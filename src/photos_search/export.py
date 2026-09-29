"""Export matched/review files and write reports atomically (DESIGN §6)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import logging
import os
import shutil
import stat
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from photos_search.matcher import NOT_INDEXED_ERROR
from photos_search.sources.base import (
    DEFERRED_STATUS,
    SOURCE_REPORT_COLUMNS,
    TIER_REPORT_COLUMNS,
    ReportSources,
    ReportSourceSummary,
    RowErrorReason,
    SourceKind,
)
from photos_search.types import REPORT_COLUMNS, ImageResult, MatchStatus

logger = logging.getLogger(__name__)

MANIFEST_NAME = ".manifest.json"
MANIFEST_VERSION = 1
HARDLINK_FALLBACK_MODE = "copy-fallback"
"""Manifest mode of a copy made because hardlinking failed (cross-device or not permitted)."""
REPORT_VERSION = 1
MASS_REMOVAL_FRACTION = 0.5
MASS_REMOVAL_MIN_FILES = 20

_SUBDIRS: dict[MatchStatus, str] = {MatchStatus.MATCH: "matched", MatchStatus.REVIEW: "_review"}


@dataclass(frozen=True, slots=True)
class ExportStats:
    created: int
    skipped: int
    replaced: int
    removed: int
    failed: int
    kept_missing: int = 0
    """Stale exports kept because their source file no longer exists on disk."""
    kept_unscanned: int = 0
    """Stale exports kept because their source was not part of this run's scan."""
    cleanup_skipped: int = 0
    """Removals withheld by the mass-removal guard (0 when cleanup ran or had nothing to do)."""


def _safe_rel(rel_path: str) -> PurePosixPath | None:
    rel = PurePosixPath(rel_path)
    if rel.is_absolute() or not rel.parts or any(p in ("", ".", "..") for p in rel.parts):
        return None
    return rel


def _key_for(result: ImageResult) -> str | None:
    sub = _SUBDIRS.get(result.status)
    rel = _safe_rel(result.rel_path)
    if sub is None or rel is None:
        return None
    return f"{sub}/{rel.as_posix()}"


def dest_for(result: ImageResult, outputs: Path) -> Path | None:
    """outputs/matched/<rel> for MATCH, outputs/_review/<rel> for REVIEW, else None."""
    key = _key_for(result)
    return None if key is None else outputs.joinpath(*key.split("/"))


def _write_tmp(path: Path, text: str) -> Path:
    """Write ``text`` to ``<name>.tmp-<pid>`` beside ``path``, fsync, return the temp path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    return tmp


def atomic_write_text(path: Path, text: str) -> None:
    """Write to ``<name>.tmp-<pid>``, fsync, then ``os.replace`` onto ``path``."""
    tmp = _write_tmp(path, text)
    try:
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


# ------------------------------------------------------------------------------ export helpers


def _is_done(dest: Path, src: Path, mode: str) -> bool:
    try:
        if mode == "symlink":
            return os.path.islink(dest) and os.readlink(dest) == str(src)
        if mode == "hardlink":
            return not dest.is_symlink() and os.path.samefile(dest, src)
        if dest.is_symlink() or not dest.is_file():
            return False
        if os.path.samefile(dest, src):
            return False  # a hardlink to the input is not a copy: editing it edits the original
        d, s = dest.stat(), src.stat()
        return d.st_size == s.st_size and d.st_mtime_ns // 1_000_000_000 == (
            s.st_mtime_ns // 1_000_000_000
        )
    except OSError:
        return False


def _has_symlinked_parent(dest: Path, outputs: Path) -> bool:
    """True when any directory between ``outputs`` (exclusive) and ``dest`` is a symlink."""
    try:
        rel = dest.parent.relative_to(outputs)
    except ValueError:
        return True
    d = outputs
    for part in rel.parts:
        d = d / part
        if d.is_symlink():
            return True
    return False


def _tmp_for(dest: Path) -> Path:
    return dest.with_name(f".{dest.name}.tmp-{os.getpid()}")


def _place(tmp: Path, dest: Path) -> None:
    if dest.is_dir() and not dest.is_symlink():
        raise IsADirectoryError(f"destination is a directory: {dest}")
    os.replace(tmp, dest)


def _copy(src: Path, dest: Path) -> None:
    tmp = _tmp_for(dest)
    try:
        shutil.copy2(src, tmp)
        _place(tmp, dest)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


class _Exporter:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.warned_fallback = False

    def create(self, src: Path, dest: Path) -> str:
        """Create dest from src; returns the mode actually used."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        if self.mode == "copy":
            _copy(src, dest)
            return "copy"
        if self.mode == "hardlink":
            tmp = _tmp_for(dest)
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()
            try:
                os.link(src, tmp)
            except OSError as exc:
                if not self.warned_fallback:
                    logger.warning("hardlink failed (%s); falling back to copy", exc)
                    self.warned_fallback = True
                _copy(src, dest)
                return HARDLINK_FALLBACK_MODE
            try:
                _place(tmp, dest)
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp.unlink()
                raise
            return "hardlink"
        if self.mode == "symlink":
            tmp = _tmp_for(dest)
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()
            os.symlink(str(src), tmp)
            try:
                _place(tmp, dest)
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp.unlink()
                raise
            return "symlink"
        raise ValueError(f"unknown export mode {self.mode!r}")


Entry = dict[str, Any]
"""Manifest entry: ``src``, ``mode`` and the dest fingerprint (``size``, ``mtime_ns``; ``ino``
for hardlinks; ``target`` for symlinks). Entries from older manifests may lack the fingerprint."""

_INT_FIELDS = ("size", "mtime_ns", "ino")


def _parse_entry(v: Any) -> Entry:
    entry: Entry = {"src": str(v["src"]), "mode": str(v.get("mode", "copy"))}
    for f in _INT_FIELDS:
        if isinstance(v.get(f), int) and not isinstance(v.get(f), bool):
            entry[f] = v[f]
    if isinstance(v.get("target"), str):
        entry["target"] = v["target"]
    return entry


def _entry_for(src: Path, mode: str, dest: Path) -> Entry:
    """Manifest entry for a dest this tool just created or verified, with its fingerprint."""
    entry: Entry = {"src": str(src), "mode": mode}
    try:
        st = os.lstat(dest)
        if mode == "symlink":
            entry["target"] = os.readlink(dest)
        else:
            entry["size"] = st.st_size
            entry["mtime_ns"] = st.st_mtime_ns
            if mode == "hardlink":
                entry["ino"] = st.st_ino
    except OSError:
        pass  # no fingerprint: treated as matching (legacy behaviour)
    return entry


def _still_ours(dest: Path, entry: Entry) -> bool:
    """False when a manifest-owned dest was replaced by the user since this tool wrote it.

    Entries without a fingerprint (older manifests) are treated as matching.
    """
    try:
        st = os.lstat(dest)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if entry.get("mode") == "symlink":
        target = entry.get("target")
        if target is None:
            return True
        try:
            return stat.S_ISLNK(st.st_mode) and os.readlink(dest) == target
        except OSError:
            return False
    if entry.get("mode") == "hardlink":
        ino = entry.get("ino")
        # Size/mtime follow the source (same inode); only the inode identifies our link.
        return ino is None or (stat.S_ISREG(st.st_mode) and st.st_ino == ino)
    size, mtime_ns = entry.get("size"), entry.get("mtime_ns")
    if size is None or mtime_ns is None:
        return True
    return stat.S_ISREG(st.st_mode) and st.st_size == size and st.st_mtime_ns == mtime_ns


def _ident(path: str | os.PathLike[str]) -> tuple[int, int] | None:
    """(st_dev, st_ino) of ``path`` following symlinks, or None if it can't be stat'ed."""
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return st.st_dev, st.st_ino


def _nfc(path: str) -> str:
    return unicodedata.normalize("NFC", path)


def _fold(key: str) -> str:
    """Key as a case-insensitive, normalisation-insensitive filesystem would see it."""
    return unicodedata.normalize("NFC", key).casefold()


def _load_manifest(path: Path) -> dict[str, Entry] | None:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = data["entries"]
        if not isinstance(entries, dict):
            raise TypeError("entries is not an object")
        return {str(k): _parse_entry(v) for k, v in entries.items()}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("export manifest %s unreadable (%s); skipping stale cleanup", path, exc)
        return None


def read_manifest_count(outputs: Path) -> int:
    """Number of exports tracked in ``outputs/.manifest.json`` (0 if missing or unreadable)."""
    path = outputs / MANIFEST_NAME
    if not path.is_file():
        return 0
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
    except (OSError, ValueError, KeyError, TypeError):
        return 0
    return len(entries) if isinstance(entries, dict) else 0


def _aliases_desired(dest: Path, candidates: Sequence[Path]) -> bool:
    """True when ``dest`` is the same directory entry as one of ``candidates``.

    Compares ``lstat`` identity (not ``samefile``, which follows links): two distinct symlinks
    or hardlinks to one source share a target, yet are different exports. ``candidates`` are the
    desired dests whose key folds to the same case/normalisation-insensitive string.
    """
    try:
        st = os.lstat(dest)
    except OSError:
        return False
    for other in candidates:
        try:
            ost = os.lstat(other)
        except OSError:
            continue
        if (st.st_dev, st.st_ino) == (ost.st_dev, ost.st_ino):
            return True
    return False


def _is_mass_removal(n_remove: int, n_manifest: int) -> bool:
    """True when a cleanup would remove more than half the manifest and more than 20 files."""
    return n_remove > MASS_REMOVAL_MIN_FILES and n_remove > MASS_REMOVAL_FRACTION * n_manifest


def _prune_empty_dirs(start: Path, stop_dirs: set[Path]) -> None:
    d = start
    while d not in stop_dirs and any(d.is_relative_to(s) for s in stop_dirs):
        try:
            d.rmdir()
        except OSError:
            return
        d = d.parent


def export_results(
    results: Sequence[ImageResult], outputs: Path, *, mode: str, prune: bool = False
) -> ExportStats:
    """§6.2 + §6.3. Per-file failures are logged and counted, never raised.

    Stale cleanup safety: an export is removed only when its source still exists, was part of
    this run's results, and now belongs in no bucket or a different one. With no results at all
    nothing is touched. A cleanup that would remove more than half the manifest and more than 20
    files is skipped unless ``prune`` is True.

    Raises OSError only if ``outputs`` itself is not writable (fatal).
    """
    outputs.mkdir(parents=True, exist_ok=True)
    if not os.access(outputs, os.W_OK):
        raise PermissionError(f"outputs directory is not writable: {outputs}")
    manifest_path = outputs / MANIFEST_NAME
    if not results:
        n = read_manifest_count(outputs)
        logger.warning(
            "no images to export; keeping %d previous exports (stale cleanup skipped)", n
        )
        return ExportStats(0, 0, 0, 0, 0)
    old = _load_manifest(manifest_path)

    desired: dict[str, Path] = {}
    # Sources of this run's results, by file identity (robust to Unicode normalisation, case and
    # symlinked aliases of --inputs); NFC path strings only for sources that could not be stat'ed.
    scanned_ids: set[tuple[int, int]] = set()
    scanned_strs: set[str] = set()
    not_indexed_ids: set[tuple[int, int]] = set()  # sources whose status is unknown this run
    not_indexed_strs: set[str] = set()
    for r in sorted(results, key=lambda r: r.rel_path):
        src_str = os.path.abspath(r.abs_path)
        ident = _ident(src_str)
        is_not_indexed = r.status is MatchStatus.ERROR and r.error == NOT_INDEXED_ERROR
        if ident is not None:
            scanned_ids.add(ident)
            if is_not_indexed:
                not_indexed_ids.add(ident)
        else:
            scanned_strs.add(_nfc(src_str))
            if is_not_indexed:
                not_indexed_strs.add(_nfc(src_str))
        key = _key_for(r)
        if key is None:
            if r.status in _SUBDIRS:
                logger.warning("skipping export of unsafe path %r", r.rel_path)
            continue
        desired[key] = Path(src_str)

    exporter = _Exporter(mode)
    new_entries: dict[str, Entry] = {}
    removed_keys: set[str] = set()
    # (key, src, existed_before) of the file being created right now, for interrupt recovery.
    current: tuple[str, Path, bool] | None = None
    created = skipped = replaced = removed = failed = 0
    kept_missing = kept_unscanned = cleanup_skipped = 0
    try:
        for key, src in desired.items():
            dest = outputs.joinpath(*key.split("/"))
            if _has_symlinked_parent(dest, outputs):
                logger.warning("refusing to export %s: a parent directory is a symlink", key)
                failed += 1
                continue
            old_entry = (old or {}).get(key)
            prev_mode = old_entry.get("mode") if old_entry else None
            # Only a copy made as a hardlink fallback (EXDEV/EPERM) counts as a done hardlink.
            fallback = mode == "hardlink" and prev_mode == HARDLINK_FALLBACK_MODE
            if _is_done(dest, src, mode) or (fallback and _is_done(dest, src, "copy")):
                skipped += 1
                done_mode = mode if _is_done(dest, src, mode) else HARDLINK_FALLBACK_MODE
                new_entries[key] = _entry_for(src, done_mode, dest)
                continue
            existed = os.path.lexists(dest)
            if existed and old_entry is None:
                # Not ours (not in the manifest) and not identical: never touch it (§6.3).
                logger.warning(
                    "not overwriting %s: file exists and was not created by this tool", key
                )
                failed += 1
                continue
            if existed and old_entry is not None and not _still_ours(dest, old_entry):
                # The user replaced our export: it is theirs now (entry dropped).
                logger.warning(
                    "not overwriting %s: file was replaced since this tool created it", key
                )
                failed += 1
                continue
            current = (key, src, existed)
            try:
                used = exporter.create(src, dest)
            except OSError as exc:
                current = None
                logger.warning("export failed for %s: %s", key, exc)
                failed += 1
                if old_entry is not None:
                    new_entries[key] = old_entry  # keep tracking a file we made earlier
                continue
            new_entries[key] = _entry_for(src, used, dest)
            current = None
            if existed:
                replaced += 1
            else:
                created += 1

        if old is not None:
            stop_dirs = {outputs / "matched", outputs / "_review"}
            # Desired dests by folded key: on case-insensitive APFS, keys differing only by case
            # or Unicode normalisation name the same file.
            desired_by_fold: dict[str, list[Path]] = {}
            for dkey in desired:
                desired_by_fold.setdefault(_fold(dkey), []).append(
                    outputs.joinpath(*dkey.split("/"))
                )
            to_remove: list[tuple[str, Entry, PurePosixPath]] = []
            for key, entry in old.items():
                if key in desired or key in new_entries:
                    continue
                rel = _safe_rel(key)
                if rel is None or rel.parts[0] not in ("matched", "_review"):
                    continue
                dest = outputs.joinpath(*rel.parts)
                if not os.path.lexists(dest):
                    continue  # deleted by the owner: stop tracking it
                if _aliases_desired(dest, desired_by_fold.get(_fold(key), [])):
                    continue  # same file as a desired dest (tracked under that key)
                src_str = entry["src"]
                src_id = _ident(src_str)
                if src_id is None:
                    # The export may be the only remaining copy: never delete it (keep owning it).
                    new_entries[key] = entry
                    kept_missing += 1
                    continue
                was_scanned = src_id in scanned_ids or _nfc(src_str) in scanned_strs
                if not was_scanned or (
                    src_id in not_indexed_ids or _nfc(src_str) in not_indexed_strs
                ):
                    # Status unknown this run (outside the scanned inputs, or not indexed).
                    new_entries[key] = entry
                    if not was_scanned:
                        kept_unscanned += 1
                    continue
                to_remove.append((key, entry, rel))
            if kept_missing:
                logger.warning(
                    "keeping %d exports whose source file no longer exists", kept_missing
                )
            if kept_unscanned:
                logger.info("keeping %d exports whose source was not scanned", kept_unscanned)
            if to_remove and not prune and _is_mass_removal(len(to_remove), len(old)):
                logger.warning(
                    "stale cleanup would remove %d of %d exports; skipped as a safety measure. "
                    "Re-run with --prune-exports (or prune_exports = true) to remove them.",
                    len(to_remove),
                    len(old),
                )
                cleanup_skipped = len(to_remove)
                new_entries.update({key: entry for key, entry, _rel in to_remove})
                to_remove = []
            for key, entry, rel in to_remove:
                dest = outputs.joinpath(*rel.parts)
                if _has_symlinked_parent(dest, outputs):
                    logger.warning("refusing to remove %s: a parent directory is a symlink", key)
                    failed += 1
                    new_entries[key] = entry
                    continue
                if not _still_ours(dest, entry):
                    # The user replaced our export: it is theirs now (entry dropped).
                    logger.warning(
                        "not removing %s: file was replaced since this tool created it", key
                    )
                    failed += 1
                    continue
                try:
                    if dest.is_symlink() or dest.is_file():
                        dest.unlink()
                        removed += 1
                    removed_keys.add(key)
                    _prune_empty_dirs(dest.parent, stop_dirs)
                except OSError as exc:
                    logger.warning("could not remove stale export %s: %s", key, exc)
                    new_entries[key] = entry
    except BaseException:
        # Interrupted (Ctrl+C) or unexpected error: record every file we own that is still on
        # disk, so later runs can verify, replace or clean it up. Then re-raise.
        entries = dict(new_entries)
        if current is not None:
            key, src, existed = current
            dest = outputs.joinpath(*key.split("/"))
            if key not in entries and not existed and os.path.lexists(dest):
                entries[key] = _entry_for(src, mode, dest)
        for key, entry in (old or {}).items():
            if key in entries or key in removed_keys:
                continue
            rel = _safe_rel(key)
            if rel is not None and os.path.lexists(outputs.joinpath(*rel.parts)):
                entries[key] = entry
        with contextlib.suppress(OSError):
            _write_manifest(manifest_path, entries)
        raise

    _write_manifest(manifest_path, new_entries)
    stats = ExportStats(
        created,
        skipped,
        replaced,
        removed,
        failed,
        kept_missing=kept_missing,
        kept_unscanned=kept_unscanned,
        cleanup_skipped=cleanup_skipped,
    )
    logger.info("export: %s", stats)
    return stats


def _write_manifest(path: Path, entries: Mapping[str, Mapping[str, Any]]) -> None:
    manifest = {
        "version": MANIFEST_VERSION,
        "entries": {k: dict(entries[k]) for k in sorted(entries)},
    }
    atomic_write_text(path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------------------ reports


def _summary(results: Sequence[ImageResult]) -> dict[str, int]:
    out = {str(s): 0 for s in MatchStatus}
    for r in results:
        out[str(r.status)] += 1
    out["total"] = len(results)
    return out


def _source_summary(s: ReportSourceSummary) -> dict[str, Any]:
    """One report.json ``sources`` entry (docs/drive/DESIGN.md §12); no timestamps or ids of a
    listing, so an unchanged folder reproduces the same bytes."""
    if s.kind is SourceKind.LOCAL:
        return {
            "kind": str(s.kind),
            "label": s.label,
            "complete": s.complete,
            "n_images": s.n_images,
        }
    return {
        "kind": str(s.kind),
        "label": s.label,
        "root_id": s.root_id,
        "url": s.url,
        "complete": s.complete,
        "from_cache": s.from_cache,
        "n_images": s.n_images,
        "skipped": {k: int(s.skipped[k]) for k in sorted(s.skipped)},
        "errors": list(s.errors),
        "tiers": {k: int(s.tiers[k]) for k in sorted(s.tiers)},
        "complete_analysis": {"analysed": int(s.n_analysed), "listed": int(s.n_images)},
    }


def _source_row(result: ImageResult, sources: ReportSources) -> dict[str, Any]:
    """``to_row()`` plus ``SOURCE_REPORT_COLUMNS`` (after ``error``). Rows without an entry in
    ``sources.rows`` are local rows."""
    row = result.to_row()
    sid = str(result.abs_path)
    info = sources.rows.get(sid)
    reason = "" if info is None else info.error_reason
    if not reason and result.status is MatchStatus.ERROR:
        reason = (
            RowErrorReason.NOT_INDEXED
            if result.error == NOT_INDEXED_ERROR
            else RowErrorReason.DECODE_FAILED
        )
    if info is not None and info.error is not None:
        row["error"] = info.error
    if info is not None and info.status is not None:
        row["status"] = info.status  # "deferred" (Drive rows only, ADR-041)
    row["source_kind"] = str(SourceKind.LOCAL if info is None else info.source_kind)
    row["source_id"] = sid if info is None else info.source_id
    row["web_link"] = "" if info is None else info.web_link
    row["error_reason"] = str(reason)
    row["analysis_tier"] = "" if info is None else info.analysis_tier
    row["deferred_reason"] = "" if info is None else info.deferred_reason
    return row


def _row_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Summary of a report with a Drive source: every ``MatchStatus`` plus ``deferred``."""
    out = {str(st): 0 for st in MatchStatus}
    out[DEFERRED_STATUS] = 0
    for row in rows:
        out[str(row["status"])] = out.get(str(row["status"]), 0) + 1
    out["total"] = len(rows)
    return out


def _kind_rank(result: ImageResult, sources: ReportSources) -> int:
    info = sources.rows.get(str(result.abs_path))
    return 0 if info is None or info.source_kind is SourceKind.LOCAL else 1


def write_reports(
    results: Sequence[ImageResult],
    outputs: Path,
    *,
    model_fingerprint: str,
    settings_summary: Mapping[str, Any],
    sources: ReportSources | None = None,
) -> tuple[Path, Path]:
    """Sort by rel_path, write report.csv and report.json atomically (§6.4).

    ``sources=None`` (every local-only run) writes today's exact bytes. With ``sources`` (a run
    with a Drive source, docs/drive/DESIGN.md §12, ADR-027) the CSV gains
    ``SOURCE_REPORT_COLUMNS``, each JSON row the same four keys after ``error``, and the JSON
    document a ``"sources"`` list between ``"summary"`` and ``"results"``; rows are ordered by
    (rel_path, local before Drive, source_id).
    """
    if sources is not None:
        return _write_source_reports(
            results,
            outputs,
            model_fingerprint=model_fingerprint,
            settings_summary=settings_summary,
            sources=sources,
        )
    ordered = sorted(results, key=lambda r: r.rel_path)
    rows = [r.to_row() for r in ordered]

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(REPORT_COLUMNS)
    for row in rows:
        writer.writerow(["" if row[c] is None else row[c] for c in REPORT_COLUMNS])
    csv_path = outputs / "report.csv"

    doc = {
        "version": REPORT_VERSION,
        "model_fingerprint": model_fingerprint,
        "settings": dict(settings_summary),
        "summary": _summary(ordered),
        "results": rows,
    }
    json_path = outputs / "report.json"
    json_text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    return _swap_reports(csv_path, buf.getvalue(), json_path, json_text)


def _write_source_reports(
    results: Sequence[ImageResult],
    outputs: Path,
    *,
    model_fingerprint: str,
    settings_summary: Mapping[str, Any],
    sources: ReportSources,
) -> tuple[Path, Path]:
    ordered = sorted(results, key=lambda r: (r.rel_path, _kind_rank(r, sources), str(r.abs_path)))
    rows = [_source_row(r, sources) for r in ordered]
    columns = (*REPORT_COLUMNS, *SOURCE_REPORT_COLUMNS, *TIER_REPORT_COLUMNS)

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(["" if row[c] is None else row[c] for c in columns])

    doc = {
        "version": REPORT_VERSION,
        "model_fingerprint": model_fingerprint,
        "settings": dict(settings_summary),
        "summary": _row_summary(rows),
        "sources": [_source_summary(s) for s in sources.summaries],
        "results": rows,
    }
    json_text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    return _swap_reports(outputs / "report.csv", buf.getvalue(), outputs / "report.json", json_text)


def _swap_reports(
    csv_path: Path, csv_text: str, json_path: Path, json_text: str
) -> tuple[Path, Path]:
    # Write and fsync both temp files first, then swap them in back to back, so an interrupt
    # can't leave a new CSV beside an old JSON (short of a crash between the two renames).
    tmps: list[Path] = []
    try:
        tmps.append(_write_tmp(csv_path, csv_text))
        tmps.append(_write_tmp(json_path, json_text))
        os.replace(tmps[0], csv_path)
        os.replace(tmps[1], json_path)
    except BaseException:
        for t in tmps:
            with contextlib.suppress(OSError):
                t.unlink()
        raise
    return csv_path, json_path
