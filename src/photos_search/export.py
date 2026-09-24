"""Export matched/review files and write reports atomically (DESIGN §6)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import logging
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from photos_search.matcher import NOT_INDEXED_ERROR
from photos_search.types import REPORT_COLUMNS, ImageResult, MatchStatus

logger = logging.getLogger(__name__)

MANIFEST_NAME = ".manifest.json"
MANIFEST_VERSION = 1
HARDLINK_FALLBACK_MODE = "copy-fallback"
"""Manifest mode of a copy made because hardlinking failed (cross-device or not permitted)."""
REPORT_VERSION = 1

_SUBDIRS: dict[MatchStatus, str] = {MatchStatus.MATCH: "matched", MatchStatus.REVIEW: "_review"}


@dataclass(frozen=True, slots=True)
class ExportStats:
    created: int
    skipped: int
    replaced: int
    removed: int
    failed: int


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


def _load_manifest(path: Path) -> dict[str, dict[str, str]] | None:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = data["entries"]
        if not isinstance(entries, dict):
            raise TypeError("entries is not an object")
        return {
            str(k): {"src": str(v["src"]), "mode": str(v.get("mode", "copy"))}
            for k, v in entries.items()
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("export manifest %s unreadable (%s); skipping stale cleanup", path, exc)
        return None


def _prune_empty_dirs(start: Path, stop_dirs: set[Path]) -> None:
    d = start
    while d not in stop_dirs and any(d.is_relative_to(s) for s in stop_dirs):
        try:
            d.rmdir()
        except OSError:
            return
        d = d.parent


def export_results(results: Sequence[ImageResult], outputs: Path, *, mode: str) -> ExportStats:
    """§6.2 + §6.3. Per-file failures are logged and counted, never raised.

    Raises OSError only if ``outputs`` itself is not writable (fatal).
    """
    outputs.mkdir(parents=True, exist_ok=True)
    if not os.access(outputs, os.W_OK):
        raise PermissionError(f"outputs directory is not writable: {outputs}")
    manifest_path = outputs / MANIFEST_NAME
    old = _load_manifest(manifest_path)

    desired: dict[str, Path] = {}
    not_indexed: set[str] = set()  # sources whose status is unknown this run
    for r in sorted(results, key=lambda r: r.rel_path):
        src_str = os.path.abspath(r.abs_path)
        if r.status is MatchStatus.ERROR and r.error == NOT_INDEXED_ERROR:
            not_indexed.add(src_str)
        key = _key_for(r)
        if key is None:
            if r.status in _SUBDIRS:
                logger.warning("skipping export of unsafe path %r", r.rel_path)
            continue
        desired[key] = Path(src_str)

    exporter = _Exporter(mode)
    new_entries: dict[str, dict[str, str]] = {}
    removed_keys: set[str] = set()
    # (key, src, existed_before) of the file being created right now, for interrupt recovery.
    current: tuple[str, Path, bool] | None = None
    created = skipped = replaced = removed = failed = 0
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
                new_entries[key] = {"src": str(src), "mode": done_mode}
                continue
            existed = dest.exists() or dest.is_symlink()
            if existed and old_entry is None:
                # Not ours (not in the manifest) and not identical: never touch it (§6.3).
                logger.warning(
                    "not overwriting %s: file exists and was not created by this tool", key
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
            new_entries[key] = {"src": str(src), "mode": used}
            current = None
            if existed:
                replaced += 1
            else:
                created += 1

        if old is not None:
            stop_dirs = {outputs / "matched", outputs / "_review"}
            for key, entry in old.items():
                if key in desired or key in new_entries:
                    continue
                rel = _safe_rel(key)
                if rel is None or rel.parts[0] not in ("matched", "_review"):
                    continue
                src_str = entry["src"]
                src_gone = not os.path.lexists(src_str)
                if not src_gone and src_str in not_indexed:
                    # Status unknown this run (e.g. not indexed after a fingerprint change).
                    new_entries[key] = entry
                    continue
                dest = outputs.joinpath(*rel.parts)
                if _has_symlinked_parent(dest, outputs):
                    logger.warning("refusing to remove %s: a parent directory is a symlink", key)
                    failed += 1
                    new_entries[key] = entry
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
                entries[key] = {"src": str(src), "mode": mode}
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
    stats = ExportStats(created, skipped, replaced, removed, failed)
    logger.info("export: %s", stats)
    return stats


def _write_manifest(path: Path, entries: Mapping[str, Mapping[str, str]]) -> None:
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


def write_reports(
    results: Sequence[ImageResult],
    outputs: Path,
    *,
    model_fingerprint: str,
    settings_summary: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Sort by rel_path, write report.csv and report.json atomically (§6.4)."""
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

    # Write and fsync both temp files first, then swap them in back to back, so an interrupt
    # can't leave a new CSV beside an old JSON (short of a crash between the two renames).
    tmps: list[Path] = []
    try:
        tmps.append(_write_tmp(csv_path, buf.getvalue()))
        tmps.append(_write_tmp(json_path, json_text))
        os.replace(tmps[0], csv_path)
        os.replace(tmps[1], json_path)
    except BaseException:
        for t in tmps:
            with contextlib.suppress(OSError):
                t.unlink()
        raise
    return csv_path, json_path
