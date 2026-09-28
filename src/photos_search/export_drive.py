"""Export Google Drive originals per root with a per-root manifest (docs/drive/DESIGN.md §10-11).

``export_drive_results`` handles ONE root: it writes ``outputs/{matched,_review}/drive/<root
dir>/...`` and ``outputs/.drive/<rootId>.json``. It never touches local exports, another root's
files, or any file that is not in this root's validated manifest (the orphan temp sweep
excepted). Cleanup runs only when this root's listing was complete in THIS run (ADR-028).
Imports ``sources.base`` only (never httpx).
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import logging
import os
import stat
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from photos_search.export import (
    MASS_REMOVAL_FRACTION,
    MASS_REMOVAL_MIN_FILES,
    _fold,
    _safe_rel,
    atomic_write_text,
)
from photos_search.matcher import NOT_INDEXED_ERROR
from photos_search.sources.base import (
    DRIVE_EXPORT_DIR,
    DRIVE_MANIFEST_DIR,
    DRIVE_MANIFEST_VERSION,
    DRIVE_TEMP_NAME_RE,
    DriveCircuitOpen,
    DriveDownloader,
    DriveError,
    DriveExportStats,
    DriveItem,
    DriveRoot,
    ErrorScope,
    is_valid_drive_id,
    redact,
)
from photos_search.types import ImageResult, MatchStatus

__all__ = [
    "COPY_FALLBACK_MODE",
    "drive_manifest_path",
    "export_drive_results",
    "read_drive_manifest",
]

logger = logging.getLogger(__name__)

COPY_FALLBACK_MODE: Final = "copy-fallback"
"""Manifest mode when ``export_mode`` is hardlink/symlink: Drive files are always copies."""

_BUCKETS: Final[dict[MatchStatus, str]] = {
    MatchStatus.MATCH: "matched",
    MatchStatus.REVIEW: "_review",
}
_BUCKET_NAMES: Final = frozenset(_BUCKETS.values())
_ENTRY_INT_FIELDS: Final = ("size", "mtime_ns", "ino")
_MODES: Final = frozenset({"copy", COPY_FALLBACK_MODE})

Entry = dict[str, Any]
"""``file_id``, ``version_key``, ``size``, ``mtime_ns``, ``ino``, ``mode``."""


class _UnsafePath(Exception):
    """A path failed the containment guard (DESIGN §10.4); nothing was touched."""


LOCK_NAME: Final = ".lock"
"""``outputs/.drive/.lock``: an exclusive ``flock`` held for each root's export, so the temp
sweep can never delete another running process's in-flight downloads."""


class DriveExportLocked(OSError):
    """Another photos-search process is exporting Drive files into the same ``outputs``."""


@contextlib.contextmanager
def _export_lock(outputs: Path) -> Iterator[None]:
    """Non-blocking exclusive lock on ``outputs/.drive/.lock`` (raises ``DriveExportLocked``)."""
    lock_dir = outputs / DRIVE_MANIFEST_DIR
    if os.path.islink(lock_dir):
        raise OSError(errno.ELOOP, f"refusing to use {lock_dir}: it is a symlink")
    lock_dir.mkdir(exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(lock_dir / LOCK_NAME, flags, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DriveExportLocked(
                errno.EWOULDBLOCK,
                f"another photos-search process is exporting Google Drive files into "
                f"{outputs}; wait for it to finish (lock: {lock_dir / LOCK_NAME})",
            ) from None
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def safe_text(text: str) -> str:
    """``text`` with every non-printable character (C0/C1 controls, bidi and other format
    characters, line separators) replaced by ``?``: for Drive names and paths printed to a
    terminal or a log (never for report values, which are data)."""
    return "".join(c if c.isprintable() else "?" for c in text)


def drive_manifest_path(outputs: Path, root: DriveRoot) -> Path:
    """``outputs/.drive/<rootId>.json`` (the id is validated, so it is a safe file name)."""
    if not is_valid_drive_id(root.root_id):
        raise ValueError(f"invalid Drive root id {root.root_id!r}")
    return outputs / DRIVE_MANIFEST_DIR / f"{root.root_id}.json"


# ------------------------------------------------------------------------------ manifest


@dataclass(slots=True)
class _Manifest:
    status: str
    """``"ok"``, ``"missing"`` or ``"corrupt"``."""
    entries: dict[str, Entry] = field(default_factory=dict)
    ignored: int = 0
    other_dirs: set[str] = field(default_factory=set)
    """Root dirs of rejected entries (a renamed root leaves its old tree in place)."""


def _key_parts(key: str, dir_name: str) -> tuple[str, ...] | None:
    """Parts of a valid key under this root (``<bucket>/drive/<dir>/<a>/.../<file>``)."""
    rel = _safe_rel(key)
    if rel is None:
        return None
    parts = rel.parts
    if (
        len(parts) < 4
        or parts[0] not in _BUCKET_NAMES
        or parts[1] != DRIVE_EXPORT_DIR
        or parts[2] != dir_name
        or any(p.startswith(".") or "\x00" in p or "\\" in p for p in parts[3:])
    ):
        return None
    return parts


def _parse_entry(v: Any) -> Entry | None:
    if not isinstance(v, dict):
        return None
    file_id, version_key = v.get("file_id"), v.get("version_key")
    if not isinstance(file_id, str) or not is_valid_drive_id(file_id):
        return None
    if not isinstance(version_key, str):
        return None
    entry: Entry = {"file_id": file_id, "version_key": version_key}
    for f in _ENTRY_INT_FIELDS:
        value = v.get(f)
        if not isinstance(value, int) or isinstance(value, bool):
            return None
        entry[f] = value
    mode = v.get("mode", "copy")
    if not isinstance(mode, str) or mode not in _MODES:
        return None
    entry["mode"] = mode
    return entry


def _load(outputs: Path, root: DriveRoot) -> _Manifest:
    path = drive_manifest_path(outputs, root)
    if not os.path.lexists(path):
        return _Manifest("missing")
    try:
        if os.path.islink(path) or os.path.islink(path.parent):
            raise ValueError("the manifest or its folder is a symlink")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("not an object")
        if data.get("version") != DRIVE_MANIFEST_VERSION:
            raise ValueError(f"unsupported version {data.get('version')!r}")
        if data.get("root_id") != root.root_id:
            raise ValueError("root_id does not match")
        raw = data.get("entries")
        if not isinstance(raw, dict):
            raise ValueError("entries is not an object")
    except (OSError, ValueError) as exc:
        logger.warning(
            "Drive export manifest %s unreadable (%s); cleanup skipped, a fresh one is written",
            safe_text(str(path)),
            safe_text(str(exc)),
        )
        return _Manifest("corrupt")
    out = _Manifest("ok")
    same_dir: dict[str, bool] = {}
    for key, value in raw.items():
        entry = _parse_entry(value)
        parts = _key_parts(key, root.dir_name) if isinstance(key, str) else None
        if entry is not None and parts is None and isinstance(key, str):
            adopted = _case_variant_key(outputs, root, key, same_dir)
            if adopted != key:
                parts = _key_parts(adopted, root.dir_name)
                if parts is not None:
                    out.entries[adopted] = entry
                    continue
        if entry is None or parts is None:
            out.ignored += 1
            rel = _safe_rel(key) if isinstance(key, str) else None
            if (
                rel is not None
                and len(rel.parts) >= 3
                and rel.parts[0] in _BUCKET_NAMES
                and rel.parts[1] == DRIVE_EXPORT_DIR
                and rel.parts[2] != root.dir_name
            ):
                out.other_dirs.add(rel.parts[2])
            continue
        out.entries[key] = entry
    return out


def _case_variant_key(outputs: Path, root: DriveRoot, key: str, cache: dict[str, bool]) -> str:
    """A key whose root dir differs from ``root.dir_name`` only by case (a Drive root renamed
    ``Trip`` -> ``trip``) is re-keyed under the new dir name, but only when both names are the
    SAME directory on disk (case-insensitive APFS). Otherwise the key is returned unchanged
    (and then rejected)."""
    rel = _safe_rel(key)
    if rel is None or len(rel.parts) < 4:
        return key
    bucket, drive_dir, old_dir = rel.parts[:3]
    if (
        bucket not in _BUCKET_NAMES
        or drive_dir != DRIVE_EXPORT_DIR
        or old_dir == root.dir_name
        or _fold(old_dir) != _fold(root.dir_name)
    ):
        return key
    marker = f"{bucket}/{old_dir}"
    if marker not in cache:
        base = outputs / bucket / DRIVE_EXPORT_DIR
        try:
            a, b = os.lstat(base / old_dir), os.lstat(base / root.dir_name)
            cache[marker] = (
                stat.S_ISDIR(a.st_mode) and not os.path.islink(base) and os.path.samestat(a, b)
            )
        except OSError:
            cache[marker] = False
    if not cache[marker]:
        return key
    return "/".join((bucket, DRIVE_EXPORT_DIR, root.dir_name, *rel.parts[3:]))


def read_drive_manifest(outputs: Path, root: DriveRoot) -> dict[str, Any] | None:
    """The validated manifest of ``root`` (only accepted entries), or None when missing or
    corrupt. ``root_dir`` is the resolved root's ``dir_name``, never the stored value."""
    m = _load(outputs, root)
    if m.status != "ok":
        return None
    return {
        "version": DRIVE_MANIFEST_VERSION,
        "root_id": root.root_id,
        "root_dir": root.dir_name,
        "entries": m.entries,
        "ignored_entries": m.ignored,
    }


def _write_manifest(outputs: Path, root: DriveRoot, entries: Mapping[str, Entry]) -> None:
    path = drive_manifest_path(outputs, root)
    if os.path.islink(path.parent):
        raise OSError(
            errno.ELOOP, f"refusing to write the Drive manifest: {path.parent} is a symlink"
        )
    doc = {
        "version": DRIVE_MANIFEST_VERSION,
        "root_id": root.root_id,
        "root_dir": root.dir_name,
        "entries": {k: dict(entries[k]) for k in sorted(entries)},
    }
    text = json.dumps(doc, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    atomic_write_text(path, text)


# ------------------------------------------------------------------------------ helpers


def _identity_ok(st: os.stat_result | None, entry: Entry) -> bool:
    return (
        st is not None
        and stat.S_ISREG(st.st_mode)
        and st.st_size == entry["size"]
        and st.st_mtime_ns == entry["mtime_ns"]
        and st.st_ino == entry["ino"]
    )


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def _md5_of(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _remove_quietly(path: Path) -> None:
    """Unlink a temp file of ours (never a directory); errors are ignored."""
    with contextlib.suppress(OSError):
        st = os.lstat(path)
        if not stat.S_ISDIR(st.st_mode):
            os.unlink(path)


# ------------------------------------------------------------------------------ exporter


@dataclass(slots=True)
class _Counts:
    created: int = 0
    skipped: int = 0
    replaced: int = 0
    moved: int = 0
    removed: int = 0
    failed: int = 0
    temp_removed: int = 0
    kept_missing: int = 0
    cleanup_skipped: int = 0
    report_only: int = 0
    downloaded_bytes: int = 0


class _RootExporter:
    """State of one ``export_drive_results`` call."""

    def __init__(
        self,
        root: DriveRoot,
        outputs: Path,
        downloader: DriveDownloader | None,
        mode: str,
    ) -> None:
        self.root = root
        self.outputs = outputs
        self.downloader = downloader
        self.entry_mode = "copy" if mode == "copy" else COPY_FALLBACK_MODE
        self.c = _Counts()
        self.new_entries: dict[str, Entry] = {}
        self.circuit_open = downloader is None
        self._real_outputs = os.path.realpath(outputs)

    # -- paths and the guard (DESIGN §10.4) ----------------------------------------------------

    def path_of(self, key: str) -> Path:
        return self.outputs.joinpath(*key.split("/"))

    def base(self, bucket: str) -> Path:
        return self.outputs / bucket / DRIVE_EXPORT_DIR / self.root.dir_name

    def guard(self, path: Path, *, is_dir: bool = False) -> None:
        """Raise ``_UnsafePath`` unless ``path`` is strictly inside (or, for a directory, equal
        to) ``<bucket>/drive/<root dir>/`` with no symlinked component on the way."""
        try:
            rel = path.relative_to(self.outputs)
        except ValueError:
            raise _UnsafePath(str(path)) from None
        parts = rel.parts
        min_parts = 3 if is_dir else 4
        if (
            len(parts) < min_parts
            or parts[0] not in _BUCKET_NAMES
            or parts[1] != DRIVE_EXPORT_DIR
            or parts[2] != self.root.dir_name
            or _safe_rel("/".join(parts)) is None
        ):
            raise _UnsafePath(rel.as_posix())
        # (a) no symlink between outputs (exclusive) and the parent (or the dir itself).
        upto = len(parts) if is_dir else len(parts) - 1
        d = self.outputs
        for part in parts[:upto]:
            d = d / part
            st = _lstat(d)
            if st is None:
                break
            if stat.S_ISLNK(st.st_mode):
                raise _UnsafePath(rel.as_posix())
        # (b) the real location stays inside the real root dir.
        base_real = os.path.realpath(self.base(parts[0]))
        target = os.path.realpath(path if is_dir else path.parent)
        if target != base_real and not target.startswith(base_real + os.sep):
            raise _UnsafePath(rel.as_posix())
        if not base_real.startswith(self._real_outputs + os.sep):
            raise _UnsafePath(rel.as_posix())

    def make_parents(self, dest: Path) -> None:
        self.guard(dest)
        d = self.outputs
        rel = dest.parent.relative_to(self.outputs)
        for part in rel.parts:
            d = d / part
            st = _lstat(d)
            if st is not None and stat.S_ISLNK(st.st_mode):
                raise _UnsafePath(str(d))
            if st is None:
                os.mkdir(d)
        self.guard(dest)

    def prune_dirs(self, start: Path, bucket: str) -> None:
        """rmdir empty parents up to and including ``<bucket>/drive/<root dir>``, never above
        and never recursive."""
        base = self.base(bucket)
        d = start
        while d == base or d.is_relative_to(base):
            try:
                self.guard(d, is_dir=True)
                os.rmdir(d)
            except (OSError, _UnsafePath):
                return
            if d == base:
                return
            d = d.parent

    # -- sweep ---------------------------------------------------------------------------------

    def sweep_temps(self) -> None:
        for bucket in sorted(_BUCKET_NAMES):
            base = self.base(bucket)
            st = _lstat(base)
            if st is None or not stat.S_ISDIR(st.st_mode):
                continue
            try:
                self.guard(base, is_dir=True)
            except _UnsafePath:
                logger.warning(
                    "unsafe export path skipped: %s", safe_text(str(base.relative_to(self.outputs)))
                )
                continue
            for dirpath, _dirnames, filenames in os.walk(base, followlinks=False):
                for name in filenames:
                    if not DRIVE_TEMP_NAME_RE.match(name):
                        continue
                    p = Path(dirpath) / name
                    try:
                        fst = os.lstat(p)
                        if not stat.S_ISREG(fst.st_mode):
                            continue
                        self.guard(p)
                        os.unlink(p)
                        self.c.temp_removed += 1
                    except (OSError, _UnsafePath) as exc:
                        logger.warning(
                            "could not remove temp file %s: %s",
                            safe_text(str(p)),
                            safe_text(str(exc)),
                        )

    # -- placing -------------------------------------------------------------------------------

    def entry_for(self, item: DriveItem, dest: Path, mode: str | None = None) -> Entry:
        st = os.lstat(dest)
        return {
            "file_id": item.file_id,
            "version_key": item.version_key,
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "ino": st.st_ino,
            "mode": mode or self.entry_mode,
        }

    def download(self, key: str, item: DriveItem, dest: Path, *, old: Entry | None) -> bool:
        """Download into a temp file beside ``dest``, verify, rename. True when placed.

        The temp file is removed on EVERY failure path (DriveError, OSError, a verification
        failure, cancellation, KeyboardInterrupt, any BaseException) before the error is
        handled or re-raised; the downloader never unlinks a partial file itself.
        """
        downloader = self.downloader
        assert downloader is not None
        self.make_parents(dest)
        tmp = dest.parent / f".{dest.name}.tmp-{os.getpid()}"
        self.guard(tmp)
        if os.path.lexists(tmp):
            # Not created by this call (a leftover the sweep did not remove, e.g. a directory):
            # never write through it or delete it; this one file fails, the export goes on.
            logger.warning(
                "not overwriting %s: a temporary path already exists: %s",
                safe_text(key),
                safe_text(tmp.name),
            )
            self.c.failed += 1
            return False
        downloaded = False
        owned = True  # False when the O_EXCL create found someone else's file
        try:
            try:
                n = downloader.download_to(item, tmp)
            except FileExistsError:
                owned = False
                raise
            if item.size and n != item.size:
                raise _Mismatch(f"size {n} != {item.size}")
            if item.md5 and _md5_of(tmp) != item.md5.lower():
                raise _Mismatch("md5 does not match Drive's md5Checksum")
            self.guard(dest)
            st = _lstat(dest)
            if old is not None:
                if not _identity_ok(st, old):
                    raise _NotOurs("file was replaced since this tool created it")
            elif st is not None:
                raise _NotOurs("file exists and was not created by this tool")
            downloaded = True
            os.replace(tmp, dest)
            self.new_entries[key] = self.entry_for(item, dest)
        except BaseException as exc:
            renamed = downloaded and not os.path.lexists(tmp)
            if owned:
                _remove_quietly(tmp)
            if renamed and key not in self.new_entries:
                with contextlib.suppress(OSError):
                    self.new_entries[key] = self.entry_for(item, dest)
            if isinstance(exc, _NotOurs):
                logger.warning("not overwriting %s: %s", safe_text(key), safe_text(str(exc)))
                self.c.failed += 1
                return False
            if isinstance(exc, _Mismatch):
                logger.warning(
                    "Drive export failed for %s: %s", safe_text(key), safe_text(str(exc))
                )
                self.c.failed += 1
                return False
            raise
        self.c.downloaded_bytes += n
        return True


class _Mismatch(Exception):
    """Post-download verification failed (size or md5)."""


class _NotOurs(Exception):
    """The dest appeared or changed while downloading."""


def _results_by_file(results: Sequence[ImageResult]) -> dict[str, ImageResult]:
    return {str(r.abs_path): r for r in results}


def export_drive_results(
    results: Sequence[ImageResult],
    items: Mapping[str, DriveItem],
    root: DriveRoot,
    outputs: Path,
    *,
    downloader: DriveDownloader | None,
    listing_complete: bool,
    mode: str,
    prune: bool = False,
) -> DriveExportStats:
    """Export ONE root (DESIGN §11, ``sources.base.ExportDriveResultsFn``).

    ``items`` maps ``source_id`` to this root's items, including reported skips (items with a
    ``skip_reason``), so cleanup can tell "no longer listed" from "listed but not exportable".
    Per-file failures are counted, never raised; an unwritable ``outputs`` is fatal
    (``OSError``). On any ``BaseException`` the manifest is saved with every owned file still
    on disk, no temp file is left behind, and the exception is re-raised.

    ``hardlink``/``symlink`` modes fall back to copies (manifest mode ``copy-fallback``); the
    CLI logs the one-per-run WARNING for that.
    """
    outputs.mkdir(parents=True, exist_ok=True)
    if not os.access(outputs, os.W_OK):
        raise PermissionError(f"outputs directory is not writable: {outputs}")
    with _export_lock(outputs):
        return _export_locked(
            results,
            items,
            root,
            outputs,
            downloader=downloader,
            listing_complete=listing_complete,
            mode=mode,
            prune=prune,
        )


def _export_locked(
    results: Sequence[ImageResult],
    items: Mapping[str, DriveItem],
    root: DriveRoot,
    outputs: Path,
    *,
    downloader: DriveDownloader | None,
    listing_complete: bool,
    mode: str,
    prune: bool,
) -> DriveExportStats:
    manifest_path = drive_manifest_path(outputs, root)
    ex = _RootExporter(root, outputs, downloader, mode)
    label = safe_text(root.dir_name)

    ex.sweep_temps()
    old = _load(outputs, root)
    if old.ignored:
        logger.warning(
            "ignored %d invalid entries in %s (never acted on)", old.ignored, manifest_path
        )
    for other in sorted(old.other_dirs):
        logger.warning("previous exports of %s are kept under %s", label, safe_text(other))
    old_entries = dict(old.entries)
    consumed: set[str] = set()  # old keys moved away or removed
    by_file = _results_by_file(results)

    # Desired exports of this run.
    desired: dict[str, tuple[DriveItem, Path]] = {}
    prefix = root.rel_prefix + "/"
    for r in sorted(results, key=lambda r: r.rel_path):
        bucket = _BUCKETS.get(r.status)
        if bucket is None:
            continue
        item = items.get(str(r.abs_path))
        key = f"{bucket}/{r.rel_path}"
        if item is None or item.skip_reason is not None:
            logger.warning(
                "cannot export %s: not a downloadable file of this Drive root", safe_text(key)
            )
            ex.c.failed += 1
            continue
        if key in desired:
            logger.warning("cannot export %s: duplicate export path", safe_text(key))
            ex.c.failed += 1
            continue
        if not r.rel_path.startswith(prefix) or _key_parts(key, root.dir_name) is None:
            logger.warning("unsafe export path skipped: %s", safe_text(key))
            ex.c.failed += 1
            continue
        desired[key] = (item, ex.path_of(key))

    try:
        for key, (item, dest) in desired.items():
            _place_one(ex, key, item, dest, old_entries, desired, consumed)

        # Carry over / clean up the remaining old entries.
        remaining = {k: e for k, e in old_entries.items() if k not in consumed and k not in desired}
        run_cleanup = listing_complete and old.status == "ok"
        if not run_cleanup:
            why = (
                "no previous manifest"
                if old.status != "ok"
                else "listing incomplete or loaded from the cache"
            )
            if remaining or old.status != "ok":
                logger.info("Drive export cleanup skipped for %s: %s", label, why)
            for k, e in remaining.items():
                if _identity_ok(_lstat(ex.path_of(k)), e):
                    ex.new_entries.setdefault(k, e)
        else:
            _cleanup(ex, remaining, items, by_file, desired, len(old_entries), prune, consumed)
    except BaseException:
        entries = dict(ex.new_entries)
        for k, e in old_entries.items():
            if k in entries or k in consumed:
                continue
            with contextlib.suppress(OSError):
                if _identity_ok(_lstat(ex.path_of(k)), e):
                    entries[k] = e
        with contextlib.suppress(OSError):
            _write_manifest(outputs, root, entries)
        raise

    _write_manifest(outputs, root, ex.new_entries)
    c = ex.c
    stats = DriveExportStats(
        created=c.created,
        skipped=c.skipped,
        replaced=c.replaced,
        moved=c.moved,
        removed=c.removed,
        failed=c.failed,
        ignored_entries=old.ignored,
        temp_removed=c.temp_removed,
        kept_missing=c.kept_missing,
        cleanup_skipped=c.cleanup_skipped,
        cleanup_not_run=not (listing_complete and old.status == "ok"),
        report_only=c.report_only,
        downloaded_bytes=c.downloaded_bytes,
    )
    logger.info("Drive export %s: %s", label, stats)
    return stats


def _find_move(
    ex: _RootExporter,
    item: DriveItem,
    old_entries: Mapping[str, Entry],
    desired: Mapping[str, Any],
    consumed: set[str],
) -> tuple[str, Entry] | None:
    for k in sorted(old_entries):
        e = old_entries[k]
        if (
            k in desired
            or k in consumed
            or e["file_id"] != item.file_id
            or e["version_key"] != item.version_key
        ):
            continue
        if _identity_ok(_lstat(ex.path_of(k)), e):
            return k, e
    return None


def _place_one(
    ex: _RootExporter,
    key: str,
    item: DriveItem,
    dest: Path,
    old_entries: dict[str, Entry],
    desired: Mapping[str, Any],
    consumed: set[str],
) -> None:
    """DESIGN §11.2 steps 1-5 for one desired export; per-file errors are counted."""
    entry = old_entries.get(key)
    was_adopted = False
    try:
        ex.guard(dest)
        st = _lstat(dest)
        if st is not None and (entry is None or not _identity_ok(st, entry)):
            adopted = _adopt_case_alias(ex, key, item, dest, st, old_entries, consumed)
            if adopted is not None:
                entry, was_adopted = adopted, True
                st = _lstat(dest)
        if st is not None:
            if entry is None or not _identity_ok(st, entry):
                why = (
                    "file exists and was not created by this tool"
                    if entry is None
                    else "file was replaced since this tool created it"
                )
                logger.warning("not overwriting %s: %s", safe_text(key), why)
                ex.c.failed += 1
                return
            if entry["file_id"] == item.file_id and entry["version_key"] == item.version_key:
                ex.new_entries[key] = entry
                if not was_adopted:
                    ex.c.skipped += 1
                return
            if ex.circuit_open and not _has_local(ex, item):
                ex.new_entries[key] = entry  # still ours, previous version
                ex.c.report_only += 1
                return
            if _download(ex, key, item, dest, old=entry):
                ex.c.replaced += 1
            elif key not in ex.new_entries and _identity_ok(_lstat(dest), entry):
                ex.new_entries[key] = entry  # keep tracking our earlier file
            return
        # dest missing
        move = _find_move(ex, item, old_entries, desired, consumed)
        if move is not None:
            src_key, src_entry = move
            src = ex.path_of(src_key)
            ex.guard(src)
            ex.make_parents(dest)
            ex.guard(dest)
            if os.path.lexists(dest):
                raise FileExistsError(errno.EEXIST, "destination appeared", str(dest))
            # Record first: a rename keeps size, mtime and inode, so an interrupt right after
            # the rename still leaves a manifest that owns the moved file.
            consumed.add(src_key)
            ex.new_entries[key] = dict(src_entry)
            try:
                os.rename(src, dest)
            except BaseException:
                if not _moved_to(src, dest, src_entry):  # it did not happen: undo the record
                    consumed.discard(src_key)
                    ex.new_entries.pop(key, None)
                raise
            ex.new_entries[key] = {**src_entry, **ex.entry_for(item, dest, src_entry["mode"])}
            ex.c.moved += 1
            ex.prune_dirs(src.parent, src_key.split("/", 1)[0])
            return
        if ex.circuit_open and not _has_local(ex, item):
            ex.c.report_only += 1
            return
        if _download(ex, key, item, dest, old=None):
            ex.c.created += 1
    except _UnsafePath:
        logger.warning("unsafe export path skipped: %s", safe_text(key))
        ex.c.failed += 1
    except OSError as exc:
        logger.warning("export failed for %s: %s", safe_text(key), safe_text(redact(str(exc))))
        ex.c.failed += 1


def _moved_to(src: Path, dest: Path, entry: Entry) -> bool:
    """True when our file (``entry``'s identity) is now at ``dest`` and no longer at ``src``:
    an interrupt landed after a rename completed."""
    try:
        if not _identity_ok(os.lstat(dest), entry):
            return False
        if os.path.samefile(src.parent, dest.parent):
            # Same folder (a case-only rename on a case-insensitive filesystem): compare the
            # exact directory entry names, since both spellings resolve to the same file.
            names = os.listdir(dest.parent)
            return dest.name in names and src.name not in names
        return not os.path.lexists(src)
    except OSError:
        return False


def _adopt_case_alias(
    ex: _RootExporter,
    key: str,
    item: DriveItem,
    dest: Path,
    st: os.stat_result,
    old_entries: Mapping[str, Entry],
    consumed: set[str],
) -> Entry | None:
    """A Drive file renamed only by case (``beach.jpg`` -> ``Beach.jpg``) on a
    case-insensitive filesystem: ``dest`` already IS our old export under the old key. Adopt
    that entry (same file id, same inode and an untouched identity), rename the file to the new
    case through a temp name, and record it under the new key. None when there is no such
    entry (the dest is then not ours)."""
    for k in sorted(old_entries):
        e = old_entries[k]
        if k == key or k in consumed or k in ex.new_entries or e["file_id"] != item.file_id:
            continue
        if _fold(k) != _fold(key):
            continue
        src = ex.path_of(k)
        kst = _lstat(src)
        if kst is None or not _identity_ok(kst, e) or not os.path.samestat(kst, st):
            continue
        ex.guard(src)
        consumed.add(k)
        adopted: Entry = dict(e)
        ex.new_entries[key] = adopted
        try:
            if src.name != dest.name:
                tmp = dest.parent / f".{dest.name}.tmp-{os.getpid()}"
                ex.guard(tmp)
                if os.path.lexists(tmp):
                    raise FileExistsError(errno.EEXIST, "temporary file exists", str(tmp))
                os.rename(src, tmp)
                try:
                    os.rename(tmp, dest)
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.rename(tmp, src)
                    raise
        except BaseException:
            if src.name != dest.name and not _moved_to(src, dest, e):
                consumed.discard(k)
                ex.new_entries.pop(key, None)
            raise
        nst = os.lstat(dest)
        adopted.update(size=nst.st_size, mtime_ns=nst.st_mtime_ns, ino=nst.st_ino)
        ex.c.moved += 1
        logger.info("Drive export %s renamed to %s (case change)", safe_text(k), safe_text(key))
        return adopted
    return None


def _has_local(ex: _RootExporter, item: DriveItem) -> bool:
    """The downloader can serve ``item`` without a request (the T4 spool; review CR-8)."""
    has_local = getattr(ex.downloader, "has_local", None)
    if has_local is None:
        return False
    try:
        return bool(has_local(item))
    except Exception:  # a broken hook never breaks the export
        return False


def _download(
    ex: _RootExporter, key: str, item: DriveItem, dest: Path, *, old: Entry | None
) -> bool:
    """``ex.download`` with Drive errors mapped to counts (the temp file is already gone)."""
    try:
        return ex.download(key, item, dest, old=old)
    except DriveCircuitOpen:
        ex.circuit_open = True
        ex.c.report_only += 1
        return False
    except DriveError as exc:
        if exc.scope is ErrorScope.RUN:
            # Systemic (offline, key, quota): the breaker is now open; stop downloading.
            ex.circuit_open = True
            ex.c.report_only += 1
            logger.warning(
                "Google Drive: %s; remaining exports of %s skipped",
                safe_text(exc.message),
                safe_text(ex.root.dir_name),
            )
            return False
        logger.warning("Drive export failed for %s: %s", safe_text(key), safe_text(exc.message))
        ex.c.failed += 1
        return False


def _cleanup(
    ex: _RootExporter,
    remaining: Mapping[str, Entry],
    items: Mapping[str, DriveItem],
    by_file: Mapping[str, ImageResult],
    desired: Mapping[str, tuple[DriveItem, Path]],
    n_manifest: int,
    prune: bool,
    consumed: set[str],
) -> None:
    """DESIGN §11.3 rules 1-6, the mass-removal guard, then guarded unlinks."""
    listed_ids = {it.file_id for it in items.values()}
    skipped_ids = {it.file_id for it in items.values() if it.skip_reason is not None}
    results_by_id = {items[sid].file_id: r for sid, r in by_file.items() if sid in items}
    desired_by_fold: dict[str, list[Path]] = {}
    for dkey, (_item, dpath) in desired.items():
        desired_by_fold.setdefault(_fold(dkey), []).append(dpath)
    candidates: list[tuple[str, Entry]] = []
    for key, entry in sorted(remaining.items()):
        dest = ex.path_of(key)
        try:
            st = _lstat(dest)
        except OSError:
            ex.new_entries[key] = entry
            continue
        if st is None:
            continue  # 1. gone: stop tracking
        if not _identity_ok(st, entry):
            logger.warning(
                "keeping %s: file was replaced since this tool created it", safe_text(key)
            )
            continue  # 2. the user's now
        fid = entry["file_id"]
        if fid not in listed_ids:
            ex.new_entries[key] = entry  # 3. missing from Drive: keep (ADR-023 rule 2)
            ex.c.kept_missing += 1
            continue
        r = results_by_id.get(fid)
        if (
            fid in skipped_ids
            or r is None
            or (r.status is MatchStatus.ERROR and r.error == NOT_INDEXED_ERROR)
        ):
            ex.new_entries[key] = entry  # 4. status unknown this run: carried over
            continue
        if _aliases(st, desired_by_fold.get(_fold(key), [])):
            continue  # 5. case alias of a desired dest: drop the entry, keep the file
        candidates.append((key, entry))  # 6.
    if ex.c.kept_missing:
        logger.warning(
            "keeping %d Drive exports of %s whose file is no longer listed",
            ex.c.kept_missing,
            safe_text(ex.root.dir_name),
        )
    if (
        candidates
        and not prune
        and len(candidates) > MASS_REMOVAL_MIN_FILES
        and len(candidates) > MASS_REMOVAL_FRACTION * n_manifest
    ):
        logger.warning(
            "Drive export cleanup for %s would remove %d of %d exports; skipped as a safety "
            "measure. Re-run with --prune-exports (or prune_exports = true) to remove them.",
            safe_text(ex.root.dir_name),
            len(candidates),
            n_manifest,
        )
        ex.c.cleanup_skipped = len(candidates)
        ex.new_entries.update(candidates)
        return
    for key, entry in candidates:
        dest = ex.path_of(key)
        try:
            ex.guard(dest)
            if not _identity_ok(_lstat(dest), entry):
                logger.warning(
                    "not removing %s: file was replaced since this tool created it",
                    safe_text(key),
                )
                continue
            os.unlink(dest)
            consumed.add(key)
            ex.c.removed += 1
            ex.prune_dirs(dest.parent, key.split("/", 1)[0])
        except _UnsafePath:
            logger.warning("unsafe export path skipped: %s", safe_text(key))
            ex.c.failed += 1
            ex.new_entries[key] = entry
        except OSError as exc:
            logger.warning(
                "could not remove stale Drive export %s: %s", safe_text(key), safe_text(str(exc))
            )
            ex.new_entries[key] = entry


def _aliases(st: os.stat_result, candidates: Sequence[Path]) -> bool:
    for other in candidates:
        ost = _lstat(other)
        if ost is not None and (st.st_dev, st.st_ino) == (ost.st_dev, ost.st_ino):
            return True
    return False
