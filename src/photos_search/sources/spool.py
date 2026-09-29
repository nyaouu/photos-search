"""Download-once spool for Tier 2 originals (docs/tiered/DESIGN.md §6, ADR-046).

One spool per Drive command, shared by every root: ``<cache_dir>/spool/<run_id>/``.

- ``cache_dir/spool`` must be a real directory owned by us; it is created and kept at 0700.
- The run directory is created as ``.<run_id>.tmp`` (0700), locked (``flock`` on ``.lock``
  inside it), then renamed to ``<run_id>``; the lock is held until ``close()``. At start, sibling
  run directories whose lock can be taken are stale and are removed (while holding their lock).
- Every file operation inside the run directory goes through one directory descriptor opened
  with ``O_DIRECTORY | O_NOFOLLOW`` (``dir_fd=``), never following symlinks.
- Only names ``<driveId>``, ``<driveId>.part`` and ``.lock`` are ever created or deleted, and
  only regular files; deletion is never recursive.
- Export reads a spooled original by **copying** it (never a hardlink), after checking that the
  file still has the size and mtime recorded right after its md5 was verified.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import logging
import os
import re
import stat
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from photos_search.sources.base import is_valid_drive_id

__all__ = ["SPOOL_DIRNAME", "Spool", "SpoolError", "sweep_stale"]

logger = logging.getLogger(__name__)

SPOOL_DIRNAME: Final = "spool"
LOCK_NAME: Final = ".lock"
_RUN_RE: Final = re.compile(r"[0-9a-f]{32}")
_TMP_RE: Final = re.compile(r"\.([0-9a-f]{32})\.tmp")
_FILE_RE: Final = re.compile(r"[A-Za-z0-9_-]{10,128}(\.part)?")
_COPY_CHUNK: Final = 1024 * 1024
_NOFOLLOW: Final = os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_DIR_FLAGS: Final = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _NOFOLLOW


class SpoolError(OSError):
    """The spool cannot be used safely (a symlink, a foreign owner, a changed file)."""


@dataclass(slots=True)
class _Entry:
    version_key: str
    size: int
    mtime_ns: int
    ino: int = 0
    dev: int = 0
    kept: bool = False


STALE_UNLOCKED_S: Final = 600.0
"""A run directory without a held lock is removed only when older than this: a concurrent run
may be between creating its directory and taking its lock."""


def _ensure_private_dir(path: Path) -> int:
    """``path`` exists as a real directory owned by us with mode 0700 (created if missing).
    Returns a descriptor of it (opened ``O_DIRECTORY | O_NOFOLLOW``); owner and mode are
    checked and fixed through that descriptor, so a later swap cannot redirect us."""
    with contextlib.suppress(FileExistsError):
        os.mkdir(path, 0o700)
    try:
        fd = os.open(path, _DIR_FLAGS)
    except OSError as exc:
        raise SpoolError(errno.ENOTDIR, f"refusing to use {path}: not a real directory") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise SpoolError(errno.ENOTDIR, f"refusing to use {path}: not a real directory")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise SpoolError(errno.EPERM, f"refusing to use {path}: owned by another user")
        if stat.S_IMODE(st.st_mode) != 0o700:
            os.fchmod(fd, 0o700)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _remove_run_dir(root: Path, name: str, *, lock_fd: int | None) -> int:
    """Delete our own files in ``root/name`` (regular files with spool names only), then rmdir.
    Returns the number of files removed. Never follows symlinks, never recursive."""
    path = root / name
    try:
        dfd = os.open(path, _DIR_FLAGS)
    except OSError:
        return 0
    removed = 0
    try:
        for entry in os.listdir(dfd):
            if entry == LOCK_NAME or _FILE_RE.fullmatch(entry) is None:
                continue
            with contextlib.suppress(OSError):
                st = os.stat(entry, dir_fd=dfd, follow_symlinks=False)
                if stat.S_ISREG(st.st_mode):
                    os.unlink(entry, dir_fd=dfd)
                    removed += 1
        with contextlib.suppress(OSError):
            st = os.stat(LOCK_NAME, dir_fd=dfd, follow_symlinks=False)
            if stat.S_ISREG(st.st_mode):
                os.unlink(LOCK_NAME, dir_fd=dfd)
    finally:
        os.close(dfd)
        if lock_fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
    with contextlib.suppress(OSError):
        os.rmdir(path)
    return removed


def sweep_stale(root: Path) -> int:
    """Remove run directories under ``root`` whose ``.lock`` is not held (a crashed or killed
    run). A directory without a lock file is stale too. Returns the files removed."""
    removed = 0
    try:
        names = os.listdir(root)
    except OSError:
        return 0
    for name in sorted(names):
        if _RUN_RE.fullmatch(name) is None and _TMP_RE.fullmatch(name) is None:
            continue
        path = root / name
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            continue
        young = time.time() - st.st_mtime < STALE_UNLOCKED_S
        if young and _TMP_RE.fullmatch(name) is not None:
            continue  # another run may be setting it up right now
        lock_fd: int | None = None
        try:
            dfd = os.open(path, _DIR_FLAGS)
            try:
                lock_fd = os.open(LOCK_NAME, os.O_RDWR | _NOFOLLOW, dir_fd=dfd)
            finally:
                os.close(dfd)
        except FileNotFoundError:
            if young:
                continue
            lock_fd = None
        except OSError:
            continue
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(lock_fd)
                continue  # a live run owns it
        n = _remove_run_dir(root, name, lock_fd=lock_fd)
        removed += n
        logger.info("removed a stale download spool (%d files)", n)
    return removed


class Spool:
    """The per-command spool. Thread-safe. Use as a context manager (``close`` removes it)."""

    def __init__(self, cache_dir: Path, *, budget_bytes: int) -> None:
        if budget_bytes < 1:
            raise ValueError("spool budget must be >= 1 byte")
        self._budget = int(budget_bytes)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._root = cache_dir / SPOOL_DIRNAME
        rfd = _ensure_private_dir(self._root)
        try:
            sweep_stale(self._root)
            self._run_id = uuid.uuid4().hex
            tmp_name = f".{self._run_id}.tmp"
            os.mkdir(tmp_name, 0o700, dir_fd=rfd)
            tfd = os.open(tmp_name, _DIR_FLAGS, dir_fd=rfd)
            try:
                self._lock_fd = os.open(
                    LOCK_NAME, os.O_RDWR | os.O_CREAT | os.O_EXCL | _NOFOLLOW, 0o600, dir_fd=tfd
                )
            finally:
                os.close(tfd)
            fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.rename(tmp_name, self._run_id, src_dir_fd=rfd, dst_dir_fd=rfd)
            self._dfd = os.open(self._run_id, _DIR_FLAGS, dir_fd=rfd)
        finally:
            os.close(rfd)
        self._dir = self._root / self._run_id
        self._entries: dict[str, _Entry] = {}
        self._lock = threading.Lock()
        self._closed = False
        self.n_copies = 0
        """Exports served from the spool (for the summary and tests)."""

    # -- properties ----------------------------------------------------------------------------

    @property
    def path(self) -> Path:
        return self._dir

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def budget_bytes(self) -> int:
        return self._budget

    @property
    def kept_bytes(self) -> int:
        with self._lock:
            return sum(e.size for e in self._entries.values() if e.kept)

    @property
    def held_bytes(self) -> int:
        with self._lock:
            return sum(e.size for e in self._entries.values())

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    # -- helpers -------------------------------------------------------------------------------

    @staticmethod
    def _check_id(file_id: str) -> None:
        if not is_valid_drive_id(file_id):
            raise SpoolError(errno.EINVAL, "not a valid Google Drive id")

    def _check_open(self) -> None:
        if self._closed:
            raise SpoolError(errno.EBADF, "the spool is closed")

    # -- writing -------------------------------------------------------------------------------

    def fetch_into(self, file_id: str, version_key: str, download: Callable[[Path], int]) -> int:
        """Download one original with ``download(part_path)`` (which must create the file with
        ``O_EXCL | O_NOFOLLOW`` and verify size and md5), then rename it into place. Returns its
        size. A previous entry for the same id is replaced."""
        self._check_open()
        self._check_id(file_id)
        part = f"{file_id}.part"
        with contextlib.suppress(FileNotFoundError):
            st = os.stat(part, dir_fd=self._dfd, follow_symlinks=False)
            if stat.S_ISREG(st.st_mode):
                os.unlink(part, dir_fd=self._dfd)
        try:
            download(self._dir / part)
            st = os.stat(part, dir_fd=self._dfd, follow_symlinks=False)
            if not stat.S_ISREG(st.st_mode):
                raise SpoolError(errno.EINVAL, "spooled download is not a regular file")
            os.replace(part, file_id, src_dir_fd=self._dfd, dst_dir_fd=self._dfd)
        except BaseException:
            with contextlib.suppress(OSError):
                st2 = os.stat(part, dir_fd=self._dfd, follow_symlinks=False)
                if stat.S_ISREG(st2.st_mode):
                    os.unlink(part, dir_fd=self._dfd)
            raise
        st = os.stat(file_id, dir_fd=self._dfd, follow_symlinks=False)
        with self._lock:
            self._entries[file_id] = _Entry(
                version_key, st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev
            )
        return st.st_size

    def read_bytes(self, file_id: str) -> bytes:
        self._check_open()
        entry = self._entry(file_id)
        fd = os.open(file_id, os.O_RDONLY | _NOFOLLOW, dir_fd=self._dfd)
        with os.fdopen(fd, "rb") as fh:
            self._verify(os.fstat(fh.fileno()), entry)
            return fh.read()

    # -- state ---------------------------------------------------------------------------------

    def _entry(self, file_id: str) -> _Entry:
        with self._lock:
            entry = self._entries.get(file_id)
        if entry is None:
            raise SpoolError(errno.ENOENT, "not in the spool")
        return entry

    @staticmethod
    def _verify(st: os.stat_result, entry: _Entry) -> None:
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_size != entry.size
            or st.st_mtime_ns != entry.mtime_ns
            or (entry.ino and (st.st_ino, st.st_dev) != (entry.ino, entry.dev))
        ):
            raise SpoolError(errno.ESTALE, "the spooled file changed after it was verified")

    def has(self, file_id: str, version_key: str) -> bool:
        with self._lock:
            entry = self._entries.get(file_id)
            return entry is not None and entry.version_key == version_key and not self._closed

    def keep(self, file_id: str) -> None:
        """Mark a spooled file as needed for export (it is not removed by ``discard_unkept``)."""
        with self._lock:
            entry = self._entries.get(file_id)
            if entry is not None:
                entry.kept = True

    def discard(self, file_id: str) -> None:
        with self._lock:
            entry = self._entries.pop(file_id, None)
        if entry is None or self._closed:
            return
        with contextlib.suppress(OSError):
            st = os.stat(file_id, dir_fd=self._dfd, follow_symlinks=False)
            if stat.S_ISREG(st.st_mode):
                os.unlink(file_id, dir_fd=self._dfd)

    def discard_unkept(self) -> int:
        with self._lock:
            ids = [fid for fid, e in self._entries.items() if not e.kept]
        for fid in ids:
            self.discard(fid)
        return len(ids)

    def room_for(self, n_bytes: int) -> bool:
        """Whether ``n_bytes`` more can be spooled without exceeding the budget (a single file
        larger than the whole budget is allowed alone)."""
        held = self.held_bytes
        return held == 0 or held + max(0, n_bytes) <= self._budget

    # -- export --------------------------------------------------------------------------------

    def copy_to(self, file_id: str, version_key: str, dest: Path) -> int:
        """Copy a spooled original to ``dest`` (created ``O_EXCL | O_NOFOLLOW``, mode 0o644,
        fsynced), checking the recorded identity first. Returns the byte count."""
        self._check_open()
        self._check_id(file_id)
        entry = self._entry(file_id)
        if entry.version_key != version_key:
            raise SpoolError(errno.ESTALE, "the spooled file is another version")
        src = os.open(file_id, os.O_RDONLY | _NOFOLLOW, dir_fd=self._dfd)
        try:
            self._verify(os.fstat(src), entry)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW
            dst = os.open(dest, flags, 0o644)
            n = 0
            try:
                while True:
                    chunk = os.read(src, _COPY_CHUNK)
                    if not chunk:
                        break
                    view = memoryview(chunk)
                    while view:
                        written = os.write(dst, view)
                        view = view[written:]
                    n += len(chunk)
                os.fsync(dst)
            except BaseException:
                os.close(dst)
                with contextlib.suppress(OSError):
                    os.unlink(dest)
                raise
            os.close(dst)
        finally:
            os.close(src)
        if n != entry.size:
            with contextlib.suppress(OSError):
                os.unlink(dest)
            raise SpoolError(errno.ESTALE, "the spooled file changed while it was copied")
        with self._lock:
            self.n_copies += 1
        return n

    # -- cleanup -------------------------------------------------------------------------------

    def close(self) -> None:
        """Remove every spooled file and the run directory; release the lock. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._entries.clear()
        with contextlib.suppress(OSError):
            os.close(self._dfd)
        _remove_run_dir(self._root, self._run_id, lock_fd=self._lock_fd)

    def __enter__(self) -> Spool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Spool(files={len(self)}, closed={self._closed})"
