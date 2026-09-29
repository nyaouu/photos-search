"""Download-once spool (docs/tiered/DESIGN.md §6, ADR-046): private run directory, O_EXCL
downloads, copy-not-link export, and a cleanup that only ever deletes its own regular files."""

from __future__ import annotations

import errno
import fcntl
import os
import stat
import time
from pathlib import Path

import pytest

from photos_search.sources.spool import (
    SPOOL_DIRNAME,
    STALE_UNLOCKED_S,
    Spool,
    SpoolError,
    sweep_stale,
)

A = "1FileAAAAAAAAAAAAAAAAAAAAAAA"
B = "1FileBBBBBBBBBBBBBBBBBBBBBBB"
C = "1FileCCCCCCCCCCCCCCCCCCCCCCC"
VK = "md5:0123"
STALE = "0123456789abcdef0123456789abcdef"


def writer(data: bytes):
    def download(dest: Path) -> int:
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        return len(data)

    return download


def names(path: Path) -> set[str]:
    return set(os.listdir(path)) if path.exists() else set()


@pytest.fixture
def spool(tmp_path: Path):
    s = Spool(tmp_path / "cache", budget_bytes=100)
    yield s
    s.close()


def test_layout_and_close(tmp_path: Path) -> None:
    s = Spool(tmp_path / "cache", budget_bytes=10)
    root = tmp_path / "cache" / SPOOL_DIRNAME
    assert stat.S_IMODE(os.lstat(root).st_mode) == 0o700
    assert s.path.parent == root and len(s.run_id) == 32 and s.path.name == s.run_id
    assert stat.S_IMODE(os.lstat(s.path).st_mode) == 0o700
    assert names(s.path) == {".lock"}
    assert names(root) == {s.run_id}  # the .tmp name was renamed away
    assert repr(s) == "Spool(files=0, closed=False)"
    assert s.budget_bytes == 10
    s.close()
    s.close()  # idempotent
    assert not s.path.exists()
    assert names(root) == set()
    assert "closed=True" in repr(s)


def test_budget_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Spool(tmp_path, budget_bytes=0)


def test_fetch_read_keep_discard(spool: Spool) -> None:
    assert spool.fetch_into(A, VK, writer(b"a" * 30)) == 30
    assert spool.fetch_into(B, VK, writer(b"b" * 20)) == 20
    assert names(spool.path) == {".lock", A, B}
    assert spool.has(A, VK) and not spool.has(A, "md5:other") and not spool.has(C, VK)
    assert spool.read_bytes(A) == b"a" * 30
    assert len(spool) == 2 and spool.held_bytes == 50 and spool.kept_bytes == 0
    spool.keep(A)
    spool.keep(C)  # unknown: ignored
    assert spool.kept_bytes == 30
    assert spool.discard_unkept() == 1
    assert names(spool.path) == {".lock", A}
    spool.discard(A)
    spool.discard(A)  # twice is fine
    assert names(spool.path) == {".lock"} and len(spool) == 0


def test_refetch_replaces_the_entry_and_a_stale_part(spool: Spool) -> None:
    spool.fetch_into(A, "md5:v1", writer(b"old"))
    (spool.path / f"{A}.part").write_bytes(b"leftover from a crash")
    spool.fetch_into(A, "md5:v2", writer(b"newer"))
    assert spool.has(A, "md5:v2") and not spool.has(A, "md5:v1")
    assert spool.read_bytes(A) == b"newer"
    assert names(spool.path) == {".lock", A}


def test_room_for(spool: Spool) -> None:
    assert spool.room_for(10**9)  # empty: a single huge file is allowed alone
    spool.fetch_into(A, VK, writer(b"x" * 60))
    assert spool.room_for(40) and not spool.room_for(41)
    assert spool.room_for(-5)


def test_invalid_ids_are_refused_before_any_path_is_built(spool: Spool) -> None:
    for bad in ("../../etc", "short", "a/b" * 10, "", A + ".part"):
        with pytest.raises(SpoolError) as info:
            spool.fetch_into(bad, VK, writer(b"x"))
        assert info.value.errno == errno.EINVAL
    with pytest.raises(SpoolError):
        spool.copy_to("../x" * 5, VK, spool.path.parent / "out")
    assert names(spool.path) == {".lock"}


@pytest.mark.parametrize("exc", [OSError("disk"), KeyboardInterrupt()])
def test_failed_or_interrupted_download_leaves_no_part(spool: Spool, exc: BaseException) -> None:
    def download(dest: Path) -> int:
        writer(b"partial bytes")(dest)
        raise exc

    with pytest.raises(type(exc)):
        spool.fetch_into(A, VK, download)
    assert names(spool.path) == {".lock"}
    assert not spool.has(A, VK)
    spool.close()
    assert not spool.path.exists()


def test_download_that_creates_a_directory_is_refused(spool: Spool) -> None:
    def download(dest: Path) -> int:
        os.mkdir(dest)
        return 0

    with pytest.raises(SpoolError):
        spool.fetch_into(A, VK, download)
    assert not spool.has(A, VK)
    os.rmdir(spool.path / f"{A}.part")


def test_read_and_copy_detect_a_changed_file(spool: Spool, tmp_path: Path) -> None:
    spool.fetch_into(A, VK, writer(b"abcdef"))
    (spool.path / A).write_bytes(b"abcdefgh")  # size changed after verification
    with pytest.raises(SpoolError) as info:
        spool.read_bytes(A)
    assert info.value.errno == errno.ESTALE
    with pytest.raises(SpoolError):
        spool.copy_to(A, VK, tmp_path / "dest.jpg")
    assert not (tmp_path / "dest.jpg").exists()
    with pytest.raises(SpoolError) as info2:
        spool.read_bytes(B)
    assert info2.value.errno == errno.ENOENT


def test_copy_to_is_a_private_copy_not_a_link(spool: Spool, tmp_path: Path) -> None:
    data = os.urandom(3 * 1024 * 1024 + 17)  # more than one copy chunk
    spool.fetch_into(A, VK, writer(data))
    dest = tmp_path / "out" / "x.jpg"
    dest.parent.mkdir()
    assert spool.copy_to(A, VK, dest) == len(data)
    assert dest.read_bytes() == data
    st_dest, st_src = os.stat(dest), os.stat(spool.path / A)
    assert st_dest.st_ino != st_src.st_ino and st_dest.st_nlink == 1
    umask = os.umask(0)
    os.umask(umask)
    assert stat.S_IMODE(st_dest.st_mode) == 0o644 & ~umask
    assert spool.n_copies == 1
    with pytest.raises(FileExistsError):
        spool.copy_to(A, VK, dest)
    with pytest.raises(SpoolError):
        spool.copy_to(A, "md5:another-version", tmp_path / "out" / "y.jpg")
    assert not (tmp_path / "out" / "y.jpg").exists()
    link = tmp_path / "out" / "link.jpg"
    link.symlink_to(tmp_path / "victim.txt")
    with pytest.raises(OSError):
        spool.copy_to(A, VK, link)  # O_EXCL | O_NOFOLLOW: never written through
    assert not (tmp_path / "victim.txt").exists()
    assert spool.n_copies == 1


def test_closed_spool_refuses_everything(tmp_path: Path) -> None:
    s = Spool(tmp_path, budget_bytes=10)
    s.fetch_into(A, VK, writer(b"x"))
    s.close()
    assert not s.has(A, VK)
    for call in (
        lambda: s.fetch_into(A, VK, writer(b"x")),
        lambda: s.read_bytes(A),
        lambda: s.copy_to(A, VK, tmp_path / "d"),
    ):
        with pytest.raises(SpoolError) as info:
            call()
        assert info.value.errno == errno.EBADF
    s.discard(A)  # no-op
    s.keep(A)


def test_context_manager_removes_the_run_dir(tmp_path: Path) -> None:
    with Spool(tmp_path, budget_bytes=10) as s:
        s.fetch_into(A, VK, writer(b"x"))
        path = s.path
    assert not path.exists()


# --------------------------------------------------------------------------------------------
# Spool root safety
# --------------------------------------------------------------------------------------------


def test_spool_root_mode_is_tightened(tmp_path: Path) -> None:
    root = tmp_path / SPOOL_DIRNAME
    root.mkdir(mode=0o755)
    os.chmod(root, 0o755)
    Spool(tmp_path, budget_bytes=1).close()
    assert stat.S_IMODE(os.lstat(root).st_mode) == 0o700


def test_spool_root_symlink_or_file_is_refused(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "c1").mkdir()
    (tmp_path / "c1" / SPOOL_DIRNAME).symlink_to(elsewhere)
    with pytest.raises(SpoolError):
        Spool(tmp_path / "c1", budget_bytes=1)
    assert names(elsewhere) == set()
    (tmp_path / "c2").mkdir()
    (tmp_path / "c2" / SPOOL_DIRNAME).write_text("a file")
    with pytest.raises(SpoolError):
        Spool(tmp_path / "c2", budget_bytes=1)


# --------------------------------------------------------------------------------------------
# Stale cleanup
# --------------------------------------------------------------------------------------------


def make_run_dir(
    root: Path, name: str, files: dict[str, bytes], *, lock: bool = True, old: bool = True
) -> Path:
    d = root / name
    d.mkdir(parents=True, mode=0o700)
    if lock:
        (d / ".lock").write_bytes(b"")
    for n, data in files.items():
        (d / n).write_bytes(data)
    if old:  # older than STALE_UNLOCKED_S (a lock-less or .tmp dir may be a run starting up)
        t = time.time() - 2 * STALE_UNLOCKED_S
        os.utime(d, (t, t))
    return d


def test_stale_run_dir_with_a_free_lock_is_removed_on_start(tmp_path: Path) -> None:
    root = tmp_path / SPOOL_DIRNAME
    root.mkdir(mode=0o700)
    make_run_dir(root, STALE, {A: b"1", f"{B}.part": b"2"})
    make_run_dir(root, "fedcba9876543210fedcba9876543210", {C: b"3"}, lock=False)
    make_run_dir(root, f".{'a' * 32}.tmp", {A: b"4"})
    (root / "keepme").mkdir()
    (root / "keepme" / A).write_bytes(b"not a run dir")
    (root / "notes.txt").write_text("user file")
    with Spool(tmp_path, budget_bytes=1) as s:
        assert names(root) == {s.run_id, "keepme", "notes.txt"}
    assert (root / "keepme" / A).read_bytes() == b"not a run dir"


def test_young_run_dir_without_a_held_lock_is_kept(tmp_path: Path) -> None:
    """A run may be between creating its directory and taking its lock: lock-less and ``.tmp``
    directories are removed only once they are old."""
    root = tmp_path / "spool"
    make_run_dir(root, STALE, {A: b"1"}, lock=False, old=False)
    make_run_dir(root, f".{'b' * 32}.tmp", {A: b"2"}, old=False)
    young_free = make_run_dir(root, "fedcba9876543210fedcba9876543210", {A: b"3"}, old=False)
    assert sweep_stale(root) == 1  # a free lock is stale at any age
    assert not young_free.exists()
    assert names(root) == {STALE, f".{'b' * 32}.tmp"}


def test_sweep_returns_the_number_of_files_removed(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    make_run_dir(root, STALE, {A: b"1", B: b"2"})
    assert sweep_stale(root) == 2
    assert names(root) == set()
    assert sweep_stale(tmp_path / "missing") == 0


def test_locked_run_dir_is_not_removed(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    d = make_run_dir(root, STALE, {A: b"live"})
    fd = os.open(d / ".lock", os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert sweep_stale(root) == 0
        assert (d / A).read_bytes() == b"live"
    finally:
        os.close(fd)
    assert sweep_stale(root) == 1


def test_a_live_spool_survives_another_command_starting(tmp_path: Path) -> None:
    first = Spool(tmp_path, budget_bytes=10)
    first.fetch_into(A, VK, writer(b"in use"))
    with Spool(tmp_path, budget_bytes=10) as second:
        assert second.run_id != first.run_id
        assert first.read_bytes(A) == b"in use"
    first.close()


def test_cleanup_never_follows_symlinks_and_deletes_only_spool_names(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / A).write_bytes(b"precious")
    (outside / "sub").mkdir()
    d = make_run_dir(root, STALE, {B: b"ours", "photo.jpg": b"not a spool name"})
    (d / A).symlink_to(outside / A)  # a spool-looking name that is a symlink
    (d / C).symlink_to(outside / "sub")
    (d / "nested").mkdir()
    (d / "nested" / B).write_bytes(b"never recursive")
    link_dir = root / "fedcba9876543210fedcba9876543210"
    link_dir.symlink_to(outside)  # a run-dir name that is a symlink: never entered
    assert sweep_stale(root) == 1  # only B
    assert (outside / A).read_bytes() == b"precious"
    assert (outside / "sub").is_dir()
    assert names(d) == {A, C, "photo.jpg", "nested"}  # .lock and B removed; rmdir failed
    assert (d / "nested" / B).read_bytes() == b"never recursive"
    assert link_dir.is_symlink() and names(outside) == {A, "sub"}


def test_run_dir_that_is_a_file_is_ignored(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    root.mkdir()
    (root / STALE).write_bytes(b"a file with a run-dir name")
    assert sweep_stale(root) == 0
    assert (root / STALE).is_file()


def test_unreadable_lock_dir_is_skipped(tmp_path: Path) -> None:
    root = tmp_path / "spool"
    d = make_run_dir(root, STALE, {A: b"1"}, lock=False)
    (d / ".lock").mkdir()  # opening the lock fails with an OSError other than ENOENT
    assert sweep_stale(root) == 0
    assert (d / A).exists()
