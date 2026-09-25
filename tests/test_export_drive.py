"""export_drive: per-root manifest, placement, moves, guarded cleanup (docs/drive/DESIGN.md §11)."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from photos_search.export_drive import (
    COPY_FALLBACK_MODE,
    drive_manifest_path,
    export_drive_results,
    read_drive_manifest,
)
from photos_search.matcher import NOT_INDEXED_ERROR
from photos_search.sources.base import (
    DriveCircuitOpen,
    DriveDownloader,
    DriveDownloadError,
    DriveErrorReason,
    DriveItem,
    DriveNetworkError,
    DriveRoot,
    ExportDriveResultsFn,
    LinkKind,
    SkipReason,
)
from photos_search.types import ImageResult, MatchStatus

_: ExportDriveResultsFn = export_drive_results

ROOT_ID = "1RootFolderAAAAAAAAAAAAAAAAA"
DIR = "Trip__1RootFol"
ROOT = DriveRoot(ROOT_ID, LinkKind.FOLDER, "Trip", DIR, None, "https://drive.example/root")
OTHER_ROOT = DriveRoot(
    "1OtherRootBBBBBBBBBBBBBBBBBB", LinkKind.FOLDER, "Other", "Other__1OtherRo", None, "u"
)


def fid(tag: str) -> str:
    return ("1" + tag + "x" * 27)[:28]


def content_of(file_id: str, version: int = 1) -> bytes:
    return f"bytes-of-{file_id}-v{version}".encode() * 10


def item(
    tag: str,
    path: str,
    *,
    version: int = 1,
    root: DriveRoot = ROOT,
    skip: SkipReason | None = None,
) -> DriveItem:
    file_id = fid(tag)
    data = content_of(file_id, version)
    return DriveItem(
        file_id=file_id,
        root_id=root.root_id,
        name=path.rsplit("/", 1)[-1],
        drive_path=path,
        rel_path=f"drive/{root.dir_name}/{path}",
        mime_type="image/jpeg",
        size=len(data),
        md5=hashlib.md5(data).hexdigest(),
        modified_time="2025-01-01T00:00:00.000Z",
        resource_key=None,
        web_link=f"https://drive.google.com/file/d/{file_id}/view",
        skip_reason=skip,
    )


def result(it: DriveItem, status: MatchStatus, error: str | None = None) -> ImageResult:
    score = {MatchStatus.MATCH: 0.8, MatchStatus.REVIEW: 0.4}.get(status)
    return ImageResult(it.rel_path, Path(it.source_id), status, score, 1, None, error)


@dataclass
class FakeDownloader:
    """Writes the item's bytes exactly like the client: O_EXCL | O_NOFOLLOW, no unlink."""

    versions: dict[str, int] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)
    fail: dict[str, BaseException] = field(default_factory=dict)
    """file_id -> exception raised AFTER writing half of the bytes."""
    corrupt: set[str] = field(default_factory=set)
    before: Callable[[DriveItem, Path], None] | None = None

    def download_to(self, item: DriveItem, dest: Path) -> int:
        self.calls.append(item.file_id)
        if self.before is not None:
            self.before(item, dest)
        data = content_of(item.file_id, self.versions.get(item.file_id, 1))
        if item.file_id in self.corrupt:
            data = b"X" * len(data)
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "wb") as fh:
            if item.file_id in self.fail:
                fh.write(data[: len(data) // 2])
                fh.flush()
                raise self.fail[item.file_id]
            fh.write(data)
        return len(data)


def export(
    outputs: Path,
    results: list[ImageResult],
    items: list[DriveItem],
    *,
    downloader: DriveDownloader | None,
    complete: bool = True,
    mode: str = "copy",
    prune: bool = False,
    root: DriveRoot = ROOT,
):
    return export_drive_results(
        results,
        {it.source_id: it for it in items},
        root,
        outputs,
        downloader=downloader,
        listing_complete=complete,
        mode=mode,
        prune=prune,
    )


def temps(outputs: Path) -> list[Path]:
    return [p for p in outputs.rglob("*") if ".tmp-" in p.name]


def manifest(outputs: Path, root: DriveRoot = ROOT) -> dict:
    return json.loads(drive_manifest_path(outputs, root).read_text(encoding="utf-8"))


@pytest.fixture
def outputs(tmp_path: Path) -> Path:
    return tmp_path / "outputs"


def test_create_then_idempotent(outputs: Path) -> None:
    a, b = item("a", "day1/IMG_1.jpg"), item("b", "IMG_2.jpg")
    dl = FakeDownloader()
    res = [result(a, MatchStatus.MATCH), result(b, MatchStatus.REVIEW)]
    st = export(outputs, res, [a, b], downloader=dl)
    assert (st.created, st.failed, st.report_only) == (2, 0, 0)
    assert st.downloaded_bytes == a.size + b.size
    da = outputs / "matched" / "drive" / DIR / "day1" / "IMG_1.jpg"
    db = outputs / "_review" / "drive" / DIR / "IMG_2.jpg"
    assert da.read_bytes() == content_of(a.file_id)
    assert db.read_bytes() == content_of(b.file_id)
    m = manifest(outputs)
    assert m["version"] == 1 and m["root_id"] == ROOT_ID and m["root_dir"] == DIR
    entry = m["entries"][f"matched/drive/{DIR}/day1/IMG_1.jpg"]
    assert entry["file_id"] == a.file_id and entry["version_key"] == a.version_key
    assert entry["mode"] == "copy" and entry["ino"] == da.stat().st_ino
    assert temps(outputs) == []
    assert read_drive_manifest(outputs, ROOT)["entries"].keys() == m["entries"].keys()

    dl2 = FakeDownloader()
    st2 = export(outputs, res, [a, b], downloader=dl2)
    assert (st2.skipped, st2.created, dl2.calls) == (2, 0, [])
    assert not st2.cleanup_not_run


def test_version_change_replaces(outputs: Path) -> None:
    a = item("a", "IMG_1.jpg")
    export(outputs, [result(a, MatchStatus.MATCH)], [a], downloader=FakeDownloader())
    a2 = item("a", "IMG_1.jpg", version=2)
    st = export(
        outputs, [result(a2, MatchStatus.MATCH)], [a2], downloader=FakeDownloader({a.file_id: 2})
    )
    assert st.replaced == 1
    assert (outputs / "matched" / "drive" / DIR / "IMG_1.jpg").read_bytes() == content_of(
        a.file_id, 2
    )
    assert manifest(outputs)["entries"][f"matched/drive/{DIR}/IMG_1.jpg"]["version_key"] == (
        a2.version_key
    )


def test_rename_and_bucket_change_are_moves_without_download(outputs: Path) -> None:
    a, b = item("a", "old/IMG_1.jpg"), item("b", "IMG_2.jpg")
    export(
        outputs,
        [result(a, MatchStatus.MATCH), result(b, MatchStatus.MATCH)],
        [a, b],
        downloader=FakeDownloader(),
    )
    a_new = item("a", "new/renamed.jpg")
    dl = FakeDownloader()
    st = export(
        outputs,
        [result(a_new, MatchStatus.MATCH), result(b, MatchStatus.REVIEW)],
        [a_new, b],
        downloader=None,  # moves need no network
        complete=False,
    )
    assert (st.moved, st.created, st.report_only, dl.calls) == (2, 0, 0, [])
    base = outputs / "matched" / "drive" / DIR
    assert (base / "new" / "renamed.jpg").read_bytes() == content_of(a.file_id)
    assert not (base / "old").exists()  # emptied parent removed
    assert (outputs / "_review" / "drive" / DIR / "IMG_2.jpg").is_file()
    assert set(manifest(outputs)["entries"]) == {
        f"matched/drive/{DIR}/new/renamed.jpg",
        f"_review/drive/{DIR}/IMG_2.jpg",
    }


def test_never_overwrites_files_not_ours(outputs: Path) -> None:
    a, b = item("a", "IMG_1.jpg"), item("b", "IMG_2.jpg")
    dest_a = outputs / "matched" / "drive" / DIR / "IMG_1.jpg"
    dest_a.parent.mkdir(parents=True)
    dest_a.write_bytes(b"user file")
    res = [result(a, MatchStatus.MATCH), result(b, MatchStatus.MATCH)]
    st = export(outputs, res, [a, b], downloader=FakeDownloader())
    assert (st.failed, st.created) == (1, 1)
    assert dest_a.read_bytes() == b"user file"
    # Our own export, edited by the user afterwards, is theirs now.
    dest_b = outputs / "matched" / "drive" / DIR / "IMG_2.jpg"
    dest_b.write_bytes(b"edited by user")
    b2 = item("b", "IMG_2.jpg", version=2)
    st2 = export(
        outputs,
        [result(a, MatchStatus.MATCH), result(b2, MatchStatus.MATCH)],
        [a, b2],
        downloader=FakeDownloader({b.file_id: 2}),
    )
    assert st2.failed == 2 and dest_b.read_bytes() == b"edited by user"
    assert manifest(outputs)["entries"] == {}


def test_cleanup_only_after_complete_listing(outputs: Path) -> None:
    a, b = item("a", "IMG_1.jpg"), item("b", "IMG_2.jpg")
    both = [result(a, MatchStatus.MATCH), result(b, MatchStatus.MATCH)]
    export(outputs, both, [a, b], downloader=FakeDownloader())
    dest_b = outputs / "matched" / "drive" / DIR / "IMG_2.jpg"
    now = [result(a, MatchStatus.MATCH), result(b, MatchStatus.NO_MATCH)]
    st = export(outputs, now, [a, b], downloader=FakeDownloader(), complete=False)
    assert st.cleanup_not_run and st.removed == 0 and dest_b.is_file()
    assert f"matched/drive/{DIR}/IMG_2.jpg" in manifest(outputs)["entries"]
    st2 = export(outputs, now, [a, b], downloader=FakeDownloader(), complete=True)
    assert st2.removed == 1 and not dest_b.exists()
    assert not st2.cleanup_not_run


def test_cleanup_keeps_missing_not_indexed_and_skipped(outputs: Path) -> None:
    a, b, c, d = (item(t, f"IMG_{t}.jpg") for t in "abcd")
    export(
        outputs,
        [result(x, MatchStatus.MATCH) for x in (a, b, c, d)],
        [a, b, c, d],
        downloader=FakeDownloader(),
    )
    c_skip = item("c", "IMG_c.jpg", skip=SkipReason.TOO_LARGE)
    res = [
        result(a, MatchStatus.MATCH),
        # b is gone from Drive (not listed)
        result(d, MatchStatus.ERROR, NOT_INDEXED_ERROR),
    ]
    st = export(outputs, res, [a, c_skip, d], downloader=FakeDownloader())
    assert st.removed == 0 and st.kept_missing == 1
    for t in "bcd":
        assert (outputs / "matched" / "drive" / DIR / f"IMG_{t}.jpg").is_file()
    assert len(manifest(outputs)["entries"]) == 4


def test_cached_decode_error_is_removed(outputs: Path) -> None:
    a, b = item("a", "IMG_1.jpg"), item("b", "IMG_2.jpg")
    export(
        outputs,
        [result(a, MatchStatus.MATCH), result(b, MatchStatus.MATCH)],
        [a, b],
        downloader=FakeDownloader(),
    )
    res = [result(a, MatchStatus.MATCH), result(b, MatchStatus.ERROR, "ValueError: bad")]
    st = export(outputs, res, [a, b], downloader=FakeDownloader())
    assert st.removed == 1


def test_mass_removal_guard_and_prune(outputs: Path) -> None:
    items = [item(f"m{i:02d}", f"IMG_{i:02d}.jpg") for i in range(25)]
    export(
        outputs, [result(x, MatchStatus.MATCH) for x in items], items, downloader=FakeDownloader()
    )
    gone = [result(x, MatchStatus.NO_MATCH) for x in items]
    st = export(outputs, gone, items, downloader=FakeDownloader())
    assert (st.removed, st.cleanup_skipped) == (0, 25)
    assert len(manifest(outputs)["entries"]) == 25
    st2 = export(outputs, gone, items, downloader=FakeDownloader(), prune=True)
    assert st2.removed == 25
    assert not (outputs / "matched" / "drive" / DIR).exists()  # emptied root dir removed
    assert (outputs / "matched" / "drive").is_dir()  # never above the root dir


def test_manifest_entries_are_untrusted(outputs: Path, tmp_path: Path) -> None:
    a = item("a", "IMG_1.jpg")
    victim = tmp_path / "victim.jpg"
    victim.write_bytes(b"precious")
    local = outputs / "matched" / "local" / "x.jpg"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"local export")
    other = outputs / "matched" / "drive" / OTHER_ROOT.dir_name / "y.jpg"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"other root")
    ok_entry = {
        "file_id": a.file_id,
        "version_key": a.version_key,
        "size": 1,
        "mtime_ns": 1,
        "ino": 1,
        "mode": "copy",
    }

    def entry_for(path: Path) -> dict:
        st = path.lstat()
        return {**ok_entry, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "ino": st.st_ino}

    bad = {
        "matched/local/x.jpg": entry_for(local),
        f"matched/drive/{OTHER_ROOT.dir_name}/y.jpg": entry_for(other),
        f"matched/drive/{DIR}/../../../../victim.jpg": entry_for(victim),
        "/etc/passwd": ok_entry,
        f"matched/drive/{DIR}/bad_id.jpg": {**ok_entry, "file_id": "../../x"},
        f"matched/drive/{DIR}/bad_type.jpg": {**ok_entry, "size": "12"},
        f"matched/drive/{DIR}/.hidden.jpg": ok_entry,
    }
    path = drive_manifest_path(outputs, ROOT)
    path.parent.mkdir(parents=True)
    doc = {"version": 1, "root_id": ROOT_ID, "root_dir": "../..", "entries": bad}
    path.write_text(json.dumps(doc), encoding="utf-8")
    st = export(outputs, [result(a, MatchStatus.NO_MATCH)], [a], downloader=FakeDownloader())
    assert st.ignored_entries == len(bad) and st.removed == 0 and st.failed == 0
    assert victim.read_bytes() == b"precious"
    assert local.read_bytes() == b"local export" and other.read_bytes() == b"other root"
    assert manifest(outputs)["entries"] == {}


def test_wrong_root_id_is_corrupt_no_cleanup(outputs: Path) -> None:
    a = item("a", "IMG_1.jpg")
    export(outputs, [result(a, MatchStatus.MATCH)], [a], downloader=FakeDownloader())
    path = drive_manifest_path(outputs, ROOT)
    doc = manifest(outputs)
    doc["root_id"] = OTHER_ROOT.root_id
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert read_drive_manifest(outputs, ROOT) is None
    st = export(outputs, [result(a, MatchStatus.NO_MATCH)], [a], downloader=FakeDownloader())
    assert st.cleanup_not_run and st.removed == 0
    assert (outputs / "matched" / "drive" / DIR / "IMG_1.jpg").is_file()
    assert manifest(outputs)["root_id"] == ROOT_ID  # fresh manifest written
    path.write_text("{not json", encoding="utf-8")
    assert read_drive_manifest(outputs, ROOT) is None


def test_temp_sweep_only_inside_root_dir(outputs: Path) -> None:
    base = outputs / "matched" / "drive" / DIR / "sub"
    base.mkdir(parents=True)
    orphan = base / ".IMG_1.jpg.tmp-4242"
    orphan.write_bytes(b"partial")
    not_temp = base / "IMG_9.jpg"
    not_temp.write_bytes(b"user")
    elsewhere = outputs / "matched" / "drive" / OTHER_ROOT.dir_name / ".x.jpg.tmp-1"
    elsewhere.parent.mkdir(parents=True)
    elsewhere.write_bytes(b"other")
    st = export(outputs, [], [], downloader=FakeDownloader())
    assert st.temp_removed == 1 and not orphan.exists()
    assert not_temp.exists() and elsewhere.exists()


def test_symlinked_root_dir_is_refused(outputs: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outputs / "matched" / "drive").mkdir(parents=True)
    (outputs / "matched" / "drive" / DIR).symlink_to(outside)
    a = item("a", "IMG_1.jpg")
    st = export(outputs, [result(a, MatchStatus.MATCH)], [a], downloader=FakeDownloader())
    assert st.failed == 1 and st.created == 0
    assert list(outside.iterdir()) == []


def test_symlinked_subfolder_is_refused(outputs: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outputs / "matched" / "drive" / DIR).mkdir(parents=True)
    (outputs / "matched" / "drive" / DIR / "day1").symlink_to(outside)
    a = item("a", "day1/IMG_1.jpg")
    st = export(outputs, [result(a, MatchStatus.MATCH)], [a], downloader=FakeDownloader())
    assert st.failed == 1 and list(outside.iterdir()) == []


@pytest.mark.parametrize("mode", ["hardlink", "symlink"])
def test_link_modes_fall_back_to_copy(outputs: Path, mode: str) -> None:
    a = item("a", "IMG_1.jpg")
    st = export(
        outputs, [result(a, MatchStatus.MATCH)], [a], downloader=FakeDownloader(), mode=mode
    )
    dest = outputs / "matched" / "drive" / DIR / "IMG_1.jpg"
    assert st.created == 1 and dest.is_file() and not dest.is_symlink()
    assert manifest(outputs)["entries"][f"matched/drive/{DIR}/IMG_1.jpg"]["mode"] == (
        COPY_FALLBACK_MODE
    )
    st2 = export(
        outputs, [result(a, MatchStatus.MATCH)], [a], downloader=FakeDownloader(), mode=mode
    )
    assert st2.skipped == 1


@pytest.mark.parametrize(
    "exc",
    [
        DriveDownloadError(DriveErrorReason.TRUNCATED),
        OSError(28, "No space left on device"),
    ],
    ids=["drive-error", "oserror"],
)
def test_failure_mid_download_leaves_nothing(outputs: Path, exc: BaseException) -> None:
    a, b = item("a", "IMG_1.jpg"), item("b", "IMG_2.jpg")
    dl = FakeDownloader(fail={a.file_id: exc})
    st = export(
        outputs, [result(a, MatchStatus.MATCH), result(b, MatchStatus.MATCH)], [a, b], downloader=dl
    )
    assert (st.failed, st.created) == (1, 1)
    assert temps(outputs) == []
    assert not (outputs / "matched" / "drive" / DIR / "IMG_1.jpg").exists()


def test_md5_mismatch_leaves_nothing(outputs: Path) -> None:
    a = item("a", "IMG_1.jpg")
    st = export(
        outputs, [result(a, MatchStatus.MATCH)], [a], downloader=FakeDownloader(corrupt={a.file_id})
    )
    assert st.failed == 1 and temps(outputs) == []
    assert not (outputs / "matched" / "drive" / DIR / "IMG_1.jpg").exists()


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit, RuntimeError])
def test_interrupt_mid_download_keeps_manifest_consistent(
    outputs: Path, exc_type: type[BaseException]
) -> None:
    a, b = item("a", "IMG_1.jpg"), item("b", "IMG_2.jpg")
    dl = FakeDownloader(fail={b.file_id: exc_type()})
    with pytest.raises(exc_type):
        export(
            outputs,
            [result(a, MatchStatus.MATCH), result(b, MatchStatus.MATCH)],
            [a, b],
            downloader=dl,
        )
    assert temps(outputs) == []
    assert not (outputs / "matched" / "drive" / DIR / "IMG_2.jpg").exists()
    assert set(manifest(outputs)["entries"]) == {f"matched/drive/{DIR}/IMG_1.jpg"}
    st = export(outputs, [result(a, MatchStatus.MATCH)], [a], downloader=FakeDownloader())
    assert st.skipped == 1


def test_circuit_open_and_no_downloader_are_report_only(outputs: Path) -> None:
    a, b, c = (item(t, f"IMG_{t}.jpg") for t in "abc")
    res = [result(x, MatchStatus.MATCH) for x in (a, b, c)]
    first = DriveNetworkError(DriveErrorReason.NETWORK)
    dl = FakeDownloader()

    def before(it: DriveItem, dest: Path) -> None:
        if it.file_id == b.file_id:
            raise DriveCircuitOpen(first)

    dl.before = before
    st = export(outputs, res, [a, b, c], downloader=dl)
    assert (st.created, st.report_only, st.failed) == (1, 2, 0)
    assert dl.calls == [a.file_id, b.file_id]
    st2 = export(outputs, res, [a, b, c], downloader=None)
    assert (st2.skipped, st2.report_only) == (1, 2)
    assert temps(outputs) == []


def test_run_scope_error_stops_downloads(outputs: Path) -> None:
    a, b = item("a", "IMG_a.jpg"), item("b", "IMG_b.jpg")
    dl = FakeDownloader()

    def before(it: DriveItem, dest: Path) -> None:
        raise DriveNetworkError(DriveErrorReason.NETWORK)

    dl.before = before
    st = export(
        outputs, [result(a, MatchStatus.MATCH), result(b, MatchStatus.MATCH)], [a, b], downloader=dl
    )
    assert st.report_only == 2 and len(dl.calls) == 1


def test_name_too_long_counts_failed(outputs: Path) -> None:
    long = item("l", "x" * 300 + ".jpg")
    ok = item("o", "IMG_ok.jpg")
    st = export(
        outputs,
        [result(long, MatchStatus.MATCH), result(ok, MatchStatus.MATCH)],
        [long, ok],
        downloader=FakeDownloader(),
    )
    assert (st.failed, st.created) == (1, 1)
    assert temps(outputs) == []


def test_results_outside_root_prefix_are_refused(outputs: Path) -> None:
    a = item("a", "IMG_1.jpg")
    alien = ImageResult(
        "drive/Other__1OtherRo/IMG.jpg", Path(a.source_id), MatchStatus.MATCH, 0.9, 1, None
    )
    st = export(outputs, [alien], [a], downloader=FakeDownloader())
    assert st.failed == 1 and not (outputs / "matched" / "drive" / "Other__1OtherRo").exists()


def test_unwritable_outputs_is_fatal(outputs: Path) -> None:
    outputs.mkdir()
    outputs.chmod(0o500)
    try:
        if os.access(outputs, os.W_OK):  # pragma: no cover - running as root
            pytest.skip("cannot make a read-only folder")
        with pytest.raises(PermissionError):
            export(outputs, [], [], downloader=None)
    finally:
        outputs.chmod(0o700)


def test_root_rename_keeps_old_tree(outputs: Path) -> None:
    a = item("a", "IMG_1.jpg")
    export(outputs, [result(a, MatchStatus.MATCH)], [a], downloader=FakeDownloader())
    renamed = DriveRoot(ROOT_ID, LinkKind.FOLDER, "Trip 2", "Trip 2__1RootFol", None, "u")
    a2 = item("a", "IMG_1.jpg", root=renamed)
    st = export(
        outputs, [result(a2, MatchStatus.MATCH)], [a2], downloader=FakeDownloader(), root=renamed
    )
    assert st.ignored_entries == 1 and st.created == 1
    assert (outputs / "matched" / "drive" / DIR / "IMG_1.jpg").is_file()
    assert (outputs / "matched" / "drive" / "Trip 2__1RootFol" / "IMG_1.jpg").is_file()
