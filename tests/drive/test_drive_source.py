"""resolve_link and DriveSource: traversal (DESIGN §9), completeness (§19.2), fetch adapter
(§19.1) and download_to, against the respx FakeDrive."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import respx

from photos_search.sources.base import (
    FOLDER_MIME,
    RESOURCE_KEYS_HEADER,
    DriveAccessError,
    DriveCancelled,
    DriveConfigError,
    DriveDownloadError,
    DriveError,
    DriveErrorReason,
    DriveSettings,
    DriveSourceProtocol,
    ErrorScope,
    FetchError,
    LinkKind,
    ResolveLinkFn,
    SkipReason,
    SourceItem,
    SourceKind,
)
from photos_search.sources.drive import DriveSource, resolve_link
from photos_search.sources.drive_client import DriveClient
from photos_search.sources.drive_names import assign_root_dirs
from photos_search.sources.drive_url import parse_drive_url

from . import FAKE_KEY, FakeDrive, drive_settings, error_response, make_client

_: ResolveLinkFn = resolve_link
R = DriveErrorReason

ROOT = "1RootFolderAAAAAAAAAAAAAAAAA"
SUB = "1SubFolderBBBBBBBBBBBBBBBBBB"
DEEP = "1DeepFolderCCCCCCCCCCCCCCCCC"


def ident(tag: str) -> str:
    return ("1" + tag + "x" * 27)[:28]


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as r:
        yield r


def build(
    router: respx.MockRouter,
    fake: FakeDrive,
    link_value: str = ROOT,
    settings: DriveSettings | None = None,
    cancel: threading.Event | None = None,
) -> tuple[DriveSource, DriveClient]:
    fake.install(router)
    settings = settings or drive_settings()
    client, _clock = make_client(settings, cancel=cancel)
    link = parse_drive_url(link_value)
    meta = resolve_link(client, link)
    dirs = assign_root_dirs([(meta.id, meta.name)])
    source = DriveSource(
        link, client, settings, root_meta=meta, dir_name=dirs[meta.id], cancel=cancel
    )
    return source, client


def run(source: DriveSource) -> list[SourceItem]:
    return list(source.discover())


def paths(items: list[SourceItem]) -> list[str]:
    return [i.record.rel_path for i in items]


def skipped(source: DriveSource) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for s in source.listing.skipped:
        out.setdefault(str(s.reason), []).append(s.name)
    return out


def tree() -> FakeDrive:
    fake = FakeDrive()
    fake.folder(ROOT, "Wedding / Day 1")
    fake.file(ident("a"), "a.jpg", ROOT)
    fake.folder(SUB, "Party", ROOT)
    fake.file(ident("b"), "b.png", SUB, mime="image/png")
    fake.folder(DEEP, "Late", SUB)
    fake.file(ident("c"), "c.jpeg", DEEP)
    return fake


# -- resolve_link ------------------------------------------------------------------------------


def test_resolve_folder_file_and_rk(router: respx.MockRouter) -> None:
    fake = tree()
    fake.file(ident("f"), "IMG_1.jpg", ROOT, resource_key="0-fileKey")
    fake.install(router)
    client, _ = make_client()
    meta = resolve_link(
        client, parse_drive_url(f"https://drive.google.com/drive/folders/{ROOT}?resourcekey=0-rk")
    )
    assert meta.is_folder and meta.resource_key == "0-rk"
    assert router.calls.last.request.headers[RESOURCE_KEYS_HEADER] == f"{ROOT}/0-rk"
    meta = resolve_link(client, parse_drive_url(ident("f")))
    assert meta.name == "IMG_1.jpg" and meta.resource_key == "0-fileKey"


def test_resolve_shortcut_root_to_target(router: respx.MockRouter) -> None:
    fake = tree()
    link_id = ident("shortcutroot")
    fake.shortcut(link_id, "Link to wedding", ROOT, ROOT, FOLDER_MIME, target_rk="0-targetrk")
    source, _client = build(router, fake, link_id)
    root = source.root
    assert root.root_id == ROOT and root.link_id == link_id
    assert root.kind is LinkKind.FOLDER and root.resource_key == "0-targetrk"
    assert root.name == "Wedding / Day 1"
    assert root.dir_name == f"Wedding _ Day 1__{ROOT[:8]}"
    assert root.rel_prefix == f"drive/{root.dir_name}"


@pytest.mark.parametrize(
    ("setup", "reason", "scope", "cls"),
    [
        ("missing", R.NOT_FOUND, ErrorScope.ROOT, DriveAccessError),
        ("forbidden", R.FORBIDDEN, ErrorScope.ROOT, DriveAccessError),
        ("doc", R.BAD_REQUEST, ErrorScope.ROOT, DriveError),
        ("invalid_key", R.INVALID_KEY, ErrorScope.RUN, DriveConfigError),
        ("shortcut_missing", R.NOT_FOUND, ErrorScope.ROOT, DriveAccessError),
        ("shortcut_to_shortcut", R.BAD_RESPONSE, ErrorScope.ROOT, DriveError),
        ("shortcut_no_target", R.BAD_RESPONSE, ErrorScope.ROOT, DriveError),
    ],
)
def test_resolve_errors(
    router: respx.MockRouter, setup: str, reason: R, scope: ErrorScope, cls: type[DriveError]
) -> None:
    fake = tree()
    target = ident("target")
    if setup == "forbidden":
        fake.fail("get", target, error_response(403, "error_403_forbidden.json"))
    elif setup == "doc":
        fake.doc(target, "Notes", ROOT)
    elif setup == "invalid_key":
        fake.fail("get", target, error_response(400, "error_400_invalid_key.json"))
    elif setup == "shortcut_missing":
        fake.shortcut(target, "s", ROOT, ident("gone"), "image/jpeg")
    elif setup == "shortcut_to_shortcut":
        fake.shortcut(ident("s2"), "s2", ROOT, ROOT, FOLDER_MIME)
        fake.shortcut(target, "s", ROOT, ident("s2"), "application/vnd.google-apps.shortcut")
    elif setup == "shortcut_no_target":
        fake.shortcut(target, "s", ROOT, "bad", "image/jpeg")
    fake.install(router)
    client, _ = make_client()
    with pytest.raises(cls) as info:
        resolve_link(client, parse_drive_url(target))
    assert info.value.reason is reason
    assert info.value.scope is scope
    if setup == "doc":
        assert "Google Docs" in info.value.message


# -- basic traversal ---------------------------------------------------------------------------


def test_nested_folders_breadth_first(router: respx.MockRouter) -> None:
    source, _ = build(router, tree())
    assert isinstance(source, DriveSourceProtocol)
    with pytest.raises(RuntimeError):
        _ = source.listing
    items = run(source)
    d = source.root.dir_name
    assert paths(items) == [
        f"drive/{d}/a.jpg",
        f"drive/{d}/Party/b.png",
        f"drive/{d}/Party/Late/c.jpeg",
    ]
    listing = source.listing
    assert listing.complete and listing.incomplete_reasons == ()
    assert listing.n_folders == 3 and listing.n_entries == 5 and listing.n_images == 3
    assert listing.total_image_bytes == sum(i.size for i in items)
    item = items[2].drive
    assert item is not None
    assert item.drive_path == "Party/Late/c.jpeg"
    assert item.root_id == ROOT
    assert item.version_key.startswith("md5:")
    rec = items[2].record
    assert str(rec.path) == f"drive:{ident('c')}" and rec.mtime_ns == 0
    assert rec.version_key == item.version_key
    assert items[0].kind is SourceKind.DRIVE and items[0].web_link.startswith("https://drive")
    assert set(source.items) == {i.source_id for i in items}
    assert source.label == d
    assert FAKE_KEY not in repr(source)
    with pytest.raises(RuntimeError):
        source.discover()


def test_pagination_over_three_pages(router: respx.MockRouter) -> None:
    fake = FakeDrive(page_size=2)
    fake.folder(ROOT, "Root")
    for i in range(5):
        fake.file(ident(f"p{i}"), f"img{i}.jpg", ROOT)
    source, _ = build(router, fake)
    items = run(source)
    assert len(items) == 5
    list_calls = [r for r in fake.requests if r.url.path.endswith("/files")]
    assert len(list_calls) == 3
    assert [r.url.params.get("pageToken") for r in list_calls] == [None, "p2", "p4"]
    assert source.listing.complete


def test_empty_folder_is_complete(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "Empty")
    source, _ = build(router, fake)
    assert run(source) == []
    assert source.listing.complete and source.listing.n_images == 0


def test_duplicate_names_and_real_suffix_file(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "R")
    a, z, q = "1AbCdEfGhIjKlMnOpQrStUvW", "1ZyXwVuTsRqPoNmLkJiHgFeD", "1QQQQQQQQQQQQQQQQQQQQQQQ"
    fake.file(a, "IMG_1.jpg", ROOT)
    fake.file(z, "IMG_1.jpg", ROOT)
    fake.file(q, "IMG_1__1AbCdEfG.jpg", ROOT)
    fake.doc(ident("doc"), "img_1.jpg", ROOT)  # skipped; takes no name
    fake.folder(ident("fa"), "Trip", ROOT)
    fake.folder(ident("fb"), "trip", ROOT)
    source, _ = build(router, fake)
    items = run(source)
    names = {i.drive.file_id: i.record.rel_path.rsplit("/", 1)[-1] for i in items if i.drive}
    assert names == {a: f"IMG_1__{a}.jpg", z: "IMG_1__1ZyXwVuT.jpg", q: "IMG_1__1AbCdEfG.jpg"}
    assert skipped(source) == {"google_native": ["img_1.jpg"]}
    assert source.listing.complete


def test_names_with_slash_thai_emoji(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "R")
    fake.folder(SUB, "ทะเล / 2024", ROOT)
    fake.file(ident("t"), "🎉 party.JPG", SUB)
    fake.file(ident("h"), ".hidden.jpg", ROOT)
    source, _ = build(router, fake)
    items = run(source)
    assert paths(items) == [f"drive/{source.root.dir_name}/ทะเล _ 2024/🎉 party.JPG"]
    assert items[0].drive is not None and items[0].drive.drive_path == "ทะเล / 2024/🎉 party.JPG"
    assert skipped(source) == {"hidden": [".hidden.jpg"]}


def test_content_filters(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "R")
    fake.file(ident("heicmime"), "IMG_0001", ROOT, mime="image/heic")  # by MIME
    fake.file(ident("octet"), "IMG_0002.HEIC", ROOT, mime="application/octet-stream")  # by ext
    fake.file(ident("pdf"), "doc.pdf", ROOT, mime="application/pdf")
    fake.file(ident("svg"), "vector", ROOT, mime="image/svg+xml")
    fake.doc(ident("sheet"), "Budget", ROOT)
    source, _ = build(router, fake)
    items = run(source)
    assert sorted(i.record.rel_path.rsplit("/", 1)[-1] for i in items) == [
        "IMG_0001",
        "IMG_0002.HEIC",
    ]
    assert skipped(source) == {"google_native": ["Budget"], "not_image": ["doc.pdf", "vector"]}
    assert source.listing.complete


def test_no_md5_uses_size_and_modified_version_key(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "R")
    fake.file(ident("nomd5"), "a.jpg", ROOT, content=b"12345", omit_md5=True)
    source, _ = build(router, fake)
    (item,) = run(source)
    assert item.drive is not None and item.drive.md5 is None
    assert item.version_key == "size:5|modified:2025-07-14T09:21:33.000Z"
    with source.fetch(item.record) as blob:
        assert blob.data == b"12345"


def test_reported_skips_cannot_download_and_too_large(
    router: respx.MockRouter, tmp_path: Path
) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "R")
    fake.file(ident("nodl"), "protected.png", ROOT, can_download=False)
    fake.file(ident("big"), "big.jpg", ROOT, size=5 * 1024 * 1024)
    fake.file(ident("ok"), "ok.jpg", ROOT)
    source, _ = build(router, fake)
    items = run(source)
    assert paths(items) == [f"drive/{source.root.dir_name}/ok.jpg"]
    skips = source.reported_skips
    assert {s.skip_reason for s in skips.values()} == {
        SkipReason.CANNOT_DOWNLOAD,
        SkipReason.TOO_LARGE,
    }
    nodl = skips[f"drive:{ident('nodl')}"]
    assert nodl.rel_path == f"drive/{source.root.dir_name}/protected.png"
    assert skipped(source) == {"cannot_download": ["protected.png"], "too_large": ["big.jpg"]}
    assert source.listing.complete
    before = len(router.calls)
    with pytest.raises(DriveDownloadError):
        source.download_to(nodl, tmp_path / "x")
    with pytest.raises(DriveDownloadError):
        source.download_to(skips[f"drive:{ident('big')}"], tmp_path / "y")
    assert len(router.calls) == before


# -- shortcuts ---------------------------------------------------------------------------------


def test_shortcut_to_file_and_folder(router: respx.MockRouter) -> None:
    fake = tree()
    other = ident("otherfolder")
    fake.folder(other, "Elsewhere", None, resource_key="0-otherkey")
    fake.file(ident("o1"), "o1.jpg", other)
    target = ident("targetfile")
    fake.file(target, "real name.heic", None, mime="image/heic", resource_key="0-tfk")
    fake.shortcut(ident("scf"), "shortcut name.heic", ROOT, target, "image/heic", target_rk="0-tfk")
    fake.shortcut(ident("scd"), "Linked", ROOT, other, FOLDER_MIME, target_rk="0-otherkey")
    source, _ = build(router, fake)
    items = run(source)
    d = source.root.dir_name
    assert f"drive/{d}/shortcut name.heic" in paths(items)
    assert f"drive/{d}/Linked/o1.jpg" in paths(items)
    by_id = {i.drive.file_id: i.drive for i in items if i.drive}
    assert by_id[target].shortcut_id == ident("scf")
    assert by_id[target].resource_key == "0-tfk"
    get_target = [r for r in fake.requests if r.url.path.endswith(target)]
    assert get_target[0].headers[RESOURCE_KEYS_HEADER] == f"{target}/0-tfk"
    list_other = [r for r in fake.requests if other in r.url.params.get("q", "")]
    assert list_other[0].headers[RESOURCE_KEYS_HEADER] == f"{other}/0-otherkey"
    assert source.listing.complete


def test_shortcut_cycle_and_duplicates(router: respx.MockRouter) -> None:
    fake = tree()
    fake.shortcut(ident("cyc"), "Back to root", DEEP, ROOT, FOLDER_MIME)
    fake.shortcut(ident("cyc2"), "Back to parent", DEEP, SUB, FOLDER_MIME)
    fake.shortcut(ident("dupf"), "Party again", ROOT, SUB, FOLDER_MIME)
    fake.shortcut(ident("dupa"), "a again.jpg", SUB, ident("a"), "image/jpeg")
    source, _ = build(router, fake)
    items = run(source)
    assert len(items) == 3
    sk = skipped(source)
    assert sorted(sk["shortcut_cycle"]) == ["Back to parent", "Back to root"]
    assert sorted(sk["duplicate"]) == ["Party again", "a again.jpg"]
    assert source.listing.complete


def test_shortcut_prefilters_skip_without_requests(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "R")
    fake.shortcut(ident("s1"), "Notes", ROOT, ident("gdoc"), "application/vnd.google-apps.document")
    fake.shortcut(ident("s2"), "report.pdf", ROOT, ident("pdf"), "application/pdf")
    source, _ = build(router, fake)
    assert run(source) == []
    assert skipped(source) == {"google_native": ["Notes"], "not_image": ["report.pdf"]}
    assert not [
        r for r in fake.requests if ident("gdoc") in str(r.url) or ident("pdf") in str(r.url)
    ]


def test_shortcut_unavailable_makes_listing_incomplete(router: respx.MockRouter) -> None:
    fake = tree()
    fake.shortcut(ident("dang"), "gone.jpg", ROOT, ident("private"), "image/jpeg")
    fake.shortcut(ident("bad"), "bad.jpg", ROOT, "x", "image/jpeg")
    source, _ = build(router, fake)
    items = run(source)
    assert len(items) == 3
    listing = source.listing
    assert not listing.complete
    assert "2 shortcut targets unavailable" in listing.incomplete_reasons
    assert {e.reason for e in listing.errors} == {R.NOT_FOUND, R.BAD_RESPONSE}


def test_shortcut_target_metadata_is_folder_or_shortcut(router: respx.MockRouter) -> None:
    fake = tree()
    fake.shortcut(ident("liar"), "liar.jpg", ROOT, SUB, "image/jpeg")  # target is really a folder
    other = ident("sc2")
    fake.shortcut(other, "inner", None, ident("a"), "image/jpeg")
    fake.shortcut(ident("chain"), "chain.jpg", ROOT, other, "image/jpeg")
    source, _ = build(router, fake)
    run(source)
    sk = skipped(source)
    assert sk["duplicate"] == ["Party"]  # the shortcut, sorted first, took the folder
    assert sk["shortcut_unavailable"] == ["chain.jpg"]


# -- limits and completeness -------------------------------------------------------------------


def test_depth_limit(router: respx.MockRouter) -> None:
    source, _ = build(router, tree(), settings=drive_settings(max_depth=1))
    items = run(source)
    assert len(items) == 2
    assert skipped(source) == {"depth_limit": ["Late"]}
    assert not source.listing.complete
    assert source.listing.incomplete_reasons == ("depth limit 1",)


def test_max_files(router: respx.MockRouter) -> None:
    source, _ = build(router, tree(), settings=drive_settings(max_files=2))
    items = run(source)
    assert len(items) == 2
    assert skipped(source) == {"max_files": ["Late"]}
    assert "max_files limit 2" in source.listing.incomplete_reasons
    assert not source.listing.complete


def test_max_files_mid_folder(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "R")
    for i in range(3):
        fake.file(ident(f"m{i}"), f"{i}.jpg", ROOT)
    source, _ = build(router, fake, settings=drive_settings(max_files=2))
    assert len(run(source)) == 2
    assert not source.listing.complete


def test_max_files_exactly_reached_is_complete(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "R")
    for i in range(2):
        fake.file(ident(f"m{i}"), f"{i}.jpg", ROOT)
    source, _ = build(router, fake, settings=drive_settings(max_files=2))
    assert len(run(source)) == 2
    assert source.listing.complete


def test_incomplete_search(router: respx.MockRouter) -> None:
    fake = tree()
    fake.incomplete_search.add(SUB)
    source, _ = build(router, fake)
    run(source)
    assert not source.listing.complete
    assert source.listing.incomplete_reasons == ("incompleteSearch",)


def test_folder_page_error_keeps_other_items(router: respx.MockRouter) -> None:
    fake = tree()
    fake.fail("list", SUB, *[httpx.Response(500)] * 3)
    source, client = build(router, fake)
    items = run(source)
    assert paths(items) == [f"drive/{source.root.dir_name}/a.jpg"]
    listing = source.listing
    assert not listing.complete
    assert listing.incomplete_reasons == ("1 folder error",)
    assert [s.reason for s in listing.skipped] == [SkipReason.FOLDER_ERROR]
    (err,) = listing.errors
    assert err.folder_id == SUB and err.reason is R.SERVER_ERROR and err.drive_path == "Party"
    assert not client.breaker.is_open
    assert source.fatal is None


def test_second_page_error_keeps_first_page_children(router: respx.MockRouter) -> None:
    fake = FakeDrive(page_size=1)
    fake.folder(ROOT, "R")
    fake.file(ident("k1"), "1.jpg", ROOT)
    fake.file(ident("k2"), "2.jpg", ROOT)

    def second_fails(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"nextPageToken": "p1", "files": [fake.nodes[ident("k1")].to_json()]}
        )

    fake.fail("list", ROOT, second_fails, *[error_response(404, "error_404_not_found.json")])
    source, _ = build(router, fake)
    items = run(source)
    assert len(items) == 1 and not source.listing.complete


def test_run_scope_error_during_listing_stops_without_raising(router: respx.MockRouter) -> None:
    fake = tree()
    fake.fail("list", SUB, error_response(400, "error_400_invalid_key.json"))
    source, client = build(router, fake)
    items = run(source)  # does not raise (§19.2)
    assert paths(items) == [f"drive/{source.root.dir_name}/a.jpg"]
    listing = source.listing
    assert not listing.complete
    assert any(r.startswith("stopped: ") for r in listing.incomplete_reasons)
    assert client.breaker.is_open
    assert source.fatal is not None and source.fatal.reason is R.INVALID_KEY
    calls = len(router.calls)
    with pytest.raises(FetchError) as info:
        source.fetch(items[0].record)
    assert info.value.suppressed and info.value.message.startswith("not downloaded: ")
    assert info.value.reason == "invalid_key"
    assert len(router.calls) == calls


def test_run_scope_error_during_shortcut_lookup_stops(router: respx.MockRouter) -> None:
    fake = tree()
    t1, t2 = ident("t1"), ident("t2")
    fake.file(t1, "t1.jpg", None)
    fake.file(t2, "t2.jpg", None)
    fake.shortcut(ident("s1"), "s1.jpg", ROOT, t1, "image/jpeg")
    fake.shortcut(ident("s2"), "s2.jpg", ROOT, t2, "image/jpeg")
    fake.fail("get", t1, *[error_response(429, "error_429_rate_limit.json")] * 3)
    source, client = build(router, fake)
    items = run(source)
    assert paths(items) == [f"drive/{source.root.dir_name}/a.jpg"]
    assert client.breaker.is_open and not source.listing.complete
    assert not [r for r in fake.requests if r.url.path.endswith(t2)]


def test_interrupted_listing(router: respx.MockRouter) -> None:
    source, _ = build(router, tree())
    gen = source.discover()
    next(gen)
    gen.close()
    assert not source.listing.complete
    assert source.listing.incomplete_reasons == ("interrupted",)


def test_cancel_during_listing(router: respx.MockRouter) -> None:
    cancel = threading.Event()
    source, _ = build(router, tree(), cancel=cancel)
    gen = source.discover()
    next(gen)
    cancel.set()
    with pytest.raises(DriveCancelled):
        list(gen)
    assert "interrupted" in source.listing.incomplete_reasons


# -- FILE roots --------------------------------------------------------------------------------


def test_file_root(router: respx.MockRouter) -> None:
    fake = tree()
    fid = ident("single")
    fake.file(fid, "IMG_1.jpg", None)
    source, _ = build(router, fake, f"https://drive.google.com/file/d/{fid}/view?usp=sharing")
    items = run(source)
    assert source.root.kind is LinkKind.FILE
    assert source.root.dir_name == f"IMG_1.jpg__{fid[:8]}"
    assert paths(items) == [f"drive/IMG_1.jpg__{fid[:8]}/IMG_1.jpg"]
    assert source.listing.complete and source.listing.n_entries == 1


def test_file_root_not_image(router: respx.MockRouter) -> None:
    fake = tree()
    fid = ident("pdfroot")
    fake.file(fid, "doc.pdf", None, mime="application/pdf")
    source, _ = build(router, fake, fid)
    assert run(source) == []
    assert skipped(source) == {"not_image": ["doc.pdf"]}
    assert source.listing.complete


# -- fetch adapter and download_to -------------------------------------------------------------


def test_fetch_success_and_failures(router: respx.MockRouter) -> None:
    fake = tree()
    fake.nodes[ident("b")].md5 = "0" * 32  # md5 mismatch for b.png
    source, client = build(router, fake)
    items = {i.drive.name: i for i in run(source) if i.drive}
    with source.fetch(items["a.jpg"].record) as blob:
        assert blob.data == fake.nodes[ident("a")].content
    with pytest.raises(FetchError) as info:
        source.fetch(items["b.png"].record)
    assert info.value.reason == "md5_mismatch" and not info.value.suppressed
    failures = source.fetch_failures
    assert set(failures) == {items["b.png"].source_id}
    assert client.byte_budget.used == 0


def test_fetch_unknown_record(router: respx.MockRouter) -> None:
    source, _ = build(router, tree())
    run(source)
    from photos_search.types import ImageRecord

    with pytest.raises(FetchError, match="not part of"):
        source.fetch(ImageRecord(Path("drive:" + ident("zzz")), "drive/x/y.jpg", 1, 0, "md5:x"))


def test_fetch_breaker_first_error_then_suppressed(router: respx.MockRouter) -> None:
    fake = tree()
    for tag in ("a", "b", "c"):
        fake.fail("media", ident(tag), error_response(403, "error_403_daily_limit.json"))
    source, client = build(router, fake)
    items = run(source)
    with pytest.raises(FetchError) as first:
        source.fetch(items[0].record)
    assert first.value.reason == "daily_limit" and not first.value.suppressed
    assert client.breaker.is_open
    calls = len(router.calls)
    for item in items[1:]:
        with pytest.raises(FetchError) as later:
            source.fetch(item.record)
        assert later.value.suppressed and later.value.reason == "daily_limit"
    assert len(router.calls) == calls
    assert source.fatal is not None and source.fatal.reason is R.DAILY_LIMIT
    assert len(source.fetch_failures) == 3


def test_fetch_cancelled_is_suppressed(router: respx.MockRouter) -> None:
    cancel = threading.Event()
    source, _ = build(router, tree(), cancel=cancel)
    items = run(source)
    cancel.set()
    with pytest.raises(FetchError) as info:
        source.fetch(items[0].record)
    assert info.value.suppressed and info.value.reason == "cancelled"


def test_fetch_download_quota_is_item_error(router: respx.MockRouter) -> None:
    """Since ADR-042 (ADR-050) ``downloadQuotaExceeded`` is a MEDIA hard block: the first file
    reports it once, the next media fetch fails fast without a request, and listing/metadata
    (the API class) keep working."""
    fake = tree()
    fake.fail("media", ident("a"), error_response(403, "error_403_download_quota.json"))
    source, client = build(router, fake)
    items = run(source)
    with pytest.raises(FetchError) as info:
        source.fetch(items[0].record)
    assert info.value.reason == "download_quota_exceeded" and not info.value.suppressed
    assert client.breaker.is_open and client.breaker.global_error is None
    n = len(router.calls)
    with pytest.raises(FetchError) as info2:
        source.fetch(items[1].record)
    assert info2.value.suppressed and info2.value.reason == "download_quota_exceeded"
    assert len(router.calls) == n
    client.get_metadata(ident("a"))
    assert len(router.calls) == n + 1


def test_download_to_via_source(router: respx.MockRouter, tmp_path: Path) -> None:
    fake = tree()
    source, _ = build(router, fake)
    items = run(source)
    item = items[0].drive
    assert item is not None
    dest = tmp_path / ".a.jpg.tmp-123"
    assert source.download_to(item, dest) == item.size
    content = fake.nodes[item.file_id].content
    assert content is not None
    assert dest.read_bytes() == content
    assert hashlib.md5(dest.read_bytes()).hexdigest() == item.md5


def test_fetch_is_thread_safe(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "R")
    for i in range(12):
        fake.file(ident(f"t{i:02d}"), f"{i}.jpg", ROOT, content=bytes([i]) * 100)
    source, client = build(router, fake)
    items = run(source)
    results: dict[str, bytes] = {}
    errors: list[BaseException] = []

    def work(item: SourceItem) -> None:
        try:
            with source.fetch(item.record) as blob:
                results[item.source_id] = blob.data
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in items]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not errors and len(results) == 12
    assert client.byte_budget.used == 0
