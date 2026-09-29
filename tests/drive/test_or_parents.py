"""OR'ed-parents listing (docs/tiered/DESIGN.md §3, ADR-043): fewer ``files.list`` calls with
``list_batch_folders > 1``, the same items, names and order as one-folder-at-a-time listing,
and a per-folder fallback when ``parents`` is missing or the batch query fails."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import respx

from photos_search.sources.base import (
    LIST_BATCH_QUERY_MAX,
    LIST_FIELDS_WITH_PARENTS,
    DriveError,
    DriveErrorReason,
    DriveSettings,
)
from photos_search.sources.drive import DriveSource, resolve_link
from photos_search.sources.drive_names import assign_root_dirs
from photos_search.sources.drive_url import parse_drive_url

from . import FakeDrive, drive_settings, error_response, fid, make_client, query_of

ROOT = fid("1OrRoot")


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as r:
        yield r


def tree(or_parents: str = "ok", page_size: int = 1000) -> FakeDrive:
    fake = FakeDrive(page_size=page_size, or_parents=or_parents)
    fake.folder(ROOT, "root")
    fake.file(fid("1RootImg"), "top.jpg", ROOT)
    for i in range(6):
        sub = fid(f"1Sub{i}")
        fake.folder(sub, f"Folder {5 - i}", ROOT)  # names sort opposite to ids
        fake.file(fid(f"1S{i}a"), "IMG_1.jpg", sub)
        fake.file(fid(f"1S{i}b"), "img_1.JPG", sub)  # a case collision inside the folder
        fake.doc(fid(f"1S{i}doc"), "notes", sub)
    nested = fid("1Nested")
    fake.folder(nested, "deeper", fid("1Sub0"))
    fake.file(fid("1NestImg"), "n.jpg", nested)
    return fake


def listing(
    router: respx.MockRouter, fake: FakeDrive, settings: DriveSettings
) -> tuple[list[tuple[str, str, str]], DriveSource]:
    fake.install(router)
    client, _ = make_client(settings)
    link = parse_drive_url(ROOT)
    meta = resolve_link(client, link)
    dirs = assign_root_dirs([(meta.id, meta.name)])
    src = DriveSource(link, client, settings, root_meta=meta, dir_name=dirs[meta.id])
    items = [(si.drive.file_id, si.drive.rel_path, si.drive.drive_path) for si in src.discover()]  # type: ignore[union-attr]
    return items, src


def test_batched_listing_is_identical_with_fewer_list_calls(router: respx.MockRouter) -> None:
    one = tree()
    base, src1 = listing(router, one, drive_settings())
    assert one.counts()["list"] == 8  # root + 6 folders + nested
    assert one.multi_queries == []
    many = tree()
    items, src4 = listing(router, many, drive_settings(list_batch_folders=4))
    assert items == base
    # Folders are queued by name ("Folder 0" = 1Sub5 first): root, [Sub5..Sub2], [Sub1, Sub0],
    # then "deeper" (found inside Sub0 after its batch was taken) alone.
    assert many.counts()["list"] == 4
    assert [len(q) for q in many.multi_queries] == [4, 2]
    for key in ("n_folders", "n_entries", "n_images", "total_image_bytes", "complete"):
        assert getattr(src4.listing, key) == getattr(src1.listing, key), key
    assert src4.listing.skipped_by_reason() == src1.listing.skipped_by_reason()
    multi = [r for r in many.requests if " or " in query_of(r).get("q", [""])[0]]
    assert multi and all(query_of(r)["fields"] == [LIST_FIELDS_WITH_PARENTS] for r in multi)


def test_batched_listing_follows_pages(router: respx.MockRouter) -> None:
    base, _ = listing(router, tree(page_size=2), drive_settings())
    paged = tree(page_size=2)
    items, src = listing(router, paged, drive_settings(list_batch_folders=30))
    assert items == base and src.listing.complete
    assert paged.multi_queries and len(paged.multi_queries[0]) == 6


def test_missing_parents_fall_back_to_one_folder_at_a_time(router: respx.MockRouter) -> None:
    base, _ = listing(router, tree(), drive_settings())
    fake = tree(or_parents="missing")
    items, src = listing(router, fake, drive_settings(list_batch_folders=4))
    assert items == base and src.listing.complete
    # root, then each batch once (useless) plus one query per folder of the batch; "deeper"
    # comes alone.
    assert fake.counts()["list"] == 1 + (1 + 4) + (1 + 2) + 1


def test_failed_batch_query_falls_back(router: respx.MockRouter) -> None:
    base, _ = listing(router, tree(), drive_settings())
    fake = tree()
    fake.fail("multi", fid("1Sub5"), error_response(400))  # the first batch fails
    items, src = listing(router, fake, drive_settings(list_batch_folders=4))
    assert items == base and src.listing.complete
    assert fake.counts()["list"] == 1 + (1 + 4) + 1 + 1


def test_incomplete_search_in_a_batch_marks_the_listing_incomplete(
    router: respx.MockRouter,
) -> None:
    fake = tree()
    fake.incomplete_search.add(fid("1Sub3"))
    _items, src = listing(router, fake, drive_settings(list_batch_folders=6))
    assert not src.listing.complete
    assert "incompleteSearch" in src.listing.incomplete_reasons


def test_max_files_inside_a_batch_truncates_like_single_listing(router: respx.MockRouter) -> None:
    base, src1 = listing(router, tree(), drive_settings(max_files=4))
    items, src4 = listing(router, tree(), drive_settings(max_files=4, list_batch_folders=6))
    assert items == base and len(items) == 4
    assert not src1.listing.complete and not src4.listing.complete


def test_list_children_multi_query_shape(router: respx.MockRouter) -> None:
    fake = tree().install(router)
    client, _ = make_client()
    folders = [fid("1Sub0"), fid("1Sub1")]
    pages = list(client.list_children_multi(folders))
    (req,) = fake.requests
    q = query_of(req)
    assert q["q"] == [
        f"('{folders[0]}' in parents or '{folders[1]}' in parents) and trashed = false"
    ]
    assert q["pageSize"] == ["1000"] and q["supportsAllDrives"] == ["true"]
    files = [f for p in pages for f in p.files]
    assert {f.parents for f in files} == {(folders[0],), (folders[1],)}
    assert len(files) == 6 + 1  # 3 entries each plus the nested folder


@pytest.mark.parametrize(
    "folders",
    [[], [fid(f"1X{i}") for i in range(LIST_BATCH_QUERY_MAX + 1)], ["bad id!"], ["short"]],
)
def test_list_children_multi_refuses_bad_batches(
    router: respx.MockRouter, folders: list[str]
) -> None:
    fake = tree().install(router)
    client, _ = make_client()
    with pytest.raises(DriveError) as info:
        list(client.list_children_multi(folders))
    assert info.value.reason is DriveErrorReason.BAD_REQUEST
    assert fake.requests == []
