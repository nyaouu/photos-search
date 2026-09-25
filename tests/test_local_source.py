"""sources/local.py: LocalSource wraps imageio.scan_images with no behaviour change (§4.2)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import OWNER

from photos_search.imageio import scan_images
from photos_search.sources.base import ListingResult, Source, SourceItem, SourceKind
from photos_search.sources.local import LocalSource


@pytest.fixture
def inputs(tmp_path: Path, image_factory: Callable[..., Path]) -> Path:
    image_factory("b.png", [(OWNER, (10, 10, 60, 60))])
    image_factory("a/x.jpg", [])
    image_factory("a/.hidden.jpg", [])
    image_factory("drive/y.webp", [])
    (tmp_path / "inputs" / "notes.txt").write_text("x")
    return tmp_path / "inputs"


def test_satisfies_source_protocol(inputs: Path) -> None:
    src = LocalSource(inputs)
    assert isinstance(src, Source)
    _: Source = src
    assert src.kind is SourceKind.LOCAL
    assert src.label == str(inputs)
    assert src.fetch is None
    assert src.root == inputs
    assert repr(src) == f"LocalSource({str(inputs)!r})"


def test_records_equal_scan_images(inputs: Path) -> None:
    src = LocalSource(inputs)
    assert src.records() == scan_images(inputs)
    assert [r.rel_path for r in src.records()] == ["a/x.jpg", "b.png", "drive/y.webp"]
    assert all(r.version_key == "" for r in src.records())


def test_discover_yields_local_items_and_a_complete_listing(inputs: Path) -> None:
    src = LocalSource(inputs)
    with pytest.raises(RuntimeError, match="listing"):
        _ = src.listing
    items = list(src.discover())
    records = scan_images(inputs)
    assert items == [SourceItem(SourceKind.LOCAL, r) for r in records]
    assert [i.source_id for i in items] == [str(r.path) for r in records]
    assert all(i.version_key == "" and i.web_link == "" and i.drive is None for i in items)
    assert src.listing == ListingResult(complete=True, listing_id="local", n_images=len(records))


def test_listing_available_after_early_close(inputs: Path) -> None:
    src = LocalSource(inputs)
    it = src.discover()
    next(it)
    it.close()  # type: ignore[attr-defined]
    assert src.listing.complete is True
    assert src.listing.n_images == 3


def test_empty_folder(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    src = LocalSource(tmp_path / "empty")
    assert list(src.discover()) == []
    assert src.listing == ListingResult(complete=True, listing_id="local", n_images=0)


@pytest.mark.parametrize("kind", ["missing", "file"])
def test_same_exceptions_as_scan_images(tmp_path: Path, kind: str) -> None:
    target = tmp_path / "nope"
    if kind == "file":
        target.write_text("x")
    with pytest.raises(OSError) as expected:
        scan_images(target)
    src = LocalSource(target)
    with pytest.raises(type(expected.value)) as got:
        src.records()
    assert str(got.value) == str(expected.value)
    with pytest.raises(type(expected.value)) as got2:
        list(src.discover())
    assert str(got2.value) == str(expected.value)
    assert src.listing.complete is False
    assert src.listing.n_images == 0
