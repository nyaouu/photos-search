"""``LocalSource``: the local inputs folder as a ``Source`` (docs/drive/DESIGN.md §4.2).

A thin wrapper around ``imageio.scan_images``: same records, same order, same exceptions and
messages. ``fetch`` is None, so the pipeline keeps its path-based decode (today's code).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from photos_search.imageio import scan_images
from photos_search.sources.base import FetchFn, ListingResult, SourceItem, SourceKind
from photos_search.types import ImageRecord

LOCAL_LISTING_ID = "local"


class LocalSource:
    """One local folder (satisfies ``sources.base.Source``)."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._listing: ListingResult | None = None

    def __repr__(self) -> str:
        return f"LocalSource({str(self._root)!r})"

    @property
    def root(self) -> Path:
        return self._root

    @property
    def kind(self) -> SourceKind:
        return SourceKind.LOCAL

    @property
    def label(self) -> str:
        return str(self._root)

    @property
    def fetch(self) -> FetchFn | None:
        return None

    def records(self) -> list[ImageRecord]:
        """Exactly ``imageio.scan_images(root)`` (sorted by ``rel_path``; raises
        ``FileNotFoundError`` / ``NotADirectoryError`` / ``OSError`` like it)."""
        return scan_images(self._root)

    def discover(self) -> Iterator[SourceItem]:
        """Yield ``SourceItem(LOCAL, record)`` for every record of ``records()``.

        The listing is complete unless the root scan raises (the exception propagates
        unchanged, and ``listing`` then reports an incomplete, empty listing).
        """
        try:
            records = self.records()
        except BaseException:
            self._listing = ListingResult(
                complete=False, listing_id=LOCAL_LISTING_ID, incomplete_reasons=("scan failed",)
            )
            raise
        try:
            for rec in records:
                yield SourceItem(SourceKind.LOCAL, rec)
        finally:
            # Exhausted or closed early: the scan itself was complete either way.
            self._listing = ListingResult(
                complete=True, listing_id=LOCAL_LISTING_ID, n_images=len(records)
            )

    @property
    def listing(self) -> ListingResult:
        """Raises RuntimeError before ``discover()`` has been exhausted or closed."""
        if self._listing is None:
            raise RuntimeError("listing is not available before discover() has run")
        return self._listing
