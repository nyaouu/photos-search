"""One public Google Drive root as a ``Source`` (DESIGN §4.2, §9, §19; ADR-033, ADR-036).

``resolve_link`` turns a parsed link into the root's metadata (a shortcut root resolves to its
target once). ``DriveSource`` lists the root breadth-first (visited set, file-id dedupe,
shortcuts, depth and file limits, every page of every folder), names children with the
sanitizer, yields image candidates as ``SourceItem``s, and provides the pipeline ``fetch`` hook
(every ``DriveError`` becomes a ``FetchError``) and ``download_to`` for exports.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Final

from photos_search.imageio import is_image_file, probe_image_size
from photos_search.sources.base import (
    CLASS_BREAKER_REASONS,
    DRIVE_EXPORT_DIR,
    FOLDER_MIME,
    INCOMPLETE_SKIP_REASONS,
    SUPPORTED_IMAGE_MIME_TYPES,
    DriveCancelled,
    DriveCircuitOpen,
    DriveClientProtocol,
    DriveDownloadError,
    DriveError,
    DriveErrorReason,
    DriveFileMeta,
    DriveItem,
    DriveLink,
    DriveRoot,
    DriveSettings,
    ErrorScope,
    FetchedBlob,
    FetchError,
    FetchFn,
    LinkKind,
    ListingError,
    ListingResult,
    RequestPurpose,
    SkippedItem,
    SkipReason,
    SourceItem,
    SourceKind,
    ThumbHint,
    is_valid_drive_id,
    redact,
)
from photos_search.sources.drive_names import assign_names, collision_key
from photos_search.sources.spool import Spool
from photos_search.types import ImageRecord

__all__ = ["DriveSource", "resolve_link"]

_log = logging.getLogger(__name__)

UNEXPECTED_REASON: Final = "unexpected"
"""``FetchError.reason`` for a non-Drive exception raised while fetching (§19.1)."""
MSG_GOOGLE_NATIVE_ROOT: Final = "this link points to a Google Docs file, not an image or folder"
MSG_SHORTCUT_ROOT: Final = "this link is a shortcut that does not point to a usable file or folder"
THUMB_TOO_SMALL_FRACTION: Final = 0.8
"""A thumbnail whose long side is below this fraction of ``min(requested, original)`` is refused
before caching (review finding CR-5): Google served a smaller image than asked for."""
MSG_THUMB_TOO_SMALL: Final = (
    "the Google Drive thumbnail is smaller than requested (thumb_too_small)"
)
MSG_THUMB_ORIENTATION: Final = (
    "the Google Drive thumbnail's orientation disagrees with the image metadata "
    "(orientation_mismatch)"
)
SQUARE_TOLERANCE: Final = 1.05
"""Images whose aspect ratio is within this factor of 1 have no orientation to compare."""


def orientation_mismatch(
    thumb_size: tuple[int, int], item: DriveItem, *, apply_rotation: bool = True
) -> bool:
    """True when the thumbnail is landscape and the (rotated) original portrait, or the other
    way round. Near-square images and unknown sizes never mismatch. With
    ``apply_rotation=False`` (``thumb_orientation == "metadata"``: the thumbnail is expected
    raw and rotated later) the raw metadata size is compared."""
    w, h = thumb_size
    if not item.dims_known or w <= 0 or h <= 0:
        return False
    ow, oh = item.width or 0, item.height or 0
    if apply_rotation and (item.rotation or 0) % 2 == 1:
        ow, oh = oh, ow
    if max(w, h) / min(w, h) < SQUARE_TOLERANCE or max(ow, oh) / min(ow, oh) < SQUARE_TOLERANCE:
        return False
    return (w > h) != (ow > oh)


def _rescope(error: DriveError, scope: ErrorScope) -> DriveError:
    """The same error with ``scope`` (ITEM errors only; RUN errors and cancel keep theirs)."""
    if error.scope is not ErrorScope.ITEM or isinstance(error, DriveCancelled | DriveCircuitOpen):
        return error
    return type(error)(error.reason, error.message, status=error.status, scope=scope)


def resolve_link(client: DriveClientProtocol, link: DriveLink, /) -> DriveFileMeta:
    """``files.get`` on the link id with the link's resource key; a shortcut resolves once to
    its target (the target's key is kept in ``resource_key``). 404/403 on the root raise
    ``DriveAccessError(scope=ROOT)``; key problems propagate; a Google-native root raises a
    ROOT-scope ``DriveError``."""
    try:
        meta = client.get_metadata(link.file_id, resource_keys=link.resource_keys)
    except DriveError as exc:
        raise _rescope(exc, ErrorScope.ROOT) from None
    if meta.is_shortcut:
        target = meta.shortcut_target_id
        if not target or not is_valid_drive_id(target):
            raise DriveError(
                DriveErrorReason.BAD_RESPONSE, MSG_SHORTCUT_ROOT, scope=ErrorScope.ROOT
            )
        target_rk = meta.shortcut_target_resource_key
        try:
            meta = client.get_metadata(
                target, resource_keys={target: target_rk} if target_rk else None
            )
        except DriveError as exc:
            raise _rescope(exc, ErrorScope.ROOT) from None
        if meta.is_shortcut:
            raise DriveError(
                DriveErrorReason.BAD_RESPONSE, MSG_SHORTCUT_ROOT, scope=ErrorScope.ROOT
            )
        if meta.resource_key is None and target_rk:
            meta = dataclasses.replace(meta, resource_key=target_rk)
    elif meta.resource_key is None and link.resource_key and meta.id == link.file_id:
        meta = dataclasses.replace(meta, resource_key=link.resource_key)
    if meta.is_google_native:
        raise DriveError(
            DriveErrorReason.BAD_REQUEST, MSG_GOOGLE_NATIVE_ROOT, scope=ErrorScope.ROOT
        )
    return meta


# --------------------------------------------------------------------------------------------
# Traversal state
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Folder:
    folder_id: str
    resource_key: str | None
    raw_parts: tuple[str, ...]
    sanitized_parts: tuple[str, ...]
    depth: int
    ancestors: frozenset[str]

    @property
    def drive_path(self) -> str:
        return "/".join(self.raw_parts)


@dataclass(slots=True)
class _Listing:
    """Mutable counters of one ``discover()``; frozen into a ``ListingResult`` at the end."""

    listing_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    n_folders: int = 0
    n_entries: int = 0
    n_images: int = 0
    total_image_bytes: int = 0
    skipped: list[SkippedItem] = field(default_factory=list)
    errors: list[ListingError] = field(default_factory=list)
    incomplete_search: bool = False
    interrupted: bool = False
    stopped_by: DriveError | None = None

    def build(self, settings: DriveSettings) -> ListingResult:
        reasons: list[str] = []
        if self.interrupted:
            reasons.append("interrupted")
        if self.stopped_by is not None:
            reasons.append(f"stopped: {self.stopped_by.message}")
        by_reason: dict[SkipReason, int] = {}
        for s in self.skipped:
            by_reason[s.reason] = by_reason.get(s.reason, 0) + 1
        if SkipReason.MAX_FILES in by_reason:
            reasons.append(f"max_files limit {settings.max_files}")
        if SkipReason.DEPTH_LIMIT in by_reason:
            reasons.append(f"depth limit {settings.max_depth}")
        n = by_reason.get(SkipReason.FOLDER_ERROR, 0)
        if n:
            reasons.append(f"{n} folder error{'s' if n != 1 else ''}")
        n = by_reason.get(SkipReason.SHORTCUT_UNAVAILABLE, 0)
        if n:
            reasons.append(f"{n} shortcut target{'s' if n != 1 else ''} unavailable")
        if self.incomplete_search:
            reasons.append("incompleteSearch")
        if self.errors and not reasons:
            reasons.append(f"{len(self.errors)} request errors")
        complete = (
            not self.interrupted
            and self.stopped_by is None
            and not self.incomplete_search
            and not self.errors
            and not any(s.reason in INCOMPLETE_SKIP_REASONS for s in self.skipped)
        )
        return ListingResult(
            complete=complete,
            listing_id=self.listing_id,
            n_folders=self.n_folders,
            n_entries=self.n_entries,
            n_images=self.n_images,
            total_image_bytes=self.total_image_bytes,
            skipped=tuple(self.skipped),
            errors=tuple(self.errors),
            incomplete_reasons=tuple(redact(r) for r in reasons),
        )


class _Stop(Exception):
    """Internal: end the traversal early (limit reached or a RUN-scope error)."""


@dataclass(frozen=True, slots=True)
class _Entry:
    """One classified child of a folder that takes a name."""

    kind: str
    """``"folder"``, ``"image"`` or ``"skip"`` (a reported skip)."""
    target_id: str
    name: str
    """Raw name used for naming (a shortcut's own name)."""
    resource_key: str | None
    meta: DriveFileMeta | None = None
    shortcut_id: str | None = None
    skip_reason: SkipReason | None = None


# --------------------------------------------------------------------------------------------
# Source
# --------------------------------------------------------------------------------------------


class DriveSource:
    """One ``--drive`` root (satisfies ``DriveSourceProtocol``)."""

    def __init__(
        self,
        link: DriveLink,
        client: DriveClientProtocol,
        settings: DriveSettings,
        *,
        root_meta: DriveFileMeta,
        dir_name: str,
        cancel: threading.Event | None = None,
    ) -> None:
        self._link = link
        self._client = client
        self._settings = settings
        self._root_meta = root_meta
        self._cancel = cancel if cancel is not None else threading.Event()
        resource_key = root_meta.resource_key
        if resource_key is None and link.file_id == root_meta.id:
            resource_key = link.resource_key
        self._root = DriveRoot(
            root_id=root_meta.id,
            kind=LinkKind.FOLDER if root_meta.is_folder else LinkKind.FILE,
            name=root_meta.name,
            dir_name=dir_name,
            resource_key=resource_key,
            url=link.canonical_url,
            drive_id=root_meta.drive_id,
            link_id=link.file_id if link.file_id != root_meta.id else None,
        )
        self._items: dict[str, DriveItem] = {}
        self._skips: dict[str, DriveItem] = {}
        self._failures: dict[str, FetchError] = {}
        self._lock = threading.Lock()
        self._listing: ListingResult | None = None
        self._started = False
        self._fatal: DriveError | None = None
        self._spool: Spool | None = None
        self._listed_at = time.monotonic()
        self._thumb_refreshes = 0

    # -- properties --------------------------------------------------------------------------

    @property
    def kind(self) -> SourceKind:
        return SourceKind.DRIVE

    @property
    def label(self) -> str:
        return self._root.dir_name

    @property
    def root(self) -> DriveRoot:
        return self._root

    @property
    def listing(self) -> ListingResult:
        if self._listing is None:
            raise RuntimeError("listing is not available before discover() has finished")
        return self._listing

    @property
    def items(self) -> Mapping[str, DriveItem]:
        return MappingProxyType(self._items)

    @property
    def reported_skips(self) -> Mapping[str, DriveItem]:
        return MappingProxyType(self._skips)

    @property
    def fetch(self) -> FetchFn:
        """Full-resolution fetch (Tier 2): through the spool when one is attached (T4)."""
        return self._fetch

    @property
    def fetch_thumbnail(self) -> FetchFn:
        """Tier 1 fetch: the item's ``thumbnailLink`` at ``thumb_size`` (DESIGN §5.2)."""
        return self._fetch_thumb

    def attach_spool(self, spool: Spool | None) -> None:
        """Share the command's download-once spool (all roots use the same one)."""
        self._spool = spool

    @property
    def spool(self) -> Spool | None:
        return self._spool

    @property
    def thumb_refreshes(self) -> int:
        """T8 ``files.get`` refreshes of expired thumbnail links in this run."""
        with self._lock:
            return self._thumb_refreshes

    def take_failures(self, source_ids: Sequence[str]) -> dict[str, FetchError]:
        """Remove and return this run's fetch failures of ``source_ids`` (the tiered pass reads
        each tier's failures once, so a Tier 1 failure never shadows a later Tier 2 result)."""
        with self._lock:
            return {sid: self._failures.pop(sid) for sid in source_ids if sid in self._failures}

    @property
    def fetch_failures(self) -> Mapping[str, FetchError]:
        with self._lock:
            return MappingProxyType(dict(self._failures))

    @property
    def fatal(self) -> DriveError | None:
        """The first RUN-scope error this source saw (listing or fetch), for the CLI (§19.1)."""
        with self._lock:
            return self._fatal

    def __repr__(self) -> str:
        return f"DriveSource(root_id={self._root.root_id!r}, dir_name={self._root.dir_name!r})"

    # -- discovery ---------------------------------------------------------------------------

    def discover(self) -> Iterator[SourceItem]:
        if self._started:
            raise RuntimeError("discover() can be called only once per DriveSource")
        self._started = True
        return self._discover()

    def _discover(self) -> Iterator[SourceItem]:
        st = _Listing()
        try:
            if self._root.kind is LinkKind.FILE:
                yield from self._discover_file(st)
            else:
                yield from self._discover_folders(st)
        except _Stop:
            pass
        except BaseException:
            st.interrupted = True
            raise
        finally:
            self._listing = st.build(self._settings)
            self._listed_at = time.monotonic()

    def _note_fatal(self, error: DriveError) -> None:
        first = error.first if isinstance(error, DriveCircuitOpen) else error
        with self._lock:
            if self._fatal is None:
                self._fatal = first

    def _listing_failure(
        self, st: _Listing, error: DriveError, folder_id: str, drive_path: str
    ) -> None:
        """Record a failed request; a RUN-scope error ends the listing (§19.2)."""
        st.errors.append(
            ListingError(folder_id, drive_path, error.reason, error.message, error.status)
        )
        if error.scope is ErrorScope.RUN:
            self._note_fatal(error)
            st.stopped_by = error
            _log.warning(redact(f"Google Drive listing of {self.label} stopped: {error.message}"))

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise DriveCancelled()

    def _discover_file(self, st: _Listing) -> Iterator[SourceItem]:
        meta = self._root_meta
        st.n_entries = 1
        root = _Folder(meta.id, self._root.resource_key, (), (), 0, frozenset())
        entries: list[_Entry] = []
        seen: set[str] = set()
        self._classify_file(st, root, meta, meta.name, None, self._root.resource_key, entries, seen)
        yield from self._emit(st, root, entries, deque(), set())

    def _discover_folders(self, st: _Listing) -> Iterator[SourceItem]:
        root_id = self._root.root_id
        queue: deque[_Folder] = deque(
            [_Folder(root_id, self._root.resource_key, (), (), 0, frozenset({root_id}))]
        )
        visited: set[str] = {root_id}
        seen_files: set[str] = set()
        limit = self._settings.max_files
        batch_size = max(1, self._settings.list_batch_folders)
        while queue:
            self._check_cancel()
            if limit > 0 and st.n_images >= limit:
                self._max_files(st, queue[0].folder_id, queue[0].drive_path)
                raise _Stop
            # ADR-043: several sibling folders from the front of the BFS queue in one OR'ed
            # query; they are then processed one by one in queue order, so the traversal order,
            # names and limits are exactly those of one-folder-at-a-time listing.
            batch = [queue.popleft() for _ in range(min(batch_size, len(queue)))]
            listed = self._list_batch(st, batch) if len(batch) > 1 else None
            for i, folder in enumerate(batch):
                self._check_cancel()
                if i and limit > 0 and st.n_images >= limit:
                    self._max_files(st, folder.folder_id, folder.drive_path)
                    raise _Stop
                if listed is not None:
                    children = listed[folder.folder_id]
                else:
                    children = self._list_folder(st, folder)
                children.sort(key=lambda m: (collision_key(m.name), m.id))
                entries: list[_Entry] = []
                for meta in children:
                    self._check_cancel()
                    if st.stopped_by is not None:
                        break
                    self._classify(st, folder, meta, entries, visited, seen_files)
                yield from self._emit(st, folder, entries, queue, visited)
                if st.stopped_by is not None:
                    raise _Stop

    def _list_batch(
        self, st: _Listing, batch: list[_Folder]
    ) -> dict[str, list[DriveFileMeta]] | None:
        """One OR'ed-parents listing of ``batch`` (ADR-043), attributed by ``parents``. None
        (nothing recorded) when the client cannot do it, a request fails, or any file lacks a
        parent in the batch: the caller then lists those folders one at a time."""
        multi = getattr(self._client, "list_children_multi", None)
        if multi is None:
            return None
        ids = [f.folder_id for f in batch]
        rks = {f.folder_id: f.resource_key for f in batch if f.resource_key}
        children: dict[str, list[DriveFileMeta]] = {fid: [] for fid in ids}
        n_entries = 0
        incomplete = False
        try:
            for page in multi(ids, resource_keys=rks or None):
                n_entries += len(page.files)
                incomplete = incomplete or page.incomplete_search
                for meta in page.files:
                    owners = [p for p in meta.parents if p in children]
                    if not owners:
                        _log.debug("OR'ed-parents listing without usable parents; one by one")
                        return None
                    for parent in owners:
                        children[parent].append(meta)
        except DriveCancelled:
            raise
        except DriveError as exc:
            _log.debug(redact(f"OR'ed-parents listing failed ({exc.reason}); one by one"))
            return None
        st.n_folders += len(batch)
        st.n_entries += n_entries
        if incomplete:
            st.incomplete_search = True
        return children

    def _list_folder(self, st: _Listing, folder: _Folder) -> list[DriveFileMeta]:
        st.n_folders += 1
        rks = {folder.folder_id: folder.resource_key} if folder.resource_key else None
        children: list[DriveFileMeta] = []
        try:
            for page in self._client.list_children(folder.folder_id, resource_keys=rks):
                st.n_entries += len(page.files)
                children.extend(page.files)
                if page.incomplete_search:
                    st.incomplete_search = True
        except DriveCancelled:
            raise
        except DriveError as exc:
            name = folder.raw_parts[-1] if folder.raw_parts else self._root.name
            st.skipped.append(
                SkippedItem(
                    SkipReason.FOLDER_ERROR,
                    folder.folder_id,
                    name,
                    folder.drive_path,
                    FOLDER_MIME,
                    None,
                    exc.message,
                )
            )
            self._listing_failure(st, exc, folder.folder_id, folder.drive_path)
        return children

    def _skip(
        self,
        st: _Listing,
        folder: _Folder,
        reason: SkipReason,
        meta: DriveFileMeta,
        name: str,
        detail: str = "",
    ) -> None:
        st.skipped.append(
            SkippedItem(
                reason,
                meta.id,
                name,
                "/".join((*folder.raw_parts, name)),
                meta.mime_type,
                meta.size,
                redact(detail),
            )
        )

    def _classify(
        self,
        st: _Listing,
        folder: _Folder,
        meta: DriveFileMeta,
        entries: list[_Entry],
        visited: set[str],
        seen_files: set[str],
    ) -> None:
        """DESIGN §9 step 5 (first match wins)."""
        name = meta.name
        if name.startswith("."):
            self._skip(st, folder, SkipReason.HIDDEN, meta, name)
        elif meta.is_folder:
            self._classify_folder(
                st, folder, meta, meta.id, name, meta.resource_key, entries, visited
            )
        elif meta.is_shortcut:
            self._classify_shortcut(st, folder, meta, entries, visited, seen_files)
        else:
            self._classify_file(
                st, folder, meta, name, None, meta.resource_key, entries, seen_files
            )

    def _classify_folder(
        self,
        st: _Listing,
        folder: _Folder,
        meta: DriveFileMeta,
        target_id: str,
        name: str,
        resource_key: str | None,
        entries: list[_Entry],
        visited: set[str],
        *,
        via_shortcut: bool = False,
    ) -> None:
        if via_shortcut and target_id in folder.ancestors:
            self._skip(st, folder, SkipReason.SHORTCUT_CYCLE, meta, name)
        elif target_id in visited:
            self._skip(st, folder, SkipReason.DUPLICATE, meta, name)
        elif folder.depth + 1 > self._settings.max_depth:
            self._skip(st, folder, SkipReason.DEPTH_LIMIT, meta, name)
        else:
            visited.add(target_id)
            entries.append(_Entry("folder", target_id, name, resource_key))

    def _classify_shortcut(
        self,
        st: _Listing,
        folder: _Folder,
        meta: DriveFileMeta,
        entries: list[_Entry],
        visited: set[str],
        seen_files: set[str],
    ) -> None:
        name = meta.name
        target_id = meta.shortcut_target_id
        target_rk = meta.shortcut_target_resource_key
        target_mime = meta.shortcut_target_mime_type or ""
        path = "/".join((*folder.raw_parts, name))
        if not target_id or not is_valid_drive_id(target_id):
            detail = "the shortcut has no valid target"
            self._skip(st, folder, SkipReason.SHORTCUT_UNAVAILABLE, meta, name, detail)
            st.errors.append(
                ListingError(meta.id, path, DriveErrorReason.BAD_RESPONSE, detail, None)
            )
            return
        if target_mime == FOLDER_MIME:
            self._classify_folder(
                st, folder, meta, target_id, name, target_rk, entries, visited, via_shortcut=True
            )
            return
        # A file target: skip the cheap cases without a request (equivalent to classifying the
        # fetched metadata, which has the same MIME type and is named after the shortcut).
        probe = DriveFileMeta(id=target_id, name=name, mime_type=target_mime)
        if target_mime and probe.is_google_native:
            self._skip(st, folder, SkipReason.GOOGLE_NATIVE, meta, name)
            return
        if not is_image_file(name) and target_mime not in SUPPORTED_IMAGE_MIME_TYPES:
            self._skip(st, folder, SkipReason.NOT_IMAGE, meta, name)
            return
        if target_id in seen_files:
            self._skip(st, folder, SkipReason.DUPLICATE, meta, name)
            return
        try:
            target = self._client.get_metadata(
                target_id, resource_keys={target_id: target_rk} if target_rk else None
            )
        except DriveCancelled:
            raise
        except DriveError as exc:
            self._skip(st, folder, SkipReason.SHORTCUT_UNAVAILABLE, meta, name, exc.message)
            self._listing_failure(st, exc, meta.id, path)
            return
        rk = target.resource_key or target_rk
        if target.is_folder:
            self._classify_folder(
                st, folder, meta, target.id, name, rk, entries, visited, via_shortcut=True
            )
        elif target.is_shortcut:
            detail = "the shortcut points to another shortcut"
            self._skip(st, folder, SkipReason.SHORTCUT_UNAVAILABLE, meta, name, detail)
            st.errors.append(
                ListingError(meta.id, path, DriveErrorReason.BAD_RESPONSE, detail, None)
            )
        else:
            self._classify_file(st, folder, target, name, meta.id, rk, entries, seen_files)

    def _classify_file(
        self,
        st: _Listing,
        folder: _Folder,
        meta: DriveFileMeta,
        name: str,
        shortcut_id: str | None,
        resource_key: str | None,
        entries: list[_Entry],
        seen_files: set[str],
    ) -> None:
        if meta.is_google_native:
            self._skip(st, folder, SkipReason.GOOGLE_NATIVE, meta, name)
        elif not is_image_file(name) and meta.mime_type not in SUPPORTED_IMAGE_MIME_TYPES:
            self._skip(st, folder, SkipReason.NOT_IMAGE, meta, name)
        elif meta.id in seen_files:
            self._skip(st, folder, SkipReason.DUPLICATE, meta, name)
        else:
            seen_files.add(meta.id)
            reason: SkipReason | None = None
            if meta.can_download is False:
                reason = SkipReason.CANNOT_DOWNLOAD
            elif meta.size is not None and meta.size > self._settings.max_file_bytes:
                reason = SkipReason.TOO_LARGE
            kind = "image" if reason is None else "skip"
            entries.append(_Entry(kind, meta.id, name, resource_key, meta, shortcut_id, reason))

    def _max_files(self, st: _Listing, file_id: str, drive_path: str) -> None:
        name = drive_path.rsplit("/", 1)[-1] if drive_path else self._root.name
        st.skipped.append(
            SkippedItem(
                SkipReason.MAX_FILES,
                file_id,
                name,
                drive_path,
                detail=f"listing stopped after {self._settings.max_files} images",
            )
        )

    def _emit(
        self,
        st: _Listing,
        folder: _Folder,
        entries: list[_Entry],
        queue: deque[_Folder],
        visited: set[str],
    ) -> Iterator[SourceItem]:
        """DESIGN §9 steps 6-7: name the entries, enqueue folders, yield images."""
        names = assign_names([(e.target_id, e.name) for e in entries])
        limit = self._settings.max_files
        for entry in entries:
            final = names[entry.target_id]
            raw_parts = (*folder.raw_parts, entry.name)
            # Only more work (an image or a folder) past the limit truncates the listing;
            # reported skips are recorded as usual and do not make it incomplete.
            if limit > 0 and st.n_images >= limit and entry.kind in ("image", "folder"):
                self._max_files(st, entry.target_id, "/".join(raw_parts))
                raise _Stop
            if entry.kind == "folder":
                queue.append(
                    _Folder(
                        entry.target_id,
                        entry.resource_key,
                        raw_parts,
                        (*folder.sanitized_parts, final),
                        folder.depth + 1,
                        folder.ancestors | {entry.target_id},
                    )
                )
                visited.add(entry.target_id)
                continue
            meta = entry.meta
            assert meta is not None
            item = DriveItem(
                file_id=meta.id,
                root_id=self._root.root_id,
                name=entry.name,
                drive_path="/".join(raw_parts),
                rel_path="/".join(
                    (DRIVE_EXPORT_DIR, self._root.dir_name, *folder.sanitized_parts, final)
                ),
                mime_type=meta.mime_type,
                size=meta.size or 0,
                md5=meta.md5,
                modified_time=meta.modified_time or "",
                resource_key=entry.resource_key,
                web_link=meta.web_view_link or "",
                shortcut_id=entry.shortcut_id,
                skip_reason=entry.skip_reason,
                width=meta.width,
                height=meta.height,
                rotation=meta.rotation,
                thumbnail_link=None if meta.has_thumbnail is False else meta.thumbnail_link,
            )
            if entry.skip_reason is not None:
                self._skips[item.source_id] = item
                self._skip(st, folder, entry.skip_reason, meta, entry.name)
                continue
            self._items[item.source_id] = item
            st.n_images += 1
            st.total_image_bytes += item.size
            yield SourceItem(SourceKind.DRIVE, item.to_record(), item)

    # -- content -----------------------------------------------------------------------------

    def _record_failure(self, source_id: str, error: FetchError) -> FetchError:
        with self._lock:
            self._failures[source_id] = error
        return error

    def _as_fetch_error(self, exc: BaseException) -> FetchError:
        """Map any exception of a content fetch to a ``FetchError`` (§19.1).
        ``DriveCircuitOpen``, cancellation, and RUN-scope errors other than the one that opened
        a breaker are suppressed (DEBUG): the opening error is logged exactly once."""
        if isinstance(exc, DriveCircuitOpen):
            self._note_fatal(exc)
            return FetchError(exc.reason, f"not downloaded: {exc.message}", suppressed=True)
        if isinstance(exc, DriveCancelled):
            return FetchError(exc.reason, exc.message, suppressed=True)
        if isinstance(exc, DriveError):
            suppressed = False
            if exc.scope is ErrorScope.RUN:
                self._note_fatal(exc)
                breaker = self._client.breaker
                # Our client trips the right (global or class) breaker before raising, so the
                # opener is the thread that holds the exact error object the breaker reports;
                # trip() covers other clients, for global reasons only (ADR-042).
                suppressed = not (
                    breaker.error is exc
                    or (exc.reason not in CLASS_BREAKER_REASONS and breaker.trip(exc))
                )
            return FetchError(exc.reason, exc.message, suppressed=suppressed)
        detail = redact(str(exc))[:200]
        message = f"unexpected error while downloading ({type(exc).__name__})"
        return FetchError(UNEXPECTED_REASON, f"{message}: {detail}" if detail else message)

    def _item_for(self, record: ImageRecord) -> DriveItem:
        source_id = str(record.path)
        item = self._items.get(source_id)
        if item is None:
            raise self._record_failure(
                source_id,
                FetchError(DriveErrorReason.BAD_REQUEST, "not part of this Google Drive listing"),
            )
        return item

    def _fetch(self, record: ImageRecord) -> FetchedBlob:
        """The pipeline ``FetchFn`` for full-resolution analysis (§4.7, §19.1): EVERY exception
        from the client becomes a ``FetchError``, so a Drive failure can never become a
        ``PipelineError``. With a spool attached the original is downloaded once into the spool
        (T4) and read from there; the export then reuses it."""
        item = self._item_for(record)
        try:
            spool = self._spool
            if (
                spool is not None
                and not spool.has(item.file_id, item.version_key)
                and not spool.room_for(item.size)
            ):
                spool = None  # over the spool budget: in memory only (export downloads again)
            if spool is None:
                return self._client.download_bytes(
                    item.file_id,
                    expected_size=item.expected_size,
                    md5=item.md5,
                    resource_keys=item.resource_keys,
                )
            vk = item.version_key
            if not spool.has(item.file_id, vk):

                def download(dest: Path) -> int:
                    return self._client.download_to(
                        item.file_id,
                        dest,
                        expected_size=item.expected_size,
                        md5=item.md5,
                        resource_keys=item.resource_keys,
                        purpose=RequestPurpose.MEDIA_ANALYSIS,
                    )

                spool.fetch_into(item.file_id, vk, download)
            budget = getattr(self._client, "byte_budget", None)
            reservation = budget.reserve(max(1, item.size), self._cancel) if budget else None
            try:
                data = spool.read_bytes(item.file_id)
            except BaseException:
                if reservation is not None:
                    reservation.release()
                raise
            return FetchedBlob(data, None if reservation is None else reservation.release)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            error = self._as_fetch_error(exc)
        raise self._record_failure(str(record.path), error) from None

    def _thumb_hint(self, item: DriveItem) -> ThumbHint:
        s = self._settings
        return ThumbHint(
            orig_width=item.width or 0,
            orig_height=item.height or 0,
            rotation=item.rotation or 0,
            requested_px=s.thumb_size,
            orientation=s.thumb_orientation,
        )

    def _fetch_thumb(self, record: ImageRecord) -> FetchedBlob:
        """Tier 1 ``FetchFn``: the thumbnail (never the API key), with the too-small guard
        (CR-5) and the T8 refresh of an expired link. Failures are ``FetchError``s."""
        item = self._item_for(record)
        try:
            link = item.thumbnail_link
            if link is None:
                raise DriveError(DriveErrorReason.THUMBNAIL_UNAVAILABLE)
            hint = self._thumb_hint(item)
            fetch_thumbnail = getattr(self._client, "fetch_thumbnail")  # noqa: B009
            validate = self._thumb_validator(item, hint)
            try:
                blob = fetch_thumbnail(link, hint=hint, validate=validate)
            except DriveCircuitOpen:
                raise  # a blocked THUMB class: never spend an API refresh on it
            except DriveError as exc:
                if (
                    exc.reason is not DriveErrorReason.THUMBNAIL_UNAVAILABLE
                    or time.monotonic() - self._listed_at < self._settings.thumb_refresh_after_s
                ):
                    raise
                # T8: the listing is old, so the link may have expired: refresh it once.
                with self._lock:
                    self._thumb_refreshes += 1
                meta = self._client.get_metadata(
                    item.file_id, resource_keys=item.resource_keys, purpose=RequestPurpose.REFRESH
                )
                if meta.thumbnail_link is None or meta.has_thumbnail is False:
                    raise
                item = dataclasses.replace(item, thumbnail_link=meta.thumbnail_link)
                with self._lock:
                    self._items[item.source_id] = item
                blob = fetch_thumbnail(meta.thumbnail_link, hint=hint, validate=validate)
            return blob
        except BaseException as exc:
            if not isinstance(exc, Exception):
                raise
            error = self._as_fetch_error(exc)
        raise self._record_failure(str(record.path), error) from None

    def _thumb_validator(self, item: DriveItem, hint: ThumbHint) -> Callable[[bytes], None]:
        """Refuse (before caching, inside the client so the THUMB failure breaker counts it) a
        thumbnail much smaller than asked for (CR-5) or whose orientation disagrees with the
        metadata (quality review finding 5)."""
        check_orientation = self._settings.escalate_orientation_mismatch

        def validate(data: bytes) -> None:
            size = probe_image_size(data)
            if size is None:
                raise DriveError(DriveErrorReason.BAD_THUMBNAIL)
            long_side = max(size)
            expected = min(hint.requested_px or long_side, item.orig_long or long_side)
            if long_side < THUMB_TOO_SMALL_FRACTION * expected:
                raise DriveError(DriveErrorReason.BAD_THUMBNAIL, MSG_THUMB_TOO_SMALL)
            raw_expected = hint.orientation == "metadata"
            if check_orientation and orientation_mismatch(
                size, item, apply_rotation=not raw_expected
            ):
                err = DriveError(DriveErrorReason.BAD_THUMBNAIL, MSG_THUMB_ORIENTATION)
                # A metadata/thumbnail disagreement says nothing about the host's health: it
                # escalates this file but never counts toward the THUMB failure breaker.
                err.thumb_failure = False  # type: ignore[attr-defined]
                raise err

        return validate

    def has_local(self, item: DriveItem) -> bool:
        """True when ``download_to`` can serve ``item`` from the spool (no network)."""
        spool = self._spool
        return spool is not None and spool.has(item.file_id, item.version_key)

    def download_to(self, item: DriveItem, dest: Path) -> int:
        """``DriveDownloader`` for exports: copy ``item`` from the spool when it was downloaded
        for analysis in this run (no request, T4), else stream it into ``dest`` (created with
        ``O_EXCL | O_NOFOLLOW``), verified and fsynced. Raises ``DriveError``."""
        if item.skip_reason is SkipReason.CANNOT_DOWNLOAD:
            raise DriveDownloadError(DriveErrorReason.DOWNLOAD_DISABLED)
        spool = self._spool
        if spool is not None and spool.has(item.file_id, item.version_key):
            try:
                return spool.copy_to(item.file_id, item.version_key, dest)
            except FileExistsError:
                raise
            except OSError as exc:
                _log.info(
                    redact(f"spooled copy unusable ({type(exc).__name__}); downloading again")
                )
        return self._client.download_to(
            item.file_id,
            dest,
            expected_size=item.expected_size,
            md5=item.md5,
            resource_keys=item.resource_keys,
            purpose=RequestPurpose.MEDIA_EXPORT,
        )
