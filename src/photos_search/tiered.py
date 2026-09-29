"""Tiered analysis of Google Drive images (docs/tiered/DESIGN.md §4-§6, §9).

``run_tiers`` is the one orchestration used by ``run --drive`` and ``scan --drive``:

1. resolve the cached variant of every item (full row, else thumbnail row, ADR-040);
2. plan the todo items (Tier 1 thumbnail, or straight to Tier 2);
3. Tier 1: ``index_records`` with the thumbnail fetch hook and the shadow detector;
4. escalation rules on every Tier 1 row (fresh or cached) plus thumbnail failures;
5. Tier 2: the prioritized queue in spool-sized chunks through the spool-backed fetch hook;
   after each chunk, match/review originals stay in the spool for the export, the rest are
   deleted;
6. everything that could not reach its required tier is ``deferred`` with a reason.

``resolve_variants`` / ``drive_results`` are also used by offline ``match`` and the reports.
Local files never go through this module.
"""

from __future__ import annotations

import logging
import shutil
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Final, Protocol

import numpy as np

from photos_search.matcher import NOT_INDEXED_ERROR
from photos_search.pipeline import index_records
from photos_search.sources.base import (
    DEFERRED_REASONS,
    AnalysisTier,
    DriveErrorReason,
    DriveItem,
    DriveSettings,
    DriveTier,
    FetchedBlob,
    FetchError,
    FetchFn,
    HostClass,
)
from photos_search.sources.tiers import (
    PRIORITY_FALLBACK,
    Escalation,
    chunks,
    escalations,
    order_tier2,
    plan,
    tier_results,
)
from photos_search.types import (
    EMBEDDING_DIM,
    EngineProtocol,
    Gallery,
    ImageRecord,
    ImageResult,
    IndexProtocol,
    MatchStatus,
    PipelineStats,
)

__all__ = [
    "DEFERRED_FULL_CHECK",
    "TierOutcome",
    "drive_results",
    "empty_gallery",
    "pending_escalations",
    "resolve_variants",
    "run_tiers",
]

logger = logging.getLogger(__name__)

DEFERRED_FULL_CHECK: Final = "needs_full_check"
"""Deferred reason of a Tier 1 row whose required escalation has not run (offline ``match``,
``scan`` without a gallery, or a Tier 2 pass that did not reach it)."""

THUMB_FAILURE_REASONS: Final = frozenset(
    {DriveErrorReason.THUMBNAIL_UNAVAILABLE, DriveErrorReason.BAD_THUMBNAIL}
)
DISK_MARGIN_BYTES: Final = 256 * 1024 * 1024


class DriveFetchSource(Protocol):
    """What the orchestration needs from a ``DriveSource`` (the fetch owner of a file)."""

    @property
    def fetch(self) -> FetchFn: ...

    @property
    def fetch_thumbnail(self) -> FetchFn: ...

    def take_failures(self, source_ids: Sequence[str]) -> dict[str, FetchError]: ...


class ClientView(Protocol):
    """The breaker view the orchestration reads (``DriveClient``)."""

    @property
    def breaker(self) -> object: ...

    def breaker_for(self, host: HostClass) -> object: ...


class SpoolView(Protocol):
    def keep(self, file_id: str) -> None: ...

    def discard(self, file_id: str) -> None: ...

    @property
    def kept_bytes(self) -> int: ...

    @property
    def budget_bytes(self) -> int: ...

    @property
    def path(self) -> object: ...


ProgressFactory = Callable[[int, str], AbstractContextManager[Callable[[int], None]]]


@dataclass(slots=True)
class TierOutcome:
    """What one tiered pass produced (all keys are ``drive:<fileId>`` source ids)."""

    stats: PipelineStats | None = None
    variants: dict[str, ImageRecord] = field(default_factory=dict)
    """Fresh record variant per item after the pass (full, else thumbnail)."""
    tiers: dict[str, AnalysisTier] = field(default_factory=dict)
    deferred: dict[str, str] = field(default_factory=dict)
    """Items without a final status this run, with the reason code."""
    failures: dict[str, FetchError] = field(default_factory=dict)
    """Final (non-deferred) fetch failures, for ``error`` report rows."""
    escalated: dict[str, Escalation] = field(default_factory=dict)
    """Tier 2 routes of this run (direct and escalated), by reason."""
    n_tier1: int = 0
    """Thumbnails attempted this run."""
    n_tier2: int = 0
    """Originals attempted this run (Tier 2)."""
    interrupted: bool = False
    fresh_before: set[str] = field(default_factory=set)
    """Items that had a usable cached row before the pass (the ``cached`` count)."""


def empty_gallery() -> Gallery:
    """A gallery without refs (``scan``): score-based rules never fire."""
    return Gallery(
        refs=(),
        embeddings=np.zeros((0, EMBEDDING_DIM), dtype=np.float32),
        ref_index=np.zeros(0, dtype=np.int32),
        pairwise=np.zeros((0, 0), dtype=np.float32),
        mean_sim=(),
        flip_augment=False,
    )


# --------------------------------------------------------------------------------------------
# Variants and results
# --------------------------------------------------------------------------------------------


def resolve_variants(
    index: IndexProtocol, items: Sequence[DriveItem]
) -> tuple[dict[str, ImageRecord], dict[str, AnalysisTier]]:
    """Per item the fresh cached variant: the full row, else the thumbnail row (review CR-12).
    Items with neither are absent from both maps."""
    variants: dict[str, ImageRecord] = {}
    tiers: dict[str, AnalysisTier] = {}
    full = [it.to_record() for it in items]
    fresh_full, todo = index.split_fresh(full)
    for rec in fresh_full:
        variants[str(rec.path)] = rec
        tiers[str(rec.path)] = AnalysisTier.FULL
    if todo:
        by_sid = {it.source_id: it for it in items}
        thumbs = [by_sid[str(r.path)].thumb_record() for r in todo]
        fresh_thumb, _ = index.split_fresh(thumbs)
        for rec in fresh_thumb:
            variants[str(rec.path)] = rec
            tiers[str(rec.path)] = AnalysisTier.THUMBNAIL
    return variants, tiers


def drive_results(
    index: IndexProtocol,
    records: Sequence[ImageRecord],
    tiers: Mapping[str, AnalysisTier],
    gallery: Gallery,
    *,
    threshold: float,
    review_threshold: float,
    min_face_px: float,
    det_thresh: float,
) -> list[ImageResult]:
    """Match ``records`` (variants from ``resolve_variants``, or the full record for items that
    are not indexed) with shadow faces of Tier 1 rows dropped. One result per record."""
    fm = index.load_face_matrix(records)
    thumb_rows = np.array(
        [tiers.get(str(r.path)) is AnalysisTier.THUMBNAIL for r in records], dtype=np.bool_
    )
    return tier_results(
        fm,
        thumb_rows,
        gallery,
        threshold=threshold,
        review_threshold=review_threshold,
        min_face_px=min_face_px,
        det_thresh=det_thresh,
    )


def pending_escalations(
    index: IndexProtocol,
    items: Sequence[DriveItem],
    variants: Mapping[str, ImageRecord],
    tiers: Mapping[str, AnalysisTier],
    gallery: Gallery,
    dsettings: DriveSettings,
    *,
    threshold: float,
    review_threshold: float,
    min_face_px: float,
    det_thresh: float,
    max_side: int,
) -> dict[str, Escalation]:
    """Escalation rules on the cached Tier 1 rows of ``items`` (empty in ``thumbnail-only``)."""
    if dsettings.drive_tier is DriveTier.THUMBNAIL_ONLY:
        return {}
    thumb_items = [it for it in items if tiers.get(it.source_id) is AnalysisTier.THUMBNAIL]
    if not thumb_items:
        return {}
    records = [variants[it.source_id] for it in thumb_items]
    fm = index.load_face_matrix(records)
    load_rolls = getattr(index, "load_face_rolls", None)
    rolls = load_rolls(records) if load_rolls is not None else None
    if rolls is not None and len(rolls) != fm.embeddings.shape[0]:
        # Another process changed these rows between the two reads: skip the roll rule this
        # time rather than fail (the next run re-evaluates).
        logger.warning("face rows changed while reading; the rotated-face rule is skipped")
        rolls = None
    return escalations(
        thumb_items,
        fm,
        gallery,
        dsettings,
        threshold=threshold,
        review_threshold=review_threshold,
        min_face_px=min_face_px,
        det_thresh=det_thresh,
        max_side=max_side,
        rolls=rolls,
    )


def deferred_result(rec: ImageRecord) -> ImageResult:
    """How a deferred row reaches reports and export (review CR-1): not indexed, so export
    skips it and cleanup carries its previous export over."""
    return ImageResult(rec.rel_path, rec.path, MatchStatus.ERROR, None, 0, None, NOT_INDEXED_ERROR)


# --------------------------------------------------------------------------------------------
# The tiered pass
# --------------------------------------------------------------------------------------------


def _merge(a: PipelineStats | None, b: PipelineStats) -> PipelineStats:
    if a is None:
        return b
    stage = dict(a.stage_s)
    for k, v in b.stage_s.items():
        stage[k] = stage.get(k, 0.0) + v
    return PipelineStats(
        n_total=a.n_total + b.n_total,
        n_cached=a.n_cached + b.n_cached,
        n_processed=a.n_processed + b.n_processed,
        n_errors=a.n_errors + b.n_errors,
        n_faces=a.n_faces + b.n_faces,
        elapsed_s=a.elapsed_s + b.elapsed_s,
        stage_s=stage,
        interrupted=a.interrupted or b.interrupted,
        n_fetch_failed=a.n_fetch_failed + b.n_fetch_failed,
    )


def _breaker_reason(breaker: object) -> str | None:
    err = getattr(breaker, "error", None)
    return None if err is None else str(getattr(err, "reason", "blocked"))


def _is_open(breaker: object) -> bool:
    return bool(getattr(breaker, "is_open", False))


@dataclass(slots=True)
class _Ctx:
    items: dict[str, DriveItem]
    owners: Mapping[str, DriveFetchSource]
    index: IndexProtocol
    engine: EngineProtocol
    gallery: Gallery | None
    dsettings: DriveSettings
    client: ClientView
    spool: SpoolView | None
    stop: threading.Event
    progress: ProgressFactory
    max_side: int
    workers: int
    decode_limit: int
    batch_size: int
    threshold: float
    review_threshold: float
    min_face_px: float
    det_thresh: float
    listing_order: list[str]
    previously_deferred: set[str]


def _fetch_for(owners: Mapping[str, DriveFetchSource], thumb: bool) -> FetchFn:
    def fetch(record: ImageRecord) -> FetchedBlob:
        src = owners.get(str(record.path))
        if src is None:
            raise FetchError(DriveErrorReason.BAD_REQUEST, "not part of this Google Drive listing")
        return (src.fetch_thumbnail if thumb else src.fetch)(record)

    return fetch


def _take_failures(ctx: _Ctx, sids: Sequence[str]) -> dict[str, FetchError]:
    by_owner: dict[int, tuple[DriveFetchSource, list[str]]] = {}
    for sid in sids:
        src = ctx.owners.get(sid)
        if src is not None:
            by_owner.setdefault(id(src), (src, []))[1].append(sid)
    out: dict[str, FetchError] = {}
    for src, owned in by_owner.values():
        out.update(src.take_failures(owned))
    return out


def _index(
    ctx: _Ctx, records: Sequence[ImageRecord], engine: EngineProtocol, *, thumb: bool, label: str
) -> PipelineStats:
    with ctx.progress(len(records), label) as advance:
        return index_records(
            records,
            engine,
            ctx.index,
            max_side=ctx.max_side,
            workers=ctx.workers,
            batch_size=ctx.batch_size,
            progress=advance,
            stop_event=ctx.stop,
            fetch=_fetch_for(ctx.owners, thumb),
            decode_limit=ctx.decode_limit,
        )


def _thumb_engine(ctx: _Ctx) -> EngineProtocol:
    shadow = ctx.dsettings.shadow_det_thresh
    if shadow <= 0 or shadow >= ctx.det_thresh:
        return ctx.engine
    from photos_search.engine import ShadowEngine

    return ShadowEngine(ctx.engine, shadow)


def _media_blocked(ctx: _Ctx) -> str | None:
    """The reason MEDIA requests are refused now (global or MEDIA breaker, no wait), else None."""
    glob = getattr(ctx.client.breaker, "global_error", None)
    if glob is not None:
        return str(glob.reason)
    media = ctx.client.breaker_for(HostClass.MEDIA)
    if _is_open(media) and ctx.dsettings.wait_on_block_min <= 0:
        return _breaker_reason(media)
    return None


def _disk_ok(ctx: _Ctx, n_bytes: int) -> bool:
    if ctx.spool is None:
        return True
    try:
        free = shutil.disk_usage(str(ctx.spool.path)).free
    except OSError:
        return True
    return free >= n_bytes + DISK_MARGIN_BYTES


def _classify_failure(
    sid: str, fail: FetchError, out: TierOutcome, *, deferred_extra: frozenset[str] = frozenset()
) -> None:
    if fail.reason in DEFERRED_REASONS or fail.reason in deferred_extra or fail.suppressed:
        out.deferred[sid] = fail.reason
    else:
        out.failures[sid] = fail


def run_tiers(
    items: Sequence[DriveItem],
    owners: Mapping[str, DriveFetchSource],
    *,
    index: IndexProtocol,
    engine: EngineProtocol,
    gallery: Gallery | None,
    dsettings: DriveSettings,
    client: ClientView,
    spool: SpoolView | None,
    stop: threading.Event,
    progress: ProgressFactory,
    max_side: int,
    workers: int,
    decode_limit: int,
    batch_size: int,
    threshold: float,
    review_threshold: float,
    min_face_px: float,
    det_thresh: float,
    previously_deferred: set[str] | None = None,
) -> TierOutcome:
    """The tiered pass over the unique Drive items of a command (one row per file)."""
    ctx = _Ctx(
        items={it.source_id: it for it in items},
        owners=owners,
        index=index,
        engine=engine,
        gallery=gallery,
        dsettings=dsettings,
        client=client,
        spool=spool,
        stop=stop,
        progress=progress,
        max_side=max_side,
        workers=workers,
        decode_limit=decode_limit,
        batch_size=batch_size,
        threshold=threshold,
        review_threshold=review_threshold,
        min_face_px=min_face_px,
        det_thresh=det_thresh,
        listing_order=[it.source_id for it in items],
        previously_deferred=set(previously_deferred or ()),
    )
    out = TierOutcome()
    mode = dsettings.drive_tier
    variants, tiers = resolve_variants(index, items)
    out.fresh_before = set(variants)
    if mode is DriveTier.FULL:
        todo = [it for it in items if tiers.get(it.source_id) is not AnalysisTier.FULL]
    else:
        todo = [it for it in items if it.source_id not in variants]
    todo.sort(key=lambda it: it.source_id not in ctx.previously_deferred)  # stable

    from photos_search.sources.drive_client import thumbnail_url

    def thumb_ok(it: DriveItem) -> bool:
        link = it.thumbnail_link
        if link is None:
            return False
        try:
            thumbnail_url(link.get_url(), dsettings.thumb_size)
        except ValueError:
            return False
        return True

    routes = plan(todo, dsettings, thumb_ok=thumb_ok)
    for sid, reason in routes.no_thumbnail.items():
        out.failures[sid] = FetchError(
            DriveErrorReason.NO_THUMBNAIL,
            f"no usable Google Drive thumbnail ({reason}); --drive-tier thumbnail-only does not "
            "download originals for analysis",
        )

    # -- Tier 1 ---------------------------------------------------------------------------------
    thumb_failed: dict[str, FetchError] = {}
    if routes.tier1 and not stop.is_set():
        records = [it.thumb_record() for it in routes.tier1]
        out.n_tier1 = len(records)
        stats = _index(ctx, records, _thumb_engine(ctx), thumb=True, label="Drive thumbnails")
        out.stats = _merge(out.stats, stats)
        thumb_failed = _take_failures(ctx, [it.source_id for it in routes.tier1])
        if stats.interrupted:
            out.interrupted = True
    variants, tiers = resolve_variants(index, items)

    # -- escalation -------------------------------------------------------------------------------
    queue: dict[str, Escalation] = dict(routes.tier2)
    thumb_blocked = _is_open(client.breaker_for(HostClass.THUMB))
    thumb_block_reason = _breaker_reason(client.breaker_for(HostClass.THUMB)) or "thumbnail"
    for sid, fail in thumb_failed.items():
        if sid in variants:
            continue  # a row exists after all (should not happen); trust the cache
        if thumb_blocked or out.interrupted:
            # A THUMB block never moves load onto MEDIA (ADR-042): defer instead.
            out.deferred[sid] = thumb_block_reason if thumb_blocked else "cancelled"
        elif fail.reason in THUMB_FAILURE_REASONS and mode is DriveTier.AUTO:
            queue[sid] = Escalation(str(fail.reason), PRIORITY_FALLBACK)
        elif fail.reason in THUMB_FAILURE_REASONS:
            out.failures[sid] = fail  # thumbnail-only: final
        else:
            _classify_failure(sid, fail, out)
    if mode is DriveTier.AUTO and not out.interrupted:
        rules = pending_escalations(
            index,
            list(items),
            variants,
            tiers,
            gallery if gallery is not None else empty_gallery(),
            dsettings,
            threshold=threshold,
            review_threshold=review_threshold,
            min_face_px=min_face_px,
            det_thresh=det_thresh,
            max_side=max_side,
        )
        for sid, esc in rules.items():
            queue.setdefault(sid, esc)
    if mode is DriveTier.FULL:
        for it in todo:
            queue.setdefault(it.source_id, Escalation("full", PRIORITY_FALLBACK))
    out.escalated = dict(queue)

    # -- Tier 2 -----------------------------------------------------------------------------------
    ordered = order_tier2(
        queue, listing_order=ctx.listing_order, previously_deferred=ctx.previously_deferred
    )
    sizes = {sid: ctx.items[sid].size for sid in ordered}
    remaining = list(ordered)
    budget = spool.budget_bytes if spool is not None else max(1, sum(sizes.values()))
    while remaining and not out.interrupted:
        if stop.is_set():
            out.interrupted = True
            break
        blocked = _media_blocked(ctx)
        if blocked is not None:
            for sid in remaining:
                out.deferred[sid] = blocked
            remaining = []
            break
        kept = spool.kept_bytes if spool is not None else 0
        chunk = chunks(remaining, sizes, budget, kept=kept)[0]
        need = sum(sizes[s] for s in chunk)
        if not _disk_ok(ctx, need):
            logger.warning("not enough free disk space for the download spool; deferring")
            for sid in remaining:
                out.deferred[sid] = "disk_full"
            remaining = []
            break
        remaining = remaining[len(chunk) :]
        records = [ctx.items[sid].to_record() for sid in chunk]
        out.n_tier2 += len(records)
        stats = _index(ctx, records, engine, thumb=False, label="Drive originals")
        out.stats = _merge(out.stats, stats)
        failed = _take_failures(ctx, chunk)
        for sid, fail in failed.items():
            _classify_failure(sid, fail, out)
        _settle_chunk(ctx, chunk, failed)
        if stats.interrupted:
            out.interrupted = True
    if out.interrupted:
        for sid in remaining:
            out.deferred.setdefault(sid, "cancelled")

    # -- final state ------------------------------------------------------------------------------
    variants, tiers = resolve_variants(index, items)
    out.variants, out.tiers = variants, tiers
    for sid in queue:
        if tiers.get(sid) is AnalysisTier.FULL:
            out.deferred.pop(sid, None)
            continue
        if sid in out.failures:
            continue
        if sid not in out.deferred:
            out.deferred[sid] = DEFERRED_FULL_CHECK if sid in variants else "not_analysed"
    for it in todo:
        sid = it.source_id
        if sid not in variants and sid not in out.failures and sid not in out.deferred:
            out.deferred[sid] = "cancelled" if out.interrupted else "not_analysed"
    for sid in list(out.deferred):
        if tiers.get(sid) is AnalysisTier.FULL:
            del out.deferred[sid]
    return out


def _settle_chunk(ctx: _Ctx, chunk: Sequence[str], failed: Mapping[str, FetchError]) -> None:
    """After a Tier 2 chunk: keep match/review originals in the spool, delete the others."""
    spool = ctx.spool
    if spool is None:
        return
    for sid in chunk:
        if sid in failed:
            spool.discard(ctx.items[sid].file_id)
    done = [sid for sid in chunk if sid not in failed]
    if not done:
        return
    if ctx.gallery is None:
        for sid in done:
            spool.discard(ctx.items[sid].file_id)
        return
    records = [ctx.items[sid].to_record() for sid in done]
    results = drive_results(
        ctx.index,
        records,
        {},
        ctx.gallery,
        threshold=ctx.threshold,
        review_threshold=ctx.review_threshold,
        min_face_px=ctx.min_face_px,
        det_thresh=ctx.det_thresh,
    )
    for sid, res in zip(done, results, strict=True):
        item = ctx.items[sid]
        if res.status in (MatchStatus.MATCH, MatchStatus.REVIEW):
            if spool.kept_bytes + item.size <= spool.budget_bytes or spool.kept_bytes == 0:
                spool.keep(item.file_id)
                continue
            logger.info("download spool full; one matched original is downloaded again for export")
        spool.discard(item.file_id)
