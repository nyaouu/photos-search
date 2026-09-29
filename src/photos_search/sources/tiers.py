"""Tiered Drive analysis: planning and escalation rules (docs/tiered/DESIGN.md §5, ADR-047).

Pure functions (no I/O, no network), so every rule is unit-tested in isolation:

- ``plan``: route each todo item to Tier 1 (thumbnail) or straight to Tier 2 (full download).
- ``decision_matrix``: the Tier 1 ``FaceMatrix`` without the shadow faces (detector score below
  ``det_thresh``), so a Tier 1 decision equals what the normal detector would give.
- ``escalations``: which Tier 1 rows must be confirmed from the original, with a reason and a
  priority (match first, then "could hide a match", then fallbacks).
- ``order_tier2`` / ``chunks``: the prioritized Tier 2 queue, cut into spool-sized chunks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Final

import numpy as np

from photos_search.matcher import SCORE_DECIMALS, face_scores, match_images
from photos_search.sources.base import DriveItem, DriveSettings, DriveTier
from photos_search.types import FaceMatrix, Gallery, ImageResult, MatchStatus

__all__ = [
    "PRIORITY_FALLBACK",
    "PRIORITY_MATCH",
    "PRIORITY_RISK",
    "Escalation",
    "Plan",
    "band_for",
    "chunks",
    "decision_matrix",
    "escalations",
    "order_tier2",
    "plan",
    "thumb_scale",
    "tier_results",
]

PRIORITY_MATCH: Final = 0
PRIORITY_RISK: Final = 1
PRIORITY_FALLBACK: Final = 2
FULL_BAND_PX: Final = 112.0
"""Faces at least this large at thumbnail scale use ``escalate_band``; smaller ones widen
linearly to ``escalate_band_tiny`` (the aligned crop is 112 px)."""


@dataclass(frozen=True, slots=True)
class Escalation:
    reason: str
    priority: int


@dataclass(slots=True)
class Plan:
    """Routes for the todo items of one run (``source_id`` keys, listing order kept)."""

    tier1: list[DriveItem] = field(default_factory=list)
    tier2: dict[str, Escalation] = field(default_factory=dict)
    """Straight to Tier 2 (``no_thumbnail``, ``unknown_size``, ``small_original``,
    ``recently_modified``, or ``full`` mode)."""
    no_thumbnail: dict[str, str] = field(default_factory=dict)
    """``thumbnail-only`` mode: items that would need Tier 2, with the reason (never fetched)."""


def _modified_recently(item: DriveItem, window_s: float, now: datetime) -> bool:
    if window_s <= 0 or not item.modified_time:
        return False
    try:
        when = datetime.fromisoformat(item.modified_time.replace("Z", "+00:00"))
    except ValueError:
        return False
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return 0 <= (now - when).total_seconds() < window_s


def plan(
    items: Iterable[DriveItem],
    settings: DriveSettings,
    *,
    thumb_ok: Callable[[DriveItem], bool],
    now: datetime | None = None,
) -> Plan:
    """DESIGN §5.1 routing for items that have no fresh row of the required tier."""
    out = Plan()
    now = now if now is not None else datetime.now(UTC)
    mode = settings.drive_tier
    for it in items:
        sid = it.source_id
        reason: str | None
        if mode is DriveTier.FULL:
            reason = "full"
        elif it.thumbnail_link is None or not thumb_ok(it):
            reason = "no_thumbnail"
        elif not it.dims_known:
            reason = "unknown_size"
        elif it.orig_long <= settings.thumb_size:
            reason = "small_original"
        elif _modified_recently(it, settings.recent_modified_s, now):
            reason = "recently_modified"
        else:
            reason = None
        if reason is None:
            out.tier1.append(it)
        elif mode is DriveTier.THUMBNAIL_ONLY:
            out.no_thumbnail[sid] = reason
        else:
            out.tier2[sid] = Escalation(reason, PRIORITY_FALLBACK)
    return out


# --------------------------------------------------------------------------------------------
# Face matrices
# --------------------------------------------------------------------------------------------


def _subset_faces(fm: FaceMatrix, keep: np.ndarray) -> FaceMatrix:
    """``fm`` with only the faces where ``keep`` is True; ``n_faces`` recounted per image."""
    keep = np.asarray(keep, dtype=np.bool_)
    if keep.all():
        return fm
    n_img = len(fm.records)
    face_image = fm.face_image[keep]
    n_faces = fm.n_faces.copy()
    counts = np.bincount(fm.face_image.astype(np.int64), minlength=n_img) if len(keep) else None
    kept = np.bincount(face_image.astype(np.int64), minlength=n_img) if len(face_image) else None
    if counts is not None:
        removed = counts - (kept if kept is not None else 0)
        n_faces = (n_faces - removed.astype(np.int32)).astype(np.int32)
    return FaceMatrix(
        records=fm.records,
        indexed=fm.indexed,
        n_faces=n_faces,
        errors=fm.errors,
        embeddings=np.ascontiguousarray(fm.embeddings[keep]),
        face_image=np.ascontiguousarray(face_image),
        bboxes=np.ascontiguousarray(fm.bboxes[keep]),
        min_side=np.ascontiguousarray(fm.min_side[keep]),
        det_scores=np.ascontiguousarray(fm.det_scores[keep]),
    )


def decision_matrix(fm: FaceMatrix, thumb_rows: np.ndarray, det_thresh: float) -> FaceMatrix:
    """Drop shadow faces (``det_score < det_thresh``) of the Tier 1 rows (``thumb_rows[i]``)."""
    if fm.embeddings.shape[0] == 0:
        return fm
    rows = np.asarray(thumb_rows, dtype=np.bool_)
    shadow = rows[fm.face_image] & (fm.det_scores < np.float32(det_thresh))
    return _subset_faces(fm, ~shadow)


def tier_results(
    fm: FaceMatrix,
    thumb_rows: np.ndarray,
    gallery: Gallery,
    *,
    threshold: float,
    review_threshold: float,
    min_face_px: float,
    det_thresh: float,
) -> list[ImageResult]:
    """``match_images`` on the decision matrix (full rows unchanged, Tier 1 rows without their
    shadow faces). One result per record, in order."""
    return match_images(
        decision_matrix(fm, thumb_rows, det_thresh),
        gallery,
        threshold=threshold,
        review_threshold=review_threshold,
        min_face_px=min_face_px,
    )


# --------------------------------------------------------------------------------------------
# Escalation rules
# --------------------------------------------------------------------------------------------


def band_for(px: float, settings: DriveSettings) -> float:
    """``escalate_band`` for faces of at least 112 px at thumbnail scale, widening linearly to
    ``escalate_band_tiny`` at 0 px (quality review finding 2)."""
    lo, hi = settings.escalate_band, settings.escalate_band_tiny
    if px >= FULL_BAND_PX:
        return lo
    frac = max(0.0, min(1.0, (FULL_BAND_PX - max(px, 0.0)) / FULL_BAND_PX))
    return lo + (hi - lo) * frac


def thumb_scale(item: DriveItem, settings: DriveSettings, max_side: int) -> float:
    """Thumbnail px per original px (``min(thumb_size, max_side) / orig_long``, at most 1)."""
    long_side = item.orig_long
    if long_side <= 0:
        return 1.0
    return min(1.0, min(settings.thumb_size, max_side) / long_side)


def _round(x: float) -> float:
    return round(float(x), SCORE_DECIMALS) if math.isfinite(x) else -math.inf


def escalations(
    items: Sequence[DriveItem],
    fm: FaceMatrix,
    gallery: Gallery,
    settings: DriveSettings,
    *,
    threshold: float,
    review_threshold: float,
    min_face_px: float,
    det_thresh: float,
    max_side: int,
    rolls: np.ndarray | None = None,
) -> dict[str, Escalation]:
    """DESIGN §5.3 rules for Tier 1 rows. ``items[i]`` belongs to ``fm.records[i]`` (all Tier 1
    rows). Rows that are not indexed are skipped (the caller handles them). First rule wins.
    ``rolls`` (per face, degrees, ``FaceIndex.load_face_rolls``) enables ``rotated_face``."""
    if len(items) != len(fm.records):
        raise ValueError("items and face matrix rows differ")
    if rolls is not None and len(rolls) != fm.embeddings.shape[0]:
        raise ValueError("rolls and faces differ")
    max_roll = settings.escalate_face_roll_deg
    all_rows = np.ones(len(fm.records), dtype=np.bool_)
    decisions = tier_results(
        fm,
        all_rows,
        gallery,
        threshold=threshold,
        review_threshold=review_threshold,
        min_face_px=min_face_px,
        det_thresh=det_thresh,
    )
    scores = face_scores(fm, gallery)  # unmasked, all faces (decision and shadow)
    per_image: list[list[int]] = [[] for _ in fm.records]
    for f, img in enumerate(fm.face_image.tolist()):
        per_image[int(img)].append(f)
    near = settings.escalate_near_min_face
    out: dict[str, Escalation] = {}
    for i, (item, res) in enumerate(zip(items, decisions, strict=True)):
        if not bool(fm.indexed[i]):
            continue
        sid = item.source_id
        if res.status is MatchStatus.ERROR:
            out[sid] = Escalation("thumb_error", PRIORITY_FALLBACK)
            continue
        if res.status is MatchStatus.MATCH:
            out[sid] = Escalation("match", PRIORITY_MATCH)
            continue
        scale = thumb_scale(item, settings, max_side)
        decision_faces: list[tuple[float, float, float]] = []  # (score, orig px, thumb px)
        shadow_faces: list[tuple[float, float, float]] = []
        for f in per_image[i]:
            s = _round(float(scores[f])) if len(scores) else -math.inf
            side = float(fm.min_side[f])
            entry = (s, side, side * scale)
            if float(fm.det_scores[f]) >= det_thresh:
                decision_faces.append(entry)
            else:
                shadow_faces.append(entry)
        reason: str | None = None
        # 2. band: an eligible decision face reaches [review - band(px), ...]
        for s, side, px in decision_faces:
            if side >= min_face_px and s >= _round(review_threshold - band_for(px, settings)):
                reason = "band"
                break
        # 3. shadow face that reaches the band (size-tolerant eligibility)
        if reason is None and settings.shadow_det_thresh > 0:
            floor_px = min_face_px * (1.0 - near)
            for s, side, px in shadow_faces:
                if side >= floor_px and s >= _round(review_threshold - band_for(px, settings)):
                    reason = "shadow_face"
                    break
        # 4. a face near min_face_px whose unmasked score reaches the band
        if reason is None and near > 0 and min_face_px > 0:
            for s, side, px in (*decision_faces, *shadow_faces):
                if abs(side - min_face_px) <= near * min_face_px and s >= _round(
                    review_threshold - band_for(px, settings)
                ):
                    reason = "near_min_face"
                    break
        if reason is not None:
            out[sid] = Escalation(reason, PRIORITY_RISK)
            continue
        # 6b. a sideways or upside-down face: the thumbnail is probably not upright (its
        # landmarks, and so its embedding, cannot be trusted), whatever the metadata says.
        if (
            rolls is not None
            and max_roll > 0
            and any(
                abs(float(rolls[f])) > max_roll
                for f in per_image[i]
                if float(fm.det_scores[f]) >= det_thresh
            )
        ):
            out[sid] = Escalation("rotated_face", PRIORITY_RISK)
            continue
        # 8. no face (decision faces) and no shadow face
        if res.status is MatchStatus.NO_FACE and settings.escalate_no_face and not shadow_faces:
            out[sid] = Escalation("no_face", PRIORITY_FALLBACK)
            continue
        # 9. small face with its own score above the floor, and no confident match
        small_px = settings.escalate_small_face_px
        if small_px > 0:
            confident = any(
                s >= _round(threshold + band_for(px, settings)) for s, _side, px in decision_faces
            )
            if not confident and any(
                px < small_px and s >= _round(settings.small_face_score_floor)
                for s, _side, px in (*decision_faces, *shadow_faces)
            ):
                out[sid] = Escalation("small_face", PRIORITY_FALLBACK)
    return out


# --------------------------------------------------------------------------------------------
# Tier 2 queue
# --------------------------------------------------------------------------------------------


def order_tier2(
    queue: Mapping[str, Escalation],
    *,
    listing_order: Sequence[str],
    previously_deferred: Iterable[str] = (),
) -> list[str]:
    """Priority first (match > risk > fallback), then files deferred by the previous run, then
    listing order (ADR-046)."""
    pos = {sid: i for i, sid in enumerate(listing_order)}
    deferred = set(previously_deferred)
    return sorted(
        queue,
        key=lambda sid: (queue[sid].priority, sid not in deferred, pos.get(sid, len(pos)), sid),
    )


def chunks(
    ordered: Sequence[str], sizes: Mapping[str, int], budget: int, *, kept: int = 0
) -> list[list[str]]:
    """Cut ``ordered`` into consecutive chunks whose expected bytes fit ``budget - kept`` (the
    spool budget minus files kept for export). A file larger than the room is a chunk alone."""
    out: list[list[str]] = []
    cur: list[str] = []
    room = max(1, budget - max(0, kept))
    used = 0
    for sid in ordered:
        n = max(0, int(sizes.get(sid, 0)))
        if cur and used + n > room:
            out.append(cur)
            cur, used = [], 0
        cur.append(sid)
        used += n
    if cur:
        out.append(cur)
    return out
