"""Pure planning and escalation rules (docs/tiered/DESIGN.md §5.1, §5.3, §5.4; ADR-047), each
rule with a positive and a negative case, plus the orientation guard of ``DriveSource``."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from conftest import near, unit_vector

from photos_search.sources.base import CapabilityUrl, DriveItem, DriveSettings
from photos_search.sources.drive import orientation_mismatch
from photos_search.sources.tiers import (
    PRIORITY_FALLBACK,
    PRIORITY_MATCH,
    PRIORITY_RISK,
    Escalation,
    band_for,
    chunks,
    decision_matrix,
    escalations,
    order_tier2,
    plan,
    thumb_scale,
    tier_results,
)
from photos_search.types import EMBEDDING_DIM, FaceMatrix, Gallery, ImageRecord, MatchStatus

OWNER = unit_vector(1)
LINK = CapabilityUrl("https://lh3.googleusercontent.com/drive-storage/tok=s220")
NOW = datetime(2026, 9, 28, 12, 0, tzinfo=UTC)
TH, RV, MIN_PX, DET = 0.45, 0.35, 40.0, 0.5
# 4000 px originals, thumb_size 1600: 0.4 thumbnail px per original px.
# The rule values these tests were written for (pinned; the defaults are tuned by ADR-047).
SETTINGS = DriveSettings(
    thumb_size=1600,
    escalate_band=0.05,
    escalate_no_face=True,
    escalate_small_face_px=0,
    small_face_score_floor=0.20,
    shadow_det_thresh=0.3,
)


def item(
    tag: str,
    *,
    width: int | None = 4000,
    height: int | None = 3000,
    rotation: int | None = 0,
    link: CapabilityUrl | None = LINK,
    modified: str = "2025-07-14T09:21:33.000Z",
) -> DriveItem:
    fid = ("1" + tag + "_" * 27)[:28]
    return DriveItem(
        file_id=fid,
        root_id="1Root_______________________",
        name=f"{tag}.jpg",
        drive_path=f"{tag}.jpg",
        rel_path=f"drive/r/{tag}.jpg",
        mime_type="image/jpeg",
        size=1000,
        md5="0" * 32,
        modified_time=modified,
        resource_key=None,
        web_link="",
        width=width,
        height=height,
        rotation=rotation,
        thumbnail_link=link,
    )


def gallery() -> Gallery:
    return Gallery(
        refs=(),
        embeddings=OWNER[None, :].copy(),
        ref_index=np.zeros(1, dtype=np.int32),
        pairwise=np.zeros((0, 0), dtype=np.float32),
        mean_sim=(),
        flip_augment=False,
    )


@dataclasses.dataclass
class F:
    """One face: cosine to the owner, min side in ORIGINAL pixels, detector score."""

    score: float
    side: float = 400.0
    det: float = 0.9


def matrix(
    rows: Sequence[Sequence[F]],
    *,
    errors: Sequence[str | None] | None = None,
    indexed: Sequence[bool] | None = None,
) -> FaceMatrix:
    records = tuple(
        ImageRecord(Path(f"drive:img{i}"), f"drive/r/{i}.jpg", 1, 0, "k") for i in range(len(rows))
    )
    embs: list[np.ndarray] = []
    face_image: list[int] = []
    sides: list[float] = []
    dets: list[float] = []
    for i, faces in enumerate(rows):
        for j, f in enumerate(faces):
            embs.append(near(OWNER, f.score, 1000 + 10 * i + j))
            face_image.append(i)
            sides.append(f.side)
            dets.append(f.det)
    n = len(embs)
    return FaceMatrix(
        records=records,
        indexed=np.array(indexed if indexed is not None else [True] * len(rows), dtype=np.bool_),
        n_faces=np.array([len(r) for r in rows], dtype=np.int32),
        errors=tuple(errors) if errors is not None else (None,) * len(rows),
        embeddings=np.array(embs, dtype=np.float32).reshape(n, EMBEDDING_DIM),
        face_image=np.array(face_image, dtype=np.int32),
        bboxes=np.array([[0, 0, s, s] for s in sides], dtype=np.float32).reshape(n, 4),
        min_side=np.array(sides, dtype=np.float32),
        det_scores=np.array(dets, dtype=np.float32),
    )


def esc(
    rows: Sequence[Sequence[F]],
    settings: DriveSettings = SETTINGS,
    items: Sequence[DriveItem] | None = None,
    **kw: object,
) -> list[Escalation | None]:
    its = list(items) if items is not None else [item(f"i{i}") for i in range(len(rows))]
    fm = matrix(rows, **kw)  # type: ignore[arg-type]
    out = escalations(
        its,
        fm,
        gallery(),
        settings,
        threshold=TH,
        review_threshold=RV,
        min_face_px=MIN_PX,
        det_thresh=DET,
        max_side=1920,
    )
    return [out.get(it.source_id) for it in its]


def reasons(rows: Sequence[Sequence[F]], settings: DriveSettings = SETTINGS) -> list[str | None]:
    return [None if e is None else e.reason for e in esc(rows, settings)]


# --------------------------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------------------------


def test_plan_routes_every_case() -> None:
    items = [
        item("tier1"),
        item("nolink", link=None),
        item("badlink"),
        item("nosize", width=None),
        item("zerosize", width=0),
        item("small", width=1600, height=1200),  # long side == thumb_size: not smaller
        item("small2", width=1601, height=900),
        item("recent", modified=(NOW - timedelta(seconds=30)).isoformat().replace("+00:00", "Z")),
        item("future", modified=(NOW + timedelta(hours=1)).isoformat()),
        item("naive", modified="2026-09-28T11:59:00"),
        item("garbage", modified="yesterday"),
        item("empty", modified=""),
    ]
    bad = items[2].source_id
    p = plan(items, SETTINGS, thumb_ok=lambda it: it.source_id != bad, now=NOW)
    assert [it.name for it in p.tier1] == [
        "tier1.jpg",
        "small2.jpg",
        "future.jpg",
        "garbage.jpg",
        "empty.jpg",
    ]
    assert {k[6:11]: (v.reason, v.priority) for k, v in p.tier2.items()} == {
        "1noli": ("no_thumbnail", PRIORITY_FALLBACK),
        "1badl": ("no_thumbnail", PRIORITY_FALLBACK),
        "1nosi": ("unknown_size", PRIORITY_FALLBACK),
        "1zero": ("unknown_size", PRIORITY_FALLBACK),
        "1smal": ("small_original", PRIORITY_FALLBACK),
        "1rece": ("recently_modified", PRIORITY_FALLBACK),
        "1naiv": ("recently_modified", PRIORITY_FALLBACK),
    }
    assert p.no_thumbnail == {}


def test_plan_recent_rule_off_and_full_and_thumbnail_only() -> None:
    recent = item("recent", modified=(NOW - timedelta(seconds=5)).isoformat())
    off = dataclasses.replace(SETTINGS, recent_modified_s=0.0)
    assert [it.name for it in plan([recent], off, thumb_ok=lambda it: True, now=NOW).tier1] == [
        "recent.jpg"
    ]
    full = dataclasses.replace(SETTINGS, tier="full")
    p = plan([item("a"), item("b", link=None)], full, thumb_ok=lambda it: True, now=NOW)
    assert p.tier1 == [] and [e.reason for e in p.tier2.values()] == ["full", "full"]
    only = dataclasses.replace(SETTINGS, tier="thumbnail-only")
    p = plan(
        [item("a"), item("b", link=None), item("c", width=800, height=600)],
        only,
        thumb_ok=lambda it: True,
        now=NOW,
    )
    assert [it.name for it in p.tier1] == ["a.jpg"]
    assert p.tier2 == {}
    assert sorted(p.no_thumbnail.values()) == ["no_thumbnail", "small_original"]


def test_plan_default_now_is_used() -> None:
    p = plan([item("a")], SETTINGS, thumb_ok=lambda it: True)
    assert len(p.tier1) == 1


# --------------------------------------------------------------------------------------------
# band, scale
# --------------------------------------------------------------------------------------------


def test_band_widens_linearly_for_small_faces() -> None:
    s = DriveSettings(escalate_band=0.05, escalate_band_tiny=0.10)
    assert band_for(112, s) == 0.05
    assert band_for(500, s) == 0.05
    assert band_for(0, s) == pytest.approx(0.10)
    assert band_for(-3, s) == pytest.approx(0.10)
    assert band_for(56, s) == pytest.approx(0.075)


def test_thumb_scale() -> None:
    assert thumb_scale(item("a"), SETTINGS, 1920) == pytest.approx(0.4)
    assert thumb_scale(item("a"), SETTINGS, 1000) == pytest.approx(0.25)  # max_side caps it
    assert thumb_scale(item("a", width=None), SETTINGS, 1920) == 1.0
    assert thumb_scale(item("a", width=800, height=600), SETTINGS, 1920) == 1.0


# --------------------------------------------------------------------------------------------
# escalation rules (defaults: band 0.05 at >= 112 thumbnail px, window starts at 0.30)
# --------------------------------------------------------------------------------------------


def test_rule1_match_is_always_confirmed_first() -> None:
    (e,) = esc([[F(0.60), F(0.31, det=0.35)]])
    assert e == Escalation("match", PRIORITY_MATCH)


def test_rule2_band_edges_are_inclusive_on_rounded_scores() -> None:
    assert reasons([[F(0.30)], [F(0.2999)], [F(0.40)], [F(0.10)]]) == [
        "band",
        None,
        "band",  # a review is always checked on the original
        None,
    ]
    assert esc([[F(0.3)]])[0] == Escalation("band", PRIORITY_RISK)


def test_rule2_band_is_per_face_size() -> None:
    # 140 px original = 56 px at thumbnail scale: band 0.075, window starts at 0.275.
    assert reasons([[F(0.28, side=140)], [F(0.28, side=400)]]) == ["band", None]


def test_rule2_band_needs_an_eligible_face() -> None:
    # A 30 px face is below min_face_px (and not within 20 % of it): masked, never a band.
    assert reasons([[F(0.40, side=30)]]) == [None]


def test_rule3_shadow_face_reaching_the_band() -> None:
    rows = [[F(0.33, det=0.40)], [F(0.20, det=0.40)], [F(0.33, side=30, det=0.40)]]
    assert reasons(rows) == ["shadow_face", None, None]
    # A shadow-only image is not "no face" for rule 8 either (the detector saw something).
    no_shadow = dataclasses.replace(SETTINGS, shadow_det_thresh=0.0, escalate_near_min_face=0.0)
    assert reasons(rows[:1], no_shadow) == [None]
    # Size tolerance: a shadow face down to min_face_px * (1 - near) counts.
    assert reasons([[F(0.33, side=33, det=0.40)]]) == ["shadow_face"]


def test_rule4_near_min_face_uses_the_unmasked_score() -> None:
    # 33 px (masked by min_face_px 40, but within 20 %) reaching the band.
    assert reasons([[F(0.40, side=33)], [F(0.40, side=48)], [F(0.40, side=31)]]) == [
        "near_min_face",
        "band",  # 48 >= 40: eligible, rule 2 fires first
        None,  # 31 px is outside +-20 %
    ]
    off = dataclasses.replace(SETTINGS, escalate_near_min_face=0.0)
    assert reasons([[F(0.40, side=33)]], off) == [None]
    assert reasons([[F(0.20, side=33)]]) == [None]  # below the band


def test_rule5_thumbnail_decode_error() -> None:
    assert esc([[], []], errors=["decode failed", None]) == [
        Escalation("thumb_error", PRIORITY_FALLBACK),
        Escalation("no_face", PRIORITY_FALLBACK),
    ]


def test_not_indexed_rows_are_left_to_the_caller() -> None:
    assert esc([[], [F(0.9)]], indexed=[False, True]) == [
        None,
        Escalation("match", PRIORITY_MATCH),
    ]


def test_rule8_no_face() -> None:
    assert reasons([[]]) == ["no_face"]
    assert reasons([[]], dataclasses.replace(SETTINGS, escalate_no_face=False)) == [None]
    # A shadow face below the band: not "no face" (and not escalated).
    assert reasons([[F(0.05, det=0.4)]]) == [None]


def test_rule9_small_face() -> None:
    small = dataclasses.replace(SETTINGS, escalate_small_face_px=50)
    # 100 px original = 40 px thumbnail; band there is ~0.082, so 0.25 is below the window.
    assert reasons([[F(0.25, side=100)]], small) == ["small_face"]
    assert reasons([[F(0.15, side=100)]], small) == [None]  # below small_face_score_floor
    assert reasons([[F(0.25, side=200)]], small) == [None]  # 80 thumbnail px: not small
    assert reasons([[F(0.25, side=100)]]) == [None]  # rule off by default
    # A confident (but masked) face >= threshold + band blocks the rule.
    assert reasons([[F(0.62, side=25), F(0.25, side=100)]], small) == [None]
    assert esc([[F(0.25, side=100)]], small)[0] == Escalation("small_face", PRIORITY_FALLBACK)


def test_final_no_match_below_the_window_is_not_escalated() -> None:
    assert reasons([[F(0.05)], [F(-0.2), F(0.1)]]) == [None, None]


def test_items_and_rows_must_agree() -> None:
    with pytest.raises(ValueError):
        escalations(
            [item("a")],
            matrix([[], []]),
            gallery(),
            SETTINGS,
            threshold=TH,
            review_threshold=RV,
            min_face_px=MIN_PX,
            det_thresh=DET,
            max_side=1920,
        )


def test_escalations_with_an_empty_gallery_only_fire_gallery_free_rules() -> None:
    empty = Gallery(
        refs=(),
        embeddings=np.zeros((0, EMBEDDING_DIM), dtype=np.float32),
        ref_index=np.zeros(0, dtype=np.int32),
        pairwise=np.zeros((0, 0), dtype=np.float32),
        mean_sim=(),
        flip_augment=False,
    )
    its = [item("a"), item("b")]
    out = escalations(
        its,
        matrix([[F(0.9)], []]),
        empty,
        SETTINGS,
        threshold=TH,
        review_threshold=RV,
        min_face_px=MIN_PX,
        det_thresh=DET,
        max_side=1920,
    )
    assert {k: v.reason for k, v in out.items()} == {its[1].source_id: "no_face"}


# --------------------------------------------------------------------------------------------
# decision matrix
# --------------------------------------------------------------------------------------------


def test_decision_matrix_drops_shadow_faces_of_tier1_rows_only() -> None:
    fm = matrix([[F(0.9, det=0.4), F(0.2)], [F(0.9, det=0.4)], [F(0.9, det=0.4)]])
    rows = np.array([True, True, False])
    dm = decision_matrix(fm, rows, DET)
    assert dm.n_faces.tolist() == [1, 0, 1]
    assert dm.face_image.tolist() == [0, 2]
    assert dm.embeddings.shape == (2, EMBEDDING_DIM)
    res = tier_results(
        fm,
        rows,
        gallery(),
        threshold=TH,
        review_threshold=RV,
        min_face_px=MIN_PX,
        det_thresh=DET,
    )
    assert [r.status for r in res] == [MatchStatus.NO_MATCH, MatchStatus.NO_FACE, MatchStatus.MATCH]
    # Nothing to drop: the same matrix object; no faces at all: unchanged.
    plain = matrix([[F(0.9)]])
    assert decision_matrix(plain, np.array([True]), DET) is plain
    empty = matrix([[], []])
    assert decision_matrix(empty, np.array([True, True]), DET) is empty


# --------------------------------------------------------------------------------------------
# Tier 2 queue
# --------------------------------------------------------------------------------------------


def test_order_tier2_priority_then_previously_deferred_then_listing_order() -> None:
    queue = {
        "d": Escalation("no_face", PRIORITY_FALLBACK),
        "a": Escalation("band", PRIORITY_RISK),
        "b": Escalation("match", PRIORITY_MATCH),
        "c": Escalation("no_thumbnail", PRIORITY_FALLBACK),
        "e": Escalation("shadow_face", PRIORITY_RISK),
        "z": Escalation("no_face", PRIORITY_FALLBACK),  # not in the listing: last in its class
        "y": Escalation("no_face", PRIORITY_FALLBACK),
    }
    listing = ["a", "b", "c", "d", "e"]
    assert order_tier2(queue, listing_order=listing) == ["b", "a", "e", "c", "d", "y", "z"]
    assert order_tier2(queue, listing_order=listing, previously_deferred={"d", "e", "y"}) == [
        "b",
        "e",
        "a",
        "d",
        "y",
        "c",
        "z",
    ]


def test_chunks_fit_the_spool_budget() -> None:
    sizes = {"a": 40, "b": 40, "c": 40, "d": 500, "e": 10, "f": 0}
    order = ["a", "b", "c", "d", "e", "f"]
    assert chunks(order, sizes, 100) == [["a", "b"], ["c"], ["d"], ["e", "f"]]
    assert chunks(order, sizes, 100, kept=50) == [["a"], ["b"], ["c"], ["d"], ["e", "f"]]
    assert chunks(order, sizes, 100, kept=1000) == [["a"], ["b"], ["c"], ["d"], ["e"], ["f"]]
    assert chunks([], sizes, 100) == []
    assert chunks(["x"], {}, 100) == [["x"]]


# --------------------------------------------------------------------------------------------
# orientation guard (sources/drive.py, rule 6)
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("thumb", "dims", "rotation", "mismatch"),
    [
        ((400, 300), (800, 600), 0, False),
        ((300, 400), (800, 600), 0, True),
        ((400, 300), (600, 800), 0, True),
        ((300, 400), (800, 600), 1, False),  # upright thumbnail of a rotated original
        ((400, 300), (800, 600), 1, True),
        ((300, 400), (800, 600), 3, False),
        ((400, 300), (800, 600), 2, False),
        ((300, 400), (800, 600), 2, True),
        ((400, 390), (800, 600), 1, False),  # a near-square thumbnail has no orientation
        ((400, 300), (800, 790), 1, False),  # a near-square original has no orientation
        ((400, 300), (None, 600), 1, False),  # unknown size
        ((0, 300), (800, 600), 1, False),
    ],
)
def test_orientation_mismatch(
    thumb: tuple[int, int], dims: tuple[int | None, int], rotation: int, mismatch: bool
) -> None:
    it = item("o", width=dims[0], height=dims[1], rotation=rotation)
    assert orientation_mismatch(thumb, it) is mismatch
