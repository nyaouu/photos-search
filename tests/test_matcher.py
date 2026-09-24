"""matcher.py: scoring, status rules, summaries, threshold sweeps (DESIGN §4)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from conftest import near, unit_vector

from photos_search.matcher import (
    SweepRow,
    assign_status,
    face_scores,
    match_images,
    recommend_thresholds,
    summarize,
    sweep_thresholds,
)
from photos_search.types import (
    EMBEDDING_DIM,
    FaceMatrix,
    Gallery,
    ImageRecord,
    ImageResult,
    MatchStatus,
)

NOT_INDEXED = "not indexed; run 'photos-search scan'"
T, RT, MIN_PX = 0.45, 0.35, 40.0


def gallery_of(rows: np.ndarray) -> Gallery:
    rows = np.asarray(rows, dtype=np.float32)
    return Gallery(
        refs=(),
        embeddings=rows,
        ref_index=np.arange(len(rows), dtype=np.int32),
        pairwise=np.eye(len(rows), dtype=np.float32),
        mean_sim=(),
        flip_augment=False,
    )


def make_fm(
    images: Sequence[dict],
) -> FaceMatrix:
    """Each image: {"faces": [(embedding, bbox, det_score)], "indexed": bool, "error": str|None}."""
    records, indexed, n_faces, errors = [], [], [], []
    embs, face_image, bboxes, dets = [], [], [], []
    for i, img in enumerate(images):
        records.append(ImageRecord(Path(f"/in/{i:04d}.jpg"), f"{i:04d}.jpg", 1, 1))
        idx = img.get("indexed", True)
        err = img.get("error")
        faces = img.get("faces", []) if idx and err is None else []
        indexed.append(idx)
        errors.append(err)
        n_faces.append(len(faces))
        for e, bbox, ds in faces:
            embs.append(e)
            face_image.append(i)
            bboxes.append(bbox)
            dets.append(ds)
    bb = np.asarray(bboxes, dtype=np.float32).reshape(-1, 4)
    return FaceMatrix(
        records=tuple(records),
        indexed=np.asarray(indexed, dtype=np.bool_),
        n_faces=np.asarray(n_faces, dtype=np.int32),
        errors=tuple(errors),
        embeddings=np.asarray(embs, dtype=np.float32).reshape(-1, EMBEDDING_DIM),
        face_image=np.asarray(face_image, dtype=np.int32),
        bboxes=bb,
        min_side=np.minimum(bb[:, 2] - bb[:, 0], bb[:, 3] - bb[:, 1]).astype(np.float32),
        det_scores=np.asarray(dets, dtype=np.float32),
    )


def brute_force(
    fm: FaceMatrix, G: np.ndarray, threshold: float, review: float, min_px: float
) -> list[tuple]:
    out = []
    for i, _r in enumerate(fm.records):
        if not fm.indexed[i]:
            out.append((MatchStatus.ERROR, None, None, 0, NOT_INDEXED))
            continue
        if fm.errors[i] is not None:
            out.append((MatchStatus.ERROR, None, None, 0, fm.errors[i]))
            continue
        idxs = [f for f in range(len(fm.face_image)) if fm.face_image[f] == i]
        n = len(idxs)
        if n == 0:
            out.append((MatchStatus.NO_FACE, None, None, 0, None))
            continue
        best, best_f = None, None
        for f in idxs:
            b = fm.bboxes[f]
            if min(b[2] - b[0], b[3] - b[1]) < min_px:
                continue
            s = max(float(np.dot(fm.embeddings[f], g)) for g in G)
            if best is None or s > best:
                best, best_f = s, f
        if best is None:
            out.append((MatchStatus.NO_MATCH, None, None, n, None))
            continue
        best = round(best, 4)  # the status is decided on the reported (rounded) score
        st = (
            MatchStatus.MATCH
            if best >= threshold
            else MatchStatus.REVIEW
            if best >= review
            else MatchStatus.NO_MATCH
        )
        out.append((st, best, tuple(float(v) for v in fm.bboxes[best_f]), n, None))
    return out


def test_random_matches_brute_force() -> None:
    rng = np.random.default_rng(7)
    G = np.stack([unit_vector(1000 + k) for k in range(5)])
    images = []
    for i in range(80):
        kind = rng.integers(0, 10)
        if kind == 0:
            images.append({"indexed": False})
            continue
        if kind == 1:
            images.append({"error": "decode failed"})
            continue
        faces = []
        for j in range(int(rng.integers(0, 5))):
            if rng.random() < 0.4:
                cos = float(rng.uniform(0.2, 0.9))
                e = near(G[int(rng.integers(0, 5))], cos, seed=i * 100 + j)
            else:
                e = unit_vector(i * 100 + j + 50_000)
            x1, y1 = rng.uniform(0, 500, size=2)
            w, h = rng.uniform(10, 200, size=2)
            faces.append((e, (x1, y1, x1 + w, y1 + h), float(rng.uniform(0.5, 1))))
        images.append({"faces": faces})
    fm = make_fm(images)
    gal = gallery_of(G)
    got = match_images(fm, gal, threshold=T, review_threshold=RT, min_face_px=MIN_PX)
    exp = brute_force(fm, G, T, RT, MIN_PX)
    assert len(got) == len(exp) == 80
    statuses = {r.status for r in got}
    assert {MatchStatus.MATCH, MatchStatus.NO_MATCH, MatchStatus.ERROR} <= statuses
    for r, rec, (st, score, bbox, n, err) in zip(got, fm.records, exp, strict=True):
        assert r.rel_path == rec.rel_path
        assert r.abs_path == rec.path
        assert r.status == st, r
        assert r.n_faces == n
        assert type(r.n_faces) is int
        if score is None:
            assert r.best_score is None
            assert r.best_bbox is None
        else:
            assert type(r.best_score) is float
            assert r.best_score == pytest.approx(score, abs=1.01e-4)
            assert r.best_bbox == pytest.approx(bbox)
            assert all(type(v) is float for v in r.best_bbox)  # type: ignore[union-attr]
        if err is None:
            assert not r.error
        else:
            assert r.error == err


def test_face_scores_max_over_refs() -> None:
    G = np.stack([unit_vector(1), unit_vector(2), unit_vector(3)])
    e1 = near(G[1], 0.7, 11)
    e2 = unit_vector(99)
    fm = make_fm([{"faces": [(e1, (0, 0, 10, 10), 0.9), (e2, (0, 0, 100, 100), 0.9)]}])
    fs = face_scores(fm, gallery_of(G))
    assert fs.shape == (2,)
    np.testing.assert_allclose(fs, (fm.embeddings @ G.T).max(axis=1), atol=1e-6)
    assert fs[0] == pytest.approx(0.7, abs=1e-5)  # not masked by min_face_px


def test_flip_rows_count_in_max() -> None:
    base = unit_vector(1)
    flipped = unit_vector(2)
    e = near(flipped, 0.8, 3)
    fm = make_fm([{"faces": [(e, (0, 0, 100, 100), 0.9)]}])
    without = match_images(
        fm, gallery_of(base[None]), threshold=T, review_threshold=RT, min_face_px=MIN_PX
    )
    with_flip = match_images(
        fm, gallery_of(np.stack([base, flipped])), threshold=T, review_threshold=RT, min_face_px=40
    )
    assert without[0].status == MatchStatus.NO_MATCH
    assert with_flip[0].status == MatchStatus.MATCH


def test_min_face_px_exclusion() -> None:
    G = unit_vector(1)[None]
    tiny = (G[0], (0, 0, 39.5, 200), 0.99)  # min side 39.5 < 40 but a perfect score
    fm = make_fm([{"faces": [tiny]}, {"faces": [tiny, (unit_vector(5), (0, 0, 40, 40), 0.9)]}])
    r = match_images(fm, gallery_of(G), threshold=T, review_threshold=RT, min_face_px=40)
    assert r[0].status == MatchStatus.NO_MATCH
    assert r[0].best_score is None
    assert r[0].best_bbox is None
    assert r[0].n_faces == 1
    # Second image: the tiny face is ignored; the eligible face (min side == 40) is scored.
    assert r[1].n_faces == 2
    assert r[1].best_score is not None
    assert r[1].best_score < 0.35
    assert r[1].best_bbox == pytest.approx((0, 0, 40, 40))
    # Lowering min_face_px makes the tiny face count.
    r2 = match_images(fm, gallery_of(G), threshold=T, review_threshold=RT, min_face_px=0)
    assert r2[0].status == MatchStatus.MATCH


def test_no_face_error_not_indexed() -> None:
    fm = make_fm([{"faces": []}, {"error": "OSError: truncated"}, {"indexed": False}])
    r = match_images(
        fm, gallery_of(unit_vector(1)[None]), threshold=T, review_threshold=RT, min_face_px=40
    )
    assert [x.status for x in r] == [MatchStatus.NO_FACE, MatchStatus.ERROR, MatchStatus.ERROR]
    assert r[1].error == "OSError: truncated"
    assert r[2].error == NOT_INDEXED
    for x in r:
        assert x.best_score is None
        assert x.best_bbox is None
        assert x.n_faces == 0
    assert r[0].to_row()["best_bbox"] == ""


def test_zero_faces_total() -> None:
    fm = make_fm([{"faces": []}, {"faces": []}])
    assert fm.embeddings.shape == (0, EMBEDDING_DIM)
    r = match_images(
        fm, gallery_of(unit_vector(1)[None]), threshold=T, review_threshold=RT, min_face_px=40
    )
    assert [x.status for x in r] == [MatchStatus.NO_FACE] * 2
    assert face_scores(fm, gallery_of(unit_vector(1)[None])).shape == (0,)


def test_empty_records() -> None:
    assert (
        match_images(
            make_fm([]),
            gallery_of(unit_vector(1)[None]),
            threshold=T,
            review_threshold=RT,
            min_face_px=40,
        )
        == []
    )


def _exact_face(score: float) -> tuple[np.ndarray, np.ndarray]:
    """A face and gallery row with a float32-exact dot product equal to ``score``."""
    e = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    e[0] = 1.0
    g = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    g[0] = score
    g[1] = np.sqrt(1 - score * score)
    return e, g


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.5, MatchStatus.MATCH),  # == threshold → match
        (0.625, MatchStatus.MATCH),
        (0.375, MatchStatus.REVIEW),  # == review threshold → review
        (0.4375, MatchStatus.REVIEW),
        (0.25, MatchStatus.NO_MATCH),
    ],
)
def test_threshold_boundaries_in_matcher(score: float, expected: MatchStatus) -> None:
    # 0.5 and 0.375 are exact in float32, so the boundary is tested without rounding noise.
    e, g = _exact_face(score)
    fm = make_fm([{"faces": [(e, (0, 0, 100, 100), 0.9)]}])
    [r] = match_images(
        fm, gallery_of(g[None]), threshold=0.5, review_threshold=0.375, min_face_px=40
    )
    assert r.status == expected
    assert r.best_score == score


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.45, MatchStatus.MATCH),  # float32(0.45) = 0.44999998 → reported 0.45 → match
        (0.35, MatchStatus.REVIEW),  # float32(0.35) = 0.34999999 → reported 0.35 → review
        (0.44994, MatchStatus.REVIEW),  # reported 0.4499
        (0.34994, MatchStatus.NO_MATCH),  # reported 0.3499
    ],
)
def test_status_decided_on_reported_score(score: float, expected: MatchStatus) -> None:
    e, g = _exact_face(score)
    fm = make_fm([{"faces": [(e, (0, 0, 100, 100), 0.9)]}])
    raw = float((fm.embeddings @ g[None].T)[0, 0])
    assert raw == float(np.float32(score))
    [r] = match_images(
        fm, gallery_of(g[None]), threshold=0.45, review_threshold=0.35, min_face_px=40
    )
    row = r.to_row()
    assert r.status == expected
    assert row["status"] == expected.value
    assert row["best_score"] == round(float(np.float32(score)), 4)
    # The report row and the status agree: re-deriving the status from the row gives the same.
    assert (
        assign_status(row["best_score"], r.n_faces, threshold=0.45, review_threshold=0.35)
        == r.status
    )


@pytest.mark.parametrize(
    ("score", "n", "expected"),
    [
        (0.45, 1, MatchStatus.MATCH),
        (0.4499, 1, MatchStatus.REVIEW),
        (0.35, 1, MatchStatus.REVIEW),
        (0.3499, 1, MatchStatus.NO_MATCH),
        (0.9, 3, MatchStatus.MATCH),
        (-0.2, 1, MatchStatus.NO_MATCH),
        (None, 0, MatchStatus.NO_FACE),
        (None, 2, MatchStatus.NO_MATCH),
    ],
)
def test_assign_status(score: float | None, n: int, expected: MatchStatus) -> None:
    assert assign_status(score, n, threshold=0.45, review_threshold=0.35) == expected


def test_equal_thresholds_no_review_band() -> None:
    assert assign_status(0.4, 1, threshold=0.4, review_threshold=0.4) == MatchStatus.MATCH
    assert assign_status(0.39, 1, threshold=0.4, review_threshold=0.4) == MatchStatus.NO_MATCH


def test_tie_lowest_face_idx_wins() -> None:
    G = unit_vector(1)[None]
    e = near(G[0], 0.6, 5)
    fm = make_fm([{"faces": [(e, (0, 0, 100, 100), 0.9), (e.copy(), (200, 200, 300, 300), 0.8)]}])
    [r] = match_images(fm, gallery_of(G), threshold=T, review_threshold=RT, min_face_px=40)
    assert r.best_bbox == pytest.approx((0, 0, 100, 100))


def test_best_face_not_first() -> None:
    G = unit_vector(1)[None]
    fm = make_fm(
        [
            {
                "faces": [
                    (near(G[0], 0.1, 1), (0, 0, 100, 100), 0.99),
                    (near(G[0], 0.8, 2), (10, 10, 90, 95), 0.7),
                    (near(G[0], 0.3, 3), (5, 5, 60, 60), 0.6),
                ]
            }
        ]
    )
    [r] = match_images(fm, gallery_of(G), threshold=T, review_threshold=RT, min_face_px=40)
    assert r.status == MatchStatus.MATCH
    assert r.best_score == pytest.approx(0.8, abs=1e-5)
    assert r.best_bbox == pytest.approx((10, 10, 90, 95))


def test_deterministic() -> None:
    G = np.stack([unit_vector(k) for k in range(3)])
    fm = make_fm([{"faces": [(near(G[1], 0.5, 9), (0, 0, 50, 50), 0.9)]}, {"faces": []}])
    a = match_images(fm, gallery_of(G), threshold=T, review_threshold=RT, min_face_px=40)
    b = match_images(fm, gallery_of(G), threshold=T, review_threshold=RT, min_face_px=40)
    assert [x.to_row() for x in a] == [x.to_row() for x in b]


# --- summarize / sweep / recommend ------------------------------------------------------------


def _res(status: MatchStatus, i: int = 0) -> ImageResult:
    return ImageResult(f"{i}.jpg", Path(f"/{i}.jpg"), status, None, 0, None)


def test_summarize() -> None:
    rs = [_res(MatchStatus.MATCH, 1), _res(MatchStatus.MATCH, 2), _res(MatchStatus.ERROR, 3)]
    s = summarize(rs)
    assert list(s) == ["match", "review", "no_match", "no_face", "error", "total"]
    assert s == {"match": 2, "review": 0, "no_match": 0, "no_face": 0, "error": 1, "total": 3}
    assert summarize([])["total"] == 0


def test_sweep_thresholds_grid_and_counts() -> None:
    pos = [0.8, 0.5, 0.3, None]
    neg = [0.1, 0.4, None, 0.6]
    rows = sweep_thresholds(pos, neg)
    assert len(rows) == 51
    assert all(isinstance(r, SweepRow) for r in rows)
    assert [r.threshold for r in rows] == [round(0.20 + i * 0.01, 2) for i in range(51)]
    by_t = {r.threshold: r for r in rows}
    r = by_t[0.45]
    assert (r.tp, r.fn, r.fp, r.tn) == (2, 2, 1, 3)
    assert r.precision == pytest.approx(2 / 3)
    assert r.recall == pytest.approx(0.5)
    assert r.f1 == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))
    r = by_t[0.5]  # >= threshold is positive
    assert (r.tp, r.fp) == (2, 1)
    r = by_t[0.7]
    assert (r.tp, r.fp, r.tn, r.fn) == (1, 0, 4, 3)
    for row in rows:
        assert row.tp + row.fn == 4
        assert row.fp + row.tn == 4


def test_sweep_precision_one_when_no_positives_predicted() -> None:
    rows = sweep_thresholds([0.1], [0.1])
    assert rows[-1].tp == 0 and rows[-1].fp == 0
    assert rows[-1].precision == 1.0


def test_recommend_thresholds_separable() -> None:
    rows = sweep_thresholds([0.6] * 20, [0.3] * 20)
    match_t, review_t = recommend_thresholds(rows)
    assert match_t is not None and 0.31 <= match_t <= 0.60
    assert review_t == 0.31


def test_recommend_thresholds_none_when_impossible() -> None:
    rows = sweep_thresholds([0.5] * 5, [0.9] * 5)
    assert recommend_thresholds(rows) == (None, None)


def test_grouping_with_empty_segments_between_faces() -> None:
    """reduceat segments: images without face rows (0 faces, error, not indexed) sit between
    images with faces and must neither receive nor shift another image's faces."""
    G = unit_vector(1)[None]

    def f(cos: float, seed: int, bbox=(0, 0, 100, 100)):
        return (near(G[0], cos, seed), bbox, 0.9)

    images = [
        {"faces": [f(0.2, 1), f(0.7, 2, (1, 1, 90, 90))]},  # 0: best is the 2nd face
        {"faces": []},  # 1: no_face
        {"error": "boom"},  # 2
        {"indexed": False},  # 3
        {"faces": [f(0.4, 3, (5, 5, 80, 80))]},  # 4: single face, review
        {"faces": []},  # 5
        {"faces": []},  # 6
        {"faces": [f(0.1, 4), f(0.3, 5), f(0.9, 6, (7, 7, 77, 77))]},  # 7: last face best
        {"faces": [f(0.8, 7, (0, 0, 10, 10))]},  # 8: faces but none eligible
        {"faces": []},  # 9: trailing empty image
    ]
    fm = make_fm(images)
    assert fm.face_image.tolist() == [0, 0, 4, 7, 7, 7, 8]
    r = match_images(fm, gallery_of(G), threshold=T, review_threshold=RT, min_face_px=40)
    assert [x.status for x in r] == [
        MatchStatus.MATCH,
        MatchStatus.NO_FACE,
        MatchStatus.ERROR,
        MatchStatus.ERROR,
        MatchStatus.REVIEW,
        MatchStatus.NO_FACE,
        MatchStatus.NO_FACE,
        MatchStatus.MATCH,
        MatchStatus.NO_MATCH,
        MatchStatus.NO_FACE,
    ]
    assert [x.n_faces for x in r] == [2, 0, 0, 0, 1, 0, 0, 3, 1, 0]
    assert r[0].best_score == pytest.approx(0.7, abs=1e-4)
    assert r[0].best_bbox == pytest.approx((1, 1, 90, 90))
    assert r[4].best_score == pytest.approx(0.4, abs=1e-4)
    assert r[4].best_bbox == pytest.approx((5, 5, 80, 80))
    assert r[7].best_score == pytest.approx(0.9, abs=1e-4)
    assert r[7].best_bbox == pytest.approx((7, 7, 77, 77))
    assert r[8].best_score is None
    for i in (1, 2, 3, 5, 6, 9):
        assert r[i].best_score is None and r[i].best_bbox is None
