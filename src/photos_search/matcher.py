"""Vectorized matching of cached faces against the enrolled gallery (DESIGN §4)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from photos_search.types import FaceMatrix, FloatArray, Gallery, ImageResult, MatchStatus

logger = logging.getLogger(__name__)

NOT_INDEXED_ERROR = "not indexed; run 'photos-search scan'"
SCORE_DECIMALS = 4
"""Scores are rounded to the report precision before any threshold comparison."""


def face_scores(fm: FaceMatrix, gallery: Gallery) -> FloatArray:
    """(F,) max over gallery rows per face, before min_face_px masking."""
    f = fm.embeddings.shape[0]
    g = np.asarray(gallery.embeddings, dtype=np.float32)
    if f == 0 or g.shape[0] == 0:
        return np.full(f, -np.inf, dtype=np.float32)
    s = np.asarray(fm.embeddings, dtype=np.float32) @ g.T  # (F, R), one BLAS call
    return s.max(axis=1).astype(np.float32, copy=False)


def assign_status(
    best_score: float | None, n_faces: int, *, threshold: float, review_threshold: float
) -> MatchStatus:
    """Status for an indexed, error-free image (§4.2 rows 3-7)."""
    if n_faces == 0:
        return MatchStatus.NO_FACE
    if best_score is None:
        return MatchStatus.NO_MATCH
    if best_score >= threshold:
        return MatchStatus.MATCH
    if best_score >= review_threshold:
        return MatchStatus.REVIEW
    return MatchStatus.NO_MATCH


def match_images(
    fm: FaceMatrix,
    gallery: Gallery,
    *,
    threshold: float,
    review_threshold: float,
    min_face_px: float,
) -> list[ImageResult]:
    """§4. One result per ``fm.records`` entry, in the same order. Pure and deterministic."""
    n_img = len(fm.records)
    f = int(fm.embeddings.shape[0])

    fs = face_scores(fm, gallery)
    if f:
        fs = fs.copy()
        fs[fm.min_side < np.float32(min_face_px)] = -np.inf

    img_best = np.full(n_img, -np.inf, dtype=np.float32)
    best_face = np.full(n_img, -1, dtype=np.int64)
    if f:
        face_image = fm.face_image.astype(np.int64, copy=False)
        counts = np.bincount(face_image, minlength=n_img)
        owners = np.flatnonzero(counts > 0)
        starts = np.searchsorted(face_image, owners)
        img_best[owners] = np.maximum.reduceat(fs, starts)
        # Best face first within each image; ties go to the lowest face_idx (lowest row).
        order = np.lexsort((np.arange(f), -fs, face_image))
        best_face[owners] = order[starts]

    results: list[ImageResult] = []
    for i, rec in enumerate(fm.records):
        n_faces = int(fm.n_faces[i])
        if not bool(fm.indexed[i]):
            results.append(
                ImageResult(
                    rec.rel_path, rec.path, MatchStatus.ERROR, None, 0, None, NOT_INDEXED_ERROR
                )
            )
            continue
        err = fm.errors[i]
        if err is not None:
            results.append(
                ImageResult(rec.rel_path, rec.path, MatchStatus.ERROR, None, 0, None, err)
            )
            continue
        score_f = float(img_best[i])
        if best_face[i] < 0 or score_f == -np.inf:
            score: float | None = None
            bbox = None
        else:
            score = score_f
            b = fm.bboxes[int(best_face[i])]
            bbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        # Decide on the value the report shows (to_row rounds to 4 decimals), so a float32
        # score of 0.44999999 reported as 0.45 is a match at threshold 0.45.
        status = assign_status(
            None if score is None else round(score, SCORE_DECIMALS),
            n_faces,
            threshold=threshold,
            review_threshold=review_threshold,
        )
        results.append(ImageResult(rec.rel_path, rec.path, status, score, n_faces, bbox))
    return results


def summarize(results: Sequence[ImageResult]) -> dict[str, int]:
    """Counts for every MatchStatus value (zeros included) plus 'total'. Fixed key order."""
    out = {str(s): 0 for s in MatchStatus}
    for r in results:
        out[str(r.status)] += 1
    out["total"] = len(results)
    return out


@dataclass(frozen=True, slots=True)
class SweepRow:
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float


def sweep_thresholds(
    pos_scores: Sequence[float | None],
    neg_scores: Sequence[float | None],
    *,
    start: float = 0.20,
    stop: float = 0.70,
    step: float = 0.01,
) -> list[SweepRow]:
    """Inclusive of stop. None is never positive. precision = 1.0 when tp+fp == 0."""
    pos = np.array(
        [-1.0 if s is None else round(float(s), SCORE_DECIMALS) for s in pos_scores],
        dtype=np.float64,
    )
    neg = np.array(
        [-1.0 if s is None else round(float(s), SCORE_DECIMALS) for s in neg_scores],
        dtype=np.float64,
    )
    n_steps = round((stop - start) / step)
    rows: list[SweepRow] = []
    for i in range(n_steps + 1):
        t = round(start + i * step, 2)
        tp = int(np.count_nonzero(pos >= t))
        fn = len(pos) - tp
        fp = int(np.count_nonzero(neg >= t))
        tn = len(neg) - fp
        precision = 1.0 if tp + fp == 0 else tp / (tp + fp)
        recall = 0.0 if tp + fn == 0 else tp / (tp + fn)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        rows.append(SweepRow(t, tp, fp, tn, fn, precision, recall, f1))
    return rows


def recommend_thresholds(rows: Sequence[SweepRow]) -> tuple[float | None, float | None]:
    """(match, review) per §4.4.

    match: highest recall among thresholds with precision >= 0.98 (ties: higher precision, then
    the lower threshold). review: the lowest threshold with precision >= 0.80.
    """
    strict = [r for r in rows if r.precision >= 0.98]
    match_t = None
    if strict:
        best = max(strict, key=lambda r: (r.recall, r.precision, -r.threshold))
        match_t = best.threshold
    loose = [r.threshold for r in rows if r.precision >= 0.80]
    review_t = min(loose) if loose else None
    return match_t, review_t
