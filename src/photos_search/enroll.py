"""Reference-photo enrollment and gallery construction (DESIGN §7, §9.4, ADR-009)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from photos_search.imageio import decode_image
from photos_search.types import (
    EMBEDDING_DIM,
    DecodeFailure,
    DecodeResult,
    EngineProtocol,
    FloatArray,
    Gallery,
    ImageRecord,
    RefFace,
)

__all__ = [
    "AMBIGUOUS_AREA_RATIO",
    "CONSISTENCY_MIN_SIM",
    "REF_MIN_DET_SCORE",
    "REF_MIN_FACE_PX",
    "EnrollmentError",
    "build_gallery",
    "enroll_ref",
    "enroll_refs",
]

REF_MIN_DET_SCORE: float = 0.6
REF_MIN_FACE_PX: float = 80.0
CONSISTENCY_MIN_SIM: float = 0.30
AMBIGUOUS_AREA_RATIO: float = 0.5


class EnrollmentError(ValueError):
    """No usable reference face."""


def _failed(record: ImageRecord, error: str, n_faces: int = 0) -> RefFace:
    return RefFace(
        record=record,
        n_faces=n_faces,
        bbox=None,
        det_score=0.0,
        face_px=0.0,
        embedding=None,
        flip_embedding=None,
        quality_ok=False,
        error=error,
    )


def enroll_ref(engine: EngineProtocol, decoded: DecodeResult) -> RefFace:
    """Enroll the largest face of one ref photo. Never raises for per-image problems."""
    if isinstance(decoded, DecodeFailure):
        return _failed(decoded.record, decoded.error)
    record = decoded.record
    try:
        detections = engine.detect(decoded.image)
    except Exception as exc:
        return _failed(record, f"{type(exc).__name__}: {exc}")
    if not detections:
        return _failed(record, "no face detected")

    faces = [d.to_face(np.zeros(EMBEDDING_DIM, np.float32), decoded.scale) for d in detections]
    areas = [(f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) for f in faces]
    order = sorted(range(len(faces)), key=lambda i: areas[i], reverse=True)
    best = order[0]
    face = faces[best]
    det = detections[best]

    warnings: list[str] = []
    if len(order) > 1 and areas[order[1]] >= AMBIGUOUS_AREA_RATIO * areas[best]:
        warnings.append("ambiguous: several large faces")
    face_px = float(face.min_side)
    quality_ok = True
    if face.det_score < REF_MIN_DET_SCORE:
        quality_ok = False
        warnings.append(f"low det_score {face.det_score:.2f} (< {REF_MIN_DET_SCORE:.2f})")
    if face_px < REF_MIN_FACE_PX:
        quality_ok = False
        warnings.append(f"small face {face_px:.0f} px (< {REF_MIN_FACE_PX:.0f} px)")

    try:
        crop = engine.align(decoded.image, det.kps)
        flipped = np.ascontiguousarray(crop[:, ::-1])
        emb = engine.embed([crop, flipped])
    except Exception as exc:
        return _failed(record, f"{type(exc).__name__}: {exc}", n_faces=len(detections))

    x1, y1, x2, y2 = face.bbox
    return RefFace(
        record=record,
        n_faces=len(detections),
        bbox=(float(x1), float(y1), float(x2), float(y2)),
        det_score=float(face.det_score),
        face_px=face_px,
        embedding=np.ascontiguousarray(emb[0], dtype=np.float32),
        flip_embedding=np.ascontiguousarray(emb[1], dtype=np.float32),
        quality_ok=quality_ok,
        warnings=tuple(warnings),
    )


def enroll_refs(
    engine: EngineProtocol, records: Sequence[ImageRecord], *, max_side: int
) -> list[RefFace]:
    """``decode_image`` + ``enroll_ref`` per record, sequentially, in input order."""
    return [enroll_ref(engine, decode_image(rec, max_side)) for rec in records]


def _exclusion_reason(ref: RefFace) -> str:
    if ref.error is not None:
        return ref.error
    if ref.embedding is None:
        return "no embedding"
    return "; ".join(w for w in ref.warnings if not w.startswith("ambiguous")) or "low quality"


def build_gallery(refs: Sequence[RefFace], *, flip_augment: bool) -> Gallery:
    """Build the gallery from enrolled refs (pure). Raises EnrollmentError on 0 usable refs."""
    ordered = tuple(sorted(refs, key=lambda r: r.record.rel_path))
    usable = [i for i, r in enumerate(ordered) if r.usable]

    warnings: list[str] = [
        f"{r.record.rel_path}: excluded ({_exclusion_reason(r)})" for r in ordered if not r.usable
    ]
    if not usable:
        detail = "; ".join(warnings) if warnings else "no ref photos found"
        raise EnrollmentError(f"no usable reference faces: {detail}")

    base: FloatArray = np.stack(
        [np.asarray(ordered[i].embedding, dtype=np.float32) for i in usable]
    ).astype(np.float32, copy=False)
    rows: list[FloatArray] = [base]
    index: list[int] = list(usable)
    if flip_augment:
        flip_idx = [i for i in usable if ordered[i].flip_embedding is not None]
        if flip_idx:
            rows.append(
                np.stack([np.asarray(ordered[i].flip_embedding, np.float32) for i in flip_idx])
            )
            index.extend(flip_idx)
    embeddings = np.ascontiguousarray(np.concatenate(rows, axis=0), dtype=np.float32)
    ref_index = np.asarray(index, dtype=np.int32)

    pairwise = np.ascontiguousarray(base @ base.T, dtype=np.float32)
    mean_sim: list[float | None] = [None] * len(ordered)
    u = len(usable)
    if u >= 2:
        sums = pairwise.sum(axis=1) - np.diag(pairwise)
        for k, i in enumerate(usable):
            m = float(sums[k] / (u - 1))
            mean_sim[i] = m
            if m < CONSISTENCY_MIN_SIM:
                warnings.append(
                    f"{ordered[i].record.rel_path}: mean similarity {m:.2f} to other refs; "
                    "may be a different person"
                )
    else:
        warnings.append("only 1 usable ref; add more")

    return Gallery(
        refs=ordered,
        embeddings=embeddings,
        ref_index=ref_index,
        pairwise=pairwise,
        mean_sim=tuple(mean_sim),
        flip_augment=flip_augment,
        warnings=tuple(warnings),
    )
