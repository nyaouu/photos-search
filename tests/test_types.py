"""Frozen interfaces in types.py: report rows, coordinate mapping, small properties."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import FakeEngine, unit_vector

from photos_search.types import (
    REPORT_COLUMNS,
    Detection,
    EngineProtocol,
    Face,
    ImageRecord,
    ImageResult,
    MatchStatus,
    RefFace,
)


def _result(**kw: object) -> ImageResult:
    base: dict[str, object] = {
        "rel_path": "a/b.jpg",
        "abs_path": Path("/x/a/b.jpg"),
        "status": MatchStatus.MATCH,
        "best_score": 0.512345678,
        "n_faces": 2,
        "best_bbox": (10.4, 20.6, 30.5, 41.49),
        "error": None,
    }
    base.update(kw)
    return ImageResult(**base)  # type: ignore[arg-type]


def test_to_row_keys_follow_report_columns() -> None:
    assert tuple(_result().to_row()) == REPORT_COLUMNS


def test_to_row_rounding_and_bbox_string() -> None:
    row = _result().to_row()
    assert row["best_score"] == 0.5123
    # round() is banker's rounding on .5: 30.5 -> 30; 20.6 -> 21; 41.49 -> 41.
    assert row["best_bbox"] == "10,21,30,41"
    assert row["status"] == "match"
    assert row["path"] == "a/b.jpg"
    assert row["error"] == ""
    assert row["n_faces"] == 2


def test_to_row_none_handling() -> None:
    row = _result(
        status=MatchStatus.ERROR, best_score=None, best_bbox=None, n_faces=0, error="boom"
    ).to_row()
    assert row["best_score"] is None
    assert row["best_bbox"] == ""
    assert row["error"] == "boom"
    assert row["status"] == "error"


def test_to_row_converts_numpy_scalars_to_python_types() -> None:
    row = _result(
        best_score=np.float32(0.4567891),
        n_faces=np.int64(3),
        best_bbox=tuple(np.float32(v) for v in (1.2, 2.7, 100.2, 200.9)),
    ).to_row()
    assert type(row["best_score"]) is float
    assert type(row["n_faces"]) is int
    assert type(row["status"]) is str
    assert type(row["path"]) is str
    assert type(row["best_bbox"]) is str
    assert row["best_bbox"] == "1,3,100,201"
    assert row["best_score"] == pytest.approx(0.4568)
    json.dumps(row)  # must not raise
    buf = io.StringIO()
    csv.writer(buf).writerow(row.values())
    assert "np." not in buf.getvalue()


def test_to_row_json_roundtrip_stable() -> None:
    row = _result().to_row()
    assert json.loads(json.dumps(row)) == row


def test_detection_to_face_scales_to_original() -> None:
    kps = np.arange(10, dtype=np.float32).reshape(5, 2)
    det = Detection(bbox=(10.0, 20.0, 50.0, 80.0), kps=kps, det_score=0.9)
    emb = unit_vector(1)
    face = det.to_face(emb, scale=0.5)
    assert face.bbox == pytest.approx((20.0, 40.0, 100.0, 160.0))
    assert face.kps.dtype == np.float32
    assert face.kps.shape == (5, 2)
    np.testing.assert_allclose(face.kps, kps * 2)
    assert face.det_score == 0.9
    assert face.embedding is emb
    assert face.min_side == pytest.approx(80.0)


def test_detection_to_face_identity_scale() -> None:
    det = Detection(bbox=(1.0, 2.0, 3.0, 4.0), kps=np.zeros((5, 2), np.float32), det_score=0.7)
    face = det.to_face(unit_vector(2), scale=1.0)
    assert face.bbox == pytest.approx((1.0, 2.0, 3.0, 4.0))


@pytest.mark.parametrize(
    ("bbox", "expected"),
    [((0, 0, 10, 20), 10), ((5, 5, 105, 55), 50), ((0.5, 0.5, 40.5, 40.5), 40)],
)
def test_face_min_side(bbox: tuple[float, ...], expected: float) -> None:
    face = Face(
        bbox=bbox,  # type: ignore[arg-type]
        kps=np.zeros((5, 2), np.float32),
        det_score=0.9,
        embedding=unit_vector(0),
    )
    assert face.min_side == pytest.approx(expected)


def _ref(**kw: object) -> RefFace:
    base: dict[str, object] = {
        "record": ImageRecord(Path("/r/a.jpg"), "a.jpg", 1, 1),
        "n_faces": 1,
        "bbox": (0.0, 0.0, 100.0, 100.0),
        "det_score": 0.9,
        "face_px": 100.0,
        "embedding": unit_vector(3),
        "flip_embedding": unit_vector(4),
        "quality_ok": True,
    }
    base.update(kw)
    return RefFace(**base)  # type: ignore[arg-type]


def test_ref_usable() -> None:
    assert _ref().usable
    assert not _ref(quality_ok=False).usable
    assert not _ref(embedding=None).usable
    assert not _ref(error="no face detected", embedding=None, quality_ok=False).usable
    assert not _ref(error="weird").usable


def test_match_status_values() -> None:
    assert [s.value for s in MatchStatus] == ["match", "review", "no_match", "no_face", "error"]
    assert str(MatchStatus.NO_FACE) == "no_face"


def test_fake_engine_satisfies_protocol(fake_engine: FakeEngine) -> None:
    assert isinstance(fake_engine, EngineProtocol)
    assert len(fake_engine.model_fingerprint) == 16
    int(fake_engine.model_fingerprint, 16)
