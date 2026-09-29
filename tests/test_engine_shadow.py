"""Shadow detection: ``FaceEngine.detect(img, min_score=...)`` and ``ShadowEngine`` (tiered
analysis, docs/tiered/DESIGN.md §5.3 rule 3)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from conftest import FakeEngine

from photos_search.engine import FaceEngine, ShadowEngine
from photos_search.types import Detection, EngineProtocol, FloatArray, UInt8Array


class FakeSCRFD:
    """Mimics insightface SCRFD: filters candidates by ``self.det_thresh`` at detect time."""

    def __init__(self, candidates: list[tuple[float, float, float, float, float]]) -> None:
        self.det_thresh = 0.5
        self.candidates = candidates
        self.seen: list[float] = []
        self.fail = False

    def detect(self, img: Any, input_size: Any = None) -> tuple[np.ndarray, np.ndarray]:
        self.seen.append(self.det_thresh)
        if self.fail:
            raise RuntimeError("session failed")
        rows = sorted((c for c in self.candidates if c[4] >= self.det_thresh), key=lambda c: -c[4])
        det = np.array(rows, dtype=np.float32).reshape(-1, 5)
        kps = np.stack(
            [np.full((5, 2), r[0], dtype=np.float32) for r in rows]
            or [np.zeros((5, 2), np.float32)]
        )[: len(rows)]
        return det, kps


CANDIDATES = [
    (10.0, 10.0, 50.0, 50.0, 0.91),
    (60.0, 10.0, 90.0, 40.0, 0.62),
    (5.0, 60.0, 25.0, 80.0, 0.45),
    (70.0, 60.0, 80.0, 70.0, 0.31),
    (30.0, 30.0, 35.0, 35.0, 0.12),
]


def _engine(det: FakeSCRFD, det_thresh: float = 0.5) -> FaceEngine:
    eng = FaceEngine.__new__(FaceEngine)
    eng._det = det
    eng._det_thresh = det_thresh
    eng._det_size = 640
    return eng


IMG = np.zeros((100, 100, 3), dtype=np.uint8)


def _key(d: Detection) -> tuple[Any, ...]:
    return (d.bbox, d.kps.tobytes(), d.det_score)


def test_detect_without_min_score_is_unchanged() -> None:
    det = FakeSCRFD(CANDIDATES)
    out = _engine(det).detect(IMG)
    assert [round(d.det_score, 2) for d in out] == [0.91, 0.62]
    assert det.seen == [0.5]
    assert det.det_thresh == 0.5


def test_min_score_lowers_threshold_for_one_call_and_restores() -> None:
    det = FakeSCRFD(CANDIDATES)
    eng = _engine(det)
    normal = eng.detect(IMG)
    shadow = eng.detect(IMG, min_score=0.3)
    assert det.seen == [0.5, 0.3]
    assert det.det_thresh == 0.5
    assert [round(d.det_score, 2) for d in shadow] == [0.91, 0.62, 0.45, 0.31]
    assert [_key(d) for d in shadow[: len(normal)]] == [_key(d) for d in normal]
    assert [_key(d) for d in eng.detect(IMG)] == [_key(d) for d in normal]


@pytest.mark.parametrize("min_score", [0.5, 0.7, float("nan")])
def test_min_score_not_below_det_thresh_is_a_normal_call(min_score: float) -> None:
    det = FakeSCRFD(CANDIDATES)
    eng = _engine(det)
    assert [_key(d) for d in eng.detect(IMG, min_score=min_score)] == [
        _key(d) for d in eng.detect(IMG)
    ]
    assert det.seen == [0.5, 0.5]


def test_threshold_restored_on_exception() -> None:
    det = FakeSCRFD(CANDIDATES)
    det.fail = True
    eng = _engine(det)
    with pytest.raises(RuntimeError, match="session failed"):
        eng.detect(IMG, min_score=0.2)
    assert det.seen == [0.2]
    assert det.det_thresh == 0.5
    det.fail = False
    assert len(eng.detect(IMG)) == 2


def test_restores_the_detector_value_it_found() -> None:
    det = FakeSCRFD(CANDIDATES)
    det.det_thresh = 0.55  # whatever the detector held is put back
    _engine(det).detect(IMG, min_score=0.1)
    assert det.det_thresh == 0.55


# --------------------------------------------------------------------------------------------
# ShadowEngine
# --------------------------------------------------------------------------------------------


class RecordingEngine:
    """EngineProtocol fake whose detect accepts ``min_score``."""

    def __init__(self) -> None:
        self.calls: list[float | None] = []
        self.provider_tag = "det=cpu;rec=cpu"

    @property
    def providers(self) -> tuple[str, ...]:
        return ("CPUExecutionProvider",)

    @property
    def model_fingerprint(self) -> str:
        return "0123456789abcdef"

    def detect(self, img: UInt8Array, *, min_score: float | None = None) -> list[Detection]:
        self.calls.append(min_score)
        return []

    def align(self, img: UInt8Array, kps: FloatArray) -> UInt8Array:
        return np.full((112, 112, 3), 7, dtype=np.uint8)

    def embed(self, crops: Sequence[UInt8Array]) -> FloatArray:
        return np.ones((len(crops), 512), dtype=np.float32)


def test_shadow_engine_passes_min_score() -> None:
    inner = RecordingEngine()
    sh = ShadowEngine(inner, 0.3)
    assert isinstance(sh, EngineProtocol)
    assert sh.detect(IMG) == []
    assert inner.calls == [0.3]
    assert sh.providers == inner.providers
    assert sh.model_fingerprint == inner.model_fingerprint
    assert sh.provider_tag == inner.provider_tag
    assert sh.align(IMG, np.zeros((5, 2), np.float32))[0, 0, 0] == 7
    assert sh.embed([IMG, IMG]).shape == (2, 512)
    assert sh.inner is inner and sh.min_score == 0.3
    with pytest.raises(AttributeError):
        _ = sh.no_such_attribute


def test_shadow_engine_over_face_engine() -> None:
    det = FakeSCRFD(CANDIDATES)
    sh = ShadowEngine(_engine(det), 0.3)
    assert [round(d.det_score, 2) for d in sh.detect(IMG)] == [0.91, 0.62, 0.45, 0.31]
    assert det.det_thresh == 0.5


def test_shadow_engine_falls_back_for_engines_without_min_score() -> None:
    inner = FakeEngine()
    sh = ShadowEngine(inner, 0.3)
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert [_key(d) for d in sh.detect(img)] == [_key(d) for d in inner.detect(img)]
    assert sh.model_fingerprint == inner.model_fingerprint


# --------------------------------------------------------------------------------------------
# Real models
# --------------------------------------------------------------------------------------------


def _real_engine(det_thresh: float) -> FaceEngine:
    from photos_search import engine as eng

    det_path = eng.DEFAULT_MODEL_DIR / eng.DET_MODEL_NAME
    rec_path = eng.DEFAULT_MODEL_DIR / eng.REC_MODEL_NAME
    if not (det_path.exists() and rec_path.exists()):
        pytest.skip("buffalo_l models not installed")
    return eng.FaceEngine(providers=("CPUExecutionProvider",), batch_size=8, det_thresh=det_thresh)


@pytest.fixture(scope="module")
def t1_images() -> list[np.ndarray]:
    pytest.importorskip("insightface")
    import cv2
    from insightface.data import get_image

    t1 = np.ascontiguousarray(get_image("t1"), dtype=np.uint8)
    small = cv2.resize(t1, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    low_contrast = np.clip(128 + (small.astype(np.float32) - 128) * 0.3, 0, 255)
    return [t1, small, np.ascontiguousarray(low_contrast.astype(np.uint8))]


def _assert_shadow_invariant(
    engine: FaceEngine, img: np.ndarray, min_score: float
) -> list[Detection]:
    normal = engine.detect(img)
    shadow = engine.detect(img, min_score=min_score)
    assert all(d.det_score >= engine.det_thresh for d in normal)
    high = [d for d in shadow if d.det_score >= engine.det_thresh]
    extra = shadow[len(high) :]
    assert all(d.det_score >= engine.det_thresh for d in shadow[: len(high)])  # extras last
    assert [_key(d) for d in high] == [_key(d) for d in normal]
    assert all(min_score <= d.det_score < engine.det_thresh for d in extra)
    assert [_key(d) for d in engine.detect(img)] == [_key(d) for d in normal]  # restored
    return extra


@pytest.mark.integration
def test_real_shadow_faces_do_not_change_decision_faces(t1_images: list[np.ndarray]) -> None:
    engine = _real_engine(0.5)
    extras = [_assert_shadow_invariant(engine, img, 0.3) for img in t1_images]
    # The low-contrast quarter-size t1 has faces scoring in [0.3, 0.5) on CPU.
    assert extras[2], "expected shadow faces in [0.3, 0.5) on the low-contrast sample"
    for img in t1_images:
        _assert_shadow_invariant(engine, img, 0.05)
    sh = ShadowEngine(engine, 0.3)
    assert sh.model_fingerprint == engine.model_fingerprint
    assert [_key(d) for d in sh.detect(t1_images[2])] == [
        _key(d) for d in engine.detect(t1_images[2], min_score=0.3)
    ]


@pytest.mark.integration
def test_real_shadow_with_threshold_splitting_real_faces(t1_images: list[np.ndarray]) -> None:
    # det_thresh 0.88 puts some of t1's six real faces on each side of the threshold, so NMS
    # runs over real, overlapping mid-score candidates.
    engine = _real_engine(0.88)
    extra = _assert_shadow_invariant(engine, t1_images[0], 0.3)
    assert len(extra) >= 2
    assert len(engine.detect(t1_images[0])) >= 1
