"""Face detection, alignment and embedding on ONNX Runtime (DESIGN §9.3, ADR-001/002/013/014).

Loads ``det_10g.onnx`` (SCRFD) and ``w600k_r50.onnx`` (ArcFace) directly with
``insightface.model_zoo.get_model``; never ``FaceAnalysis``.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import threading
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnxruntime as ort

from photos_search.types import (
    ALIGNED_SIZE,
    EMBEDDING_DIM,
    Detection,
    EngineProtocol,
    FloatArray,
    UInt8Array,
)

if TYPE_CHECKING:
    from photos_search.config import Settings

__all__ = [
    "DEFAULT_MODEL_DIR",
    "DET_MODEL_NAME",
    "NMS_THRESH",
    "PIPELINE_VERSION",
    "REC_MODEL_NAME",
    "EngineError",
    "FaceEngine",
    "ShadowEngine",
    "available_providers",
    "compute_model_fingerprint",
    "ensure_models",
    "expected_provider_tag",
    "file_sha256",
    "fingerprint_from_settings",
    "model_paths",
    "provider_short_name",
    "select_providers",
]

log = logging.getLogger(__name__)

# insightface's norm_crop calls the deprecated skimage ``SimilarityTransform.estimate``. Filtered
# once here: ``warnings.catch_warnings()`` per call swaps process-global state (unsafe while
# decode threads run) and cost ~2-9 % of a norm_crop call in a 1000-call micro-benchmark.
warnings.filterwarnings("ignore", category=FutureWarning, module=r"insightface\.utils\.face_align")

PIPELINE_VERSION: int = 1
"""Bump in the same change as any edit to decode, detection post-processing, alignment, or
embedding normalization/padding (DESIGN §3.5)."""
NMS_THRESH: float = 0.4
DEFAULT_MODEL_DIR: Path = Path.home() / ".insightface" / "models" / "buffalo_l"
DET_MODEL_NAME = "det_10g.onnx"
REC_MODEL_NAME = "w600k_r50.onnx"

COREML = "CoreMLExecutionProvider"
CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


class EngineError(RuntimeError):
    """Models or providers are unavailable, or a session could not be created."""


# --------------------------------------------------------------------------------------------
# Providers
# --------------------------------------------------------------------------------------------


def available_providers() -> list[str]:
    """``onnxruntime.get_available_providers()``."""
    return list(ort.get_available_providers())


def select_providers(preference: str) -> tuple[str, ...]:
    """Resolve a provider preference to an ordered provider list ending with CPU."""
    pref = preference.strip().lower()
    avail = set(available_providers())
    if pref == "auto":
        if COREML in avail:
            return (COREML, CPU)
        if CUDA in avail:
            return (CUDA, CPU)
        return (CPU,)
    if pref == "cpu":
        return (CPU,)
    wanted = {"coreml": COREML, "cuda": CUDA}.get(pref)
    if wanted is None:
        raise EngineError(f"unknown provider {preference!r}; use auto, coreml, cuda or cpu")
    if wanted not in avail:
        raise EngineError(
            f"provider {preference!r} ({wanted}) is not available; "
            f"available: {', '.join(sorted(avail))}"
        )
    return (wanted, CPU)


def provider_short_name(provider: str) -> str:
    """'CoreMLExecutionProvider' → 'coreml', 'CUDAExecutionProvider' → 'cuda', else 'cpu'."""
    if provider == COREML:
        return "coreml"
    if provider == CUDA:
        return "cuda"
    return "cpu"


def _provider_tag(det_provider: str, rec_provider: str) -> str:
    return f"det={provider_short_name(det_provider)};rec={provider_short_name(rec_provider)}"


def expected_provider_tag(preference: str) -> str:
    """'det=<x>;rec=<x>' from ``select_providers(preference)[0]``. Creates no sessions."""
    first = select_providers(preference)[0]
    return _provider_tag(first, first)


# --------------------------------------------------------------------------------------------
# Models and fingerprint
# --------------------------------------------------------------------------------------------


def model_paths(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[Path, Path]:
    """Return (det_path, rec_path) WITHOUT downloading; EngineError when either is missing.

    For commands that must never download (``match``, ``cache``). ``ensure_models`` downloads.
    """
    model_dir = model_dir.expanduser()
    det_path = model_dir / DET_MODEL_NAME
    rec_path = model_dir / REC_MODEL_NAME
    missing = [p for p in (det_path, rec_path) if not p.is_file()]
    if missing:
        raise EngineError(
            f"models not found at {model_dir} (missing: {', '.join(p.name for p in missing)}); "
            "run `photos-search doctor` or `photos-search run` to download"
        )
    return det_path, rec_path


def ensure_models(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[Path, Path]:
    """Return (det_path, rec_path), downloading the model pack only when a file is missing."""
    model_dir = model_dir.expanduser()
    det_path = model_dir / DET_MODEL_NAME
    rec_path = model_dir / REC_MODEL_NAME
    if det_path.is_file() and rec_path.is_file():
        return det_path, rec_path
    try:
        from insightface.utils import storage

        # model_dir is <root>/models/<pack>
        root = str(model_dir.parent.parent)
        if model_dir.exists():
            # ensure_available() is a no-op for an existing (incomplete) dir; force re-download.
            storage.download("models", model_dir.name, force=True, root=root)
        else:
            storage.ensure_available("models", model_dir.name, root=root)
    except Exception as exc:
        raise EngineError(f"could not download models to {model_dir}: {exc}") from exc
    if not (det_path.is_file() and rec_path.is_file()):
        raise EngineError(f"models missing after download: {det_path}, {rec_path}")
    return det_path, rec_path


_SHA_CACHE: dict[tuple[str, int, int], str] = {}
_SHA_LOCK = threading.Lock()


def file_sha256(path: Path) -> str:
    """Full hex sha256 of a file, memoized per process by (path, size, mtime_ns)."""
    st = path.stat()
    key = (str(path.absolute()), st.st_size, st.st_mtime_ns)
    with _SHA_LOCK:
        cached = _SHA_CACHE.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    value = digest.hexdigest()
    with _SHA_LOCK:
        _SHA_CACHE[key] = value
    return value


def compute_model_fingerprint(
    det_path: Path,
    rec_path: Path,
    *,
    det_size: int,
    max_side: int,
    det_thresh: float,
    provider_tag: str,
) -> str:
    """DESIGN §3.5 model fingerprint (16 hex chars). Creates no sessions."""
    canonical = (
        f"v{PIPELINE_VERSION}|{file_sha256(det_path)}|{file_sha256(rec_path)}|{det_size}"
        f"|{max_side}|{det_thresh:.4f}|{NMS_THRESH:.4f}|{provider_tag}"
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def fingerprint_from_settings(
    settings: Settings,
    *,
    provider_tag: str,
    model_dir: Path = DEFAULT_MODEL_DIR,
    download: bool = True,
) -> str:
    """``ensure_models`` (or ``model_paths`` when ``download=False``, which never downloads and
    raises EngineError if models are missing) + ``compute_model_fingerprint``."""
    det_path, rec_path = ensure_models(model_dir) if download else model_paths(model_dir)
    return compute_model_fingerprint(
        det_path,
        rec_path,
        det_size=settings.det_size,
        max_side=settings.max_side,
        det_thresh=settings.det_thresh,
        provider_tag=provider_tag,
    )


# --------------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------------


def _session_options() -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Thread counts stay at ORT defaults; tuned in Phase 6.
    return opts


def _load_model(path: Path, providers: Sequence[str], extra: dict[str, Any]) -> Any:
    """``get_model`` with a CoreML/CUDA → CPU retry. Raises EngineError if CPU also fails."""
    from insightface import model_zoo

    providers = list(providers)
    try:
        model = model_zoo.get_model(
            str(path), providers=providers, sess_options=_session_options(), **extra
        )
        if model is None:
            raise EngineError(f"insightface could not route model {path.name}")
        return model
    except Exception as exc:
        if providers == [CPU]:
            raise EngineError(f"failed to load {path.name} on CPU: {exc}") from exc
        log.warning("failed to load %s with %s (%s); retrying on CPU", path.name, providers, exc)
    try:
        model = model_zoo.get_model(str(path), providers=[CPU], sess_options=_session_options())
    except Exception as exc:
        raise EngineError(f"failed to load {path.name} on CPU: {exc}") from exc
    if model is None:
        raise EngineError(f"insightface could not route model {path.name}")
    return model


class FaceEngine:
    """SCRFD detector + ArcFace recognizer; implements ``EngineProtocol``.

    Not thread-safe: one inference thread calls it.
    """

    def __init__(
        self,
        *,
        model_dir: Path = DEFAULT_MODEL_DIR,
        providers: Sequence[str] = (CPU,),
        det_size: int = 640,
        det_thresh: float = 0.5,
        max_side: int = 1920,
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise EngineError(f"batch_size must be >= 1, got {batch_size}")
        ort.set_default_logger_severity(3)
        self._det_path, self._rec_path = ensure_models(model_dir)
        self._det_size = int(det_size)
        self._det_thresh = float(det_thresh)
        self._max_side = int(max_side)
        self._batch_size = int(batch_size)
        self._requested = tuple(providers) or (CPU,)

        det_extra: dict[str, Any] = {}
        if self._requested[0] == COREML:
            det_extra["_coreml_detector_input_size"] = (self._det_size, self._det_size)
        self._det: Any = _load_model(self._det_path, self._requested, det_extra)
        self._rec: Any = _load_model(self._rec_path, self._requested, {})

        size = (self._det_size, self._det_size)
        self._det.prepare(0, input_size=size, det_thresh=self._det_thresh, nms_thresh=NMS_THRESH)
        self._det.nms_thresh = NMS_THRESH
        self._det.det_thresh = self._det_thresh
        self._rec.prepare(0)
        self._pad = np.zeros((ALIGNED_SIZE, ALIGNED_SIZE, 3), dtype=np.uint8)
        self._fingerprint: str | None = None

    @classmethod
    def from_settings(cls, settings: Settings, model_dir: Path = DEFAULT_MODEL_DIR) -> FaceEngine:
        return cls(
            model_dir=model_dir,
            providers=select_providers(settings.provider),
            det_size=settings.det_size,
            det_thresh=settings.det_thresh,
            max_side=settings.max_side,
            batch_size=settings.batch_size,
        )

    # -- properties ---------------------------------------------------------------------------

    @property
    def det_providers(self) -> tuple[str, ...]:
        return tuple(self._det.session.get_providers())

    @property
    def rec_providers(self) -> tuple[str, ...]:
        return tuple(self._rec.session.get_providers())

    @property
    def providers(self) -> tuple[str, ...]:
        """Effective providers of the detector session, in priority order."""
        return self.det_providers

    @property
    def requested_providers(self) -> tuple[str, ...]:
        return self._requested

    @property
    def provider_tag(self) -> str:
        return _provider_tag(self.det_providers[0], self.rec_providers[0])

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def det_size(self) -> int:
        return self._det_size

    @property
    def det_thresh(self) -> float:
        return self._det_thresh

    @property
    def max_side(self) -> int:
        return self._max_side

    @property
    def det_path(self) -> Path:
        return self._det_path

    @property
    def rec_path(self) -> Path:
        return self._rec_path

    @property
    def model_fingerprint(self) -> str:
        if self._fingerprint is None:
            self._fingerprint = compute_model_fingerprint(
                self._det_path,
                self._rec_path,
                det_size=self._det_size,
                max_side=self._max_side,
                det_thresh=self._det_thresh,
                provider_tag=self.provider_tag,
            )
        return self._fingerprint

    # -- inference ----------------------------------------------------------------------------

    def detect(self, img: UInt8Array, *, min_score: float | None = None) -> list[Detection]:
        """Faces in decoded coordinates, sorted by det_score descending.

        ``min_score`` below ``det_thresh`` (shadow detection, docs/tiered/DESIGN.md §5.3 rule 3)
        also returns faces scoring in ``[min_score, det_thresh)``. Faces scoring >= det_thresh
        are identical (boxes, landmarks, order) to a call without ``min_score``: insightface
        2.0 SCRFD (``insightface/model_zoo/scrfd.py``) keeps candidates by score
        (``forward``, line 731), sorts them by score with a stable sort before NMS
        (``_detect_candidates`` lines 830-837, ``detect`` lines 778-781, ``nms`` line 896) and
        runs greedy NMS (lines 899-913), where a candidate is only suppressed by an earlier,
        i.e. higher-or-equal scoring, kept box. Every extra candidate scores below det_thresh,
        so it sorts after all the others and cannot suppress one of them; the stable sorts keep
        the relative order of the others. ``max_num`` stays 0 (no re-ranking).
        """
        threshold = self._det_thresh
        if min_score is not None and float(min_score) < threshold:
            threshold = float(min_score)
        size = (self._det_size, self._det_size)
        if threshold == self._det_thresh:
            bboxes, kpss = self._det.detect(img, input_size=size)
        else:
            # One inference thread uses the engine, so a temporary attribute change is safe.
            previous = self._det.det_thresh
            self._det.det_thresh = threshold
            try:
                bboxes, kpss = self._det.detect(img, input_size=size)
            finally:
                self._det.det_thresh = previous
        return self._to_detections(img, bboxes, kpss, threshold)

    @staticmethod
    def _to_detections(
        img: UInt8Array, bboxes: Any, kpss: Any, threshold: float
    ) -> list[Detection]:
        h, w = img.shape[:2]
        if bboxes is None or len(bboxes) == 0:
            return []
        out: list[Detection] = []
        for i in range(bboxes.shape[0]):
            score = float(bboxes[i, 4])
            if score < threshold:
                continue
            x1 = min(max(float(bboxes[i, 0]), 0.0), float(w))
            y1 = min(max(float(bboxes[i, 1]), 0.0), float(h))
            x2 = min(max(float(bboxes[i, 2]), 0.0), float(w))
            y2 = min(max(float(bboxes[i, 3]), 0.0), float(h))
            if x2 <= x1 or y2 <= y1 or kpss is None:
                continue
            kps = np.ascontiguousarray(kpss[i], dtype=np.float32).reshape(5, 2)
            out.append(Detection(bbox=(x1, y1, x2, y2), kps=kps, det_score=score))
        out.sort(key=lambda d: d.det_score, reverse=True)
        return out

    def align(self, img: UInt8Array, kps: FloatArray) -> UInt8Array:
        """112x112x3 uint8 BGR ArcFace-aligned crop."""
        from insightface.utils import face_align

        crop = face_align.norm_crop(img, np.asarray(kps, dtype=np.float32), ALIGNED_SIZE)
        return np.ascontiguousarray(crop, dtype=np.uint8)

    def embed(self, crops: Sequence[UInt8Array]) -> FloatArray:
        """(N, 512) float32 L2-normalized; recognizer always runs at ``batch_size`` (ADR-013)."""
        n = len(crops)
        if n == 0:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        bs = self._batch_size
        out = np.empty((n, EMBEDDING_DIM), dtype=np.float32)
        for start in range(0, n, bs):
            chunk = [np.ascontiguousarray(c, dtype=np.uint8) for c in crops[start : start + bs]]
            k = len(chunk)
            if k < bs:
                chunk.extend([self._pad] * (bs - k))
            feats = np.asarray(self._rec.get_feat(chunk), dtype=np.float32)
            out[start : start + k] = feats[:k]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        out /= np.maximum(norms, np.float32(1e-12))
        return out

    def warmup(self) -> None:
        """Absorb CoreML compile / first-call latency (one detect + one padded embed)."""
        self.detect(np.zeros((self._det_size, self._det_size, 3), dtype=np.uint8))
        self.embed([self._pad])


def _accepts_min_score(detect: Any) -> bool:
    """True when ``detect`` takes a ``min_score`` keyword (or ``**kwargs``)."""
    try:
        params = inspect.signature(detect).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        or (p.name == "min_score" and p.kind is not inspect.Parameter.POSITIONAL_ONLY)
        for p in params
    )


class ShadowEngine:
    """``EngineProtocol`` wrapper whose ``detect`` also returns faces down to ``min_score``
    (Tier 1 shadow detector, docs/tiered/DESIGN.md §5.3 rule 3).

    ``detect`` calls ``inner.detect(img, min_score=...)`` when the inner engine supports the
    keyword, else plain ``inner.detect(img)``. Everything else (``providers``,
    ``model_fingerprint``, ``align``, ``embed`` and any other attribute such as
    ``provider_tag``) is the inner engine's; the fingerprint is NOT changed. Not thread-safe
    (like the inner engine).
    """

    def __init__(self, inner: FaceEngine | EngineProtocol, min_score: float) -> None:
        self._inner = inner
        self._min_score = float(min_score)
        self._shadow = _accepts_min_score(inner.detect)

    @property
    def inner(self) -> FaceEngine | EngineProtocol:
        return self._inner

    @property
    def min_score(self) -> float:
        return self._min_score

    @property
    def providers(self) -> tuple[str, ...]:
        return self._inner.providers

    @property
    def model_fingerprint(self) -> str:
        return self._inner.model_fingerprint

    def detect(self, img: UInt8Array) -> list[Detection]:
        if self._shadow:
            detect: Any = self._inner.detect
            return detect(img, min_score=self._min_score)
        return self._inner.detect(img)

    def align(self, img: UInt8Array, kps: FloatArray) -> UInt8Array:
        return self._inner.align(img, kps)

    def embed(self, crops: Sequence[UInt8Array]) -> FloatArray:
        return self._inner.embed(crops)

    def __getattr__(self, name: str) -> Any:
        # Only reached for attributes not defined above (e.g. provider_tag, warmup).
        if name.startswith("__") or name in ("_inner", "_min_score", "_shadow"):
            raise AttributeError(name)
        return getattr(self._inner, name)
