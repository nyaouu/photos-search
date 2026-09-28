"""Frozen interfaces shared by every photos-search module.

This module is the contract between the vision layer (engine, imageio, enroll) and the pipeline
layer (config, index, pipeline, matcher, export, cli). It imports only the stdlib and numpy.
Changing anything here requires an ADR in ``docs/DECISIONS.md``.

Coordinate conventions:
- "decoded" coordinates refer to the (possibly downscaled) ``DecodedImage.image``.
- "original" coordinates refer to the EXIF-oriented image at full resolution.
- ``original = decoded / scale`` where ``scale = decoded px / original px`` (``0 < scale <= 1``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

EMBEDDING_DIM = 512
"""Length of an ArcFace (w600k_r50) embedding."""

ALIGNED_SIZE = 112
"""Side length of an aligned face crop fed to the recognizer."""

type BBox = tuple[float, float, float, float]
"""``(x1, y1, x2, y2)`` in pixels, x1 < x2 and y1 < y2."""

type FloatArray = npt.NDArray[np.float32]
type IntArray = npt.NDArray[np.int32]
type BoolArray = npt.NDArray[np.bool_]
type UInt8Array = npt.NDArray[np.uint8]


class MatchStatus(StrEnum):
    """Final per-image status written to the reports."""

    MATCH = "match"
    REVIEW = "review"
    NO_MATCH = "no_match"
    NO_FACE = "no_face"
    ERROR = "error"


# --------------------------------------------------------------------------------------------
# Files and decoding
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ImageRecord:
    """An image discovered by a source. Identity for caching is
    (path, size, mtime_ns, version_key) under the model fingerprint (ADR-004, ADR-025).

    Local records are exactly what the scanner has always produced: ``version_key`` is ``""``.
    Google Drive records (ADR-024) use ``path = Path("drive:<fileId>")`` (never absolute, so it
    can never match a filesystem prefix), ``mtime_ns = 0``, and a non-empty ``version_key``.
    """

    path: Path
    """Local: absolute path (not resolved through symlinks). Drive: ``Path("drive:<fileId>")``."""
    rel_path: str
    """POSIX path relative to the scanned root (inputs root or refs root). Drive: the sanitized
    report and export key ``drive/<root dir>/<sanitized path>`` (docs/drive/DESIGN.md §10)."""
    size: int
    """File size in bytes (``os.stat().st_size``, following symlinks). Drive: ``files.size``
    (0 when Drive reports none)."""
    mtime_ns: int
    """``os.stat().st_mtime_ns``, following symlinks. Drive: always 0 (see ``version_key``)."""
    version_key: str = ""
    """Content version for sources without a stat. ``""`` for local files (freshness stays
    (size, mtime_ns)); Drive: ``md5:<md5Checksum>`` or ``size:<n>|modified:<modifiedTime>``."""


@dataclass(frozen=True, slots=True, eq=False)
class DecodedImage:
    """A successfully decoded, EXIF-oriented, possibly downscaled BGR image."""

    record: ImageRecord
    image: UInt8Array
    """HxWx3 uint8 BGR, C-contiguous, long side <= ``max_side``."""
    scale: float
    """Decoded px / original oriented px; 1.0 when not downscaled."""
    orig_width: int
    """Width of the EXIF-oriented original, in pixels."""
    orig_height: int
    """Height of the EXIF-oriented original, in pixels."""


@dataclass(frozen=True, slots=True)
class DecodeFailure:
    """A file that could not be read or decoded. Never raised; returned instead."""

    record: ImageRecord
    error: str
    """Short human-readable message, e.g. ``"UnidentifiedImageError: cannot identify image"``."""


type DecodeResult = DecodedImage | DecodeFailure


# --------------------------------------------------------------------------------------------
# Faces
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class Detection:
    """A detected face in DECODED image coordinates, before embedding."""

    bbox: BBox
    kps: FloatArray
    """(5, 2) float32 landmarks (eyes, nose, mouth corners) in decoded coordinates."""
    det_score: float

    def to_face(self, embedding: FloatArray, scale: float) -> Face:
        """Map this detection to ORIGINAL coordinates and attach its embedding."""
        inv = 1.0 / scale
        x1, y1, x2, y2 = self.bbox
        return Face(
            bbox=(x1 * inv, y1 * inv, x2 * inv, y2 * inv),
            kps=(self.kps * np.float32(inv)).astype(np.float32, copy=False),
            det_score=self.det_score,
            embedding=embedding,
        )


@dataclass(frozen=True, slots=True, eq=False)
class Face:
    """An embedded face in ORIGINAL (EXIF-oriented, full resolution) image coordinates."""

    bbox: BBox
    kps: FloatArray
    """(5, 2) float32 landmarks in original coordinates."""
    det_score: float
    embedding: FloatArray
    """(512,) float32, L2-normalized."""

    @property
    def min_side(self) -> float:
        """Shorter bbox side in original pixels (compared against ``min_face_px``)."""
        x1, y1, x2, y2 = self.bbox
        return min(x2 - x1, y2 - y1)


@dataclass(frozen=True, slots=True)
class ImageFaces:
    """Everything the cache stores about one image. ``error`` set means status ``error``."""

    record: ImageRecord
    faces: tuple[Face, ...]
    """Ordered by det_score descending; the position is ``face_idx`` in the cache."""
    width: int
    """Original oriented width (0 when unknown because of an error)."""
    height: int
    """Original oriented height (0 when unknown because of an error)."""
    error: str | None = None


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------

REPORT_COLUMNS: tuple[str, ...] = ("path", "status", "best_score", "n_faces", "best_bbox", "error")
"""Fixed column order for report.csv and the ``results`` rows of report.json."""


@dataclass(frozen=True, slots=True)
class ImageResult:
    """The matcher's verdict for one input image (one report row)."""

    rel_path: str
    abs_path: Path
    status: MatchStatus
    best_score: float | None
    """Max over eligible faces of max over refs; None when no eligible face or error."""
    n_faces: int
    """All detected faces, including those below ``min_face_px``."""
    best_bbox: BBox | None
    """Original-coordinate bbox of the best eligible face, or None."""
    error: str | None = None

    def to_row(self) -> dict[str, Any]:
        """Report row with keys in ``REPORT_COLUMNS`` order.

        All values are plain Python types (never numpy scalars), so ``json.dumps`` and
        ``csv`` output are stable (ADR-015). ``best_score`` is ``round(float(x), 4)`` (None
        stays None); ``best_bbox`` becomes ``"x1,y1,x2,y2"`` with ``round(float(v))`` (a Python
        int) per value, or ``""``; ``n_faces`` is ``int``; ``error`` becomes ``""`` when None.
        The CSV writer renders None as ``""``; JSON keeps ``null``.
        """
        bbox = (
            "" if self.best_bbox is None else ",".join(str(round(float(v))) for v in self.best_bbox)
        )
        score = None if self.best_score is None else round(float(self.best_score), 4)
        return {
            "path": str(self.rel_path),
            "status": str(self.status),
            "best_score": score,
            "n_faces": int(self.n_faces),
            "best_bbox": bbox,
            "error": self.error or "",
        }


@dataclass(frozen=True, slots=True, eq=False)
class FaceMatrix:
    """All cached faces for a list of records, laid out for one vectorized matmul.

    Image-level arrays have length I = ``len(records)`` and follow ``records`` order.
    Face-level arrays have length F; faces of one image are contiguous and ``face_image`` is
    non-decreasing, so ``np.maximum.reduceat`` works on segment starts.
    """

    records: tuple[ImageRecord, ...]
    indexed: BoolArray
    """(I,) True when the cache holds a fresh row for the record."""
    n_faces: IntArray
    """(I,) number of detected faces (0 for not indexed or error)."""
    errors: tuple[str | None, ...]
    """(I,) cached error message, or None."""
    embeddings: FloatArray
    """(F, 512) float32, L2-normalized."""
    face_image: IntArray
    """(F,) index into ``records``; non-decreasing."""
    bboxes: FloatArray
    """(F, 4) float32 original-coordinate bboxes."""
    min_side: FloatArray
    """(F,) float32 shorter bbox side in original pixels."""
    det_scores: FloatArray
    """(F,) float32 detector confidence (used by error analysis, not by matching)."""


# --------------------------------------------------------------------------------------------
# Enrollment
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class RefFace:
    """The enrollment outcome for one reference photo (the largest face only)."""

    record: ImageRecord
    n_faces: int
    """Faces detected in the ref photo (0 on error)."""
    bbox: BBox | None
    """Original-coordinate bbox of the chosen (largest) face."""
    det_score: float
    """det_score of the chosen face (0.0 if none)."""
    face_px: float
    """Shorter bbox side of the chosen face in original pixels (0.0 if none)."""
    embedding: FloatArray | None
    """(512,) L2-normalized embedding of the chosen face, or None."""
    flip_embedding: FloatArray | None
    """(512,) L2-normalized embedding of the horizontally flipped aligned crop, or None."""
    quality_ok: bool
    """True when det_score >= 0.6 and face_px >= 80 (and an embedding exists)."""
    warnings: tuple[str, ...] = ()
    """Per-ref warnings (low det_score, small face, several large faces, ...)."""
    error: str | None = None
    """Decode failure or "no face detected"; implies ``embedding is None``."""

    @property
    def usable(self) -> bool:
        """Whether this ref contributes to the gallery."""
        return self.error is None and self.embedding is not None and self.quality_ok


@dataclass(frozen=True, slots=True, eq=False)
class Gallery:
    """The enrolled identity: the matrix the matcher multiplies against."""

    refs: tuple[RefFace, ...]
    """All refs, usable or not, sorted by ``record.rel_path``."""
    embeddings: FloatArray
    """(R, 512) float32 rows of usable refs (plus flipped rows when ``flip_augment``)."""
    ref_index: IntArray
    """(R,) index into ``refs`` for each gallery row."""
    pairwise: FloatArray
    """(U, U) cosine similarity among usable refs (non-flipped), U = number of usable refs."""
    mean_sim: tuple[float | None, ...]
    """Per ref (aligned with ``refs``): mean similarity to the other usable refs, or None."""
    flip_augment: bool
    warnings: tuple[str, ...] = ()
    """Gallery-level warnings, e.g. consistency outliers (mean_sim < 0.30) or few usable refs."""

    @property
    def n_usable(self) -> int:
        return sum(1 for r in self.refs if r.usable)


# --------------------------------------------------------------------------------------------
# Pipeline statistics
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PipelineStats:
    """Counters and per-stage wall/busy seconds for one indexing run."""

    n_total: int
    """Records handed to the pipeline (cached + processed)."""
    n_cached: int
    """Records skipped because the cache already held a fresh row."""
    n_processed: int
    """Records decoded and written this run (including errors)."""
    n_errors: int
    """Processed records that ended with an error."""
    n_faces: int
    """Faces detected in processed records."""
    elapsed_s: float
    """Wall-clock seconds for the whole indexing call."""
    stage_s: dict[str, float] = field(default_factory=dict)
    """Summed busy seconds per stage: decode, detect, align, embed, write."""
    interrupted: bool = False
    """True when a stop was requested (Ctrl+C) before all records were processed."""
    n_fetch_failed: int = 0
    """Records whose content fetch raised ``FetchError`` (Drive only; never cached, they stay
    todo). Always 0 when ``index_records`` is called without ``fetch`` (ADR-026)."""


@dataclass(frozen=True, slots=True)
class CacheStats:
    """Summary of the cache database for ``doctor`` and the run summary."""

    path: Path
    size_bytes: int
    model_fingerprint: str
    n_images: int
    """Image rows under the current fingerprint."""
    n_faces: int
    """Face rows under the current fingerprint."""
    n_errors: int
    """Image rows with status 'error' under the current fingerprint."""
    n_refs: int
    """Ref rows under the current fingerprint."""
    n_stale_rows: int
    """Image + ref rows under any fingerprint other than the current one (``cache clear``)."""


# --------------------------------------------------------------------------------------------
# Protocols
# --------------------------------------------------------------------------------------------


@runtime_checkable
class EngineProtocol(Protocol):
    """Face detection, alignment, and embedding. Implemented by ``engine.FaceEngine``.

    Not required to be thread-safe: exactly one thread (the inference thread) calls it.
    """

    @property
    def providers(self) -> tuple[str, ...]:
        """ONNX Runtime providers actually in use, in priority order."""
        ...

    @property
    def model_fingerprint(self) -> str:
        """16 hex chars; see DESIGN.md "Model fingerprint"."""
        ...

    def detect(self, img: UInt8Array) -> list[Detection]:
        """Detect faces in a BGR image; decoded coordinates; sorted by det_score descending."""
        ...

    def align(self, img: UInt8Array, kps: FloatArray) -> UInt8Array:
        """Return the 112x112x3 uint8 BGR ArcFace-aligned crop for (5, 2) landmarks."""
        ...

    def embed(self, crops: Sequence[UInt8Array]) -> FloatArray:
        """Embed aligned crops; returns (N, 512) float32 L2-normalized rows, input order.

        The recognizer is ALWAYS run at one fixed batch size (the engine's ``batch_size``):
        inputs are chunked into groups of that size and the last group is padded with zero
        crops whose output rows are discarded (ADR-013). Returns a (0, 512) array for an empty
        input without running the model.
        """
        ...


@runtime_checkable
class IndexProtocol(Protocol):
    """The SQLite face cache. Implemented by ``index.FaceIndex``.

    Bound to one model fingerprint at construction. During a pipeline run only the
    cache-writer thread calls ``put_many``; all other methods are called from the main thread.
    """

    @property
    def model_fingerprint(self) -> str: ...

    def split_fresh(
        self, records: Sequence[ImageRecord]
    ) -> tuple[list[ImageRecord], list[ImageRecord]]:
        """Return ``(fresh, todo)``, each preserving input order.

        Fresh means a row exists for (abs_path, fingerprint) with equal size, mtime_ns and
        version_key (``""`` for local rows, so local freshness is unchanged; ADR-025).
        Cached errors count as fresh (they are retried only when the file changes).
        """
        ...

    def put_many(self, items: Sequence[ImageFaces]) -> None:
        """Upsert images and their faces in ONE transaction (replacing older rows per path).

        Rolls back on any ``BaseException`` (including KeyboardInterrupt) and re-raises.
        """
        ...

    def load_face_matrix(self, records: Sequence[ImageRecord]) -> FaceMatrix:
        """Load fresh cached faces for exactly ``records`` (no decoding, no model).

        Looks up only the requested paths (temp table + JOIN), never the whole cache.
        """
        ...

    def put_refs(self, refs: Sequence[RefFace]) -> None:
        """Upsert enrollment results in one transaction."""
        ...

    def load_refs(self, records: Sequence[ImageRecord]) -> list[RefFace | None]:
        """Cached enrollment result per record (aligned with input), None when not fresh."""
        ...

    def prune_missing(self, root: Path, present: Sequence[ImageRecord]) -> int:
        """Delete image rows (all fingerprints) whose abs_path is under ``root`` but not in
        ``present`` (files deleted since they were cached). Returns rows deleted. One txn.
        """
        ...

    def stats(self) -> CacheStats: ...

    def clear(self) -> None:
        """Delete every row under every fingerprint (``cache clear``)."""
        ...

    def close(self) -> None: ...
