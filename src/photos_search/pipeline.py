"""Indexing pipeline: decode -> detect -> align -> embed (batched across images) -> write.

Phase 3 implements the sequential mode (DESIGN §2.4). The threaded model (§2.2) is a measured
Phase 6 experiment; the constants below are already part of the frozen API.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from photos_search.imageio import decode_image
from photos_search.types import (
    DecodedImage,
    DecodeFailure,
    DecodeResult,
    Detection,
    EngineProtocol,
    FloatArray,
    ImageFaces,
    ImageRecord,
    IndexProtocol,
    PipelineStats,
    UInt8Array,
)

logger = logging.getLogger(__name__)

POLL_S: Final = 0.1
IDLE_FLUSH_S: Final = 0.05
WRITE_BATCH_IMAGES: Final = 64
WRITE_MAX_DELAY_S: Final = 1.0
JOIN_TIMEOUT_S: Final = 30.0

STAGES: Final[tuple[str, ...]] = ("decode", "detect", "align", "embed", "write")


class PipelineError(RuntimeError):
    """Wraps an unexpected failure inside the pipeline (the original is ``__cause__``)."""


def _err(exc: BaseException) -> str:
    msg = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


@dataclass(slots=True)
class _Pending:
    """One image waiting for the next flush. Holds no pixel data."""

    record: ImageRecord
    detections: list[Detection]
    scale: float
    width: int
    height: int
    crop_start: int
    n_crops: int
    error: str | None = None


class EmbedBatcher:
    """Accumulates detections and crops across images, plus failures.

    ``flush()`` embeds all pending crops with ``engine.embed`` (which pads and chunks to the
    fixed batch) and returns ``ImageFaces`` in insertion order.
    """

    def __init__(self, engine: EngineProtocol) -> None:
        self._engine = engine
        self._pending: list[_Pending] = []
        self._crops: list[UInt8Array] = []
        self.embed_s = 0.0
        """Summed seconds spent in ``engine.embed`` (stage timer)."""

    @property
    def n_crops(self) -> int:
        return len(self._crops)

    @property
    def n_images(self) -> int:
        return len(self._pending)

    def add(
        self,
        decoded: DecodedImage,
        detections: Sequence[Detection],
        crops: Sequence[UInt8Array],
    ) -> None:
        if len(detections) != len(crops):
            raise ValueError("detections and crops must have the same length")
        self._pending.append(
            _Pending(
                record=decoded.record,
                detections=list(detections),
                scale=decoded.scale,
                width=decoded.orig_width,
                height=decoded.orig_height,
                crop_start=len(self._crops),
                n_crops=len(crops),
            )
        )
        self._crops.extend(crops)

    def add_failure(self, failure: DecodeFailure) -> None:
        self._pending.append(
            _Pending(
                record=failure.record,
                detections=[],
                scale=1.0,
                width=0,
                height=0,
                crop_start=len(self._crops),
                n_crops=0,
                error=failure.error,
            )
        )

    def discard(self) -> int:
        n = len(self._pending)
        self._pending.clear()
        self._crops.clear()
        return n

    def _embed(self, crops: Sequence[UInt8Array]) -> FloatArray:
        t = time.perf_counter()
        try:
            return self._engine.embed(crops)
        finally:
            self.embed_s += time.perf_counter() - t

    def flush(self) -> list[ImageFaces]:
        pending, crops = self._pending, self._crops
        self._pending, self._crops = [], []
        if not pending:
            return []
        embs = None
        if crops:
            try:
                embs = self._embed(crops)
                if embs.shape[0] != len(crops):
                    raise RuntimeError(f"embed returned {embs.shape[0]} rows for {len(crops)}")
            except Exception as exc:
                logger.warning("batch embed failed (%s); retrying per image", _err(exc))
                embs = None

        out: list[ImageFaces] = []
        for p in pending:
            if p.error is not None:
                out.append(ImageFaces(p.record, (), 0, 0, error=p.error))
                continue
            if p.n_crops == 0:
                out.append(ImageFaces(p.record, (), p.width, p.height))
                continue
            if embs is not None:
                rows = embs[p.crop_start : p.crop_start + p.n_crops]
            else:
                try:
                    rows = self._embed(crops[p.crop_start : p.crop_start + p.n_crops])
                    if rows.shape[0] != p.n_crops:
                        raise RuntimeError(f"embed returned {rows.shape[0]} rows")
                except Exception as exc:
                    msg = f"embed failed: {_err(exc)}"
                    logger.warning("%s: %s", p.record.rel_path, msg)
                    out.append(ImageFaces(p.record, (), 0, 0, error=msg))
                    continue
            faces = tuple(d.to_face(rows[i], p.scale) for i, d in enumerate(p.detections))
            out.append(ImageFaces(p.record, faces, p.width, p.height))
        return out


def _detect_align_timed(
    engine: EngineProtocol, decoded: DecodedImage
) -> tuple[list[Detection], list[UInt8Array], float, float]:
    t0 = time.perf_counter()
    dets = engine.detect(decoded.image)
    t1 = time.perf_counter()
    crops = [engine.align(decoded.image, d.kps) for d in dets]
    t2 = time.perf_counter()
    return dets, crops, t1 - t0, t2 - t1


def detect_and_align(
    engine: EngineProtocol, decoded: DecodedImage
) -> tuple[list[Detection], list[UInt8Array]]:
    """Detect faces (decoded coordinates) and return their aligned 112x112 crops."""
    dets, crops, _, _ = _detect_align_timed(engine, decoded)
    return dets, crops


def process_image(engine: EngineProtocol, decoded: DecodeResult) -> ImageFaces:
    """Single-image convenience (detect, align, embed). Used by tests."""
    batcher = EmbedBatcher(engine)
    if isinstance(decoded, DecodeFailure):
        batcher.add_failure(decoded)
    else:
        try:
            dets, crops = detect_and_align(engine, decoded)
        except Exception as exc:
            batcher.add_failure(DecodeFailure(decoded.record, f"detect failed: {_err(exc)}"))
        else:
            batcher.add(decoded, dets, crops)
    return batcher.flush()[0]


def _safe_decode(record: ImageRecord, max_side: int) -> DecodeResult:
    try:
        return decode_image(record, max_side)
    except Exception as exc:  # decode_image should never raise; be defensive
        return DecodeFailure(record, _err(exc))


def index_records(
    records: Sequence[ImageRecord],
    engine: EngineProtocol,
    index: IndexProtocol,
    *,
    max_side: int,
    workers: int,
    batch_size: int,
    progress: Callable[[int], None] | None = None,
    stop_event: threading.Event | None = None,
) -> PipelineStats:
    """Index the records that are not fresh in the cache.

    1. ``split_fresh``, then process todo sequentially (§2.4).
    2. ``progress(n_cached)`` is called once up front, then with each completed batch size.
    3. Catches KeyboardInterrupt: sets stop, commits complete images, and returns
       ``PipelineStats(interrupted=True)``.
    4. Re-raises unexpected failures (for example from ``put_many``) as ``PipelineError``.
    Installs no signal handlers. Does not prune (the caller calls ``prune_missing`` first).
    Tests may monkeypatch ``photos_search.pipeline.decode_image``.
    """
    t_start = time.perf_counter()
    if workers > 0:
        # TODO(phase 6): threaded model from DESIGN §2.2 (feeder + decode pool + inference thread
        # + cache-writer thread). It is a measured experiment; until then run sequentially.
        logger.debug("workers=%d requested; running sequentially (threaded mode: Phase 6)", workers)

    fresh, todo = index.split_fresh(records)
    if progress is not None and fresh:
        progress(len(fresh))

    stop = stop_event if stop_event is not None else threading.Event()
    stage: dict[str, float] = dict.fromkeys(STAGES, 0.0)
    batcher = EmbedBatcher(engine)
    pending_out: list[ImageFaces] = []
    counts = {"processed": 0, "errors": 0, "faces": 0}
    failure: BaseException | None = None

    def commit(items: list[ImageFaces]) -> None:
        t = time.perf_counter()
        index.put_many(items)
        stage["write"] += time.perf_counter() - t
        counts["processed"] += len(items)
        counts["errors"] += sum(1 for it in items if it.error is not None)
        counts["faces"] += sum(len(it.faces) for it in items)

    def take_flush() -> None:
        done = batcher.flush()
        pending_out.extend(done)
        if progress is not None and done:
            progress(len(done))

    try:
        for record in todo:
            if stop.is_set():
                break
            t = time.perf_counter()
            result = _safe_decode(record, max_side)
            stage["decode"] += time.perf_counter() - t
            if isinstance(result, DecodeFailure):
                logger.warning("%s: %s", record.rel_path, result.error)
                batcher.add_failure(result)
            else:
                try:
                    dets, crops, t_det, t_align = _detect_align_timed(engine, result)
                except Exception as exc:
                    msg = f"detect failed: {_err(exc)}"
                    logger.warning("%s: %s", record.rel_path, msg)
                    batcher.add_failure(DecodeFailure(record, msg))
                else:
                    stage["detect"] += t_det
                    stage["align"] += t_align
                    batcher.add(result, dets, crops)
                del result
            if batcher.n_crops >= batch_size:
                take_flush()
            if len(pending_out) >= WRITE_BATCH_IMAGES:
                commit(pending_out)
                pending_out.clear()  # only after put_many succeeded
        else:
            take_flush()  # end of input: final flush
    except KeyboardInterrupt:
        stop.set()
    except Exception as exc:
        failure = exc
        stop.set()
    finally:
        dropped = batcher.discard()
        if dropped:
            logger.info("discarded %d partially processed images (they stay todo)", dropped)
        stage["embed"] += batcher.embed_s
        if pending_out and failure is None:
            try:
                commit(pending_out)
                pending_out.clear()
            except KeyboardInterrupt:
                stop.set()  # put_many rolled back; these images stay todo
            except Exception as exc:
                failure = exc

    if failure is not None:
        raise PipelineError(f"pipeline failed: {_err(failure)}") from failure

    return PipelineStats(
        n_total=len(records),
        n_cached=len(fresh),
        n_processed=counts["processed"],
        n_errors=counts["errors"],
        n_faces=counts["faces"],
        elapsed_s=time.perf_counter() - t_start,
        stage_s=stage,
        interrupted=stop.is_set(),
    )
