"""Indexing pipeline: decode -> detect -> align -> embed (batched across images) -> write.

``workers == 0`` runs the stages sequentially (DESIGN §2.4). ``workers > 0`` runs the threaded
model (§2.2): a feeder thread owning a decode ``ThreadPoolExecutor(workers)``, one inference
thread (the only engine caller), and one cache-writer thread (the only SQLite writer), connected
by bounded queues. No thread blocks without a timeout (ADR-016).

With a ``fetch`` hook (Google Drive, docs/drive/DESIGN.md §4.7, ADR-026) the pool threads fetch
bytes and decode them with ``decode_bytes`` under a per-call decode semaphore; without one
(every local run) the code path is exactly the path-based one.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Final

from photos_search.imageio import decode_bytes, decode_image, decode_thumbnail
from photos_search.sources.base import FetchError, FetchFn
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
FLUSH_MAX_IMAGES: Final = WRITE_BATCH_IMAGES
"""Flush the batcher once this many images are pending, even with few crops (faceless or
failed images add none). The engine pads every flush to the fixed batch, so the embed shape
never changes."""
FLUSH_MAX_AGE_S: Final = WRITE_MAX_DELAY_S
"""Threaded mode: flush pending images older than this even while decoded_q stays busy."""
JOIN_TIMEOUT_S: Final = 30.0

STAGES: Final[tuple[str, ...]] = ("decode", "detect", "align", "embed", "write")
FETCH_STAGES: Final[tuple[str, ...]] = ("fetch", *STAGES)
"""``stage_s`` keys in fetch mode only (local runs keep ``STAGES``)."""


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


@dataclass(frozen=True, slots=True)
class _FetchFailed:
    """A record whose content could not be fetched (pipeline-internal; never cached)."""

    record: ImageRecord
    error: FetchError


def _acquire_polling(sem: threading.BoundedSemaphore, stop: threading.Event) -> bool:
    """Acquire ``sem`` in ``POLL_S`` slices; False (not acquired) once ``stop`` is set."""
    while not stop.is_set():
        if sem.acquire(timeout=POLL_S):
            return True
    return False


def _safe_load(
    record: ImageRecord,
    max_side: int,
    fetch: FetchFn,
    decode_sem: threading.BoundedSemaphore,
    stop: threading.Event,
) -> tuple[DecodeResult | _FetchFailed, float, float]:
    """Fetch then decode one record (DESIGN §4.7). Returns (result, fetch_s, decode_s).

    ``FetchError`` becomes ``_FetchFailed``; any other exception from ``fetch`` propagates (the
    caller turns it into ``PipelineError``). The blob is closed after decode, which releases its
    byte-budget reservation, and at most ``decode_limit`` decodes run at once.
    """
    t = time.perf_counter()
    try:
        blob = fetch(record)
    except FetchError as exc:
        return _FetchFailed(record, exc), time.perf_counter() - t, 0.0
    fetch_s = time.perf_counter() - t
    with blob:
        if not _acquire_polling(decode_sem, stop):
            cancelled = FetchError("cancelled", "cancelled", suppressed=True)
            return _FetchFailed(record, cancelled), fetch_s, 0.0
        t = time.perf_counter()
        try:
            hint = blob.thumb
            if hint is None:
                result: DecodeResult = decode_bytes(record, blob.data, max_side)
            else:  # Tier 1 thumbnail: faces in original pixels (docs/tiered/DESIGN.md §5.2)
                result = decode_thumbnail(record, blob.data, max_side, hint)
        except Exception as exc:  # the decoders should never raise; be defensive
            result = DecodeFailure(record, _err(exc))
        finally:
            decode_sem.release()
        return result, fetch_s, time.perf_counter() - t


def _log_fetch_failure(failed: _FetchFailed) -> None:
    level = logging.DEBUG if failed.error.suppressed else logging.WARNING
    logger.log(level, "%s: %s", failed.record.rel_path, failed.error.message)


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
    fetch: FetchFn | None = None,
    decode_limit: int | None = None,
) -> PipelineStats:
    """Index the records that are not fresh in the cache.

    1. ``split_fresh``, then process todo sequentially (``workers == 0``, §2.4) or with the
       threaded model (§2.2).
    2. ``progress(n_cached)`` is called once up front, then with each completed batch size.
    3. Catches KeyboardInterrupt: sets stop, commits complete images, and returns
       ``PipelineStats(interrupted=True)``.
    4. Re-raises unexpected failures (for example from ``put_many``) as ``PipelineError``.
    Installs no signal handlers. Does not prune (the caller calls ``prune_missing`` first).
    Tests may monkeypatch ``photos_search.pipeline.decode_image`` / ``decode_bytes``.

    ``fetch`` (docs/drive/DESIGN.md §4.7): when set, each todo record is fetched as bytes and
    decoded with ``decode_bytes``; at most ``decode_limit`` (default ``workers``, ignored when
    ``fetch`` is None) decodes run at once. ``FetchError`` is logged (DEBUG when suppressed),
    counted in ``n_fetch_failed`` and never cached, so the record is retried next run.
    """
    if fetch is not None:
        limit = workers if decode_limit is None else decode_limit
        if workers > 0 and limit < 1:
            raise ValueError(f"decode_limit must be >= 1, got {limit}")
    else:
        limit = 0
    t_start = time.perf_counter()
    fresh, todo = index.split_fresh(records)
    if progress is not None and fresh:
        progress(len(fresh))

    stop = stop_event if stop_event is not None else threading.Event()
    if workers > 0 and todo:
        run = _ThreadedRun(
            todo, engine, index, max_side=max_side, workers=workers, batch_size=batch_size,
            progress=progress, stop=stop, fetch=fetch, decode_limit=limit,
        )  # fmt: skip
        run.run()
        return PipelineStats(
            n_total=len(records),
            n_cached=len(fresh),
            n_processed=run.counts["processed"],
            n_errors=run.counts["errors"],
            n_faces=run.counts["faces"],
            elapsed_s=time.perf_counter() - t_start,
            stage_s=run.stage,
            interrupted=stop.is_set(),
            n_fetch_failed=run.n_fetch_failed,
        )
    stage: dict[str, float] = dict.fromkeys(STAGES if fetch is None else FETCH_STAGES, 0.0)
    batcher = EmbedBatcher(engine)
    pending_out: list[ImageFaces] = []
    counts = {"processed": 0, "errors": 0, "faces": 0}
    failure: BaseException | None = None
    n_fetch_failed = 0
    decode_sem = threading.BoundedSemaphore(1)  # sequential fetch mode: one decode at a time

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
            if fetch is None:
                t = time.perf_counter()
                result = _safe_decode(record, max_side)
                stage["decode"] += time.perf_counter() - t
            else:
                loaded, fetch_s, decode_s = _safe_load(record, max_side, fetch, decode_sem, stop)
                stage["fetch"] += fetch_s
                stage["decode"] += decode_s
                if isinstance(loaded, _FetchFailed):
                    if stop.is_set():
                        break  # stopping: discarded, the record stays todo
                    _log_fetch_failure(loaded)
                    n_fetch_failed += 1
                    if progress is not None:
                        progress(1)
                    continue
                result = loaded
            _process_decoded(engine, batcher, result, stage)
            del result
            if batcher.n_crops >= batch_size or batcher.n_images >= FLUSH_MAX_IMAGES:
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
        n_fetch_failed=n_fetch_failed,
    )


def _process_decoded(
    engine: EngineProtocol, batcher: EmbedBatcher, result: DecodeResult, stage: dict[str, float]
) -> None:
    """Detect + align one decode result into ``batcher`` (inference thread; per-file errors)."""
    record = result.record
    if isinstance(result, DecodeFailure):
        logger.warning("%s: %s", record.rel_path, result.error)
        batcher.add_failure(result)
        return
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


class _ThreadedRun:
    """One threaded ``index_records`` run (DESIGN §2.2, ADR-016).

    Threads: feeder (owns the decode pool) -> ``decoded_q`` -> inference -> ``write_q`` -> writer.
    ``inflight`` bounds decoded-but-not-consumed images to ``2 * workers``. End of stream is
    signalled with Events set in ``finally`` blocks; every blocking call polls ``stop``.
    Fetch mode: ``inflight = workers + 2 * decode_limit`` (downloads in flight plus decoded
    images waiting) and ``decoded_q`` holds ``2 * decode_limit``; ``_FetchFailed`` items travel
    through ``decoded_q`` and are counted by the inference thread, never written.
    A ``KeyboardInterrupt`` raised inside a worker thread (e.g. by an engine) is treated like
    Ctrl+C in sequential mode: it sets ``stop`` and is not an error.
    """

    def __init__(
        self,
        todo: Sequence[ImageRecord],
        engine: EngineProtocol,
        index: IndexProtocol,
        *,
        max_side: int,
        workers: int,
        batch_size: int,
        progress: Callable[[int], None] | None,
        stop: threading.Event,
        fetch: FetchFn | None = None,
        decode_limit: int = 0,
    ) -> None:
        self.todo = todo
        self.engine = engine
        self.index = index
        self.max_side = max_side
        self.workers = workers
        self.batch_size = batch_size
        self.progress = progress
        self.stop = stop
        self.fetch = fetch
        self.decoded_q: queue.Queue[DecodeResult | _FetchFailed]
        if fetch is None:
            self.inflight = threading.Semaphore(2 * workers)
            self.decoded_q = queue.Queue(maxsize=2 * workers)
        else:
            self.inflight = threading.Semaphore(workers + 2 * decode_limit)
            self.decoded_q = queue.Queue(maxsize=2 * decode_limit)
            self.decode_sem = threading.BoundedSemaphore(decode_limit)
        self.write_q: queue.Queue[ImageFaces] = queue.Queue(maxsize=4 * batch_size)
        self.decode_done = threading.Event()
        self.infer_done = threading.Event()
        self.errors: list[BaseException] = []
        self.lock = threading.Lock()
        self.stage: dict[str, float] = dict.fromkeys(STAGES if fetch is None else FETCH_STAGES, 0.0)
        self.counts = {"processed": 0, "errors": 0, "faces": 0}
        self.n_fetch_failed = 0
        self._flushed = 0  # images completed by the inference thread (progress source)
        self._reported = 0

    # -- shared helpers ----------------------------------------------------------------------

    def _fail(self, exc: BaseException) -> None:
        if not isinstance(exc, KeyboardInterrupt):
            with self.lock:
                self.errors.append(exc)
        self.stop.set()

    def _put(self, q: queue.Queue[Any], item: Any) -> bool:
        """Polling put; False (item dropped) when ``stop`` is set first."""
        while not self.stop.is_set():
            try:
                q.put(item, timeout=POLL_S)
                return True
            except queue.Full:
                continue
        return False

    # -- threads -----------------------------------------------------------------------------

    def _decode_job(self, record: ImageRecord) -> None:
        handed = False
        try:
            if self.stop.is_set():
                return
            if self.fetch is not None:
                handed = self._fetch_job(record, self.fetch)
                return
            t = time.perf_counter()
            result = _safe_decode(record, self.max_side)
            dt = time.perf_counter() - t
            with self.lock:
                self.stage["decode"] += dt
            handed = self._put(self.decoded_q, result)
        except BaseException as exc:  # defensive: _safe_decode never raises
            self._fail(exc)
        finally:
            if not handed:
                self.inflight.release()

    def _fetch_job(self, record: ImageRecord, fetch: FetchFn) -> bool:
        """Fetch + decode one record (pool thread). Non-FetchError exceptions propagate."""
        loaded, fetch_s, decode_s = _safe_load(
            record, self.max_side, fetch, self.decode_sem, self.stop
        )
        with self.lock:
            self.stage["fetch"] += fetch_s
            self.stage["decode"] += decode_s
        return self._put(self.decoded_q, loaded)

    def _on_fetch_failed(self, failed: _FetchFailed) -> None:
        """Inference thread: log, count and advance progress; never batched or written."""
        _log_fetch_failure(failed)
        with self.lock:
            self.n_fetch_failed += 1
            self._flushed += 1  # progress: this record is done for this run

    def _feeder(self) -> None:
        pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="decode")
        try:
            for record in self.todo:
                acquired = False
                while not self.stop.is_set():
                    if self.inflight.acquire(timeout=POLL_S):
                        acquired = True
                        break
                if not acquired:
                    break
                if self.stop.is_set():
                    self.inflight.release()
                    break
                pool.submit(self._decode_job, record)
        except BaseException as exc:
            self._fail(exc)
        finally:
            pool.shutdown(wait=True, cancel_futures=self.stop.is_set())
            self.decode_done.set()

    def _emit(self, batcher: EmbedBatcher) -> None:
        done = batcher.flush()
        for item in done:
            if not self._put(self.write_q, item):
                return  # stop: the rest stay todo
            with self.lock:
                self._flushed += 1  # count only images actually handed to the writer

    def _inference(self) -> None:
        batcher = EmbedBatcher(self.engine)
        stage: dict[str, float] = {"detect": 0.0, "align": 0.0}
        first_pending_t = 0.0  # when the oldest pending image entered the batcher
        try:
            while not self.stop.is_set():
                pending = batcher.n_images > 0
                try:
                    item = self.decoded_q.get(timeout=IDLE_FLUSH_S if pending else POLL_S)
                except queue.Empty:
                    if pending:
                        self._emit(batcher)  # idle flush (or final flush below)
                    if self.decode_done.is_set() and self.decoded_q.empty():
                        if batcher.n_images:
                            self._emit(batcher)
                        break
                    continue
                self.inflight.release()
                if isinstance(item, _FetchFailed):
                    self._on_fetch_failed(item)
                    del item
                    if batcher.n_images and time.perf_counter() - first_pending_t >= (
                        FLUSH_MAX_AGE_S
                    ):
                        self._emit(batcher)
                    continue
                if batcher.n_images == 0:
                    first_pending_t = time.perf_counter()
                _process_decoded(self.engine, batcher, item, stage)
                del item
                if (
                    batcher.n_crops >= self.batch_size
                    or batcher.n_images >= FLUSH_MAX_IMAGES
                    or time.perf_counter() - first_pending_t >= FLUSH_MAX_AGE_S
                ):
                    self._emit(batcher)
        except BaseException as exc:
            self._fail(exc)
        finally:
            if self.stop.is_set():
                dropped = batcher.discard()
                if dropped:
                    logger.info("discarded %d partially processed images (they stay todo)", dropped)
                while True:  # drain so blocked decode jobs can finish
                    try:
                        self.decoded_q.get_nowait()
                    except queue.Empty:
                        break
                    self.inflight.release()
            with self.lock:
                self.stage["detect"] += stage["detect"]
                self.stage["align"] += stage["align"]
                self.stage["embed"] += batcher.embed_s
            self.infer_done.set()

    def _commit(self, batch: list[ImageFaces]) -> None:
        if not batch:
            return
        t = time.perf_counter()
        self.index.put_many(batch)
        dt = time.perf_counter() - t
        with self.lock:
            self.stage["write"] += dt
            self.counts["processed"] += len(batch)
            self.counts["errors"] += sum(1 for it in batch if it.error is not None)
            self.counts["faces"] += sum(len(it.faces) for it in batch)
        batch.clear()

    def _writer(self) -> None:
        batch: list[ImageFaces] = []
        first_t = 0.0
        try:
            while True:
                try:
                    item = self.write_q.get(timeout=POLL_S)
                except queue.Empty:
                    pass
                else:
                    if not batch:
                        first_t = time.perf_counter()
                    batch.append(item)
                if self.stop.is_set():
                    while True:  # complete images: safe to commit
                        try:
                            batch.append(self.write_q.get_nowait())
                        except queue.Empty:
                            break
                    self._commit(batch)
                    return
                if len(batch) >= WRITE_BATCH_IMAGES or (
                    batch and time.perf_counter() - first_t >= WRITE_MAX_DELAY_S
                ):
                    self._commit(batch)
                if self.infer_done.is_set() and self.write_q.empty():
                    self._commit(batch)
                    return
        except BaseException as exc:  # put_many rolled back; those images stay todo
            self._fail(exc)

    # -- main thread -------------------------------------------------------------------------

    def _report_progress(self) -> None:
        if self.progress is None:
            return
        with self.lock:
            delta = self._flushed - self._reported
            self._reported = self._flushed
        if delta:
            self.progress(delta)

    def run(self) -> None:
        threads = [
            threading.Thread(target=self._feeder, name="feeder", daemon=True),
            threading.Thread(target=self._inference, name="inference", daemon=True),
            threading.Thread(target=self._writer, name="cache-writer", daemon=True),
        ]
        failure: BaseException | None = None
        try:
            for t in threads:  # inside the try: a failed start or Ctrl+C still stops the rest
                t.start()
            while alive := [t for t in threads if t.is_alive()]:
                alive[0].join(POLL_S)  # one poll per iteration: progress every <= POLL_S
                self._report_progress()
            self._report_progress()
        except KeyboardInterrupt:
            self.stop.set()
        except Exception as exc:  # e.g. from the progress callback
            failure = exc
            self.stop.set()
        if self.stop.is_set():
            deadline = time.perf_counter() + JOIN_TIMEOUT_S
            for t in threads:
                if t.ident is None:
                    continue  # never started
                t.join(max(0.0, deadline - time.perf_counter()))  # a 2nd Ctrl+C propagates
            if any(t.is_alive() for t in threads):
                logger.warning("pipeline threads did not stop within %.0f s", JOIN_TIMEOUT_S)
        if failure is None and self.errors:
            failure = self.errors[0]
        if failure is not None:
            raise PipelineError(f"pipeline failed: {_err(failure)}") from failure
