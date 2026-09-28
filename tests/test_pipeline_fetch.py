"""pipeline.index_records(fetch=..., decode_limit=...): the Drive content hook.

docs/drive/DESIGN.md §4.7, §19.1, ADR-026. Uses FakeEngine and a real FaceIndex; the "remote"
files are ``drive:<id>`` records whose bytes a fake FetchFn serves from memory.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import OTHER_A, OTHER_B, OWNER, FakeEngine, assert_db_consistent

from photos_search import pipeline
from photos_search.imageio import decode_bytes as real_decode_bytes
from photos_search.imageio import scan_images
from photos_search.index import FaceIndex
from photos_search.pipeline import STAGES, PipelineError, index_records
from photos_search.sources.base import FetchedBlob, FetchError
from photos_search.types import DecodeResult, ImageRecord, PipelineStats

WATCHDOG_S = 20.0
PIPELINE_THREAD_NAMES = ("feeder", "inference", "cache-writer", "decode")
MODES = pytest.mark.parametrize("workers", [0, 2, 4])


def run(
    records: list[ImageRecord], engine: FakeEngine, index: FaceIndex, **kw: Any
) -> PipelineStats:
    """index_records in a watchdog thread: a hang fails the test instead of the session."""
    kw.setdefault("max_side", 1920)
    kw.setdefault("workers", 0)
    kw.setdefault("batch_size", 4)
    box: dict[str, object] = {}

    def target() -> None:
        try:
            box["stats"] = index_records(records, engine, index, **kw)
        except BaseException as exc:
            box["exc"] = exc

    t = threading.Thread(target=target, name="test-watchdog-runner", daemon=True)
    t.start()
    t.join(WATCHDOG_S)
    if t.is_alive():
        pytest.fail(f"index_records did not return within {WATCHDOG_S:.0f} s (deadlock?)")
    exc = box.get("exc")
    if isinstance(exc, KeyboardInterrupt):
        pytest.fail("KeyboardInterrupt escaped index_records")
    if isinstance(exc, BaseException):
        raise exc
    stats = box["stats"]
    assert isinstance(stats, PipelineStats)
    return stats


def assert_no_pipeline_threads(timeout: float = 5.0) -> None:
    def names() -> list[str]:
        return [
            t.name
            for t in threading.enumerate()
            if t.is_alive() and t.name.startswith(PIPELINE_THREAD_NAMES)
        ]

    deadline = time.monotonic() + timeout
    while names() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert names() == []


class FakeRemote:
    """A thread-safe FetchFn over in-memory bytes, with failure injection and counters."""

    def __init__(self, data: dict[str, bytes]) -> None:
        self.data = data
        self.lock = threading.Lock()
        self.calls: list[str] = []
        self.open_blobs = 0
        self.released = 0
        self.fail: dict[str, BaseException] = {}
        self.before: Callable[[int], None] | None = None
        """Called with the 1-based call number before serving (test synchronisation)."""

    def _release(self) -> None:
        with self.lock:
            self.open_blobs -= 1
            self.released += 1

    def __call__(self, record: ImageRecord) -> FetchedBlob:
        sid = str(record.path)
        with self.lock:
            self.calls.append(sid)
            n = len(self.calls)
        if self.before is not None:
            self.before(n)
        exc = self.fail.get(sid)
        if exc is not None:
            raise exc
        with self.lock:
            self.open_blobs += 1
        return FetchedBlob(self.data[sid], self._release)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / ".cache" / "index.sqlite3"


@pytest.fixture
def corpus(tmp_path: Path, image_factory: Callable[..., Path]) -> Path:
    image_factory("owner.png", [(OWNER, (40, 40, 140, 140))])
    image_factory("group.jpg", [(OWNER, (10, 10, 90, 90)), (OTHER_A, (150, 20, 250, 120))])
    image_factory("sub/other.webp", [(OTHER_B, (60, 60, 160, 160))])
    image_factory("sub/none.png", [])
    for i in range(6):
        image_factory(f"many/{i}.png", [(OTHER_A, (20 + i, 20, 120 + i, 120))])
    (tmp_path / "inputs" / "empty.jpg").write_bytes(b"")
    return tmp_path / "inputs"


def to_drive(local: list[ImageRecord]) -> tuple[list[ImageRecord], dict[str, bytes]]:
    """Drive-style records (``drive:<id>``, mtime 0, md5 version key) for local files."""
    records: list[ImageRecord] = []
    data: dict[str, bytes] = {}
    for i, r in enumerate(local):
        blob = r.path.read_bytes()
        md5 = hashlib.md5(blob, usedforsecurity=False).hexdigest()
        rec = ImageRecord(
            Path(f"drive:1File{i:08d}"), f"drive/Trip__1RootFol/{r.rel_path}", len(blob), 0,
            f"md5:{md5}",
        )  # fmt: skip
        records.append(rec)
        data[str(rec.path)] = blob
    return records, data


@MODES
def test_fetch_results_equal_local_results(
    corpus: Path, tmp_path: Path, fake_engine: FakeEngine, workers: int
) -> None:
    local = scan_images(corpus)
    drive, data = to_drive(local)
    remote = FakeRemote(data)
    with FaceIndex(tmp_path / "local.sqlite3", fake_engine.model_fingerprint) as li:
        s_local = run(local, fake_engine, li, workers=workers)
        fm_local = li.load_face_matrix(local)
    progress: list[int] = []
    with FaceIndex(tmp_path / "drive.sqlite3", fake_engine.model_fingerprint) as di:
        s_drive = run(
            drive, fake_engine, di, workers=workers, fetch=remote, progress=progress.append
        )
        fm_drive = di.load_face_matrix(drive)
        assert di.split_fresh(drive) == (drive, [])
    assert sum(progress) == len(drive)
    assert remote.open_blobs == 0 and remote.released == len(drive)
    assert sorted(remote.calls) == sorted(data)
    assert (s_drive.n_processed, s_drive.n_errors, s_drive.n_faces) == (
        s_local.n_processed,
        s_local.n_errors,
        s_local.n_faces,
    )
    assert s_drive.n_fetch_failed == 0
    assert list(s_drive.stage_s) == ["fetch", *STAGES]
    assert fm_drive.indexed.all()
    assert fm_drive.n_faces.tolist() == fm_local.n_faces.tolist()
    assert fm_drive.errors == fm_local.errors
    assert fm_drive.face_image.tolist() == fm_local.face_image.tolist()
    np.testing.assert_array_equal(fm_drive.embeddings, fm_local.embeddings)
    np.testing.assert_array_equal(fm_drive.bboxes, fm_local.bboxes)


@pytest.mark.parametrize("workers", [0, 3])
def test_fetch_none_is_the_path_based_code(
    corpus: Path, db_path: Path, fake_engine: FakeEngine, monkeypatch: pytest.MonkeyPatch,
    workers: int,
) -> None:  # fmt: skip
    calls = {"image": 0, "bytes": 0}
    real_decode_image = pipeline.decode_image

    def spy_image(record: ImageRecord, max_side: int) -> DecodeResult:
        calls["image"] += 1
        return real_decode_image(record, max_side)

    def spy_bytes(*a: Any, **k: Any) -> DecodeResult:
        calls["bytes"] += 1
        raise AssertionError("decode_bytes must not run without fetch")

    runs: list[pipeline._ThreadedRun] = []
    real_init = pipeline._ThreadedRun.__init__

    def init(self: pipeline._ThreadedRun, *a: Any, **k: Any) -> None:
        real_init(self, *a, **k)
        runs.append(self)

    monkeypatch.setattr(pipeline, "decode_image", spy_image)
    monkeypatch.setattr(pipeline, "decode_bytes", spy_bytes)
    monkeypatch.setattr(pipeline._ThreadedRun, "__init__", init)
    records = scan_images(corpus)
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run(records, fake_engine, idx, workers=workers, decode_limit=1)
    assert calls == {"image": len(records), "bytes": 0}
    assert list(stats.stage_s) == list(STAGES)
    assert stats.n_fetch_failed == 0
    if workers:
        (r,) = runs
        assert r.decoded_q.maxsize == 2 * workers
        assert r.inflight._value == 2 * workers  # type: ignore[attr-defined]
        assert r.write_q.maxsize == 4 * 4
    else:
        assert runs == []


@pytest.mark.parametrize(("workers", "limit"), [(4, None), (4, 1), (2, 3)])
def test_fetch_mode_queue_bounds(
    corpus: Path, db_path: Path, fake_engine: FakeEngine, monkeypatch: pytest.MonkeyPatch,
    workers: int, limit: int | None,
) -> None:  # fmt: skip
    runs: list[pipeline._ThreadedRun] = []
    real_init = pipeline._ThreadedRun.__init__

    def init(self: pipeline._ThreadedRun, *a: Any, **k: Any) -> None:
        real_init(self, *a, **k)
        runs.append(self)

    monkeypatch.setattr(pipeline._ThreadedRun, "__init__", init)
    drive, data = to_drive(scan_images(corpus))
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        run(drive, fake_engine, idx, workers=workers, fetch=FakeRemote(data), decode_limit=limit)
    (r,) = runs
    dl = workers if limit is None else limit
    assert r.decoded_q.maxsize == 2 * dl
    assert r.inflight._value == workers + 2 * dl  # type: ignore[attr-defined]


@MODES
def test_fetch_failures_are_counted_logged_and_not_cached(
    corpus: Path, db_path: Path, fake_engine: FakeEngine, caplog: pytest.LogCaptureFixture,
    workers: int,
) -> None:  # fmt: skip
    drive, data = to_drive(scan_images(corpus))
    remote = FakeRemote(data)
    failing = [drive[1], drive[4], drive[7]]
    for r in failing:
        remote.fail[str(r.path)] = FetchError("download_quota_exceeded", "quota exceeded")
    progress: list[int] = []
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        with caplog.at_level(logging.DEBUG, logger="photos_search.pipeline"):
            stats = run(drive, fake_engine, idx, workers=workers, fetch=remote,
                        progress=progress.append)  # fmt: skip
        assert stats.n_fetch_failed == 3
        assert stats.n_processed == len(drive) - 3
        assert stats.interrupted is False
        assert sum(progress) == len(drive)
        warned = [r for r in caplog.records if r.levelno == logging.WARNING]
        for r in failing:
            assert any(w.getMessage() == f"{r.rel_path}: quota exceeded" for w in warned)
        assert idx.split_fresh(drive)[1] == failing  # never cached: retried next run
        assert not idx.load_face_matrix(failing).indexed.any()

        remote.fail.clear()
        remote.calls.clear()
        again = run(drive, fake_engine, idx, workers=workers, fetch=remote)
        assert (again.n_cached, again.n_processed, again.n_fetch_failed) == (len(drive) - 3, 3, 0)
        assert sorted(remote.calls) == sorted(str(r.path) for r in failing)
        assert idx.split_fresh(drive)[1] == []
    assert remote.open_blobs == 0
    assert_db_consistent(db_path)


@MODES
def test_suppressed_fetch_errors_log_at_debug(
    corpus: Path, db_path: Path, fake_engine: FakeEngine, caplog: pytest.LogCaptureFixture,
    workers: int,
) -> None:  # fmt: skip
    """Breaker path: once open, every fetch fails fast with a suppressed FetchError."""
    drive, data = to_drive(scan_images(corpus))
    remote = FakeRemote(data)
    first = drive[0]
    remote.fail[str(first.path)] = FetchError("invalid_key", "the key is not valid")
    for r in drive[1:]:
        remote.fail[str(r.path)] = FetchError(
            "invalid_key", "not downloaded: the key is not valid", suppressed=True
        )
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        with caplog.at_level(logging.DEBUG, logger="photos_search.pipeline"):
            stats = run(drive, fake_engine, idx, workers=workers, fetch=remote)
        assert stats.n_fetch_failed == len(drive)
        assert stats.n_processed == 0
        assert idx.split_fresh(drive)[1] == drive
    ours = [r for r in caplog.records if r.name == "photos_search.pipeline"]
    warnings = [r.getMessage() for r in ours if r.levelno >= logging.WARNING]
    assert warnings == [f"{first.rel_path}: the key is not valid"]
    debug = [r for r in ours if r.levelno == logging.DEBUG and "not downloaded" in r.getMessage()]
    assert len(debug) == len(drive) - 1
    assert fake_engine.detect_calls == 0


@pytest.mark.parametrize("workers", [0, 2, 4])
def test_non_fetch_error_becomes_pipeline_error(
    corpus: Path, db_path: Path, fake_engine: FakeEngine, workers: int
) -> None:
    drive, data = to_drive(scan_images(corpus))
    remote = FakeRemote(data)
    remote.fail[str(drive[2].path)] = RuntimeError("boom")
    with (
        FaceIndex(db_path, fake_engine.model_fingerprint) as idx,
        pytest.raises(PipelineError, match="RuntimeError: boom"),
    ):
        run(drive, fake_engine, idx, workers=workers, fetch=remote)
    assert_no_pipeline_threads()
    assert remote.open_blobs == 0
    assert_db_consistent(db_path)


@MODES
def test_stop_mid_fetch_then_resume(
    corpus: Path, db_path: Path, fake_engine: FakeEngine, workers: int
) -> None:
    drive, data = to_drive(scan_images(corpus))
    remote = FakeRemote(data)
    stop = threading.Event()

    def before(n: int) -> None:
        if n == 3:
            stop.set()  # Ctrl+C while a download is in flight
            raise FetchError("cancelled", "cancelled", suppressed=True)

    remote.before = before
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run(drive, fake_engine, idx, workers=workers, fetch=remote, stop_event=stop)
        assert stats.interrupted is True
        assert stats.n_fetch_failed == 0  # discarded while stopping
        assert stats.n_processed < len(drive)
        assert_no_pipeline_threads()
        remote.before = None
        again = run(drive, fake_engine, idx, workers=workers, fetch=remote)
        assert again.interrupted is False
        assert again.n_cached + again.n_processed == len(drive)
        assert idx.split_fresh(drive)[1] == []
    assert remote.open_blobs == 0
    assert_db_consistent(db_path)


@pytest.mark.parametrize("workers", [0, 2, 4])
def test_keyboard_interrupt_in_fetch_is_a_stop(
    corpus: Path, db_path: Path, fake_engine: FakeEngine, workers: int
) -> None:
    drive, data = to_drive(scan_images(corpus))
    remote = FakeRemote(data)
    remote.fail[str(drive[3].path)] = KeyboardInterrupt()
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run(drive, fake_engine, idx, workers=workers, fetch=remote)
        assert stats.interrupted is True
        assert idx.split_fresh(drive)[1]  # the rest stays todo
    assert_no_pipeline_threads()


def test_stop_while_waiting_for_decode_slot(
    corpus: Path, db_path: Path, fake_engine: FakeEngine, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:  # fmt: skip
    """Downloads that finished while another decode holds the only slot are cancelled."""
    drive, data = to_drive(scan_images(corpus))
    remote = FakeRemote(data)
    stop = threading.Event()
    waiting = threading.Event()

    def before(n: int) -> None:
        if n >= 2:
            waiting.set()

    decodes: list[str] = []

    def slow_decode(record: ImageRecord, blob: bytes, max_side: int, **k: Any) -> DecodeResult:
        decodes.append(str(record.path))
        waiting.wait(5)
        time.sleep(0.15)  # the other pool threads are now blocked on the decode semaphore
        stop.set()
        time.sleep(0.25)
        return real_decode_bytes(record, blob, max_side, **k)

    remote.before = before
    monkeypatch.setattr(pipeline, "decode_bytes", slow_decode)
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        with caplog.at_level(logging.DEBUG, logger="photos_search.pipeline"):
            stats = run(drive, fake_engine, idx, workers=4, decode_limit=1, fetch=remote,
                        stop_event=stop)  # fmt: skip
        assert stats.interrupted is True
        assert stats.n_fetch_failed == 0
        assert idx.split_fresh(drive)[1]  # the cancelled items stay todo
    # Only the decode that held the slot ran: the fetched blobs waiting for the slot were
    # cancelled by stop instead of being decoded after it (a stop-blind acquire decodes them).
    assert len(decodes) == 1, decodes
    assert len(remote.calls) >= 2  # at least one other blob really was waiting
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING and "cancel" in r.msg]
    assert remote.open_blobs == 0  # blobs of cancelled items were released
    assert_no_pipeline_threads()


@pytest.mark.parametrize(("workers", "limit"), [(4, 1), (4, 2), (6, 3)])
def test_decode_limit_is_respected(
    corpus: Path, db_path: Path, fake_engine: FakeEngine, monkeypatch: pytest.MonkeyPatch,
    workers: int, limit: int,
) -> None:  # fmt: skip
    drive, data = to_drive(scan_images(corpus))
    remote = FakeRemote(data)
    lock = threading.Lock()
    state = {"now": 0, "max": 0, "fetch_now": 0, "fetch_max": 0}

    def slow_fetch(record: ImageRecord) -> FetchedBlob:
        with lock:
            state["fetch_now"] += 1
            state["fetch_max"] = max(state["fetch_max"], state["fetch_now"])
        try:
            time.sleep(0.02)
            return remote(record)
        finally:
            with lock:
                state["fetch_now"] -= 1

    # The first ``limit`` decodes wait for each other, so the pipeline must run exactly
    # ``limit`` at once to get past them (a limit that is too low times out the barrier and
    # fails the run; one that is too high shows up in ``state["max"]``).
    barrier = threading.Barrier(limit, timeout=5)
    started = {"n": 0}

    def counting_decode(record: ImageRecord, blob: bytes, max_side: int, **k: Any) -> DecodeResult:
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
            started["n"] += 1
            first = started["n"] <= limit
        try:
            if first:
                barrier.wait()
            time.sleep(0.03)
            return real_decode_bytes(record, blob, max_side, **k)
        finally:
            with lock:
                state["now"] -= 1

    monkeypatch.setattr(pipeline, "decode_bytes", counting_decode)
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run(drive, fake_engine, idx, workers=workers, decode_limit=limit, fetch=slow_fetch)
    assert stats.n_processed == len(drive)
    assert not barrier.broken  # the first ``limit`` decodes really ran together
    assert state["max"] == limit
    assert state["fetch_max"] <= workers
    if limit < workers:
        assert state["fetch_max"] > limit  # downloads overlap beyond the decode limit
    assert remote.open_blobs == 0


def test_sequential_fetch_decodes_one_at_a_time(
    corpus: Path, db_path: Path, fake_engine: FakeEngine
) -> None:
    drive, data = to_drive(scan_images(corpus))
    remote = FakeRemote(data)
    seen_open: list[int] = []

    def before(n: int) -> None:
        seen_open.append(remote.open_blobs)

    remote.before = before
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run(drive, fake_engine, idx, workers=0, decode_limit=8, fetch=remote)
    assert stats.n_processed == len(drive)
    assert set(seen_open) == {0}  # each blob is released before the next fetch


@pytest.mark.parametrize("workers", [0, 2])
def test_decode_bytes_exception_is_a_cached_decode_failure(
    corpus: Path, db_path: Path, fake_engine: FakeEngine, monkeypatch: pytest.MonkeyPatch,
    workers: int,
) -> None:  # fmt: skip
    drive, data = to_drive(scan_images(corpus))

    def broken(*a: Any, **k: Any) -> DecodeResult:
        raise OSError("disk on fire\nsecond line")

    monkeypatch.setattr(pipeline, "decode_bytes", broken)
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run(drive, fake_engine, idx, workers=workers, fetch=FakeRemote(data))
        assert stats.n_errors == len(drive)
        fm = idx.load_face_matrix(drive)
        assert set(fm.errors) == {"OSError: disk on fire"}


def test_invalid_decode_limit(corpus: Path, db_path: Path, fake_engine: FakeEngine) -> None:
    drive, data = to_drive(scan_images(corpus))
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        with pytest.raises(ValueError, match="decode_limit"):
            index_records(drive, fake_engine, idx, max_side=1920, workers=2, batch_size=4,
                          fetch=FakeRemote(data), decode_limit=0)  # fmt: skip
        # Ignored without fetch, and in sequential mode.
        run(scan_images(corpus), fake_engine, idx, workers=2, decode_limit=0)
        run(drive, fake_engine, idx, workers=0, decode_limit=0, fetch=FakeRemote(data))


def test_pending_image_is_flushed_while_fetch_failures_stream(
    corpus: Path, db_path: Path, fake_engine: FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A steady stream of fetch failures must not hold a decoded image past FLUSH_MAX_AGE_S."""
    drive, data = to_drive(scan_images(corpus))
    good = drive[0]
    bad = [
        ImageRecord(Path(f"drive:1Bad{i:08d}"), f"drive/Trip__1RootFol/bad/{i:03d}.jpg", 1, 0, "x")
        for i in range(80)
    ]
    remote = FakeRemote(data)
    for r in bad:
        remote.fail[str(r.path)] = FetchError("server_error", "server errors")

    def before(n: int) -> None:
        if n > 1:
            time.sleep(0.02)  # below IDLE_FLUSH_S, so decoded_q never idles

    remote.before = before
    flushes: list[tuple[float, int]] = []
    real_flush = pipeline.EmbedBatcher.flush

    def spy_flush(self: pipeline.EmbedBatcher) -> list[Any]:
        flushes.append((time.perf_counter(), self.n_images))
        return real_flush(self)

    monkeypatch.setattr(pipeline.EmbedBatcher, "flush", spy_flush)
    t0 = time.perf_counter()
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run([good, *bad], fake_engine, idx, workers=1, fetch=remote)
    t_end = time.perf_counter()
    assert (stats.n_processed, stats.n_fetch_failed) == (1, 80)
    first = next(t for t, n in flushes if n)
    assert first - t0 < t_end - t0 - 0.2  # flushed well before the stream ended
