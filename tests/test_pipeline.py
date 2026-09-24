"""pipeline.py (sequential mode) with FakeEngine and a real FaceIndex (DESIGN §2.4, §5.2)."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    OTHER_A,
    OTHER_B,
    OWNER,
    POISON,
    FakeEngine,
    FakeIdentity,
    assert_db_consistent,
    draw_faces,
    identity_for_seed,
    record_for,
    save_image,
)

from photos_search.imageio import decode_image, scan_images
from photos_search.index import FaceIndex
from photos_search.pipeline import (
    FLUSH_MAX_AGE_S,
    FLUSH_MAX_IMAGES,
    WRITE_BATCH_IMAGES,
    EmbedBatcher,
    PipelineError,
    detect_and_align,
    index_records,
    process_image,
)
from photos_search.types import DecodedImage, DecodeFailure, ImageFaces, PipelineStats


@pytest.fixture
def inputs(tmp_path: Path) -> Path:
    return tmp_path / "inputs"


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / ".cache" / "index.sqlite3"


@pytest.fixture
def corpus(
    inputs: Path,
    image_factory: Callable[..., Path],
    bad_file_factory: Callable[[str, str], Path],
) -> dict[str, int]:
    """Files and their expected face counts (-1 = error)."""
    image_factory("owner.png", [(OWNER, (40, 40, 140, 140))])
    image_factory("group.png", [(OWNER, (10, 10, 90, 90)), (OTHER_A, (150, 20, 250, 120))])
    image_factory("sub/other.jpg", [(OTHER_B, (60, 60, 160, 160))])
    image_factory("sub/empty.png", [])
    image_factory(
        "three.webp",
        [(OWNER, (5, 5, 60, 60)), (OTHER_A, (100, 5, 160, 60)), (OTHER_B, (200, 5, 260, 60))],
    )
    image_factory("sub/deep/x.png", [(OTHER_A, (30, 30, 130, 130))])
    bad_file_factory("broken/zero.jpg", "zero")
    bad_file_factory("broken/garbage.png", "garbage")
    return {
        "owner.png": 1,
        "group.png": 2,
        "sub/other.jpg": 1,
        "sub/empty.png": 0,
        "three.webp": 3,
        "sub/deep/x.png": 1,
        "broken/zero.jpg": -1,
        "broken/garbage.png": -1,
    }


WATCHDOG_S = 20.0
PIPELINE_THREAD_NAMES = ("feeder", "inference", "cache-writer", "decode")
WORKERS = pytest.mark.parametrize("workers", [0, 4])


def run(records, engine, index, **kw) -> PipelineStats:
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
    if isinstance(exc, KeyboardInterrupt):  # must never escape index_records
        pytest.fail("KeyboardInterrupt escaped index_records")
    if isinstance(exc, BaseException):
        raise exc
    stats = box["stats"]
    assert isinstance(stats, PipelineStats)
    return stats


def pipeline_threads() -> list[str]:
    return [
        t.name
        for t in threading.enumerate()
        if t.is_alive() and t.name.startswith(PIPELINE_THREAD_NAMES)
    ]


def assert_no_pipeline_threads(timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while pipeline_threads() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert pipeline_threads() == []


@WORKERS
def test_first_and_second_run(
    inputs: Path, db_path: Path, corpus: dict[str, int], fake_engine: FakeEngine, workers: int
) -> None:
    records = scan_images(inputs)
    assert len(records) == len(corpus)
    progress: list[int] = []
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run(records, fake_engine, idx, progress=progress.append, workers=workers)
        assert isinstance(stats, PipelineStats)
        assert stats.interrupted is False
        assert stats.n_total == len(corpus)
        assert stats.n_cached == 0
        assert stats.n_processed == len(corpus)
        assert stats.n_errors == 2
        assert stats.n_faces == sum(n for n in corpus.values() if n > 0)
        assert stats.elapsed_s >= 0
        assert {"decode", "detect", "align", "embed", "write"} <= set(stats.stage_s)
        assert sum(progress) == len(corpus)

        fm = idx.load_face_matrix(records)
        assert fm.indexed.all()
        by_rel = {r.rel_path: i for i, r in enumerate(fm.records)}
        for rel, n in corpus.items():
            i = by_rel[rel]
            if n < 0:
                assert fm.errors[i], rel
                assert fm.n_faces[i] == 0
            else:
                assert fm.errors[i] is None, rel
                assert fm.n_faces[i] == n, rel
        owner_emb = fake_engine.identities[OWNER].embedding
        i_owner = by_rel["owner.png"]
        row = int(np.flatnonzero(fm.face_image == i_owner)[0])
        np.testing.assert_allclose(fm.embeddings[row], owner_emb, atol=1e-4)
        np.testing.assert_allclose(fm.bboxes[row], [40, 40, 140, 140], atol=1.5)

        # Every crop embedded exactly once; sequential mode batches across images.
        assert sum(fake_engine.embed_calls) == stats.n_faces
        if workers == 0:
            assert 0 < len(fake_engine.embed_calls) < sum(1 for n in corpus.values() if n > 0)

        # Second run: everything cached, nothing decoded or detected.
        calls_before = fake_engine.detect_calls
        progress2: list[int] = []
        stats2 = run(records, fake_engine, idx, progress=progress2.append, workers=workers)
        assert stats2.n_cached == len(corpus)
        assert stats2.n_processed == 0
        assert stats2.n_errors == 0
        assert fake_engine.detect_calls == calls_before
        assert sum(progress2) == len(corpus)
    assert_db_consistent(db_path)


@WORKERS
def test_changed_file_is_reprocessed(
    inputs: Path,
    db_path: Path,
    image_factory: Callable[..., Path],
    fake_engine: FakeEngine,
    workers: int,
) -> None:
    image_factory("a.png", [(OWNER, (40, 40, 140, 140))])
    image_factory("b.png", [])
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        run(scan_images(inputs), fake_engine, idx, workers=workers)
        image_factory("b.png", [(OTHER_A, (10, 10, 110, 110))], size=(330, 240))
        records = scan_images(inputs)
        stats = run(records, fake_engine, idx, workers=workers)
        assert (stats.n_cached, stats.n_processed) == (1, 1)
        assert idx.load_face_matrix(records).n_faces.tolist() == [1, 1]


@WORKERS
def test_downscaled_bboxes_in_original_coordinates(
    inputs: Path,
    db_path: Path,
    image_factory: Callable[..., Path],
    fake_engine: FakeEngine,
    workers: int,
) -> None:
    image_factory("big.png", [(OWNER, (200, 100, 600, 500))], size=(1600, 1200))
    records = scan_images(inputs)
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        run(records, fake_engine, idx, max_side=400, workers=workers)
        fm = idx.load_face_matrix(records)
    assert fm.n_faces.tolist() == [1]
    np.testing.assert_allclose(fm.bboxes[0], [200, 100, 600, 500], atol=8)
    assert fm.min_side[0] == pytest.approx(400, abs=10)


@WORKERS
def test_detector_failure_is_per_file_error(
    inputs: Path,
    db_path: Path,
    image_factory: Callable[..., Path],
    fake_engine: FakeEngine,
    workers: int,
) -> None:
    image_factory("a.png", [(OWNER, (40, 40, 140, 140))])
    image_factory("poison.png", [(POISON, (40, 40, 140, 140))])
    image_factory("z.png", [(OTHER_A, (40, 40, 140, 140))])
    records = scan_images(inputs)
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run(records, fake_engine, idx, workers=workers)
        assert stats.n_errors == 1
        assert stats.interrupted is False
        fm = idx.load_face_matrix(records)
    assert fm.indexed.all()
    assert fm.errors[0] is None and fm.errors[2] is None
    assert fm.errors[1]
    assert fm.n_faces.tolist() == [1, 0, 1]


@WORKERS
def test_keyboard_interrupt_mid_run_then_resume(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path], workers: int
) -> None:
    for i in range(8):
        image_factory(f"img{i}.png", [(OWNER if i % 2 else OTHER_A, (20, 20, 120, 120))])
    records = scan_images(inputs)
    engine = FakeEngine.with_colors(raise_on_detect_call=4, exc_factory=KeyboardInterrupt)
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        stats = run(records, engine, idx, batch_size=1, workers=workers)
        assert stats.interrupted is True
        assert stats.n_processed < len(records)
        fresh, todo = idx.split_fresh(records)
    assert_db_consistent(db_path)
    assert len(fresh) >= 1
    assert len(todo) >= 1
    assert sorted(fresh + todo, key=lambda r: r.rel_path) == records
    # Only complete images were committed.
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        fm = idx.load_face_matrix(fresh)
        assert fm.n_faces.tolist() == [1] * len(fresh)

        engine2 = FakeEngine.with_colors()
        stats2 = run(records, engine2, idx, batch_size=1, workers=workers)
        assert stats2.interrupted is False
        assert stats2.n_cached == len(fresh)
        assert stats2.n_processed == len(todo)
        assert engine2.detect_calls == len(todo)
        assert idx.split_fresh(records) == (records, [])
    assert_db_consistent(db_path)


@WORKERS
def test_stop_event_preset(
    inputs: Path,
    db_path: Path,
    image_factory: Callable[..., Path],
    fake_engine: FakeEngine,
    workers: int,
) -> None:
    for i in range(3):
        image_factory(f"img{i}.png", [(OWNER, (20, 20, 120, 120))])
    records = scan_images(inputs)
    stop = threading.Event()
    stop.set()
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run(records, fake_engine, idx, stop_event=stop, workers=workers)
        assert stats.interrupted is True
        assert stats.n_processed == 0
        assert idx.split_fresh(records) == ([], records)


def test_stop_from_progress_callback(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path], fake_engine: FakeEngine
) -> None:
    for i in range(6):
        image_factory(f"img{i}.png", [(OWNER, (20, 20, 120, 120))])
    records = scan_images(inputs)
    stop = threading.Event()
    seen: list[int] = []

    def progress(n: int) -> None:
        seen.append(n)
        if sum(seen) >= 2:
            stop.set()

    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run(records, fake_engine, idx, stop_event=stop, progress=progress, batch_size=1)
        assert stats.interrupted is True
        _fresh, todo = idx.split_fresh(records)
        assert len(todo) >= 1
    assert_db_consistent(db_path)


@WORKERS
def test_empty_records(db_path: Path, fake_engine: FakeEngine, workers: int) -> None:
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run([], fake_engine, idx, workers=workers)
    assert (stats.n_total, stats.n_processed, stats.interrupted) == (0, 0, False)


# --- stage functions --------------------------------------------------------------------------


def _decoded(tmp_path: Path, faces, size=(320, 240)) -> DecodedImage:
    p = save_image(draw_faces(size, faces), tmp_path / f"d{len(list(tmp_path.iterdir()))}.png")
    d = decode_image(record_for(p, tmp_path), 1920)
    assert isinstance(d, DecodedImage)
    return d


def test_detect_and_align(tmp_path: Path, fake_engine: FakeEngine) -> None:
    d = _decoded(tmp_path, [(OWNER, (10, 10, 90, 90)), (OTHER_A, (150, 20, 250, 120))])
    dets, crops = detect_and_align(fake_engine, d)
    assert len(dets) == len(crops) == 2
    for c in crops:
        assert c.shape == (112, 112, 3) and c.dtype == np.uint8


def test_process_image(tmp_path: Path) -> None:
    hi = identity_for_seed(1, det_score=0.95)
    lo = identity_for_seed(2, det_score=0.7)
    engine = FakeEngine.with_colors(
        {
            OWNER: FakeIdentity(hi.embedding, hi.flip_embedding, 0.7),
            OTHER_A: FakeIdentity(lo.embedding, lo.flip_embedding, 0.95),
        }
    )
    d = _decoded(tmp_path, [(OWNER, (10, 10, 90, 90)), (OTHER_A, (150, 20, 250, 120))])
    out = process_image(engine, d)
    assert isinstance(out, ImageFaces)
    assert out.error is None
    assert (out.width, out.height) == (320, 240)
    assert [f.det_score for f in out.faces] == [0.95, 0.7]  # det_score descending
    np.testing.assert_allclose(out.faces[0].embedding, lo.embedding, atol=1e-6)

    failure = DecodeFailure(record=d.record, error="boom")
    bad = process_image(engine, failure)
    assert bad.error == "boom"
    assert bad.faces == ()


def test_embed_batcher(tmp_path: Path, fake_engine: FakeEngine) -> None:
    b = EmbedBatcher(fake_engine)
    assert (b.n_crops, b.n_images) == (0, 0)
    d1 = _decoded(tmp_path, [(OWNER, (10, 10, 90, 90)), (OTHER_A, (150, 20, 250, 120))])
    d2 = _decoded(tmp_path, [])
    d3 = _decoded(tmp_path, [(OTHER_B, (10, 10, 90, 90))])
    b.add(d1, *detect_and_align(fake_engine, d1))
    b.add_failure(DecodeFailure(record=d2.record, error="nope"))
    b.add(d2, *detect_and_align(fake_engine, d2))
    b.add(d3, *detect_and_align(fake_engine, d3))
    assert b.n_crops == 3
    assert b.n_images == 4
    calls = len(fake_engine.embed_calls)
    out = b.flush()
    assert len(fake_engine.embed_calls) == calls + 1  # one embed call for all pending crops
    assert [o.record for o in out] == [d1.record, d2.record, d2.record, d3.record]
    assert [len(o.faces) for o in out] == [2, 0, 0, 1]
    assert out[1].error == "nope"
    np.testing.assert_allclose(
        out[3].faces[0].embedding, fake_engine.identities[OTHER_B].embedding, atol=1e-6
    )
    assert (b.n_crops, b.n_images) == (0, 0)
    assert b.flush() == []
    b.add(d3, *detect_and_align(fake_engine, d3))
    assert b.discard() == 1
    assert (b.n_crops, b.n_images) == (0, 0)


class InterruptingIndex:
    """Delegates to a real FaceIndex; ``put_many`` call number ``on_call`` is interrupted by a
    KeyboardInterrupt raised INSIDE the real transaction (while encoding the last face)."""

    def __init__(self, inner: FaceIndex, on_call: int) -> None:
        self._inner = inner
        self._on_call = on_call
        self.put_calls: list[int] = []
        self.committed: list[str] = []

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    @property
    def model_fingerprint(self) -> str:
        return self._inner.model_fingerprint

    def put_many(self, items) -> None:
        self.put_calls.append(len(items))
        if len(self.put_calls) != self._on_call:
            self._inner.put_many(items)
            self.committed += [i.record.rel_path for i in items]
            return
        import photos_search.index as index_mod

        real = index_mod.encode_array
        n_calls = [0]
        total = 2 * sum(len(i.faces) for i in items)  # kps + embedding per face

        def encode(arr):
            n_calls[0] += 1
            if n_calls[0] >= total:
                raise KeyboardInterrupt
            return real(arr)

        index_mod.encode_array = encode
        try:
            self._inner.put_many(items)
        finally:
            index_mod.encode_array = real


@pytest.mark.parametrize("on_call", [1, 2])
def test_keyboard_interrupt_inside_put_many(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path], on_call: int
) -> None:
    from photos_search.pipeline import WRITE_BATCH_IMAGES

    n = WRITE_BATCH_IMAGES + 6
    for i in range(n):
        image_factory(f"img{i:03d}.png", [(OWNER, (4, 4, 40, 40))], size=(48, 48))
    records = scan_images(inputs)
    engine = FakeEngine.with_colors()
    with FaceIndex(db_path, engine.model_fingerprint) as real:
        wrapped = InterruptingIndex(real, on_call)
        stats = run(records, engine, wrapped, batch_size=1)
        assert stats.interrupted is True
        assert len(wrapped.put_calls) >= on_call
        fresh, todo = real.split_fresh(records)
    assert_db_consistent(db_path)
    assert len(todo) >= 1
    # Exactly the images whose put_many committed are fresh; the interrupted batch rolled back.
    assert sorted(r.rel_path for r in fresh) == sorted(wrapped.committed)
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        engine2 = FakeEngine.with_colors()
        stats2 = run(records, engine2, idx, batch_size=1)
        assert stats2.interrupted is False
        assert stats2.n_cached == len(fresh)
        assert stats2.n_processed == len(todo)
        assert engine2.detect_calls == len(todo)  # committed images are not reprocessed
        assert idx.split_fresh(records) == (records, [])
    assert_db_consistent(db_path)


# --- threaded mode (DESIGN §2.2-2.6, ADR-016) ---------------------------------------------------


def _many(image_factory: Callable[..., Path], n: int) -> None:
    colors = [OWNER, OTHER_A, OTHER_B]
    for i in range(n):
        faces = [(colors[i % 3], (4, 4, 40, 40))]
        if i % 4 == 0:
            faces.append((colors[(i + 1) % 3], (44, 4, 80, 40)))
        if i % 7 == 3:
            faces = []
        image_factory(f"img{i:03d}.png", faces, size=(96, 48))


def test_modes_produce_identical_cache(
    tmp_path: Path,
    inputs: Path,
    corpus: dict[str, int],
    image_factory: Callable[..., Path],
) -> None:
    _many(image_factory, 30)
    records = scan_images(inputs)
    mats = {}
    for workers in (0, 4):
        engine = FakeEngine.with_colors()
        db = tmp_path / f"w{workers}" / "index.sqlite3"
        with FaceIndex(db, engine.model_fingerprint) as idx:
            stats = run(records, engine, idx, workers=workers, batch_size=5)
            assert stats.n_processed == len(records)
            mats[workers] = idx.load_face_matrix(records)
        assert_db_consistent(db)
    a, b = mats[0], mats[4]
    assert a.records == b.records
    assert a.indexed.tolist() == b.indexed.tolist()
    assert a.n_faces.tolist() == b.n_faces.tolist()
    assert a.errors == b.errors
    assert a.face_image.tolist() == b.face_image.tolist()
    np.testing.assert_allclose(a.embeddings, b.embeddings, atol=1e-4)
    np.testing.assert_allclose(a.bboxes, b.bboxes, atol=1e-4)
    np.testing.assert_allclose(a.det_scores, b.det_scores, atol=1e-6)
    assert_no_pipeline_threads()


def test_threaded_embed_batching(inputs: Path, db_path: Path, image_factory) -> None:
    _many(image_factory, 40)
    records = scan_images(inputs)
    engine = FakeEngine.with_colors()
    batch = 6
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        stats = run(records, engine, idx, workers=4, batch_size=batch)
    assert stats.n_faces > batch
    assert sum(engine.embed_calls) == stats.n_faces  # every crop embedded exactly once
    assert all(n > 0 for n in engine.embed_calls)  # no empty embed calls
    # A flush happens as soon as pending crops reach batch_size, so no call can exceed
    # batch_size - 1 + (max faces of one image).
    assert max(engine.embed_calls) <= batch - 1 + 2
    assert len(engine.embed_calls) < len(records)  # crops of several images share a call
    assert_no_pipeline_threads()


def test_threaded_keyboard_interrupt_in_engine_then_resume(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path]
) -> None:
    _many(image_factory, 24)
    records = scan_images(inputs)
    engine = FakeEngine.with_colors(raise_on_detect_call=10, exc_factory=KeyboardInterrupt)
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        stats = run(records, engine, idx, workers=4, batch_size=1)
        assert stats.interrupted is True
        fresh, todo = idx.split_fresh(records)
    assert_no_pipeline_threads()
    assert_db_consistent(db_path)
    assert len(todo) >= 1
    assert len(fresh) <= 9
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        engine2 = FakeEngine.with_colors()
        stats2 = run(records, engine2, idx, workers=4, batch_size=1)
        assert stats2.interrupted is False
        assert (stats2.n_cached, stats2.n_processed) == (len(fresh), len(todo))
        assert engine2.detect_calls == len(todo)
        assert idx.split_fresh(records) == (records, [])
    assert_no_pipeline_threads()


def test_threaded_ctrl_c_on_main_thread_is_deterministic(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path]
) -> None:
    """The engine blocks on image 5 until the stop request arrives; the stop request is a
    KeyboardInterrupt raised in the thread that joins (via the progress callback)."""
    _many(image_factory, 20)
    records = scan_images(inputs)
    stop = threading.Event()

    def block_until_stopped(call: int) -> None:
        if call == 5:
            stop.wait(5.0)

    def progress(n: int) -> None:
        if n and stop is not None and not stop.is_set():
            raise KeyboardInterrupt

    engine = FakeEngine.with_colors(on_detect=block_until_stopped)
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        stats = run(
            records, engine, idx, workers=4, batch_size=1, stop_event=stop, progress=progress
        )
        assert stats.interrupted is True
        assert stop.is_set()
        fresh, todo = idx.split_fresh(records)
    assert_no_pipeline_threads()
    assert_db_consistent(db_path)
    assert len(fresh) <= 4  # nothing after the blocked image 5 was processed before the stop
    assert len(todo) >= len(records) - 4
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        engine2 = FakeEngine.with_colors()
        stats2 = run(records, engine2, idx, workers=4, batch_size=1)
        assert stats2.n_processed == len(todo)
        assert engine2.detect_calls == len(todo)


def test_threaded_stop_event_from_engine(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path]
) -> None:
    """A deterministic external stop (stop_event set while image 6 is being detected)."""
    _many(image_factory, 20)
    records = scan_images(inputs)
    stop = threading.Event()

    def stop_at(call: int) -> None:
        if call == 6:
            stop.set()

    engine = FakeEngine.with_colors(on_detect=stop_at)
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        stats = run(records, engine, idx, workers=4, batch_size=1, stop_event=stop)
        assert stats.interrupted is True
        fresh, todo = idx.split_fresh(records)
    assert engine.detect_calls <= 6 + 1  # at most the in-hand image after the stop
    assert len(fresh) <= 5
    assert len(todo) >= len(records) - 5
    assert_no_pipeline_threads()
    assert_db_consistent(db_path)


def test_threaded_detect_exception_is_per_image_error(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path]
) -> None:
    _many(image_factory, 12)
    image_factory("img005.png", [(POISON, (4, 4, 40, 40))], size=(96, 48))
    records = scan_images(inputs)
    engine = FakeEngine.with_colors()
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        stats = run(records, engine, idx, workers=4, batch_size=3)
        assert stats.interrupted is False
        assert stats.n_errors == 1
        assert stats.n_processed == len(records)
        fm = idx.load_face_matrix(records)
    i = [r.rel_path for r in records].index("img005.png")
    assert fm.errors[i] and "detect" in fm.errors[i]
    assert sum(1 for e in fm.errors if e) == 1
    assert_no_pipeline_threads()


@pytest.mark.parametrize("workers", [0, 4])
def test_engine_crash_non_per_file_raises_pipeline_error(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path], workers: int
) -> None:
    """A failure outside the per-file guards (here: every embed call raises, including the
    per-image retry) still never hangs: images become errors or a PipelineError is raised."""
    _many(image_factory, 10)
    records = scan_images(inputs)
    engine = FakeEngine.with_colors()

    def broken_embed(crops):
        raise RuntimeError("recognizer exploded")

    engine.embed = broken_embed  # type: ignore[method-assign]
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        try:
            stats = run(records, engine, idx, workers=workers, batch_size=4)
        except PipelineError:
            pass
        else:
            assert stats.n_errors >= 1  # per-image errors after the per-image retry
            fm = idx.load_face_matrix(records)
            with_faces = [i for i, r in enumerate(records) if fm.errors[i] is None]
            assert all(fm.n_faces[i] == 0 for i in with_faces)
    assert_no_pipeline_threads()
    assert_db_consistent(db_path)


class _FailingWriterIndex:
    def __init__(self, inner: FaceIndex, fail_on: int) -> None:
        self._inner = inner
        self._fail_on = fail_on
        self.calls = 0

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    @property
    def model_fingerprint(self) -> str:
        return self._inner.model_fingerprint

    def put_many(self, items) -> None:
        self.calls += 1
        if self.calls >= self._fail_on:
            raise sqlite3.OperationalError("database is locked")
        self._inner.put_many(items)


@pytest.mark.parametrize("workers", [0, 4])
def test_writer_failure_raises_pipeline_error(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path], workers: int
) -> None:
    from photos_search.pipeline import WRITE_BATCH_IMAGES

    _many(image_factory, WRITE_BATCH_IMAGES + 10)
    records = scan_images(inputs)
    engine = FakeEngine.with_colors()
    with FaceIndex(db_path, engine.model_fingerprint) as real:
        wrapped = _FailingWriterIndex(real, fail_on=1)
        with pytest.raises(PipelineError) as exc:
            run(records, engine, wrapped, workers=workers, batch_size=4)
        assert isinstance(exc.value.__cause__, sqlite3.OperationalError)
        assert real.split_fresh(records) == ([], records)
    assert_no_pipeline_threads()
    assert_db_consistent(db_path)


# --- final review regressions -------------------------------------------------------------------


class _RecordingIndex:
    """Delegates to a FaceIndex and records put_many calls (and whether ``stop`` was set)."""

    def __init__(self, inner: FaceIndex, stop: threading.Event | None = None) -> None:
        self._inner = inner
        self._stop = stop
        self.put_sizes: list[int] = []
        self.put_before_stop = 0

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    @property
    def model_fingerprint(self) -> str:
        return self._inner.model_fingerprint

    def put_many(self, items) -> None:
        if self._stop is None or not self._stop.is_set():
            self.put_before_stop += 1
        self._inner.put_many(items)
        self.put_sizes.append(len(items))


def test_flush_constants() -> None:
    assert FLUSH_MAX_IMAGES == WRITE_BATCH_IMAGES == 64
    assert FLUSH_MAX_AGE_S == 1.0


def _faceless(image_factory: Callable[..., Path], n: int) -> None:
    for i in range(n):
        image_factory(f"f{i:04d}.png", [], size=(24, 16))


BATCH = 32
FACELESS_N = 3 * FLUSH_MAX_IMAGES + 8  # 200 with the current constant
STOP_AT = 2 * FLUSH_MAX_IMAGES + 22  # 150


@pytest.mark.parametrize("workers", [0, 4])
def test_faceless_images_are_flushed_and_committed(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path], workers: int
) -> None:
    _faceless(image_factory, FACELESS_N)
    records = scan_images(inputs)
    engine = FakeEngine.with_colors()
    progress: list[int] = []
    with FaceIndex(db_path, engine.model_fingerprint) as real:
        idx = _RecordingIndex(real)
        stats = run(
            records, engine, idx, workers=workers, batch_size=BATCH, progress=progress.append
        )
        assert stats.n_processed == FACELESS_N
        assert real.split_fresh(records) == (records, [])
    assert sum(idx.put_sizes) == FACELESS_N
    assert len(idx.put_sizes) >= 2, idx.put_sizes  # not one single final flush
    assert sum(progress) == FACELESS_N
    assert len(progress) >= 2, progress  # progress moves during the run
    assert engine.embed_calls == [] or sum(engine.embed_calls) == 0
    assert_no_pipeline_threads()


@pytest.mark.parametrize("workers", [0, 4])
def test_faceless_stop_commits_flushed_work_and_resumes(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path], workers: int
) -> None:
    _faceless(image_factory, FACELESS_N)
    records = scan_images(inputs)
    stop = threading.Event()
    progress: list[int] = []
    progress_at_stop: list[int] = []

    def slow_then_stop(call: int) -> None:
        time.sleep(0.002)  # keep the decoded queue busy: no idle flush in threaded mode
        if call == STOP_AT:
            progress_at_stop.append(sum(progress))
            stop.set()

    engine = FakeEngine.with_colors(on_detect=slow_then_stop)
    with FaceIndex(db_path, engine.model_fingerprint) as real:
        idx = _RecordingIndex(real, stop)
        stats = run(
            records,
            engine,
            idx,
            workers=workers,
            batch_size=BATCH,
            progress=progress.append,
            stop_event=stop,
        )
        assert stats.interrupted is True
        fresh, todo = real.split_fresh(records)
    assert_no_pipeline_threads()
    assert_db_consistent(db_path)
    assert idx.put_before_stop >= 1, "put_many never ran before the stop"
    assert progress_at_stop and progress_at_stop[0] > 0, "progress never moved before the stop"
    # At most one un-flushed group (< FLUSH_MAX_IMAGES images) plus in-flight slack is discarded.
    cap = FLUSH_MAX_IMAGES + 2 * max(workers, 1)
    assert len(fresh) >= STOP_AT - cap, (len(fresh), idx.put_sizes)
    assert len(fresh) == stats.n_processed
    # Progress accuracy: reported images == committed images.
    assert sum(progress) == len(fresh)
    with FaceIndex(db_path, engine.model_fingerprint) as real:
        engine2 = FakeEngine.with_colors()
        stats2 = run(records, engine2, real, workers=workers, batch_size=BATCH)
        assert (stats2.n_cached, stats2.n_processed) == (len(fresh), len(todo))
        assert engine2.detect_calls == len(todo)
    assert_no_pipeline_threads()


@pytest.mark.parametrize("workers", [0, 4])
def test_progress_equals_committed_after_interrupt_with_faces(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path], workers: int
) -> None:
    _many(image_factory, 60)
    records = scan_images(inputs)
    stop = threading.Event()
    progress: list[int] = []

    def stop_at(call: int) -> None:
        time.sleep(0.001)
        if call == 40:
            stop.set()

    engine = FakeEngine.with_colors(on_detect=stop_at)
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        stats = run(
            records,
            engine,
            idx,
            workers=workers,
            batch_size=3,
            progress=progress.append,
            stop_event=stop,
        )
        assert stats.interrupted is True
        fresh, _todo = idx.split_fresh(records)
    assert sum(progress) == len(fresh) == stats.n_processed
    assert_no_pipeline_threads()


def test_thread_start_failure_is_clean(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path], monkeypatch
) -> None:
    _many(image_factory, 12)
    records = scan_images(inputs)
    engine = FakeEngine.with_colors()
    real_start = threading.Thread.start
    started: list[str] = []

    def start(self: threading.Thread) -> None:
        if self.name in ("feeder", "inference", "cache-writer"):
            started.append(self.name)
            if len(started) == 2:
                raise RuntimeError("can't start new thread")
        real_start(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        with pytest.raises((PipelineError, RuntimeError)) as exc:
            run(records, engine, idx, workers=4, batch_size=4)
        assert "can't start new thread" in str(exc.value) or isinstance(
            exc.value.__cause__, RuntimeError
        )
    monkeypatch.undo()
    assert len(started) == 2
    assert_no_pipeline_threads()
    assert_db_consistent(db_path)
