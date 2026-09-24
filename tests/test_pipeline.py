"""pipeline.py (sequential mode) with FakeEngine and a real FaceIndex (DESIGN §2.4, §5.2)."""

from __future__ import annotations

import threading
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
    EmbedBatcher,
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


def run(records, engine, index, **kw) -> PipelineStats:
    kw.setdefault("max_side", 1920)
    kw.setdefault("workers", 0)
    kw.setdefault("batch_size", 4)
    try:
        return index_records(records, engine, index, **kw)
    except KeyboardInterrupt:  # must never escape index_records; do not kill the test session
        pytest.fail("KeyboardInterrupt escaped index_records")


def test_first_and_second_run(
    inputs: Path, db_path: Path, corpus: dict[str, int], fake_engine: FakeEngine
) -> None:
    records = scan_images(inputs)
    assert len(records) == len(corpus)
    progress: list[int] = []
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run(records, fake_engine, idx, progress=progress.append)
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

        # Batching across images: fewer embed calls than images with faces.
        assert 0 < len(fake_engine.embed_calls) < sum(1 for n in corpus.values() if n > 0)

        # Second run: everything cached, nothing decoded or detected.
        calls_before = fake_engine.detect_calls
        progress2: list[int] = []
        stats2 = run(records, fake_engine, idx, progress=progress2.append)
        assert stats2.n_cached == len(corpus)
        assert stats2.n_processed == 0
        assert stats2.n_errors == 0
        assert fake_engine.detect_calls == calls_before
        assert sum(progress2) == len(corpus)
    assert_db_consistent(db_path)


def test_changed_file_is_reprocessed(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path], fake_engine: FakeEngine
) -> None:
    image_factory("a.png", [(OWNER, (40, 40, 140, 140))])
    image_factory("b.png", [])
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        run(scan_images(inputs), fake_engine, idx)
        image_factory("b.png", [(OTHER_A, (10, 10, 110, 110))], size=(330, 240))
        records = scan_images(inputs)
        stats = run(records, fake_engine, idx)
        assert (stats.n_cached, stats.n_processed) == (1, 1)
        assert idx.load_face_matrix(records).n_faces.tolist() == [1, 1]


def test_downscaled_bboxes_in_original_coordinates(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path], fake_engine: FakeEngine
) -> None:
    image_factory("big.png", [(OWNER, (200, 100, 600, 500))], size=(1600, 1200))
    records = scan_images(inputs)
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        run(records, fake_engine, idx, max_side=400)
        fm = idx.load_face_matrix(records)
    assert fm.n_faces.tolist() == [1]
    np.testing.assert_allclose(fm.bboxes[0], [200, 100, 600, 500], atol=8)
    assert fm.min_side[0] == pytest.approx(400, abs=10)


def test_detector_failure_is_per_file_error(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path], fake_engine: FakeEngine
) -> None:
    image_factory("a.png", [(OWNER, (40, 40, 140, 140))])
    image_factory("poison.png", [(POISON, (40, 40, 140, 140))])
    image_factory("z.png", [(OTHER_A, (40, 40, 140, 140))])
    records = scan_images(inputs)
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run(records, fake_engine, idx)
        assert stats.n_errors == 1
        assert stats.interrupted is False
        fm = idx.load_face_matrix(records)
    assert fm.indexed.all()
    assert fm.errors[0] is None and fm.errors[2] is None
    assert fm.errors[1]
    assert fm.n_faces.tolist() == [1, 0, 1]


def test_keyboard_interrupt_mid_run_then_resume(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path]
) -> None:
    for i in range(8):
        image_factory(f"img{i}.png", [(OWNER if i % 2 else OTHER_A, (20, 20, 120, 120))])
    records = scan_images(inputs)
    engine = FakeEngine.with_colors(raise_on_detect_call=4, exc_factory=KeyboardInterrupt)
    with FaceIndex(db_path, engine.model_fingerprint) as idx:
        stats = run(records, engine, idx, batch_size=1)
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
        stats2 = run(records, engine2, idx, batch_size=1)
        assert stats2.interrupted is False
        assert stats2.n_cached == len(fresh)
        assert stats2.n_processed == len(todo)
        assert engine2.detect_calls == len(todo)
        assert idx.split_fresh(records) == (records, [])
    assert_db_consistent(db_path)


def test_stop_event_preset(
    inputs: Path, db_path: Path, image_factory: Callable[..., Path], fake_engine: FakeEngine
) -> None:
    for i in range(3):
        image_factory(f"img{i}.png", [(OWNER, (20, 20, 120, 120))])
    records = scan_images(inputs)
    stop = threading.Event()
    stop.set()
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run(records, fake_engine, idx, stop_event=stop)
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


def test_empty_records(db_path: Path, fake_engine: FakeEngine) -> None:
    with FaceIndex(db_path, fake_engine.model_fingerprint) as idx:
        stats = run([], fake_engine, idx)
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
