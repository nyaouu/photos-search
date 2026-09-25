"""index.py: the SQLite face cache (DESIGN §3)."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from conftest import assert_db_consistent, unit_vector

from photos_search.index import (
    SCHEMA_VERSION,
    CacheError,
    FaceIndex,
    decode_array,
    encode_array,
    read_meta,
)
from photos_search.types import (
    EMBEDDING_DIM,
    CacheStats,
    Face,
    FaceMatrix,
    ImageFaces,
    ImageRecord,
    IndexProtocol,
    RefFace,
)

FP = "aaaaaaaaaaaaaaaa"
FP2 = "bbbbbbbbbbbbbbbb"


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "cache" / "sub" / "index.sqlite3"


@pytest.fixture
def idx(db_path: Path):
    with FaceIndex(db_path, FP) as index:
        yield index


def rec(root: Path, rel: str, size: int = 100, mtime_ns: int = 1_000) -> ImageRecord:
    return ImageRecord(path=root / rel, rel_path=rel, size=size, mtime_ns=mtime_ns)


def face(seed: int, bbox=(10.0, 20.0, 110.0, 140.0), det_score: float = 0.9) -> Face:
    return Face(
        bbox=bbox,
        kps=np.arange(10, dtype=np.float32).reshape(5, 2) + seed,
        det_score=det_score,
        embedding=unit_vector(seed),
    )


def item(r: ImageRecord, faces: Sequence[Face] = (), error: str | None = None) -> ImageFaces:
    if error is not None:
        return ImageFaces(record=r, faces=(), width=0, height=0, error=error)
    return ImageFaces(record=r, faces=tuple(faces), width=640, height=480)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return (tmp_path / "inputs").absolute()


# --- basics -----------------------------------------------------------------------------------


def test_protocol_and_properties(idx: FaceIndex, db_path: Path) -> None:
    assert isinstance(idx, IndexProtocol)
    assert idx.model_fingerprint == FP
    assert idx.path == db_path
    assert db_path.exists()
    assert SCHEMA_VERSION == 1


def test_wal_mode(idx: FaceIndex, db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        conn.close()


def test_memory_index() -> None:
    with FaceIndex(Path(":memory:"), "fp") as index:
        r = ImageRecord(Path("/x/a.jpg"), "a.jpg", 1, 1)
        index.put_many([item(r, [face(1)])])
        assert index.split_fresh([r]) == ([r], [])


def test_encode_decode_array_roundtrip() -> None:
    a = np.random.default_rng(0).standard_normal((5, 2)).astype(np.float32)
    blob = encode_array(a)
    assert isinstance(blob, bytes)
    assert len(blob) == 40
    np.testing.assert_array_equal(decode_array(blob, (5, 2)), a)
    assert decode_array(blob, (5, 2)).dtype == np.float32


def test_meta(idx: FaceIndex, db_path: Path) -> None:
    assert idx.get_meta("nope") is None
    idx.set_meta("provider_tag:auto", "det=cpu;rec=cpu")
    assert idx.get_meta("provider_tag:auto") == "det=cpu;rec=cpu"
    idx.set_meta("provider_tag:auto", "det=coreml;rec=coreml")
    assert idx.get_meta("provider_tag:auto") == "det=coreml;rec=coreml"
    assert idx.get_meta("last_fingerprint") == FP
    assert idx.get_meta("schema_version") == "1"


def test_read_meta(tmp_path: Path, db_path: Path) -> None:
    assert read_meta(tmp_path / "missing.sqlite3", "x") is None
    assert not (tmp_path / "missing.sqlite3").exists()
    with FaceIndex(db_path, FP) as index:
        index.set_meta("k", "v")
    assert read_meta(db_path, "k") == "v"
    assert read_meta(db_path, "absent") is None


def test_newer_schema_raises(db_path: Path) -> None:
    FaceIndex(db_path, FP).close()
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    with pytest.raises(CacheError):
        FaceIndex(db_path, FP)


# --- split_fresh / put_many -------------------------------------------------------------------


def test_split_fresh_empty_cache(idx: FaceIndex, root: Path) -> None:
    rs = [rec(root, f"{i}.jpg") for i in range(3)]
    assert idx.split_fresh(rs) == ([], rs)
    assert idx.split_fresh([]) == ([], [])


def test_put_then_fresh_preserves_order(idx: FaceIndex, root: Path) -> None:
    rs = [rec(root, f"{c}.jpg") for c in "dcba"]
    idx.put_many([item(rs[1], [face(1)]), item(rs[3])])
    fresh, todo = idx.split_fresh(rs)
    assert fresh == [rs[1], rs[3]]
    assert todo == [rs[0], rs[2]]


@pytest.mark.parametrize("change", ["size", "mtime"])
def test_changed_file_is_todo(idx: FaceIndex, root: Path, change: str) -> None:
    r = rec(root, "a.jpg", size=100, mtime_ns=5)
    idx.put_many([item(r, [face(1)])])
    r2 = rec(
        root, "a.jpg", size=101 if change == "size" else 100, mtime_ns=5 if change == "size" else 6
    )
    assert idx.split_fresh([r2]) == ([], [r2])
    assert idx.split_fresh([r]) == ([r], [])


def test_cached_error_is_fresh(idx: FaceIndex, root: Path) -> None:
    r = rec(root, "bad.jpg")
    idx.put_many([item(r, error="UnidentifiedImageError: nope")])
    assert idx.split_fresh([r]) == ([r], [])
    fm = idx.load_face_matrix([r])
    assert fm.indexed.tolist() == [True]
    assert fm.errors == ("UnidentifiedImageError: nope",)
    assert fm.n_faces.tolist() == [0]


def test_replacing_stale_row(idx: FaceIndex, root: Path, db_path: Path) -> None:
    old = rec(root, "a.jpg", mtime_ns=1)
    idx.put_many([item(old, [face(1), face(2), face(3)])])
    new = rec(root, "a.jpg", mtime_ns=2)
    idx.put_many([item(new, [face(9)])])
    fm = idx.load_face_matrix([new])
    assert fm.n_faces.tolist() == [1]
    np.testing.assert_allclose(fm.embeddings[0], unit_vector(9), atol=1e-6)
    assert idx.load_face_matrix([old]).indexed.tolist() == [False]
    s = idx.stats()
    assert (s.n_images, s.n_faces) == (1, 1)
    assert_db_consistent(db_path)


def test_put_same_record_twice_is_upsert(idx: FaceIndex, root: Path) -> None:
    r = rec(root, "a.jpg")
    idx.put_many([item(r, [face(1)])])
    idx.put_many([item(r, [face(2), face(3)])])
    assert idx.load_face_matrix([r]).n_faces.tolist() == [2]
    assert idx.stats().n_faces == 2


def test_fingerprint_isolation(db_path: Path, root: Path) -> None:
    r = rec(root, "a.jpg")
    with FaceIndex(db_path, FP) as a:
        a.put_many([item(r, [face(1)])])
        a.put_refs([make_ref(root, "ref.jpg", 5)])
    with FaceIndex(db_path, FP2) as b:
        assert b.split_fresh([r]) == ([], [r])
        assert b.load_face_matrix([r]).indexed.tolist() == [False]
        assert b.load_refs([rec(root, "ref.jpg")]) == [None]
        s = b.stats()
        assert (s.n_images, s.n_faces, s.n_refs) == (0, 0, 0)
        assert s.n_stale_rows == 2
        assert s.model_fingerprint == FP2
    with FaceIndex(db_path, FP) as a:
        assert a.split_fresh([r]) == ([r], [])


# --- load_face_matrix -------------------------------------------------------------------------


def test_load_face_matrix_layout(idx: FaceIndex, root: Path) -> None:
    A = rec(root, "A.jpg")
    B = rec(root, "B.jpg")
    C = rec(root, "C.jpg")
    D = rec(root, "D.jpg")  # never indexed
    E = rec(root, "E.jpg")
    X = rec(root, "X.jpg")  # cached but not requested
    S = rec(root, "S.jpg", size=1)  # cached with another size → stale
    idx.put_many(
        [
            item(E, [face(50, det_score=0.95), face(51, det_score=0.9), face(52, det_score=0.8)]),
            item(A, [face(10, (0, 0, 100, 50), 0.99), face(11, (5, 5, 25, 45), 0.7)]),
            item(B, []),
            item(C, error="boom"),
            item(X, [face(70)]),
            item(ImageRecord(S.path, S.rel_path, 2, S.mtime_ns), [face(80)]),
        ]
    )
    fm = idx.load_face_matrix([A, B, C, D, E, S])
    assert isinstance(fm, FaceMatrix)
    assert fm.records == (A, B, C, D, E, S)
    assert fm.indexed.dtype == np.bool_
    assert fm.indexed.tolist() == [True, True, True, False, True, False]
    assert fm.n_faces.tolist() == [2, 0, 0, 0, 3, 0]
    assert fm.errors == (None, None, "boom", None, None, None)
    assert fm.face_image.tolist() == [0, 0, 4, 4, 4]
    assert np.all(np.diff(fm.face_image) >= 0)
    assert fm.embeddings.shape == (5, EMBEDDING_DIM)
    assert fm.embeddings.dtype == np.float32
    for row, seed in zip(fm.embeddings, [10, 11, 50, 51, 52], strict=True):
        np.testing.assert_allclose(row, unit_vector(seed), atol=1e-6)
    assert fm.bboxes.dtype == np.float32
    assert fm.bboxes.shape == (5, 4)
    np.testing.assert_allclose(fm.bboxes[0], [0, 0, 100, 50])
    np.testing.assert_allclose(fm.bboxes[1], [5, 5, 25, 45])
    np.testing.assert_allclose(fm.min_side[:2], [50, 20])
    assert fm.min_side.dtype == np.float32
    np.testing.assert_allclose(fm.det_scores, [0.99, 0.7, 0.95, 0.9, 0.8], rtol=1e-6)
    assert fm.det_scores.dtype == np.float32


def test_load_face_matrix_follows_request_order(idx: FaceIndex, root: Path) -> None:
    A = rec(root, "A.jpg")
    E = rec(root, "E.jpg")
    idx.put_many([item(A, [face(1), face(2)]), item(E, [face(3), face(4), face(5)])])
    fm = idx.load_face_matrix([E, A])
    assert fm.face_image.tolist() == [0, 0, 0, 1, 1]
    np.testing.assert_allclose(fm.embeddings[0], unit_vector(3), atol=1e-6)
    np.testing.assert_allclose(fm.embeddings[3], unit_vector(1), atol=1e-6)
    assert fm.n_faces.tolist() == [3, 2]


def test_load_face_matrix_empty(idx: FaceIndex) -> None:
    fm = idx.load_face_matrix([])
    assert fm.records == ()
    assert fm.indexed.shape == (0,)
    assert fm.n_faces.shape == (0,)
    assert fm.embeddings.shape == (0, EMBEDDING_DIM)
    assert fm.face_image.shape == (0,)
    assert fm.bboxes.shape == (0, 4)
    assert fm.min_side.shape == (0,)
    assert fm.det_scores.shape == (0,)


def test_load_face_matrix_many_records(idx: FaceIndex, root: Path) -> None:
    rs = [rec(root, f"{i:05d}.jpg") for i in range(1500)]
    idx.put_many([item(r, [face(i % 7)] * (i % 3)) for i, r in enumerate(rs)])
    fm = idx.load_face_matrix(rs[::-1])
    assert fm.n_faces.tolist() == [i % 3 for i in range(1500)][::-1]
    assert np.all(np.diff(fm.face_image) >= 0)
    assert len(fm.face_image) == sum(i % 3 for i in range(1500))


# --- rollback ---------------------------------------------------------------------------------


class _Boom:
    """An embedding stand-in whose serialization raises."""

    def __init__(self, exc: type[BaseException]) -> None:
        self.exc = exc
        self.shape = (EMBEDDING_DIM,)
        self.dtype = np.float32

    def astype(self, *a: object, **k: object) -> None:
        raise self.exc("boom")

    def tobytes(self, *a: object, **k: object) -> None:
        raise self.exc("boom")

    def __array__(self, *a: object, **k: object) -> None:
        raise self.exc("boom")


@pytest.mark.parametrize("exc", [RuntimeError, KeyboardInterrupt])
def test_put_many_rolls_back(
    idx: FaceIndex, root: Path, db_path: Path, exc: type[BaseException]
) -> None:
    good = rec(root, "good.jpg")
    bad = rec(root, "bad.jpg")
    bad_face = Face(
        bbox=(0, 0, 50, 50),
        kps=np.zeros((5, 2), np.float32),
        det_score=0.9,
        embedding=_Boom(exc),  # type: ignore[arg-type]
    )
    with pytest.raises(exc):
        idx.put_many([item(good, [face(1)]), item(bad, [bad_face])])
    assert idx.split_fresh([good, bad]) == ([], [good, bad])
    assert idx.stats().n_images == 0
    # The connection is usable afterwards (no dangling transaction).
    idx.put_many([item(good, [face(1)])])
    assert idx.split_fresh([good]) == ([good], [])
    assert_db_consistent(db_path)


# --- prune_missing ----------------------------------------------------------------------------


def test_prune_missing(db_path: Path, tmp_path: Path, root: Path) -> None:
    a, b, c = (rec(root, n) for n in ("a.jpg", "sub/b.jpg", "c.jpg"))
    outside = rec(tmp_path / "other", "x.jpg")
    sibling = rec((tmp_path / "inputs2").absolute(), "y.jpg")  # prefix trap
    with FaceIndex(db_path, FP2) as other_fp:
        other_fp.put_many([item(b, [face(1)])])
    with FaceIndex(db_path, FP) as index:
        index.put_many([item(r, [face(2)]) for r in (a, b, c, outside, sibling)])
        n = index.prune_missing(root, [a, c])
        assert n == 2  # b's image row under FP and under FP2 (faces cascade, not counted)
        assert index.split_fresh([a, b, c, outside, sibling]) == ([a, c, outside, sibling], [b])
        assert index.prune_missing(root, [a, c]) == 0
    with FaceIndex(db_path, FP2) as other_fp:
        assert other_fp.split_fresh([b]) == ([], [b])  # pruned under every fingerprint
    assert_db_consistent(db_path)


def test_prune_missing_special_chars(idx: FaceIndex, tmp_path: Path) -> None:
    root = (tmp_path / "in_%dir").absolute()
    a = rec(root, "a_1%.jpg")
    other = rec((tmp_path / "inXa%dir").absolute(), "b.jpg")
    keep = rec(root, "keep.jpg")
    idx.put_many([item(a), item(other), item(keep)])
    # A naive LIKE 'in_%dir%' prefix would also match 'inXa%dir' and prune `other`.
    assert idx.prune_missing(root, [keep]) == 1
    assert idx.split_fresh([a, other, keep]) == ([other, keep], [a])


def test_prune_missing_empty_present_is_noop(
    idx: FaceIndex, root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    a, b = rec(root, "a.jpg"), rec(root, "sub/b.jpg")
    idx.put_many([item(a, [face(1)]), item(b)])
    refs_root = root / "refs"
    ref = make_ref(refs_root, "me.jpg", 3)
    idx.put_refs([ref])
    with caplog.at_level("WARNING"):
        assert idx.prune_missing(root, []) == 0
        assert idx.prune_missing(refs_root, []) == 0
    assert "cache prune skipped" in caplog.text
    assert idx.split_fresh([a, b]) == ([a, b], [])
    assert idx.load_refs([ref.record])[0] is not None


def test_prune_missing_refs(idx: FaceIndex, tmp_path: Path) -> None:
    refs_root = (tmp_path / "refs").absolute()
    keep = make_ref(refs_root, "keep.jpg", 1)
    gone = make_ref(refs_root, "gone.jpg", 2)
    idx.put_refs([keep, gone])
    idx.prune_missing(refs_root, [keep.record])
    loaded = idx.load_refs([keep.record, gone.record])
    assert loaded[0] is not None
    assert loaded[1] is None


# --- refs -------------------------------------------------------------------------------------


def make_ref(root: Path, rel: str, seed: int, **kw: object) -> RefFace:
    base: dict[str, object] = {
        "record": rec(root, rel),
        "n_faces": 2,
        "bbox": (10.0, 20.0, 150.0, 180.0),
        "det_score": 0.88,
        "face_px": 140.0,
        "embedding": unit_vector(seed),
        "flip_embedding": unit_vector(seed + 1000),
        "quality_ok": True,
        "warnings": ("ambiguous: several large faces",),
        "error": None,
    }
    base.update(kw)
    return RefFace(**base)  # type: ignore[arg-type]


def test_refs_roundtrip(idx: FaceIndex, tmp_path: Path) -> None:
    refs_root = (tmp_path / "refs").absolute()
    good = make_ref(refs_root, "a.jpg", 1)
    noface = make_ref(
        refs_root,
        "b.jpg",
        2,
        n_faces=0,
        bbox=None,
        det_score=0.0,
        face_px=0.0,
        embedding=None,
        flip_embedding=None,
        quality_ok=False,
        warnings=(),
        error="no face detected",
    )
    lowq = make_ref(refs_root, "c.jpg", 3, quality_ok=False, det_score=0.4, warnings=("low", "x"))
    idx.put_refs([good, noface, lowq])
    unknown = rec(refs_root, "d.jpg")
    changed = rec(refs_root, "a.jpg", size=999)
    loaded = idx.load_refs([lowq.record, unknown, good.record, changed, noface.record])
    assert loaded[1] is None
    assert loaded[3] is None
    lq, g, nf = loaded[0], loaded[2], loaded[4]
    assert g is not None and lq is not None and nf is not None
    assert g.record == good.record
    assert g.n_faces == 2
    assert g.bbox == pytest.approx(good.bbox)
    assert g.det_score == pytest.approx(0.88)
    assert g.face_px == pytest.approx(140.0)
    assert g.embedding is not None and g.flip_embedding is not None
    np.testing.assert_allclose(g.embedding, unit_vector(1), atol=1e-6)
    np.testing.assert_allclose(g.flip_embedding, unit_vector(1001), atol=1e-6)
    assert g.embedding.dtype == np.float32
    assert g.quality_ok is True
    assert g.warnings == ("ambiguous: several large faces",)
    assert g.error is None
    assert g.usable
    assert nf.error == "no face detected"
    assert nf.embedding is None and nf.flip_embedding is None and nf.bbox is None
    assert not nf.usable
    assert lq.quality_ok is False
    assert lq.warnings == ("low", "x")
    assert not lq.usable


def test_put_refs_upsert(idx: FaceIndex, tmp_path: Path) -> None:
    refs_root = (tmp_path / "refs").absolute()
    idx.put_refs([make_ref(refs_root, "a.jpg", 1)])
    idx.put_refs([make_ref(refs_root, "a.jpg", 5)])
    [r] = idx.load_refs([rec(refs_root, "a.jpg")])
    assert r is not None and r.embedding is not None
    np.testing.assert_allclose(r.embedding, unit_vector(5), atol=1e-6)
    assert idx.stats().n_refs == 1


# --- stats / clear ----------------------------------------------------------------------------


def test_stats(idx: FaceIndex, root: Path, db_path: Path, tmp_path: Path) -> None:
    idx.put_many(
        [
            item(rec(root, "a.jpg"), [face(1), face(2)]),
            item(rec(root, "b.jpg"), [face(3)]),
            item(rec(root, "c.jpg"), error="bad"),
        ]
    )
    idx.put_refs([make_ref((tmp_path / "refs").absolute(), "r.jpg", 1)])
    s = idx.stats()
    assert isinstance(s, CacheStats)
    assert s.path == db_path
    assert s.size_bytes > 0
    assert s.model_fingerprint == FP
    assert (s.n_images, s.n_faces, s.n_errors, s.n_refs, s.n_stale_rows) == (3, 3, 1, 1, 0)


def test_clear(db_path: Path, root: Path, tmp_path: Path) -> None:
    with FaceIndex(db_path, FP2) as other:
        other.put_many([item(rec(root, "z.jpg"), [face(1)])])
    with FaceIndex(db_path, FP) as index:
        index.set_meta("provider_tag:auto", "det=cpu;rec=cpu")
        index.put_many([item(rec(root, "a.jpg"), [face(1)])])
        index.put_refs([make_ref((tmp_path / "refs").absolute(), "r.jpg", 1)])
        index.clear()
        s = index.stats()
        assert (s.n_images, s.n_faces, s.n_refs, s.n_stale_rows) == (0, 0, 0, 0)
        assert index.get_meta("provider_tag:auto") == "det=cpu;rec=cpu"  # meta is kept
    conn = sqlite3.connect(db_path)
    try:
        for table in ("images", "faces", "refs"):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    finally:
        conn.close()


def test_close_checkpoints_wal(db_path: Path, root: Path) -> None:
    index = FaceIndex(db_path, FP)
    index.put_many([item(rec(root, "a.jpg"), [face(1)])])
    index.close()
    wal = db_path.with_name(db_path.name + "-wal")
    assert not wal.exists() or wal.stat().st_size == 0
    with FaceIndex(db_path, FP) as again:
        assert again.stats().n_images == 1
