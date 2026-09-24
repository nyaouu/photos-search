"""Real FaceEngine on insightface's public sample image 't1' (six faces)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.integration

insightface = pytest.importorskip("insightface")

from PIL import Image  # noqa: E402

from photos_search.types import DecodedImage, ImageRecord  # noqa: E402


def _record(path: Path) -> ImageRecord:
    st = path.stat()
    return ImageRecord(path.absolute(), path.name, st.st_size, st.st_mtime_ns)


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


@pytest.fixture(scope="module")
def engine():
    from photos_search import engine as eng

    det, rec = (
        eng.DEFAULT_MODEL_DIR / eng.DET_MODEL_NAME,
        eng.DEFAULT_MODEL_DIR / eng.REC_MODEL_NAME,
    )
    if not (det.exists() and rec.exists()):
        pytest.skip("buffalo_l models not installed")
    e = eng.FaceEngine(providers=("CPUExecutionProvider",), batch_size=8)
    return e


@pytest.fixture(scope="module")
def t1() -> np.ndarray:
    from insightface.data import get_image

    img = get_image("t1")
    assert img is not None
    return np.ascontiguousarray(img)


def _faces(engine, decoded: DecodedImage):
    dets = engine.detect(decoded.image)
    crops = [engine.align(decoded.image, d.kps) for d in dets]
    embs = engine.embed(crops)
    return [d.to_face(e, decoded.scale) for d, e in zip(dets, embs, strict=True)]


@pytest.fixture(scope="module")
def original_faces(engine, t1):
    rec = ImageRecord(Path("/t1.jpg"), "t1.jpg", 1, 1)
    d = DecodedImage(rec, t1, 1.0, t1.shape[1], t1.shape[0])
    return _faces(engine, d)


def test_detection_and_unit_norm(engine, t1, original_faces) -> None:
    assert len(original_faces) > 0
    dets = engine.detect(t1)
    scores = [d.det_score for d in dets]
    assert scores == sorted(scores, reverse=True)
    for d in dets:
        assert d.kps.shape == (5, 2) and d.kps.dtype == np.float32
        x1, y1, x2, y2 = d.bbox
        assert 0 <= x1 < x2 <= t1.shape[1] and 0 <= y1 < y2 <= t1.shape[0]
    E = np.stack([f.embedding for f in original_faces])
    assert E.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(E, axis=1), 1.0, atol=1e-4)
    assert engine.embed([]).shape == (0, 512)
    assert len(engine.model_fingerprint) == 16


@pytest.mark.parametrize("k", [1, 5, 8, 9])
def test_embed_padding_consistent(engine, t1, k: int) -> None:
    dets = engine.detect(t1)
    crops = [engine.align(t1, d.kps) for d in dets]
    crops = (crops * 3)[:k]
    alone = engine.embed(crops)
    assert alone.shape == (k, 512)
    full = engine.embed([*crops, *[np.zeros((112, 112, 3), np.uint8)] * (16 - k)])
    np.testing.assert_allclose(alone, full[:k], atol=1e-4)


def _rotated_copy(tmp_path: Path, t1: np.ndarray, factor: float = 0.8) -> Path:
    rgb = Image.fromarray(t1[:, :, ::-1].copy(), "RGB")
    small = rgb.resize((round(rgb.width * factor), round(rgb.height * factor)), Image.LANCZOS)
    stored = small.transpose(Image.Transpose.ROTATE_90)  # displayed upright via orientation 6
    exif = Image.Exif()
    exif[0x0112] = 6
    path = tmp_path / "t1_rot.jpg"
    stored.save(path, "JPEG", quality=95, exif=exif)
    return path


def test_same_face_in_rotated_rescaled_copy(engine, t1, original_faces, tmp_path: Path) -> None:
    from photos_search.imageio import decode_image

    factor = 0.8
    path = _rotated_copy(tmp_path, t1, factor)
    d = decode_image(_record(path), 1920)
    assert isinstance(d, DecodedImage), getattr(d, "error", "")
    assert (d.orig_width, d.orig_height) == (
        round(t1.shape[1] * factor),
        round(t1.shape[0] * factor),
    )
    copy_faces = _faces(engine, d)
    assert len(copy_faces) >= len(original_faces) - 1
    E0 = np.stack([f.embedding for f in original_faces])
    E1 = np.stack([f.embedding for f in copy_faces])
    S = E0 @ E1.T
    matched = 0
    for i, f in enumerate(original_faces):
        target = tuple(v * factor for v in f.bbox)
        ious = [_iou(target, g.bbox) for g in copy_faces]
        j = int(np.argmax(ious))
        if ious[j] < 0.5:
            continue
        matched += 1
        assert S[i, j] > 0.6, (i, j, S[i, j])
        others = np.delete(S[i], j)
        assert np.all(others < 0.35), (i, others)
    assert matched >= max(1, len(original_faces) - 1)


def test_enroll_crop_matches_only_that_face(engine, t1, original_faces, tmp_path: Path) -> None:
    from photos_search.enroll import build_gallery, enroll_ref
    from photos_search.imageio import decode_image
    from photos_search.index import FaceIndex
    from photos_search.matcher import face_scores, match_images
    from photos_search.pipeline import index_records
    from photos_search.types import MatchStatus

    target = original_faces[0]
    x1, y1, x2, y2 = target.bbox
    w, h = x2 - x1, y2 - y1
    box = (
        max(0, int(x1 - w)),
        max(0, int(y1 - h)),
        min(t1.shape[1], int(x2 + w)),
        min(t1.shape[0], int(y2 + h)),
    )
    crop = Image.fromarray(t1[:, :, ::-1].copy(), "RGB").crop(box)
    crop = crop.resize((crop.width * 2, crop.height * 2), Image.LANCZOS)  # ensure >= 80 px face
    refs_root = tmp_path / "refs"
    refs_root.mkdir()
    ref_path = refs_root / "me.png"
    crop.save(ref_path)
    ref = enroll_ref(engine, decode_image(_record(ref_path), 1920))
    assert ref.error is None
    assert ref.usable, ref.warnings
    gallery = build_gallery([ref], flip_augment=False)

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    path = _rotated_copy(inputs, t1, 0.8)
    rec = _record(path)
    with FaceIndex(tmp_path / ".cache" / "index.sqlite3", engine.model_fingerprint) as idx:
        stats = index_records([rec], engine, idx, max_side=1920, workers=0, batch_size=8)
        assert stats.n_processed == 1
        fm = idx.load_face_matrix([rec])
    [result] = match_images(fm, gallery, threshold=0.45, review_threshold=0.35, min_face_px=20)
    assert result.status == MatchStatus.MATCH
    assert result.best_bbox is not None
    exp = tuple(v * 0.8 for v in target.bbox)
    assert _iou(exp, result.best_bbox) > 0.5
    fs = face_scores(fm, gallery)
    best = int(np.argmax(fs))
    assert fs[best] > 0.45
    assert np.all(np.delete(fs, best) < 0.35)
