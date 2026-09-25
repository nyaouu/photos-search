"""Real FaceEngine on insightface's sample 't1' (six faces) re-encoded in the new formats."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.integration

insightface = pytest.importorskip("insightface")

from PIL import Image  # noqa: E402

from photos_search.types import DecodedImage, Face, ImageRecord  # noqa: E402

EXPECTED_FACES = 6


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

    det = eng.DEFAULT_MODEL_DIR / eng.DET_MODEL_NAME
    rec = eng.DEFAULT_MODEL_DIR / eng.REC_MODEL_NAME
    if not (det.exists() and rec.exists()):
        pytest.skip("buffalo_l models not installed")
    return eng.FaceEngine(providers=("CPUExecutionProvider",), batch_size=8)


@pytest.fixture(scope="module")
def t1_rgb() -> Image.Image:
    from insightface.data import get_image

    img = get_image("t1")
    assert img is not None
    return Image.fromarray(np.ascontiguousarray(img[:, :, ::-1]), "RGB")


def _faces_from_file(engine, path: Path) -> list[Face]:
    from photos_search.imageio import decode_image

    d = decode_image(_record(path), 1920)
    assert isinstance(d, DecodedImage), getattr(d, "error", "")
    dets = engine.detect(d.image)
    crops = [engine.align(d.image, x.kps) for x in dets]
    embs = engine.embed(crops)
    return [x.to_face(e, d.scale) for x, e in zip(dets, embs, strict=True)]


@pytest.fixture(scope="module")
def jpeg_faces(engine, t1_rgb, tmp_path_factory: pytest.TempPathFactory) -> list[Face]:
    path = tmp_path_factory.mktemp("jpeg") / "t1.jpg"
    t1_rgb.save(path, format="JPEG", quality=95)
    faces = _faces_from_file(engine, path)
    assert len(faces) == EXPECTED_FACES
    return faces


@pytest.mark.parametrize(
    ("suffix", "fmt", "kwargs"),
    [
        (".avif", "AVIF", {"quality": 95}),
        (".tiff", "TIFF", {}),
        (".gif", "GIF", {}),
        (".mpo", "MPO", {"quality": 95}),
    ],
)
def test_new_format_same_faces_as_jpeg(
    engine, t1_rgb, jpeg_faces, tmp_path: Path, suffix: str, fmt: str, kwargs: dict
) -> None:
    path = tmp_path / f"t1{suffix}"
    if fmt == "MPO":
        kwargs = {**kwargs, "save_all": True, "append_images": [t1_rgb.copy()]}
    t1_rgb.save(path, format=fmt, **kwargs)
    with Image.open(path) as check:
        assert check.format == fmt
    faces = _faces_from_file(engine, path)
    assert len(faces) == EXPECTED_FACES
    for ref in jpeg_faces:
        ious = [_iou(ref.bbox, f.bbox) for f in faces]
        j = int(np.argmax(ious))
        assert ious[j] > 0.7, (suffix, ious[j])
        cos = float(np.dot(ref.embedding, faces[j].embedding))
        assert cos > 0.95, (suffix, cos)
