"""Real-model end-to-end checks on generated copies of insightface's public sample 't1'.

Uses the provider that ``provider="auto"`` selects (CoreML on this machine), so the CoreML path is
exercised. A padded crop of one person in t1 is the only ref. Copies of t1 in several orientations,
scales and formats must match that person (and only that person); images without the person must
not match.
"""

from __future__ import annotations

import contextlib
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.integration

insightface = pytest.importorskip("insightface")

from PIL import Image  # noqa: E402

from photos_search.types import BBox, ImageRecord, MatchStatus  # noqa: E402

ORIENT_INVERSE = {  # stored = canonical.transpose(inverse) so exif_transpose restores it
    3: Image.Transpose.ROTATE_180,
    6: Image.Transpose.ROTATE_90,
    8: Image.Transpose.ROTATE_270,
}


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _record(path: Path, root: Path) -> ImageRecord:
    st = path.stat()
    return ImageRecord(
        path.absolute(), path.relative_to(root).as_posix(), st.st_size, st.st_mtime_ns
    )


def _rotate_bbox_ccw90(b: BBox, width: int) -> BBox:
    """The bbox after rotating an image of the given width 90° counter-clockwise (ROTATE_90)."""
    x1, y1, x2, y2 = b
    return (y1, width - x2, y2, width - x1)


@dataclass
class Sample:
    rel: str
    expected_bbox: BBox | None
    """Target person's bbox in ORIGINAL oriented coordinates of this file, or None."""
    stored_bbox: BBox | None = None
    """Where the face sits in the STORED (un-oriented) pixels, when different."""


@pytest.fixture(scope="module")
def engine():
    from photos_search import engine as eng

    if not all(
        (eng.DEFAULT_MODEL_DIR / n).exists() for n in (eng.DET_MODEL_NAME, eng.REC_MODEL_NAME)
    ):
        pytest.skip("buffalo_l models not installed")
    e = eng.FaceEngine(providers=eng.select_providers("auto"), batch_size=32)
    e.warmup()
    return e


@pytest.fixture(scope="module")
def t1_rgb() -> Image.Image:
    from insightface.data import get_image

    return Image.fromarray(np.ascontiguousarray(get_image("t1")[:, :, ::-1]), "RGB")


@pytest.fixture(scope="module")
def target(engine, t1_rgb: Image.Image) -> BBox:
    """The highest-scoring face in t1 (original coordinates)."""
    dets = engine.detect(np.ascontiguousarray(np.asarray(t1_rgb)[:, :, ::-1]))
    assert len(dets) >= 4
    return dets[0].bbox


def _save(img: Image.Image, path: Path, fmt: str, **kw) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "HEIF":
        import pillow_heif

        pillow_heif.register_heif_opener()
    img.save(path, format=fmt, **kw)
    return path


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory, t1_rgb: Image.Image, target: BBox):
    """refs/me.png (padded 2x crop of the target) and inputs/ with copies and negatives."""
    from insightface.data import get_image

    root = tmp_path_factory.mktemp("real")
    refs, inputs = root / "refs", root / "inputs"
    x1, y1, x2, y2 = target
    w, h = x2 - x1, y2 - y1
    box = (
        int(max(0, x1 - w)),
        int(max(0, y1 - h)),
        int(min(t1_rgb.width, x2 + w)),
        int(min(t1_rgb.height, y2 + h)),
    )
    crop = t1_rgb.crop(box)
    _save(crop.resize((crop.width * 2, crop.height * 2), Image.LANCZOS), refs / "me.png", "PNG")

    W, H = t1_rgb.size
    samples: list[Sample] = []
    for o, inv in ORIENT_INVERSE.items():
        exif = Image.Exif()
        exif[0x0112] = o
        stored = t1_rgb.transpose(inv)
        rel = f"rotated/o{o}.jpg"
        _save(stored, inputs / rel, "JPEG", quality=92, exif=exif)
        stored_bbox = _rotate_bbox_ccw90(target, W) if o == 6 else None
        samples.append(Sample(rel, target, stored_bbox))
    for f in (0.5, 2.0):
        size = (round(W * f), round(H * f))
        rel = f"scaled/x{f:g}.jpg"
        _save(t1_rgb.resize(size, Image.LANCZOS), inputs / rel, "JPEG", quality=92)
        samples.append(Sample(rel, tuple(v * f for v in target)))
    for fmt, ext, kw in (
        ("PNG", "png", {}),
        ("WEBP", "webp", {"quality": 90}),
        ("HEIF", "heic", {"quality": 90}),
    ):
        rel = f"formats/t1.{ext}"
        _save(t1_rgb, inputs / rel, fmt, **kw)
        samples.append(Sample(rel, target))
    # Negatives: t1 with the target painted out, and a sample with no face at all.
    arr = np.asarray(t1_rgb).copy()
    arr[int(y1) - 5 : int(y2) + 5, int(x1) - 5 : int(x2) + 5] = 0
    _save(Image.fromarray(arr), inputs / "neg/t1_without.jpg", "JPEG", quality=92)
    samples.append(Sample("neg/t1_without.jpg", None))
    mask = Image.fromarray(np.ascontiguousarray(get_image("mask_white")[:, :, ::-1]))
    _save(mask, inputs / "neg/mask.jpg", "JPEG", quality=92)
    samples.append(Sample("neg/mask.jpg", None))
    return root, samples


@pytest.fixture(scope="module")
def results(engine, corpus):
    from photos_search.enroll import build_gallery, enroll_refs
    from photos_search.imageio import scan_images
    from photos_search.index import FaceIndex
    from photos_search.matcher import face_scores, match_images
    from photos_search.pipeline import index_records

    root, _samples = corpus
    ref_records = scan_images(root / "refs")
    refs = enroll_refs(engine, ref_records, max_side=1920)
    assert refs[0].usable, (refs[0].error, refs[0].warnings)
    gallery = build_gallery(refs, flip_augment=False)
    records = scan_images(root / "inputs")
    db = root / ".cache" / "index.sqlite3"
    with contextlib.suppress(FileNotFoundError):
        shutil.rmtree(db.parent)
    with FaceIndex(db, engine.model_fingerprint) as idx:
        stats = index_records(records, engine, idx, max_side=1920, workers=2, batch_size=32)
        assert stats.n_errors == 0
        assert not stats.interrupted
        fm = idx.load_face_matrix(records)
    res = match_images(fm, gallery, threshold=0.45, review_threshold=0.35, min_face_px=40)
    return {r.rel_path: r for r in res}, fm, face_scores(fm, gallery)


def test_every_copy_matches_the_target(corpus, results) -> None:
    _root, samples = corpus
    by_rel, _fm, _fs = results
    for s in samples:
        if s.expected_bbox is None:
            continue
        r = by_rel[s.rel]
        assert r.status == MatchStatus.MATCH, (s.rel, r)
        assert r.best_score is not None and r.best_score > 0.6, (s.rel, r.best_score)
        assert r.best_bbox is not None
        assert _iou(r.best_bbox, s.expected_bbox) > 0.5, (s.rel, r.best_bbox, s.expected_bbox)


def test_orientation_6_bbox_in_oriented_coordinates(corpus, results, t1_rgb) -> None:
    _root, samples = corpus
    by_rel, _fm, _fs = results
    s = next(x for x in samples if x.rel == "rotated/o6.jpg")
    assert s.stored_bbox is not None and s.expected_bbox is not None
    r = by_rel[s.rel]
    assert r.best_bbox is not None
    # The reported box is in oriented (upright) coordinates, not in the stored pixel grid.
    assert _iou(r.best_bbox, s.expected_bbox) > 0.5
    assert _iou(r.best_bbox, s.stored_bbox) < 0.1
    # And the stored grid really is rotated: the target sits at the rotated box there.
    stored = Image.open(_root / "inputs" / s.rel)
    assert stored.size == (t1_rgb.height, t1_rgb.width)


def test_other_faces_score_low(corpus, results) -> None:
    _root, samples = corpus
    _by_rel, fm, fs = results
    index_of = {r.rel_path: i for i, r in enumerate(fm.records)}
    for s in samples:
        i = index_of[s.rel]
        faces = np.flatnonzero(fm.face_image == i)
        if s.expected_bbox is None:
            assert np.all(fs[faces] < 0.35), (s.rel, fs[faces])
            continue
        best = int(faces[np.argmax(fs[faces])])
        assert len(faces) >= 4, s.rel
        others = np.array([f for f in faces if f != best])
        assert np.all(fs[others] < 0.35), (s.rel, fs[others])


def test_negatives_do_not_match(results) -> None:
    by_rel, _fm, _fs = results
    assert by_rel["neg/t1_without.jpg"].status == MatchStatus.NO_MATCH
    assert by_rel["neg/t1_without.jpg"].n_faces >= 4
    assert by_rel["neg/mask.jpg"].status in (MatchStatus.NO_MATCH, MatchStatus.NO_FACE)


def test_provider_is_auto_selection(engine) -> None:
    from photos_search.engine import expected_provider_tag

    assert engine.provider_tag == expected_provider_tag("auto")


# --- regression: `run` then `match` produce byte-identical reports ----------------------------


def test_cli_run_then_match_byte_identical(
    corpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging

    from typer.testing import CliRunner

    import photos_search.cli as cli_mod
    from photos_search.cli import app

    src_root, _samples = corpus
    work = tmp_path / "proj"
    shutil.copytree(src_root / "refs", work / "refs")
    shutil.copytree(src_root / "inputs", work / "inputs")
    monkeypatch.chdir(work)
    runner = CliRunner()
    try:
        r = runner.invoke(app, ["run", "--workers", "2"])
        assert r.exit_code == 0, r.output
        csv1 = (work / "outputs" / "report.csv").read_bytes()
        json1 = (work / "outputs" / "report.json").read_bytes()
        assert csv1.count(b"\n") == 1 + len(list((work / "inputs").rglob("*.*")))

        def no_engine(*a: object, **k: object) -> None:
            raise AssertionError("match must not create an engine")

        monkeypatch.setattr(cli_mod, "_make_engine", no_engine)
        r = runner.invoke(app, ["match"])
        assert r.exit_code == 0, r.output
        assert (work / "outputs" / "report.csv").read_bytes() == csv1
        assert (work / "outputs" / "report.json").read_bytes() == json1
    finally:
        root = logging.getLogger()
        for h in list(root.handlers):
            if getattr(h, "_photos_search_handler", False):
                root.removeHandler(h)
                h.close()
