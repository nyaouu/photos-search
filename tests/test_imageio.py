"""imageio.py: scanning rules and decoding (never raises, EXIF orientation, modes, downscale)."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from conftest import OWNER, draw_faces, record_for, save_image
from PIL import Image

from photos_search import imageio
from photos_search.imageio import (
    IMAGE_EXTENSIONS,
    decode_image,
    is_image_file,
    iter_images,
    load_bgr,
    scan_images,
)
from photos_search.types import DecodedImage, DecodeFailure, ImageRecord

# --- is_image_file / scanning -----------------------------------------------------------------


def test_extensions_constant() -> None:
    assert (
        frozenset(
            {
                ".jpg",
                ".jpeg",
                ".jfif",
                ".jpe",
                ".mpo",
                ".png",
                ".webp",
                ".bmp",
                ".heic",
                ".heif",
                ".avif",
                ".avifs",
                ".tif",
                ".tiff",
                ".gif",
            }
        )
        == IMAGE_EXTENSIONS
    )
    assert imageio.MAX_IMAGE_PIXELS == 300_000_000


@pytest.mark.parametrize(
    ("name", "ok"),
    [
        ("a.jpg", True),
        ("a.JPG", True),
        ("a.JpEg", True),
        ("a.png", True),
        ("a.PNG", True),
        ("a.webp", True),
        ("a.bmp", True),
        ("a.HEIC", True),
        ("a.heif", True),
        ("my photo ภาพ.jpg", True),
        ("a.txt", False),
        ("a.gif", True),
        ("a.gifv", False),
        ("a.svg", False),
        ("a.jpg.bak", False),
        ("jpg", False),
        (".hidden.jpg", False),
        ("._a.jpg", False),
        (".DS_Store", False),
    ],
)
def test_is_image_file(name: str, ok: bool) -> None:
    assert is_image_file(name) is ok


def _touch(root: Path, rel: str, data: bytes = b"x") -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "inputs"
    for rel in [
        "b.jpg",
        "a.PNG",
        "sub/c.jpeg",
        "sub/deeper/d.webp",
        "sub/deeper/e.HEIC",
        "zz/café photo.jpg",
        "ภาพ ถ่าย/รูป 1.jpg",
        "notes.txt",
        ".hidden.jpg",
        "._b.jpg",
        ".hiddendir/x.jpg",
        "sub/._c.jpeg",
        "sub/.cache/y.png",
    ]:
        _touch(root, rel, data=rel.encode())
    return root


EXPECTED_REL = sorted(
    [
        "a.PNG",
        "b.jpg",
        "sub/c.jpeg",
        "sub/deeper/d.webp",
        "sub/deeper/e.HEIC",
        "zz/café photo.jpg",
        "ภาพ ถ่าย/รูป 1.jpg",
    ]
)


def test_scan_filters_and_orders(tree: Path) -> None:
    recs = scan_images(tree)
    assert [r.rel_path for r in recs] == EXPECTED_REL


def test_scan_record_fields(tree: Path) -> None:
    for r in scan_images(tree):
        assert r.path == tree.absolute() / r.rel_path
        assert r.path.is_absolute()
        st = r.path.stat()
        assert r.size == st.st_size
        assert r.mtime_ns == st.st_mtime_ns
        assert "\\" not in r.rel_path


def test_scan_deterministic(tree: Path) -> None:
    assert scan_images(tree) == scan_images(tree)
    assert sorted(iter_images(tree), key=lambda r: r.rel_path) == scan_images(tree)


def test_scan_empty_and_missing(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert scan_images(empty) == []
    with pytest.raises(FileNotFoundError):
        scan_images(tmp_path / "missing")
    f = _touch(tmp_path, "file.jpg")
    with pytest.raises(NotADirectoryError):
        scan_images(f)


def test_scan_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "inputs"
    real = _touch(tmp_path, "elsewhere/real.jpg")
    _touch(tmp_path, "elsewhere/dir/inside.jpg")
    root.mkdir()
    os.symlink(real, root / "link.jpg")
    os.symlink(tmp_path / "elsewhere" / "dir", root / "linkdir", target_is_directory=True)
    os.symlink(tmp_path / "nowhere.jpg", root / "broken.jpg")
    recs = scan_images(root)
    assert [r.rel_path for r in recs] == ["link.jpg"]
    # stat follows the link; path is not resolved.
    assert recs[0].path == root.absolute() / "link.jpg"
    assert recs[0].size == real.stat().st_size


# --- decode: failures never raise ---------------------------------------------------------------


@pytest.mark.parametrize("kind", ["zero", "truncated", "garbage"])
def test_decode_bad_files_return_failure(
    tmp_path: Path, bad_file_factory: Callable[[str, str], Path], kind: str
) -> None:
    p = bad_file_factory(f"bad-{kind}.jpg", kind)
    rec = record_for(p, tmp_path / "inputs")
    res = decode_image(rec, 1920)
    assert isinstance(res, DecodeFailure)
    assert res.record == rec
    assert isinstance(res.error, str) and res.error


def test_decode_missing_file_returns_failure(tmp_path: Path) -> None:
    rec = ImageRecord(tmp_path / "gone.jpg", "gone.jpg", 10, 10)
    assert isinstance(decode_image(rec, 1920), DecodeFailure)


def test_decode_wrong_extension_content(tmp_path: Path) -> None:
    # A PNG named .jpg still decodes (content sniffing).
    p = save_image(draw_faces((64, 48), [(OWNER, (8, 8, 40, 40))]), tmp_path / "x.jpg", "PNG")
    res = decode_image(record_for(p, tmp_path), 1920)
    assert isinstance(res, DecodedImage)


def test_load_bgr_raises_on_bad(
    tmp_path: Path, bad_file_factory: Callable[[str, str], Path]
) -> None:
    p = bad_file_factory("z.jpg", "zero")
    with pytest.raises(Exception):  # noqa: B017 - any error type is acceptable
        load_bgr(p, 1920)


# --- decode: output format ----------------------------------------------------------------------


def _check_bgr(img: np.ndarray, h: int, w: int) -> None:
    assert img.dtype == np.uint8
    assert img.shape == (h, w, 3)
    assert img.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize("suffix", [".png", ".jpg", ".webp", ".bmp", ".heic"])
def test_decode_formats_bgr(tmp_path: Path, suffix: str) -> None:
    img = draw_faces((80, 60), [((255, 0, 0), (0, 0, 80, 60))])  # pure red RGB
    p = save_image(img, tmp_path / f"red{suffix}")
    res = decode_image(record_for(p, tmp_path), 1920)
    assert isinstance(res, DecodedImage), getattr(res, "error", "")
    _check_bgr(res.image, 60, 80)
    assert (res.orig_width, res.orig_height) == (80, 60)
    assert res.scale == 1.0
    b, g, r = (int(v) for v in res.image[30, 40])
    assert r > 200 and g < 50 and b < 50, (b, g, r)


def test_decode_grayscale(tmp_path: Path) -> None:
    p = tmp_path / "gray.png"
    Image.new("L", (40, 30), 100).save(p)
    res = decode_image(record_for(p, tmp_path), 1920)
    assert isinstance(res, DecodedImage)
    _check_bgr(res.image, 30, 40)
    assert tuple(int(v) for v in res.image[10, 10]) == (100, 100, 100)


def test_decode_la_and_palette(tmp_path: Path) -> None:
    p1 = tmp_path / "la.png"
    Image.new("LA", (20, 10), (50, 255)).save(p1)
    p2 = tmp_path / "pal.png"
    Image.new("RGB", (20, 10), (10, 200, 30)).convert("P").save(p2)
    for p in (p1, p2):
        res = decode_image(record_for(p, tmp_path), 1920)
        assert isinstance(res, DecodedImage)
        _check_bgr(res.image, 10, 20)


def test_decode_rgba_composited_on_white(tmp_path: Path) -> None:
    arr = np.zeros((20, 40, 4), dtype=np.uint8)
    arr[:, :20] = (0, 0, 255, 255)  # opaque blue on the left
    arr[:, 20:] = (0, 0, 0, 0)  # fully transparent on the right
    p = tmp_path / "alpha.png"
    Image.fromarray(arr, "RGBA").save(p)
    res = decode_image(record_for(p, tmp_path), 1920)
    assert isinstance(res, DecodedImage)
    _check_bgr(res.image, 20, 40)
    assert tuple(int(v) for v in res.image[10, 5]) == (255, 0, 0)  # BGR blue
    assert tuple(int(v) for v in res.image[10, 35]) == (255, 255, 255)


def test_decode_cmyk_jpeg(tmp_path: Path) -> None:
    p = tmp_path / "cmyk.jpg"
    Image.new("CMYK", (40, 30), (0, 255, 255, 0)).save(p, quality=95)  # red in CMYK
    res = decode_image(record_for(p, tmp_path), 1920)
    assert isinstance(res, DecodedImage)
    _check_bgr(res.image, 30, 40)
    b, g, r = (int(v) for v in res.image[15, 20])
    assert r > 180 and g < 80 and b < 80, (b, g, r)


def test_decode_16bit_png(tmp_path: Path) -> None:
    arr = np.full((30, 40), 40000, dtype=np.uint16)
    arr[:, 20:] = 0
    p = tmp_path / "deep.png"
    Image.fromarray(arr).save(p)
    res = decode_image(record_for(p, tmp_path), 1920)
    assert isinstance(res, DecodedImage)
    _check_bgr(res.image, 30, 40)
    assert int(res.image[10, 5].min()) > int(res.image[10, 35].max())


# --- EXIF orientation -------------------------------------------------------------------------

QUAD = {  # RGB colors of the canonical (displayed) image quadrants
    "tl": (255, 0, 0),
    "tr": (0, 255, 0),
    "bl": (0, 0, 255),
    "br": (255, 255, 255),
}
# Transpose that turns the canonical image into stored pixels for each orientation tag, i.e. the
# inverse of what exif_transpose applies.
INVERSE = {
    1: None,
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,
}


def _canonical(w: int = 96, h: int = 48) -> Image.Image:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[: h // 2, : w // 2] = QUAD["tl"]
    arr[: h // 2, w // 2 :] = QUAD["tr"]
    arr[h // 2 :, : w // 2] = QUAD["bl"]
    arr[h // 2 :, w // 2 :] = QUAD["br"]
    return Image.fromarray(arr, "RGB")


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_orientation(tmp_path: Path, orientation: int, fmt: str) -> None:
    canon = _canonical()
    inv = INVERSE[orientation]
    stored = canon if inv is None else canon.transpose(inv)
    p = save_image(stored, tmp_path / f"o{orientation}.{fmt.lower()}", fmt, orientation=orientation)
    res = decode_image(record_for(p, tmp_path), 1920)
    assert isinstance(res, DecodedImage), getattr(res, "error", "")
    h, w = canon.height, canon.width
    _check_bgr(res.image, h, w)
    assert (res.orig_width, res.orig_height) == (w, h)
    pts = {"tl": (h // 4, w // 4), "tr": (h // 4, 3 * w // 4)}
    pts |= {"bl": (3 * h // 4, w // 4), "br": (3 * h // 4, 3 * w // 4)}
    for name, (y, x) in pts.items():
        got_rgb = tuple(int(v) for v in res.image[y, x][::-1])
        exp = QUAD[name]
        assert all(abs(a - b) <= 40 for a, b in zip(got_rgb, exp, strict=True)), (
            orientation,
            name,
            got_rgb,
            exp,
        )


# --- downscale --------------------------------------------------------------------------------


def test_downscale_png(tmp_path: Path) -> None:
    p = save_image(draw_faces((1000, 500), [(OWNER, (100, 100, 300, 300))]), tmp_path / "big.png")
    res = decode_image(record_for(p, tmp_path), 400)
    assert isinstance(res, DecodedImage)
    h, w = res.image.shape[:2]
    assert max(h, w) <= 400
    assert max(h, w) >= 398
    assert (res.orig_width, res.orig_height) == (1000, 500)
    assert res.scale == pytest.approx(max(h, w) / 1000)
    assert w / h == pytest.approx(2.0, rel=0.02)


def test_downscale_jpeg_draft_keeps_original_size(tmp_path: Path) -> None:
    p = save_image(draw_faces((2400, 1200), [(OWNER, (200, 200, 800, 800))]), tmp_path / "b.jpg")
    res = decode_image(record_for(p, tmp_path), 500)
    assert isinstance(res, DecodedImage)
    h, w = res.image.shape[:2]
    assert max(h, w) <= 500
    assert max(h, w) >= 498
    assert (res.orig_width, res.orig_height) == (2400, 1200)
    assert res.scale == pytest.approx(max(h, w) / 2400)


def test_downscale_with_rotation(tmp_path: Path) -> None:
    # Stored 1200x600 with orientation 6 → displayed 600x1200 (portrait).
    stored = draw_faces((1200, 600))
    p = save_image(stored, tmp_path / "rot.jpg", orientation=6)
    res = decode_image(record_for(p, tmp_path), 400)
    assert isinstance(res, DecodedImage)
    h, w = res.image.shape[:2]
    assert h > w
    assert (res.orig_width, res.orig_height) == (600, 1200)
    assert res.scale == pytest.approx(h / 1200)


def test_no_upscale(tmp_path: Path) -> None:
    p = save_image(draw_faces((100, 50)), tmp_path / "small.png")
    img, scale, ow, oh = load_bgr(p, 1920)
    assert img.shape == (50, 100, 3)
    assert (scale, ow, oh) == (1.0, 100, 50)


def test_heic_with_faces(tmp_path: Path) -> None:
    p = save_image(draw_faces((200, 100), [(OWNER, (20, 20, 80, 80))]), tmp_path / "x.heic")
    res = decode_image(record_for(p, tmp_path), 1920)
    assert isinstance(res, DecodedImage), getattr(res, "error", "")
    b, g, r = (int(v) for v in res.image[50, 50])
    assert r > 170 and g < 90 and b < 90


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores chmod")
def test_scan_unreadable_subdir_continues_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "inputs"
    _touch(root, "a.jpg")
    _touch(root, "locked/b.jpg")
    _touch(root, "z/c.jpg")
    locked = root / "locked"
    os.chmod(locked, 0)
    try:
        with caplog.at_level(logging.WARNING, logger="photos_search"):
            recs = scan_images(root)
    finally:
        os.chmod(locked, 0o755)
    assert [r.rel_path for r in recs] == ["a.jpg", "z/c.jpg"]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings, "an unreadable directory must be logged at WARNING"
    assert any("locked" in r.getMessage() for r in warnings)
