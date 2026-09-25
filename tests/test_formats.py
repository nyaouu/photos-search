"""Additional image formats: AVIF(S), TIFF, GIF, JFIF, JPE and MPO.

Scanning accepts the new extensions case-insensitively, and decoding yields C-contiguous HxWx3
uint8 BGR with the right orientation, frame 0 of multi-frame files, alpha composited on white, and
the same JPEG draft fast path for the JPEG-family containers.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import draw_faces, record_for, save_image
from PIL import Image, JpegImagePlugin

from photos_search.imageio import IMAGE_EXTENSIONS, decode_image, is_image_file, scan_images
from photos_search.types import DecodedImage, DecodeFailure

NEW_SUFFIXES = [".avif", ".avifs", ".tif", ".tiff", ".gif", ".jfif", ".jpe", ".mpo"]

QUAD = {"tl": (255, 0, 0), "tr": (0, 255, 0), "bl": (0, 0, 255), "br": (255, 255, 255)}


def _canonical(w: int = 96, h: int = 48) -> Image.Image:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[: h // 2, : w // 2] = QUAD["tl"]
    arr[: h // 2, w // 2 :] = QUAD["tr"]
    arr[h // 2 :, : w // 2] = QUAD["bl"]
    arr[h // 2 :, w // 2 :] = QUAD["br"]
    return Image.fromarray(arr, "RGB")


def _check_bgr(img: np.ndarray, h: int, w: int) -> None:
    assert img.dtype == np.uint8
    assert img.shape == (h, w, 3)
    assert img.flags["C_CONTIGUOUS"]


def _rgb_at(img: np.ndarray, y: int, x: int) -> tuple[int, ...]:
    return tuple(int(v) for v in img[y, x][::-1])


def _close(got: tuple[int, ...], exp: tuple[int, ...], tol: int = 40) -> bool:
    return all(abs(a - b) <= tol for a, b in zip(got, exp, strict=True))


def _assert_quadrants(img: np.ndarray, h: int, w: int) -> None:
    pts = {
        "tl": (h // 4, w // 4),
        "tr": (h // 4, 3 * w // 4),
        "bl": (3 * h // 4, w // 4),
        "br": (3 * h // 4, 3 * w // 4),
    }
    for name, (y, x) in pts.items():
        got = _rgb_at(img, y, x)
        assert _close(got, QUAD[name]), (name, got, QUAD[name])


def _decoded(path: Path, root: Path, max_side: int = 1920) -> DecodedImage:
    res = decode_image(record_for(path, root), max_side)
    assert isinstance(res, DecodedImage), getattr(res, "error", "")
    return res


# --- extensions and scanning ------------------------------------------------------------------


def test_new_extensions_in_constant() -> None:
    assert set(NEW_SUFFIXES) <= IMAGE_EXTENSIONS


@pytest.mark.parametrize("suffix", NEW_SUFFIXES)
def test_is_image_file_new_extensions_case_insensitive(suffix: str) -> None:
    stem = "photo"
    assert is_image_file(stem + suffix)
    assert is_image_file(stem + suffix.upper())
    mixed = suffix[:2].upper() + suffix[2:]  # e.g. ".Avif"
    assert is_image_file(stem + mixed)
    assert not is_image_file("." + stem + suffix)
    assert not is_image_file("._" + stem + suffix)
    assert not is_image_file(stem + suffix + ".bak")


@pytest.mark.parametrize("name", ["PHOTO.TIFF", "x.Avif", "a.GIF", "b.JFIF", "c.Jpe", "d.MPO"])
def test_is_image_file_examples(name: str) -> None:
    assert is_image_file(name)


def test_scan_picks_up_new_formats(tmp_path: Path) -> None:
    root = tmp_path / "inputs"
    names = [f"ev/{i}{s}" for i, s in enumerate(NEW_SUFFIXES)] + ["UP/X.TIFF", "UP/Y.Avif"]
    hidden = ["ev/._a.tif", ".hidden.gif", "ev/.b.avif"]
    for rel in [*names, *hidden]:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    assert [r.rel_path for r in scan_images(root)] == sorted(names)


# --- decode: every new format → oriented BGR --------------------------------------------------


@pytest.mark.parametrize("suffix", NEW_SUFFIXES)
def test_decode_new_formats_quadrants(tmp_path: Path, suffix: str) -> None:
    canon = _canonical()
    p = save_image(canon, tmp_path / f"q{suffix}")
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, canon.height, canon.width)
    assert (res.orig_width, res.orig_height) == canon.size
    assert res.scale == 1.0
    _assert_quadrants(res.image, canon.height, canon.width)


@pytest.mark.parametrize("suffix", NEW_SUFFIXES)
def test_decode_new_formats_uppercase_suffix(tmp_path: Path, suffix: str) -> None:
    canon = _canonical()
    p = save_image(canon, tmp_path / f"Q{suffix.upper()}")
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, canon.height, canon.width)


@pytest.mark.parametrize("suffix", NEW_SUFFIXES)
def test_decode_new_formats_downscale(tmp_path: Path, suffix: str) -> None:
    canon = _canonical(800, 400)
    p = save_image(canon, tmp_path / f"big{suffix}")
    res = _decoded(p, tmp_path, max_side=200)
    h, w = res.image.shape[:2]
    assert max(h, w) == 200
    assert (res.orig_width, res.orig_height) == (800, 400)
    assert res.scale == pytest.approx(200 / 800, rel=0.02)
    assert res.image.flags["C_CONTIGUOUS"]
    _assert_quadrants(res.image, h, w)


# --- EXIF orientation -------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".avif", ".tif", ".tiff", ".jfif", ".jpe"])
@pytest.mark.parametrize("orientation", [3, 6, 8])
def test_exif_orientation_new_formats(tmp_path: Path, suffix: str, orientation: int) -> None:
    inverse = {
        3: Image.Transpose.ROTATE_180,
        6: Image.Transpose.ROTATE_90,
        8: Image.Transpose.ROTATE_270,
    }
    canon = _canonical()  # displayed 96x48
    stored = canon.transpose(inverse[orientation])
    p = save_image(stored, tmp_path / f"o{orientation}{suffix}", orientation=orientation)
    with Image.open(p) as check:
        if check.getexif().get(0x0112) != orientation:
            pytest.skip(f"Pillow did not write EXIF orientation into {suffix}")
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, canon.height, canon.width)
    assert (res.orig_width, res.orig_height) == canon.size
    _assert_quadrants(res.image, canon.height, canon.width)


# --- multi-frame: frame 0 is decoded ----------------------------------------------------------


@pytest.mark.parametrize(("suffix", "fmt"), [(".gif", "GIF"), (".tif", "TIFF"), (".mpo", "MPO")])
def test_multiframe_decodes_frame_0(tmp_path: Path, suffix: str, fmt: str) -> None:
    f0 = Image.new("RGB", (60, 40), (255, 0, 0))
    f1 = Image.new("RGB", (60, 40), (0, 0, 255))
    p = tmp_path / f"multi{suffix}"
    f0.save(p, format=fmt, save_all=True, append_images=[f1])
    with Image.open(p) as check:
        assert getattr(check, "n_frames", 1) == 2
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, 40, 60)
    got = _rgb_at(res.image, 20, 30)
    assert _close(got, (255, 0, 0)), got


def test_multiframe_frame_1_differs_in_size(tmp_path: Path) -> None:
    # A 2-page TIFF whose second page has different dims: dims come from page 0.
    p = tmp_path / "pages.tiff"
    Image.new("RGB", (60, 40), (255, 0, 0)).save(
        p, format="TIFF", save_all=True, append_images=[Image.new("RGB", (30, 90), (0, 0, 255))]
    )
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, 40, 60)
    assert (res.orig_width, res.orig_height) == (60, 40)


# --- GIF palette and transparency -------------------------------------------------------------


def test_gif_transparency_composited_on_white(tmp_path: Path) -> None:
    img = Image.new("P", (40, 20), 0)
    img.putpalette([0, 0, 255, 255, 0, 0] + [0] * (256 * 3 - 6))
    img.paste(1, (20, 0, 40, 20))  # right half uses palette index 1, declared transparent
    p = tmp_path / "alpha.gif"
    img.save(p, format="GIF", transparency=1)
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, 20, 40)
    assert tuple(int(v) for v in res.image[10, 5]) == (255, 0, 0)  # BGR blue, opaque
    assert tuple(int(v) for v in res.image[10, 35]) == (255, 255, 255)


def test_gif_palette_without_transparency(tmp_path: Path) -> None:
    img = Image.new("RGB", (30, 20), (10, 200, 30)).convert("P")
    p = tmp_path / "pal.gif"
    img.save(p, format="GIF")
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, 20, 30)
    assert _close(_rgb_at(res.image, 10, 15), (10, 200, 30), tol=30)


# --- TIFF variants ----------------------------------------------------------------------------


def test_tiff_16bit_grayscale(tmp_path: Path) -> None:
    arr = np.full((30, 40), 40000, dtype=np.uint16)
    arr[:, 20:] = 0
    p = tmp_path / "deep.tif"
    Image.fromarray(arr).save(p, format="TIFF")
    with Image.open(p) as check:
        assert check.mode.startswith("I;16")
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, 30, 40)
    left, right = res.image[10, 5], res.image[10, 35]
    assert int(left.min()) > 100  # scaled, not clipped to 255 or wrapped
    assert int(left.max()) < 255
    assert int(right.max()) == 0


def test_tiff_cmyk(tmp_path: Path) -> None:
    p = tmp_path / "cmyk.tiff"
    Image.new("CMYK", (40, 30), (0, 255, 255, 0)).save(p, format="TIFF")
    with Image.open(p) as check:
        assert check.mode == "CMYK"
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, 30, 40)
    b, g, r = (int(v) for v in res.image[15, 20])
    assert r > 180 and g < 80 and b < 80, (b, g, r)


def test_tiff_rgba_composited_on_white(tmp_path: Path) -> None:
    arr = np.zeros((20, 40, 4), dtype=np.uint8)
    arr[:, :20] = (0, 0, 255, 255)
    arr[:, 20:] = (0, 0, 0, 0)
    p = tmp_path / "alpha.tif"
    Image.fromarray(arr, "RGBA").save(p, format="TIFF")
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, 20, 40)
    assert tuple(int(v) for v in res.image[10, 5]) == (255, 0, 0)
    assert tuple(int(v) for v in res.image[10, 35]) == (255, 255, 255)


@pytest.mark.parametrize("compression", ["tiff_lzw", "tiff_adobe_deflate", "jpeg"])
def test_tiff_compressions(tmp_path: Path, compression: str) -> None:
    canon = _canonical()
    p = tmp_path / f"c-{compression}.tif"
    try:
        canon.save(p, format="TIFF", compression=compression)
    except (OSError, ValueError) as exc:  # pragma: no cover - depends on libtiff build
        pytest.skip(f"Pillow cannot write TIFF with {compression}: {exc}")
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, canon.height, canon.width)
    _assert_quadrants(res.image, canon.height, canon.width)


def test_avif_with_alpha_composited_on_white(tmp_path: Path) -> None:
    arr = np.zeros((32, 64, 4), dtype=np.uint8)
    arr[:, :32] = (0, 0, 255, 255)
    arr[:, 32:] = (0, 0, 0, 0)
    p = tmp_path / "alpha.avif"
    Image.fromarray(arr, "RGBA").save(p, format="AVIF", quality=100)
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, 32, 64)
    assert _close(_rgb_at(res.image, 16, 8), (0, 0, 255))
    assert _close(_rgb_at(res.image, 16, 56), (255, 255, 255))


# --- JPEG-family draft fast path --------------------------------------------------------------


@pytest.fixture
def draft_spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str | None, Any]]:
    """Records ``(format, result)`` for every JpegImageFile.draft call (MPO inherits it)."""
    calls: list[tuple[str | None, Any]] = []
    real = JpegImagePlugin.JpegImageFile.draft

    def spy(self: Any, mode: Any, size: Any) -> Any:
        out = real(self, mode, size)
        calls.append((self.format, out))
        return out

    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "draft", spy)
    return calls


@pytest.mark.parametrize("suffix", [".jfif", ".jpe", ".mpo"])
def test_jpeg_family_uses_draft_like_jpeg(
    tmp_path: Path, suffix: str, draft_spy: list[tuple[str | None, Any]]
) -> None:
    img = draw_faces((2400, 1200), [((255, 0, 0), (200, 200, 800, 800))])
    ref = _decoded(save_image(img, tmp_path / "ref.jpg"), tmp_path, max_side=500)
    assert draft_spy and draft_spy[-1][1] is not None, "baseline JPEG must use draft"
    draft_spy.clear()

    p = save_image(img, tmp_path / f"x{suffix}")
    res = _decoded(p, tmp_path, max_side=500)
    assert draft_spy, f"{suffix} did not call draft"
    assert draft_spy[-1][1] is not None, f"{suffix} draft was a no-op"
    assert res.image.shape == ref.image.shape
    assert res.scale == pytest.approx(ref.scale)
    assert (res.orig_width, res.orig_height) == (2400, 1200)
    assert _close(_rgb_at(res.image, 100, 100), (255, 0, 0))


def test_mpo_draft_keeps_frame_0(tmp_path: Path, draft_spy: list[tuple[str | None, Any]]) -> None:
    f0 = Image.new("RGB", (2400, 1200), (255, 0, 0))
    f1 = Image.new("RGB", (2400, 1200), (0, 0, 255))
    p = tmp_path / "pair.mpo"
    f0.save(p, format="MPO", quality=95, save_all=True, append_images=[f1])
    res = _decoded(p, tmp_path, max_side=500)
    assert max(res.image.shape[:2]) == 500
    assert _close(_rgb_at(res.image, 100, 100), (255, 0, 0))
    assert any(fmt == "MPO" and out is not None for fmt, out in draft_spy), draft_spy


def test_non_jpeg_formats_do_not_draft(
    tmp_path: Path, draft_spy: list[tuple[str | None, Any]]
) -> None:
    for suffix in (".tif", ".gif", ".avif"):
        p = save_image(_canonical(1200, 600), tmp_path / f"n{suffix}")
        res = _decoded(p, tmp_path, max_side=300)
        assert max(res.image.shape[:2]) == 300
    assert draft_spy == []


def test_jfif_orientation_with_draft(tmp_path: Path) -> None:
    stored = _canonical(1200, 600).transpose(Image.Transpose.ROTATE_90)  # stored 600x1200
    p = save_image(stored, tmp_path / "rot.jfif", orientation=6)
    res = _decoded(p, tmp_path, max_side=300)
    h, w = res.image.shape[:2]
    assert (res.orig_width, res.orig_height) == (1200, 600)
    assert (w, h) == (300, 150)
    _assert_quadrants(res.image, h, w)


# --- garbage never raises ---------------------------------------------------------------------


@pytest.mark.parametrize("suffix", NEW_SUFFIXES)
@pytest.mark.parametrize("kind", ["garbage", "zero", "truncated"])
def test_bad_new_format_files_return_failure(tmp_path: Path, suffix: str, kind: str) -> None:
    p = tmp_path / f"bad{suffix}"
    if kind == "garbage":
        p.write_bytes(b"this is not an image at all \x00\x01\x02" * 50)
    elif kind == "zero":
        p.write_bytes(b"")
    else:
        buf = io.BytesIO()
        full = tmp_path / f"full{suffix}"
        save_image(_canonical(400, 300), full)
        buf.write(full.read_bytes()[:64])
        full.unlink()
        p.write_bytes(buf.getvalue())
    rec = record_for(p, tmp_path)
    res = decode_image(rec, 1920)
    assert isinstance(res, DecodeFailure)
    assert res.record == rec
    assert isinstance(res.error, str) and res.error


def test_mpo_structured_jpg_keeps_full_decode(
    tmp_path: Path, draft_spy: list[tuple[str | None, Any]]
) -> None:
    # Phone JPEGs with an MPF gain map open as MPO; under PIPELINE_VERSION 1 they are not drafted,
    # so the cached output of existing libraries does not change.
    f0 = Image.new("RGB", (2400, 1200), (255, 0, 0))
    p = tmp_path / "phone.jpg"
    f0.save(p, format="MPO", quality=95, save_all=True, append_images=[f0.copy()])
    with Image.open(p) as check:
        assert check.format == "MPO"
    res = _decoded(p, tmp_path, max_side=500)
    assert max(res.image.shape[:2]) == 500
    assert (res.orig_width, res.orig_height) == (2400, 1200)
    assert not any(out is not None for _, out in draft_spy), draft_spy


# --- TIFF float and LAB pixel modes -----------------------------------------------------------


@pytest.mark.parametrize(
    ("lo", "hi", "exp_lo", "exp_hi"),
    [
        (0.0, 1.0, 0, 255),  # normalized
        (0.0, 200.0, 0, 200),  # already 8-bit range
        (0.0, 40000.0, 0, round(40000 / 257)),  # 16-bit range
        (-10.0, 10.0, 0, 255),  # arbitrary: min-max stretch
    ],
)
def test_tiff_float_ranges(tmp_path: Path, lo: float, hi: float, exp_lo: int, exp_hi: int) -> None:
    arr = np.full((20, 40), lo, dtype=np.float32)
    arr[:, 20:] = hi
    p = tmp_path / "float.tif"
    Image.fromarray(arr, "F").save(p, format="TIFF")
    with Image.open(p) as check:
        assert check.mode == "F"
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, 20, 40)
    assert tuple(int(v) for v in res.image[10, 5]) == (exp_lo,) * 3
    assert tuple(int(v) for v in res.image[10, 35]) == (exp_hi,) * 3


def test_tiff_float_nonfinite_pixels_become_black(tmp_path: Path) -> None:
    arr = np.full((20, 40), 1.0, dtype=np.float32)
    arr[:, :10] = np.nan
    p = tmp_path / "nan.tif"
    Image.fromarray(arr, "F").save(p, format="TIFF")
    res = _decoded(p, tmp_path)
    assert tuple(int(v) for v in res.image[10, 5]) == (0, 0, 0)
    assert tuple(int(v) for v in res.image[10, 35]) == (255, 255, 255)


def test_tiff_float_all_nan_is_failure(tmp_path: Path) -> None:
    p = tmp_path / "allnan.tif"
    Image.fromarray(np.full((10, 10), np.nan, dtype=np.float32), "F").save(p, format="TIFF")
    res = decode_image(record_for(p, tmp_path), 1920)
    assert isinstance(res, DecodeFailure)
    assert "finite" in res.error


def test_tiff_lab(tmp_path: Path) -> None:
    from PIL import ImageCms

    rgb = Image.new("RGB", (40, 30), (220, 40, 40))
    to_lab = ImageCms.buildTransform(
        ImageCms.createProfile("sRGB"), ImageCms.createProfile("LAB"), "RGB", "LAB"
    )
    lab = ImageCms.applyTransform(rgb, to_lab)
    assert lab is not None and lab.mode == "LAB"
    p = tmp_path / "lab.tif"
    try:
        lab.save(p, format="TIFF")
    except (OSError, ValueError) as exc:  # pragma: no cover - depends on the Pillow build
        pytest.skip(f"Pillow cannot write LAB TIFF: {exc}")
    with Image.open(p) as check:
        if check.mode != "LAB":  # pragma: no cover
            pytest.skip(f"LAB TIFF reopened as {check.mode}")
    res = _decoded(p, tmp_path)
    _check_bgr(res.image, 30, 40)
    assert _close(_rgb_at(res.image, 15, 20), (220, 40, 40), tol=30), _rgb_at(res.image, 15, 20)


# --- keyed transparency (GIF frames decoded as L / RGB) ---------------------------------------


@pytest.mark.parametrize(
    ("mode", "opaque", "key"), [("L", 60, 200), ("RGB", (0, 0, 255), (1, 2, 3))]
)
def test_keyed_transparency_only_for_gif_frames(mode: str, opaque: Any, key: Any) -> None:
    from photos_search.imageio import _to_rgb_array

    img = Image.new(mode, (40, 20), opaque)
    img.paste(key, (20, 0, 40, 20))
    img.info["transparency"] = key
    keyed = _to_rgb_array(img, keyed_transparency=True)
    assert tuple(int(v) for v in keyed[10, 35]) == (255, 255, 255)
    plain = _to_rgb_array(img)
    assert tuple(int(v) for v in plain[10, 35]) != (255, 255, 255)
    assert tuple(int(v) for v in keyed[10, 5]) == tuple(int(v) for v in plain[10, 5])
