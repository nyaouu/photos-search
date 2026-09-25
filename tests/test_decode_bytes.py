"""``imageio.decode_bytes`` is exactly ``decode_image`` for in-memory bytes (DESIGN drive §4.6).

For every fixture format, ``decode_bytes(rec, path.read_bytes(), m)`` must equal
``decode_image(rec, m)``: same result type, same ``error`` text, identical pixels and the same
``scale`` / ``orig_width`` / ``orig_height``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import OWNER, draw_faces, record_for, save_image
from PIL import Image, ImageCms, JpegImagePlugin

import photos_search.imageio as imageio
from photos_search.imageio import decode_bytes, decode_image, load_bgr
from photos_search.sources.base import DecodeBytesFn
from photos_search.types import DecodedImage, DecodeFailure, DecodeResult, ImageRecord

_: DecodeBytesFn = decode_bytes

QUAD = {"tl": (255, 0, 0), "tr": (0, 255, 0), "bl": (0, 0, 255), "br": (255, 255, 255)}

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


def _assert_same(a: DecodeResult, b: DecodeResult) -> None:
    assert type(a) is type(b), (a, b)
    assert a.record == b.record
    if isinstance(a, DecodeFailure):
        assert isinstance(b, DecodeFailure)
        assert a.error == b.error
        return
    assert isinstance(a, DecodedImage) and isinstance(b, DecodedImage)
    assert a.image.dtype == b.image.dtype == np.uint8
    assert a.image.flags["C_CONTIGUOUS"] and b.image.flags["C_CONTIGUOUS"]
    assert np.array_equal(a.image, b.image)
    assert a.scale == b.scale
    assert (a.orig_width, a.orig_height) == (b.orig_width, b.orig_height)


def _check(path: Path, root: Path, max_side: int = 1920) -> DecodeResult:
    rec = record_for(path, root)
    expected = decode_image(rec, max_side)
    got = decode_bytes(rec, path.read_bytes(), max_side)
    _assert_same(got, expected)
    return got


# --- fixture builders (write only under tmp_path) ---------------------------------------------


def _mpo(path: Path, size: tuple[int, int] = (2400, 1200)) -> Path:
    f0 = Image.new("RGB", size, (255, 0, 0))
    f1 = Image.new("RGB", size, (0, 0, 255))
    f0.save(path, format="MPO", quality=95, save_all=True, append_images=[f1])
    with Image.open(path) as check:
        assert check.format == "MPO"
    return path


def _gif_transparent(path: Path) -> Path:
    img = Image.new("P", (40, 20), 0)
    img.putpalette([0, 0, 255, 255, 0, 0] + [0] * (256 * 3 - 6))
    img.paste(1, (20, 0, 40, 20))
    img.save(path, format="GIF", transparency=1)
    return path


def _gif_multi(path: Path) -> Path:
    Image.new("RGB", (60, 40), (255, 0, 0)).save(
        path, format="GIF", save_all=True, append_images=[Image.new("RGB", (60, 40), (0, 0, 255))]
    )
    return path


def _tiff_pages(path: Path) -> Path:
    Image.new("RGB", (60, 40), (255, 0, 0)).save(
        path,
        format="TIFF",
        save_all=True,
        append_images=[Image.new("RGB", (30, 90), (0, 0, 255))],
    )
    return path


def _tiff_float(path: Path, lo: float = -10.0, hi: float = 10.0) -> Path:
    arr = np.full((20, 40), lo, dtype=np.float32)
    arr[:, 20:] = hi
    arr[0, 0] = np.nan
    Image.fromarray(arr, "F").save(path, format="TIFF")
    return path


def _tiff_all_nan(path: Path) -> Path:
    Image.fromarray(np.full((10, 10), np.nan, dtype=np.float32), "F").save(path, format="TIFF")
    return path


def _tiff_16bit(path: Path) -> Path:
    arr = np.zeros((20, 40), dtype=np.uint16)
    arr[:, 20:] = 60000
    Image.fromarray(arr).save(path, format="TIFF")
    return path


def _tiff_cmyk(path: Path) -> Path:
    Image.new("CMYK", (40, 30), (0, 200, 200, 20)).save(path, format="TIFF")
    return path


def _png_rgba(path: Path) -> Path:
    img = Image.new("RGBA", (40, 20), (255, 0, 0, 255))
    img.paste((0, 0, 255, 0), (20, 0, 40, 20))
    img.save(path, format="PNG")
    return path


def _png_16bit(path: Path) -> Path:
    arr = np.zeros((20, 40), dtype=np.uint16)
    arr[:, 20:] = 50000
    Image.fromarray(arr).save(path, format="PNG")
    return path


def _cmyk_jpeg(path: Path) -> Path:
    Image.new("CMYK", (40, 30), (0, 200, 200, 20)).save(path, format="JPEG", quality=95)
    return path


def _faces(size: tuple[int, int] = (320, 240)) -> Image.Image:
    return draw_faces(size, [(OWNER, (40, 40, 160, 180))])


# --- equivalence matrix -----------------------------------------------------------------------

SIMPLE_SUFFIXES = [
    ".jpg",
    ".jpeg",
    ".jfif",
    ".jpe",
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
    ".mpo",
]


@pytest.mark.parametrize("suffix", SIMPLE_SUFFIXES)
@pytest.mark.parametrize("max_side", [1920, 100])
def test_equivalent_simple_formats(tmp_path: Path, suffix: str, max_side: int) -> None:
    p = save_image(_faces(), tmp_path / f"img{suffix}")
    res = _check(p, tmp_path, max_side)
    assert isinstance(res, DecodedImage)


@pytest.mark.parametrize("suffix", [".JPG", ".Png", ".HEIC", ".TIF", ".MPO"])
def test_equivalent_uppercase_suffix(tmp_path: Path, suffix: str) -> None:
    p = save_image(
        _canonical(1200, 600),
        tmp_path / f"up{suffix}",
        {
            ".JPG": "JPEG",
            ".Png": "PNG",
            ".HEIC": "HEIF",
            ".TIF": "TIFF",
            ".MPO": "MPO",
        }[suffix],
    )
    assert isinstance(_check(p, tmp_path, 300), DecodedImage)


@pytest.mark.parametrize("suffix", [".jpg", ".png", ".webp", ".heic", ".avif", ".tif", ".jfif"])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_equivalent_exif_orientations(tmp_path: Path, suffix: str, orientation: int) -> None:
    canon = _canonical()
    inv = INVERSE[orientation]
    stored = canon if inv is None else canon.transpose(inv)
    p = save_image(stored, tmp_path / f"o{orientation}{suffix}", orientation=orientation)
    # HEIF/AVIF orientation is applied by libheif itself; only equivalence is asserted here.
    assert isinstance(_check(p, tmp_path), DecodedImage)


@pytest.mark.parametrize("orientation", [1, 6, 8])
def test_equivalent_orientation_with_draft(tmp_path: Path, orientation: int) -> None:
    canon = _canonical(1200, 600)
    inv = INVERSE[orientation]
    stored = canon if inv is None else canon.transpose(inv)
    p = save_image(stored, tmp_path / f"rot{orientation}.jpg", orientation=orientation)
    res = _check(p, tmp_path, 300)
    assert isinstance(res, DecodedImage)
    assert (res.orig_width, res.orig_height) == (1200, 600)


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


@pytest.mark.parametrize("suffix", [".jpg", ".jpeg", ".jfif", ".jpe"])
def test_equivalent_large_jpeg_draft(
    tmp_path: Path, suffix: str, draft_spy: list[tuple[str | None, Any]]
) -> None:
    img = draw_faces((2400, 1200), [((255, 0, 0), (200, 200, 800, 800))])
    p = save_image(img, tmp_path / f"big{suffix}")
    res = _check(p, tmp_path, 500)
    assert isinstance(res, DecodedImage)
    assert max(res.image.shape[:2]) == 500
    drafted = [out is not None for _fmt, out in draft_spy]
    assert drafted == [True, True], draft_spy  # decode_image and decode_bytes both drafted


@pytest.mark.parametrize(("name", "drafts"), [("pair.mpo", True), ("phone.jpg", False)])
def test_equivalent_mpo(
    tmp_path: Path, name: str, drafts: bool, draft_spy: list[tuple[str | None, Any]]
) -> None:
    p = _mpo(tmp_path / name)
    res = _check(p, tmp_path, 500)
    assert isinstance(res, DecodedImage)
    assert max(res.image.shape[:2]) == 500
    assert (res.orig_width, res.orig_height) == (2400, 1200)
    assert [out is not None for _fmt, out in draft_spy] == ([True, True] if drafts else [])


BUILDERS: dict[str, Callable[[Path], Path]] = {
    "gif-transparent.gif": _gif_transparent,
    "gif-multi.gif": _gif_multi,
    "pages.tiff": _tiff_pages,
    "float.tif": _tiff_float,
    "float-01.tif": lambda p: _tiff_float(p, 0.0, 1.0),
    "float-16.tif": lambda p: _tiff_float(p, 0.0, 40000.0),
    "all-nan.tif": _tiff_all_nan,
    "gray16.tif": _tiff_16bit,
    "cmyk.tif": _tiff_cmyk,
    "rgba.png": _png_rgba,
    "gray16.png": _png_16bit,
    "cmyk.jpg": _cmyk_jpeg,
    "small-mpo.mpo": lambda p: _mpo(p, (60, 40)),
    "png-named.jpg": lambda p: save_image(_faces((64, 48)), p, "PNG"),
    "gray.png": lambda p: save_image(_faces().convert("L"), p, "PNG"),
    "palette.png": lambda p: save_image(_faces().convert("P"), p, "PNG"),
    "la.png": lambda p: save_image(_faces().convert("LA"), p, "PNG"),
}


@pytest.mark.parametrize("name", sorted(BUILDERS))
@pytest.mark.parametrize("max_side", [1920, 16])
def test_equivalent_special_modes(tmp_path: Path, name: str, max_side: int) -> None:
    p = BUILDERS[name](tmp_path / name)
    _check(p, tmp_path, max_side)


def test_equivalent_tiff_lab(tmp_path: Path) -> None:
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
    assert isinstance(_check(p, tmp_path), DecodedImage)


# --- failures ---------------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".jpg", ".png", ".heic", ".avif", ".tif", ".gif", ".mpo"])
@pytest.mark.parametrize("kind", ["zero", "truncated", "garbage"])
def test_equivalent_bad_files(
    tmp_path: Path, bad_file_factory: Callable[[str, str], Path], suffix: str, kind: str
) -> None:
    p = bad_file_factory(f"bad-{kind}{suffix}", kind)
    res = _check(p, tmp_path / "inputs")
    assert isinstance(res, DecodeFailure)
    assert "BytesIO" not in res.error


@pytest.mark.parametrize("suffix", [".jpg", ".png", ".webp", ".heic", ".avif", ".tif", ".gif"])
def test_equivalent_truncated_header(tmp_path: Path, suffix: str) -> None:
    full = save_image(_canonical(400, 300), tmp_path / f"full{suffix}")
    p = tmp_path / f"cut{suffix}"
    p.write_bytes(full.read_bytes()[:64])
    assert isinstance(_check(p, tmp_path), DecodeFailure)


def test_empty_bytes_message(tmp_path: Path) -> None:
    rec = ImageRecord(Path("drive:abc"), "drive/root/x.jpg", 0, 0, "v1")
    res = decode_bytes(rec, b"", 1920)
    assert res == DecodeFailure(record=rec, error="ValueError: empty file")


def test_garbage_bytes_message_names_record_path() -> None:
    rec = ImageRecord(Path("drive:abc"), "drive/root/x.jpg", 10, 0, "v1")
    res = decode_bytes(rec, b"not an image" * 20, 1920)
    assert isinstance(res, DecodeFailure)
    assert res.error == "UnidentifiedImageError: cannot identify image file 'drive:abc'"


@pytest.mark.parametrize("max_side", [0, -5])
def test_equivalent_bad_max_side(tmp_path: Path, max_side: int) -> None:
    p = save_image(_faces(), tmp_path / "x.jpg")
    res = _check(p, tmp_path, max_side)
    assert isinstance(res, DecodeFailure)
    assert "max_side" in res.error
    rec = ImageRecord(Path("drive:abc"), "drive/x.jpg", 0, 0)
    assert decode_bytes(rec, b"", max_side) == DecodeFailure(
        record=rec, error=f"ValueError: max_side must be >= 1, got {max_side}"
    )


@pytest.mark.parametrize("suffix", [".jpg", ".png", ".tif", ".heic"])
def test_equivalent_over_limit_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    p = save_image(_faces(), tmp_path / f"huge{suffix}")
    monkeypatch.setattr(imageio, "MAX_IMAGE_PIXELS", 320 * 240 - 1)
    res = _check(p, tmp_path)
    assert isinstance(res, DecodeFailure)
    assert res.error == "ValueError: image too large: 320x240 px"


def test_equivalent_large_decode_semaphore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = save_image(_faces(), tmp_path / "big.png")
    monkeypatch.setattr(imageio, "LARGE_IMAGE_PIXELS", 10)
    assert isinstance(_check(p, tmp_path, 100), DecodedImage)
    # The semaphore is released on both paths (it is bounded; acquire succeeds twice).
    for _i in range(2):
        assert imageio._LARGE_DECODE_SEM.acquire(blocking=False)
    for _i in range(2):
        imageio._LARGE_DECODE_SEM.release()


def test_error_truncated_to_500(tmp_path: Path) -> None:
    rec = ImageRecord(Path("drive:" + "x" * 1000), "drive/x.jpg", 10, 0)
    res = decode_bytes(rec, b"garbage" * 10, 1920)
    assert isinstance(res, DecodeFailure)
    assert len(res.error) == 500


def test_never_raises_on_unexpected_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("")

    monkeypatch.setattr(imageio, "_decode_opened", boom)
    rec = ImageRecord(Path("drive:abc"), "drive/x.jpg", 10, 0)
    res = decode_bytes(rec, b"data", 1920)
    assert res == DecodeFailure(record=rec, error="RuntimeError: decode failed")


def test_keyboard_interrupt_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupt(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(imageio, "_decode_opened", interrupt)
    rec = ImageRecord(Path("drive:abc"), "drive/x.jpg", 10, 0)
    with pytest.raises(KeyboardInterrupt):
        decode_bytes(rec, b"data", 1920)


def test_load_bgr_matches_decode_bytes(tmp_path: Path) -> None:
    p = save_image(_canonical(1200, 600), tmp_path / "x.jpg", orientation=6)
    img, scale, w, h = load_bgr(p, 300)
    res = decode_bytes(record_for(p, tmp_path), p.read_bytes(), 300)
    assert isinstance(res, DecodedImage)
    assert np.array_equal(img, res.image)
    assert (scale, w, h) == (res.scale, res.orig_width, res.orig_height)


# --- suffix: override and rel_path default ----------------------------------------------------


def test_suffix_override_controls_mpo_draft(
    tmp_path: Path, draft_spy: list[tuple[str | None, Any]]
) -> None:
    as_jpg = _mpo(tmp_path / "phone.jpg")
    as_mpo = _mpo(tmp_path / "pair.mpo")
    data = as_jpg.read_bytes()
    assert data == as_mpo.read_bytes()
    rec_jpg = record_for(as_jpg, tmp_path)

    full = decode_image(rec_jpg, 500)
    drafted = decode_image(record_for(as_mpo, tmp_path), 500)
    assert isinstance(full, DecodedImage) and isinstance(drafted, DecodedImage)
    draft_spy.clear()

    # Default: the rel_path suffix (.jpg) keeps the legacy full decode.
    _assert_same(decode_bytes(rec_jpg, data, 500), full)
    assert not any(out is not None for _fmt, out in draft_spy)
    # Override (any case): .mpo enables draft, giving exactly the .mpo file's output.
    for sfx in (".mpo", ".MPO"):
        draft_spy.clear()
        got = decode_bytes(rec_jpg, data, 500, suffix=sfx)
        assert isinstance(got, DecodedImage)
        assert np.array_equal(got.image, drafted.image)
        assert (got.scale, got.orig_width, got.orig_height) == (
            drafted.scale,
            drafted.orig_width,
            drafted.orig_height,
        )
        assert any(out is not None for _fmt, out in draft_spy)
    # An override of .JPG (upper case) is lower-cased and keeps the full decode.
    draft_spy.clear()
    rec_mpo = record_for(as_mpo, tmp_path)
    got = decode_bytes(rec_mpo, data, 500, suffix=".JPG")
    assert isinstance(got, DecodedImage)
    assert np.array_equal(got.image, full.image)
    assert not any(out is not None for _fmt, out in draft_spy)
    # An empty override means "no suffix": not a legacy JPEG suffix, so MPO drafts.
    got = decode_bytes(rec_jpg, data, 500, suffix="")
    assert isinstance(got, DecodedImage)
    assert np.array_equal(got.image, drafted.image)


@pytest.mark.parametrize(
    ("rel_path", "drafts"),
    [
        ("drive/root/a/phone.jpg", False),
        ("drive/root/a/phone.JPEG", False),
        ("drive/root/a/pair.mpo", True),
        ("drive/root/a/pair.MPO", True),
        ("drive/root.jpg/noext", True),
    ],
)
def test_rel_path_default_suffix(
    tmp_path: Path, rel_path: str, drafts: bool, draft_spy: list[tuple[str | None, Any]]
) -> None:
    data = _mpo(tmp_path / "src.mpo").read_bytes()
    draft_spy.clear()
    rec = ImageRecord(Path("drive:abc"), rel_path, len(data), 0, "v")
    res = decode_bytes(rec, data, 500)
    assert isinstance(res, DecodedImage)
    assert res.record is rec
    assert any(out is not None for _fmt, out in draft_spy) is drafts
