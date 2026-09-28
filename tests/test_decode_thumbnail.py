"""``imageio.decode_thumbnail`` / ``probe_image_size`` / ``sniff_thumbnail_format`` (tiered
analysis, docs/tiered/DESIGN.md §5.2, ADR-040/044/049), plus local decode byte-identity."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageFile

import photos_search.imageio as imageio
from photos_search.imageio import (
    decode_bytes,
    decode_image,
    decode_thumbnail,
    probe_image_size,
    sniff_thumbnail_format,
)
from photos_search.sources.base import ThumbHint, ThumbOrientation
from photos_search.types import DecodedImage, DecodeFailure, DecodeResult, Detection, ImageRecord

# RGB quadrant colours of the canonical test image.
TL, TR, BL, BR = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)


def _quad(w: int, h: int) -> np.ndarray:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[: h // 2, : w // 2] = TL
    arr[: h // 2, w // 2 :] = TR
    arr[h // 2 :, : w // 2] = BL
    arr[h // 2 :, w // 2 :] = BR
    return arr


def _encode(arr: np.ndarray, fmt: str, **kw: Any) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, fmt, **kw)
    return buf.getvalue()


def _jpeg(w: int, h: int, **kw: Any) -> bytes:
    return _encode(_quad(w, h), "JPEG", quality=95, **kw)


def _png(w: int, h: int, **kw: Any) -> bytes:
    return _encode(_quad(w, h), "PNG", **kw)


def _rec(name: str = "IMG_0001.heic", size: int = 1) -> ImageRecord:
    # The original's name deliberately is not a JPEG: the thumbnail's own content decides.
    return ImageRecord(path=Path("/drive/root") / name, rel_path=name, size=size, mtime_ns=0)


def _ok(result: DecodeResult) -> DecodedImage:
    assert isinstance(result, DecodedImage), result
    assert result.image.dtype == np.uint8
    assert result.image.flags["C_CONTIGUOUS"]
    assert result.image.ndim == 3 and result.image.shape[2] == 3
    return result


def _fail(result: DecodeResult) -> DecodeFailure:
    assert isinstance(result, DecodeFailure), result
    return result


def _bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return rgb[2], rgb[1], rgb[0]


def _corners(img: np.ndarray) -> tuple[tuple[int, ...], ...]:
    h, w = img.shape[:2]
    pts = [(h // 4, w // 4), (h // 4, 3 * w // 4), (3 * h // 4, w // 4), (3 * h // 4, 3 * w // 4)]
    return tuple(tuple(int(v) for v in img[y, x]) for y, x in pts)


# --------------------------------------------------------------------------------------------
# Scale and original size
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("meta", [(4000, 3000), (3000, 4000)])
def test_landscape_thumbnail_maps_to_original_long_short(meta: tuple[int, int]) -> None:
    hint = ThumbHint(orig_width=meta[0], orig_height=meta[1], requested_px=400)
    d = _ok(decode_thumbnail(_rec(), _jpeg(400, 300), 1920, hint))
    assert d.image.shape == (300, 400, 3)
    assert (d.orig_width, d.orig_height) == (4000, 3000)
    assert d.scale == pytest.approx(0.1)


@pytest.mark.parametrize("meta", [(4000, 3000), (3000, 4000)])
def test_portrait_thumbnail_maps_to_original_long_short(meta: tuple[int, int]) -> None:
    hint = ThumbHint(orig_width=meta[0], orig_height=meta[1], requested_px=400)
    d = _ok(decode_thumbnail(_rec(), _jpeg(300, 400), 1920, hint))
    assert d.image.shape == (400, 300, 3)
    assert (d.orig_width, d.orig_height) == (3000, 4000)
    assert d.scale == pytest.approx(0.1)


def test_thumbnail_larger_than_metadata_gives_scale_above_one() -> None:
    hint = ThumbHint(orig_width=200, orig_height=150, requested_px=400)
    d = _ok(decode_thumbnail(_rec(), _jpeg(400, 300), 1920, hint))
    assert d.scale == pytest.approx(2.0)
    assert (d.orig_width, d.orig_height) == (200, 150)


def test_missing_short_side_is_derived_from_aspect() -> None:
    hint = ThumbHint(orig_width=4000, orig_height=0, requested_px=400)
    d = _ok(decode_thumbnail(_rec(), _jpeg(300, 400), 1920, hint))
    assert (d.orig_width, d.orig_height) == (3000, 4000)


def test_thumbnail_above_max_side_is_reduced_like_decode_bytes() -> None:
    data = _jpeg(1600, 1200)
    hint = ThumbHint(orig_width=4000, orig_height=3000, requested_px=1600)
    d = _ok(decode_thumbnail(_rec(), data, 800, hint))
    assert d.image.shape == (600, 800, 3)
    assert d.scale == pytest.approx(800 / 4000)
    ref = _ok(decode_bytes(_rec("thumb.jpg"), data, 800))
    assert np.array_equal(d.image, ref.image)


@pytest.mark.parametrize("encode", [_jpeg, _png])
def test_pixels_equal_decode_bytes_core(encode: Any) -> None:
    data = encode(640, 480)
    hint = ThumbHint(orig_width=6400, orig_height=4800, requested_px=640)
    d = _ok(decode_thumbnail(_rec(), data, 1920, hint))
    ref = _ok(decode_bytes(_rec("thumb.jpg"), data, 1920))
    assert np.array_equal(d.image, ref.image)


# --------------------------------------------------------------------------------------------
# Orientation (ADR-044)
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rotation", "shape", "corners", "orig"),
    [
        # Clockwise quarter turns of a 96x48 image with quadrants TL TR / BL BR.
        (1, (96, 48, 3), (BL, TL, BR, TR), (480, 960)),
        (2, (48, 96, 3), (BR, BL, TR, TL), (960, 480)),
        (3, (96, 48, 3), (TR, BR, TL, BL), (480, 960)),
    ],
)
def test_metadata_rotation_is_clockwise(
    rotation: int,
    shape: tuple[int, int, int],
    corners: tuple[tuple[int, int, int], ...],
    orig: tuple[int, int],
) -> None:
    data = _png(96, 48)
    hint = ThumbHint(
        orig_width=960,
        orig_height=480,
        rotation=rotation,
        requested_px=96,
        orientation=ThumbOrientation.METADATA,
    )
    d = _ok(decode_thumbnail(_rec(), data, 1920, hint))
    assert d.image.shape == shape
    assert _corners(d.image) == tuple(_bgr(c) for c in corners)
    upright = _ok(decode_bytes(_rec("t.png"), data, 1920)).image
    assert np.array_equal(d.image, np.rot90(upright, k=-rotation))
    assert (d.orig_width, d.orig_height) == orig
    assert d.scale == pytest.approx(0.1)


def test_metadata_orientation_accepts_plain_string() -> None:
    hint = ThumbHint(960, 480, rotation=1, requested_px=96, orientation="metadata")
    d = _ok(decode_thumbnail(_rec(), _png(96, 48), 1920, hint))
    assert d.image.shape == (96, 48, 3)


@pytest.mark.parametrize("rotation", [1, 2, 3])
def test_upright_ignores_rotation(rotation: int) -> None:
    data = _png(96, 48)
    hint = ThumbHint(960, 480, rotation=rotation, requested_px=96)
    assert hint.orientation == ThumbOrientation.UPRIGHT
    d = _ok(decode_thumbnail(_rec(), data, 1920, hint))
    assert d.image.shape == (48, 96, 3)
    assert _corners(d.image) == tuple(_bgr(c) for c in (TL, TR, BL, BR))


@pytest.mark.parametrize("rotation", [0, 4, -1, 7])
def test_metadata_out_of_range_rotation_is_ignored(rotation: int) -> None:
    hint = ThumbHint(960, 480, rotation=rotation, requested_px=96, orientation="metadata")
    d = _ok(decode_thumbnail(_rec(), _png(96, 48), 1920, hint))
    assert d.image.shape == (48, 96, 3)
    assert _corners(d.image) == tuple(_bgr(c) for c in (TL, TR, BL, BR))


def test_bad_rotation_type_is_ignored() -> None:
    hint = ThumbHint(960, 480, rotation=None, orientation="metadata")  # type: ignore[arg-type]
    d = _ok(decode_thumbnail(_rec(), _png(96, 48), 1920, hint))
    assert d.image.shape == (48, 96, 3)


# --------------------------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------------------------


def test_pixel_cap_from_requested_px_refuses_before_load(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(self: Any) -> Any:
        raise AssertionError("load() must not run for a refused thumbnail")

    monkeypatch.setattr(ImageFile.ImageFile, "load", boom)
    hint = ThumbHint(4000, 4000, requested_px=40)  # cap (2*40)**2 = 6400 < 100*100
    f = _fail(decode_thumbnail(_rec(), _jpeg(100, 100), 1920, hint))
    assert f.error.startswith("ValueError: thumbnail too large: 100x100 px")


def test_pixel_cap_boundary_is_inclusive() -> None:
    hint = ThumbHint(4000, 4000, requested_px=50)  # cap 10000 == 100*100: accepted
    _ok(decode_thumbnail(_rec(), _jpeg(100, 100), 1920, hint))


def test_pixel_cap_falls_back_to_max_side() -> None:
    data = _jpeg(100, 100)
    f = _fail(decode_thumbnail(_rec(), data, 40, ThumbHint(4000, 4000)))
    assert "thumbnail too large" in f.error
    d = _ok(decode_thumbnail(_rec(), data, 50, ThumbHint(4000, 4000)))
    assert d.image.shape == (50, 50, 3)


def test_max_image_pixels_still_applies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(imageio, "MAX_IMAGE_PIXELS", 100)
    f = _fail(decode_thumbnail(_rec(), _jpeg(20, 20), 1920, ThumbHint(4000, 4000, 0, 20)))
    assert f.error == "ValueError: image too large: 20x20 px"


@pytest.mark.parametrize("meta", [(0, 0), (-5, 0), (0, -1)])
def test_unknown_original_size(meta: tuple[int, int]) -> None:
    f = _fail(decode_thumbnail(_rec(), _jpeg(40, 30), 1920, ThumbHint(*meta)))
    assert f.error == "ValueError: unknown original size"


@pytest.mark.parametrize(
    "data",
    [b"", b"not an image at all", b"<!DOCTYPE html><html><body>x</body></html>", b"\xff\xd8\xff"],
)
def test_garbage_bytes_give_failure(data: bytes) -> None:
    rec = _rec()
    f = _fail(decode_thumbnail(rec, data, 1920, ThumbHint(4000, 3000, 0, 400)))
    assert f.record == rec
    assert f.error


def test_never_raises_on_bad_arguments() -> None:
    _fail(decode_thumbnail(_rec(), _jpeg(40, 30), 0, ThumbHint(4000, 3000)))
    _fail(decode_thumbnail(_rec(), _jpeg(40, 30), 1920, None))  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------
# Faces map back to original pixels
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("thumb", "meta", "factor"),
    [
        ((400, 300), (4000, 3000), 10.0),
        ((300, 400), (3000, 4000), 10.0),
        ((400, 300), (200, 150), 0.5),
    ],
)
def test_detection_maps_to_original_coordinates(
    thumb: tuple[int, int], meta: tuple[int, int], factor: float
) -> None:
    d = _ok(decode_thumbnail(_rec(), _jpeg(*thumb), 1920, ThumbHint(*meta, requested_px=400)))
    kps = np.array([[10, 20], [30, 20], [20, 30], [12, 40], [28, 40]], dtype=np.float32)
    det = Detection(bbox=(5.0, 10.0, 35.0, 50.0), kps=kps, det_score=0.9)
    emb = np.zeros(512, dtype=np.float32)
    face = det.to_face(emb, d.scale)
    assert face.bbox == pytest.approx((5 * factor, 10 * factor, 35 * factor, 50 * factor))
    assert np.allclose(face.kps, kps * factor, rtol=1e-6)
    x2, y2 = face.bbox[2], face.bbox[3]
    assert x2 <= d.orig_width and y2 <= d.orig_height


def test_rotated_detection_maps_into_rotated_original_frame() -> None:
    hint = ThumbHint(960, 480, rotation=1, requested_px=96, orientation="metadata")
    d = _ok(decode_thumbnail(_rec(), _png(96, 48), 1920, hint))
    det = Detection((0.0, 0.0, 48.0, 96.0), np.zeros((5, 2), np.float32), 0.9)
    face = det.to_face(np.zeros(512, np.float32), d.scale)
    assert face.bbox == pytest.approx((0.0, 0.0, 480.0, 960.0))
    assert (d.orig_width, d.orig_height) == (480, 960)


# --------------------------------------------------------------------------------------------
# Local decoding is bit-for-bit unchanged
# --------------------------------------------------------------------------------------------


def _fixture(kind: str) -> bytes:
    rng = np.random.default_rng(1234)
    arr = rng.integers(0, 256, size=(300, 500, 3), dtype=np.uint8)
    arr[:, :250] //= 2
    buf = io.BytesIO()
    if kind == "png":
        Image.fromarray(arr, "RGB").save(buf, "PNG")
    elif kind == "jpg":
        Image.fromarray(arr, "RGB").save(buf, "JPEG", quality=90)
    elif kind == "jpg6":
        exif = Image.Exif()
        exif[0x0112] = 6
        Image.fromarray(arr, "RGB").save(buf, "JPEG", quality=90, exif=exif.tobytes())
    else:
        alpha = rng.integers(0, 256, (300, 500), dtype=np.uint8)
        Image.fromarray(np.dstack([arr, alpha]), "RGBA").save(buf, "PNG")
    return buf.getvalue()


# (kind, max_side) -> (shape, scale, orig_w, orig_h, sha256[:16]) computed with the code BEFORE
# decode_thumbnail was added. max_side 120 on the JPEGs exercises the draft path.
BASELINE: dict[tuple[str, int], tuple[tuple[int, int, int], float, int, int, str]] = {
    ("png", 1920): ((300, 500, 3), 1.0, 500, 300, "6398c44260ea786a"),
    ("png", 240): ((144, 240, 3), 0.48, 500, 300, "bd54daf97c77a364"),
    ("png", 120): ((72, 120, 3), 0.24, 500, 300, "d3ffee127819b659"),
    ("jpg", 1920): ((300, 500, 3), 1.0, 500, 300, "923fc061c777f3bd"),
    ("jpg", 240): ((144, 240, 3), 0.48, 500, 300, "86941784328d3829"),
    ("jpg", 120): ((72, 120, 3), 0.24, 500, 300, "152b5767d579bc73"),
    ("jpg6", 1920): ((500, 300, 3), 1.0, 300, 500, "74f5cce93fd60734"),
    ("jpg6", 240): ((240, 144, 3), 0.48, 300, 500, "abf335d323eadcf8"),
    ("jpg6", 120): ((120, 72, 3), 0.24, 300, 500, "2bf69ea1cafa3c34"),
    ("rgba", 1920): ((300, 500, 3), 1.0, 500, 300, "e4ddb8963e30c5f6"),
    ("rgba", 240): ((144, 240, 3), 0.48, 500, 300, "45c3407cad95cfd0"),
    ("rgba", 120): ((72, 120, 3), 0.24, 500, 300, "dee70048d101a057"),
}


@pytest.mark.parametrize(("kind", "max_side"), sorted(BASELINE))
def test_local_decode_matches_pre_change_baseline(tmp_path: Path, kind: str, max_side: int) -> None:
    data = _fixture(kind)
    path = tmp_path / ("x.png" if kind in ("png", "rgba") else "x.jpg")
    path.write_bytes(data)
    rec = ImageRecord(path=path, rel_path=path.name, size=len(data), mtime_ns=0)
    shape, scale, ow, oh, digest = BASELINE[(kind, max_side)]
    for result in (decode_image(rec, max_side), decode_bytes(rec, data, max_side)):
        d = _ok(result)
        assert d.image.shape == shape
        assert d.scale == scale
        assert (d.orig_width, d.orig_height) == (ow, oh)
        assert hashlib.sha256(d.image.tobytes()).hexdigest()[:16] == digest


def test_decode_core_default_has_no_pixel_cap() -> None:
    data = _jpeg(200, 100)
    rec = _rec("x.jpg")
    default = imageio._decode_data(rec, data, 1920, None)
    explicit = imageio._decode_data(rec, data, 1920, None, pixel_cap=None)
    assert np.array_equal(default[0], explicit[0]) and default[1:] == explicit[1:]
    with pytest.raises(ValueError, match="thumbnail too large"):
        imageio._decode_data(rec, data, 1920, None, pixel_cap=100)


# --------------------------------------------------------------------------------------------
# Header probe and signature sniffing
# --------------------------------------------------------------------------------------------


def _exif(orientation: int) -> bytes:
    exif = Image.Exif()
    exif[0x0112] = orientation
    return exif.tobytes()


@pytest.fixture
def no_pixel_load(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(self: Any) -> Any:
        raise AssertionError("probe_image_size must not load pixels")

    monkeypatch.setattr(ImageFile.ImageFile, "load", boom)


@pytest.mark.usefixtures("no_pixel_load")
@pytest.mark.parametrize(
    ("orientation", "size"), [(1, (96, 48)), (3, (96, 48)), (6, (48, 96)), (8, (48, 96))]
)
def test_probe_jpeg_applies_exif_orientation(orientation: int, size: tuple[int, int]) -> None:
    assert probe_image_size(_jpeg(96, 48, exif=_exif(orientation))) == size


@pytest.mark.usefixtures("no_pixel_load")
def test_probe_png_webp_gif() -> None:
    arr = _quad(96, 48)
    assert probe_image_size(_png(96, 48)) == (96, 48)
    assert probe_image_size(_encode(arr, "WEBP", quality=80)) == (96, 48)
    assert probe_image_size(_encode(arr, "GIF")) == (96, 48)


@pytest.mark.usefixtures("no_pixel_load")
def test_probe_png_with_exif_orientation() -> None:
    assert probe_image_size(_png(96, 48, exif=_exif(6))) == (48, 96)


@pytest.mark.parametrize(
    "data", [b"", b"<html><body>blocked</body></html>", b"\xff\xd8\xff\xe0garbage", b"\x00" * 64]
)
def test_probe_failure_is_none(data: bytes) -> None:
    assert probe_image_size(data) is None


@pytest.mark.parametrize(
    ("data", "fmt"),
    [
        (_jpeg(8, 8), "jpeg"),
        (_png(8, 8), "png"),
        (b"GIF87a" + b"\x00" * 10, "gif"),
        (_encode(_quad(8, 8), "GIF"), "gif"),
        (_encode(_quad(8, 8), "WEBP"), "webp"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "webp"),
        (b"RIFF\x00\x00\x00\x00WAVEfmt ", None),
        (b"<!DOCTYPE html><html>", None),
        (b"<svg xmlns='http://www.w3.org/2000/svg'/>", None),
        (b"II*\x00", None),  # TIFF is refused
        (b"", None),
        (b"\xff\xd8", None),
    ],
)
def test_sniff_thumbnail_format(data: bytes, fmt: str | None) -> None:
    assert sniff_thumbnail_format(data) == fmt
