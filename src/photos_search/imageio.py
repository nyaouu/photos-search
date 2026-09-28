"""Image discovery and decoding (DESIGN §9.2).

Supported extensions (case-insensitive): JPEG (``.jpg .jpeg .jfif .jpe``), MPO (``.mpo``), PNG,
WebP, BMP, HEIC/HEIF (pillow-heif), AVIF/AVIFS, TIFF (``.tif .tiff``) and GIF. Formats are detected
from the file content, not the extension. Multi-frame files (GIF, AVIFS, multi-page TIFF, MPO)
always decode frame 0 only; other frames are never loaded.

``decode_image`` never raises for a bad file: it returns a ``DecodeFailure``. ``decode_bytes`` does
the same for in-memory data (Drive source) and runs exactly the same decode statements. Any
change to the decoded output (orientation, draft policy, resize filter, colour conversion)
requires bumping ``engine.PIPELINE_VERSION``.

``decode_thumbnail`` decodes a Drive thumbnail (tiered analysis, docs/tiered/DESIGN.md §5.2) with
the same core, plus a pixel cap checked before any pixel is loaded, an optional metadata
rotation and a scale expressed against the ORIGINAL file's size (``ThumbHint``), so faces map
back to original pixels. ``probe_image_size`` and ``sniff_thumbnail_format`` inspect headers only.
"""

from __future__ import annotations

import io
import logging
import os
import threading
from collections.abc import Callable, Iterator
from functools import cache
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import pillow_heif
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from photos_search.sources.base import THUMB_IMAGE_MAGIC, ThumbHint, ThumbOrientation
from photos_search.types import DecodedImage, DecodeFailure, DecodeResult, ImageRecord, UInt8Array

__all__ = [
    "IMAGE_EXTENSIONS",
    "MAX_IMAGE_PIXELS",
    "decode_bytes",
    "decode_image",
    "decode_thumbnail",
    "is_image_file",
    "iter_images",
    "load_bgr",
    "probe_image_size",
    "scan_images",
    "sniff_thumbnail_format",
]

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {
        # JPEG and its variants, plus multi-picture JPEG (MPO).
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
MAX_IMAGE_PIXELS: int = 300_000_000
"""Images with more pixels are rejected with ``DecodeFailure("image too large: ...")``."""

LARGE_IMAGE_PIXELS: int = 40_000_000
"""Full-resolution decodes above this size are serialized by ``_LARGE_DECODE_SEM``."""

_LARGE_DECODE_SEM = threading.BoundedSemaphore(2)

# Allow large camera images (50+ MP) but keep a finite decompression-bomb guard. Pillow warns
# above this value and raises above twice it; we reject above it explicitly first.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
pillow_heif.register_heif_opener()

_EXIF_ORIENTATION = 0x0112

_MULTI_FRAME_FORMATS = frozenset({"GIF", "TIFF", "MPO", "AVIF"})
"""Formats that may hold several frames/pages; they are explicitly positioned on frame 0."""

_LEGACY_NO_DRAFT_SUFFIXES = frozenset({".jpg", ".jpeg"})
"""MPO-structured files with these suffixes keep the full decode they had in PIPELINE_VERSION 1
(many phone JPEGs carry an MPF gain map and open as MPO). Enabling draft for them would change the
cached output of existing libraries; drop this exception on the next PIPELINE_VERSION bump."""


# --------------------------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------------------------


def is_image_file(name: str) -> bool:
    """Case-insensitive extension check. False for hidden names ('.x') and AppleDouble ('._x')."""
    if not name or name.startswith("."):
        return False
    return os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS


def iter_images(root: Path) -> Iterator[ImageRecord]:
    """Yield image records under ``root`` recursively, in no particular order.

    Skips hidden files and directories, AppleDouble files and non-regular files. Follows symlinks
    to files but does not descend into symlinked directories.
    """
    base = root.absolute()
    stack: list[tuple[Path, str]] = [(base, "")]
    while stack:
        dir_path, rel_dir = stack.pop()
        try:
            with os.scandir(dir_path) as it:
                entries = list(it)
        except OSError as exc:
            if not rel_dir:
                raise
            log.warning("cannot list directory %s (skipped): %s", dir_path, exc)
            continue
        for entry in entries:
            name = entry.name
            if name.startswith("."):
                continue
            rel = f"{rel_dir}/{name}" if rel_dir else name
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append((dir_path / name, rel))
                    continue
                if not is_image_file(name) or not entry.is_file(follow_symlinks=True):
                    continue
                st = entry.stat(follow_symlinks=True)
            except OSError as exc:
                log.debug("skipping %s: %s", rel, exc)
                continue
            yield ImageRecord(
                path=base / rel, rel_path=rel, size=st.st_size, mtime_ns=st.st_mtime_ns
            )


def scan_images(root: Path) -> list[ImageRecord]:
    """All image records under ``root`` sorted by ``rel_path``.

    Raises FileNotFoundError / NotADirectoryError when ``root`` is missing or not a directory.
    """
    if not root.exists():
        raise FileNotFoundError(f"directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    return sorted(iter_images(root), key=lambda r: r.rel_path)


# --------------------------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------------------------


@cache
def _lab_to_srgb() -> ImageCms.ImageCmsTransform:
    """LAB (D50) -> sRGB transform. Pillow's plain ``convert`` does not handle LAB."""
    return ImageCms.buildTransform(
        ImageCms.createProfile("LAB"), ImageCms.createProfile("sRGB"), "LAB", "RGB"
    )


def _float_to_gray(arr: np.ndarray) -> UInt8Array:
    """Scale a float ('F' mode) plane to uint8 using its value range. Non-finite values -> 0."""
    finite = np.isfinite(arr)
    if not finite.any():
        raise ValueError("float image has no finite pixel values")
    vals = arr[finite]
    lo, hi = float(vals.min()), float(vals.max())
    data = np.where(finite, arr, 0.0).astype(np.float64)
    if lo >= 0.0 and hi <= 1.0:
        data = data * 255.0  # normalized [0, 1]
    elif lo >= 0.0 and hi <= 255.0:
        pass  # already 8-bit range
    elif lo >= 0.0 and hi <= 65535.0:
        data = data / 257.0  # 16-bit range
    else:
        data = (data - lo) * (255.0 / (hi - lo))  # arbitrary range: min-max stretch
    return np.clip(np.rint(data), 0, 255).astype(np.uint8)


def _to_rgb_array(img: Image.Image, *, keyed_transparency: bool = False) -> UInt8Array:
    """Convert any Pillow mode to an HxWx3 uint8 RGB array (alpha composited on white).

    ``keyed_transparency`` also honours ``info['transparency']`` on L / RGB images (GIF frames).
    """
    mode = img.mode
    if mode == "RGB" and not (keyed_transparency and "transparency" in img.info):
        return np.asarray(img, dtype=np.uint8)
    if mode == "F":
        gray = _float_to_gray(np.asarray(img, dtype=np.float32))
        return np.repeat(gray[:, :, None], 3, axis=2)
    if mode.startswith("I"):
        # 16-bit / 32-bit grayscale. Pillow's convert("L") clips instead of scaling.
        arr = np.asarray(img)
        if mode.startswith("I;16") or (arr.size and int(arr.max()) > 255):
            arr = arr.astype(np.float32) / 257.0
        gray = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        return np.repeat(gray[:, :, None], 3, axis=2)
    if mode == "LAB":
        return np.asarray(ImageCms.applyTransform(img, _lab_to_srgb()), dtype=np.uint8)
    has_alpha = mode in ("RGBA", "LA", "PA", "RGBa", "La") or (
        "transparency" in img.info
        and (mode == "P" or (keyed_transparency and mode in ("L", "RGB")))
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        white.alpha_composite(rgba)
        return np.asarray(white.convert("RGB"), dtype=np.uint8)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _check_max_side(max_side: int) -> None:
    if max_side < 1:
        raise ValueError(f"max_side must be >= 1, got {max_side}")


def _decode_opened(
    open_fn: Callable[[], Image.Image],
    n_bytes: int,
    suffix: str,
    max_side: int,
    *,
    pixel_cap: int | None = None,
) -> tuple[UInt8Array, float, int, int]:
    """Shared decode core. ``suffix`` is lower-cased and drives the MPO draft rule.

    ``pixel_cap`` (thumbnails only) refuses frames with more pixels, before ``load()``. The
    default ``None`` adds no check, so local and ``decode_bytes`` output is unchanged.

    Returns (BGR image, scale, orig_w, orig_h). Raises on any problem.
    """
    _check_max_side(max_side)
    if n_bytes == 0:
        raise ValueError("empty file")
    with open_fn() as img:
        fmt = img.format
        if fmt in _MULTI_FRAME_FORMATS:
            img.seek(0)  # deterministic: first frame / page / primary image only
        raw_w, raw_h = img.size
        if raw_w <= 0 or raw_h <= 0:
            raise ValueError(f"invalid image size {raw_w}x{raw_h}")
        if raw_w * raw_h > MAX_IMAGE_PIXELS:
            raise ValueError(f"image too large: {raw_w}x{raw_h} px")
        if pixel_cap is not None and raw_w * raw_h > pixel_cap:
            raise ValueError(f"thumbnail too large: {raw_w}x{raw_h} px (cap {pixel_cap} px)")
        raw_long = max(raw_w, raw_h)

        drafted = False
        can_draft = fmt == "JPEG" or (fmt == "MPO" and suffix not in _LEGACY_NO_DRAFT_SUFFIXES)
        if can_draft and raw_long >= 2 * max_side:
            # Reduced DCT decode (1/2, 1/4, 1/8) that keeps both sides >= the target size.
            s = max_side / raw_long
            target = (max(1, int(np.ceil(raw_w * s))), max(1, int(np.ceil(raw_h * s))))
            drafted = img.draft(img.mode, target) is not None

        big = not drafted and raw_w * raw_h > LARGE_IMAGE_PIXELS
        if big:
            _LARGE_DECODE_SEM.acquire()
        try:
            img.load()
            loaded_size = img.size
            oriented = ImageOps.exif_transpose(img)
            if oriented is None:  # pragma: no cover - only when in_place=True
                oriented = img
            # Orientations 5-8 swap the axes; detect it from the transposed size.
            if oriented.size != loaded_size and oriented.size == loaded_size[::-1]:
                orig_w, orig_h = raw_h, raw_w
            else:
                orig_w, orig_h = raw_w, raw_h
            rgb = _to_rgb_array(oriented, keyed_transparency=fmt == "GIF")
        finally:
            if big:
                _LARGE_DECODE_SEM.release()

    h, w = rgb.shape[:2]
    long_side = max(w, h)
    if long_side > max_side:
        f = max_side / long_side
        new_w = max(1, round(w * f)) if w != long_side else max_side
        new_h = max(1, round(h * f)) if h != long_side else max_side
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    bgr = np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), dtype=np.uint8)
    scale = max(bgr.shape[0], bgr.shape[1]) / max(orig_w, orig_h)
    return bgr, min(1.0, scale), orig_w, orig_h


def _decode(path: Path, max_side: int) -> tuple[UInt8Array, float, int, int]:
    """Decode the file at ``path`` (opened by path, never read into memory first)."""
    _check_max_side(max_side)
    return _decode_opened(
        lambda: Image.open(path), path.stat().st_size, path.suffix.lower(), max_side
    )


def _decode_data(
    record: ImageRecord,
    data: bytes,
    max_side: int,
    suffix: str | None,
    *,
    pixel_cap: int | None = None,
) -> tuple[UInt8Array, float, int, int]:
    """Decode in-memory ``data`` for ``record``; same statements as ``_decode``."""
    _check_max_side(max_side)
    sfx = (suffix if suffix is not None else PurePosixPath(record.rel_path).suffix).lower()

    def open_fn() -> Image.Image:
        try:
            return Image.open(io.BytesIO(data))
        except UnidentifiedImageError:
            # Pillow names a path source by its filename but a file object by its repr (with a
            # memory address); name the record path instead, exactly as the path-based open does.
            raise UnidentifiedImageError(
                f"cannot identify image file {os.fspath(record.path)!r}"
            ) from None

    return _decode_opened(open_fn, len(data), sfx, max_side, pixel_cap=pixel_cap)


def _failure(record: ImageRecord, exc: Exception) -> DecodeFailure:
    msg = str(exc).strip() or "decode failed"
    return DecodeFailure(record=record, error=f"{type(exc).__name__}: {msg}"[:500])


def decode_image(record: ImageRecord, max_side: int) -> DecodeResult:
    """Decode an image record; never raises (except KeyboardInterrupt / SystemExit)."""
    try:
        image, scale, orig_w, orig_h = _decode(record.path, max_side)
    except Exception as exc:
        return _failure(record, exc)
    return DecodedImage(
        record=record, image=image, scale=scale, orig_width=orig_w, orig_height=orig_h
    )


def decode_bytes(
    record: ImageRecord, data: bytes, max_side: int, *, suffix: str | None = None
) -> DecodeResult:
    """``decode_image`` for in-memory ``data``; never raises (except KeyboardInterrupt /
    SystemExit).

    ``suffix`` (default: the suffix of ``record.rel_path``) is lower-cased and drives the MPO
    draft rule exactly like the file suffix does for ``decode_image``. Empty ``data`` gives
    ``DecodeFailure("ValueError: empty file")``.
    """
    try:
        image, scale, orig_w, orig_h = _decode_data(record, data, max_side, suffix)
    except Exception as exc:
        return _failure(record, exc)
    return DecodedImage(
        record=record, image=image, scale=scale, orig_width=orig_w, orig_height=orig_h
    )


def load_bgr(path: Path, max_side: int) -> tuple[UInt8Array, float, int, int]:
    """Same as ``decode_image`` but raises. Returns (image, scale, orig_w, orig_h)."""
    return _decode(path, max_side)


# --------------------------------------------------------------------------------------------
# Drive thumbnails (tiered analysis, docs/tiered/DESIGN.md §5.2, ADR-040/044/049)
# --------------------------------------------------------------------------------------------

_THUMB_SUFFIX = ".jpg"
"""Suffix passed to the decode core for every thumbnail: the thumbnail's own content drives the
format, not the original's name (only the legacy MPO draft rule reads the suffix)."""


def _thumb_pixel_cap(max_side: int, requested_px: int) -> int:
    """``(2 * requested_px)**2`` when a size was requested, else ``(2 * max_side)**2``."""
    side = requested_px if requested_px > 0 else max_side
    return (2 * side) ** 2


def _thumb_rotation(hint: ThumbHint) -> int:
    """Clockwise quarter turns to apply: ``hint.rotation`` in {1, 2, 3} under ``"metadata"``."""
    if hint.orientation != ThumbOrientation.METADATA:
        return 0
    rot = hint.rotation
    if isinstance(rot, bool) or not isinstance(rot, int) or rot not in (1, 2, 3):
        return 0
    return rot


def _decode_thumb(
    record: ImageRecord, data: bytes, max_side: int, hint: ThumbHint
) -> tuple[UInt8Array, float, int, int]:
    orig_long = max(int(hint.orig_width), int(hint.orig_height))
    orig_short = min(int(hint.orig_width), int(hint.orig_height))
    if orig_long <= 0:
        raise ValueError("unknown original size")
    cap = _thumb_pixel_cap(max_side, int(hint.requested_px))
    bgr, _, _, _ = _decode_data(record, data, max_side, _THUMB_SUFFIX, pixel_cap=cap)
    rot = _thumb_rotation(hint)
    if rot:
        bgr = np.ascontiguousarray(np.rot90(bgr, k=-rot), dtype=np.uint8)
    h, w = bgr.shape[:2]
    if orig_short <= 0:
        # Only the long side is known: take the short side from the thumbnail's aspect.
        orig_short = max(1, round(orig_long * min(w, h) / max(w, h)))
    if w >= h:
        orig_w, orig_h = orig_long, orig_short
    else:
        orig_w, orig_h = orig_short, orig_long
    # Not clamped at 1: a thumbnail larger than the metadata size gives scale > 1, and
    # ``Detection.to_face(emb, scale)`` (which divides by scale) still lands in original pixels.
    scale = max(w, h) / orig_long
    return bgr, scale, orig_w, orig_h


def decode_thumbnail(
    record: ImageRecord, data: bytes, max_side: int, hint: ThumbHint
) -> DecodeResult:
    """Decode a Drive thumbnail for ``record``; never raises (except KeyboardInterrupt /
    SystemExit).

    Same decode core as ``decode_bytes`` (EXIF, colour, draft, ``INTER_AREA`` reduction to
    ``max_side``) with suffix ``.jpg``. Before any pixel is loaded, images above
    ``(2 * hint.requested_px)**2`` pixels (``(2 * max_side)**2`` when ``requested_px <= 0``) are
    refused. Under ``hint.orientation == "metadata"`` the decoded image is rotated clockwise by
    ``hint.rotation * 90`` degrees (rotation 1, 2 or 3; anything else: no rotation).

    ``scale = decoded_long / orig_long`` from the hint (NOT clamped at 1: a thumbnail larger than
    the metadata size gives scale > 1). ``orig_width`` / ``orig_height`` are the original's long
    and short sides, arranged like the decoded image's aspect, so ``Detection.to_face(emb,
    scale)`` gives faces in original pixels. ``orig_long <= 0`` gives
    ``DecodeFailure("ValueError: unknown original size")``; a missing short side (<= 0) is
    derived from the thumbnail's aspect.
    """
    try:
        image, scale, orig_w, orig_h = _decode_thumb(record, data, max_side, hint)
    except Exception as exc:
        return _failure(record, exc)
    return DecodedImage(
        record=record, image=image, scale=scale, orig_width=orig_w, orig_height=orig_h
    )


_SWAPPING_ORIENTATIONS = frozenset({5, 6, 7, 8})


def _exif_orientation(img: Image.Image) -> int:
    """EXIF orientation from the header's raw EXIF block only (``getexif()`` may load pixels
    for PNG); 1 when absent or unreadable."""
    raw = img.info.get("exif")
    if not isinstance(raw, bytes | bytearray) or not raw:
        return 1
    try:
        exif = Image.Exif()
        exif.load(bytes(raw))
        value = exif.get(_EXIF_ORIENTATION, 1)
    except Exception:
        return 1
    return value if isinstance(value, int) else 1


def probe_image_size(data: bytes) -> tuple[int, int] | None:
    """Header-only (width, height) of ``data`` with EXIF orientation applied (5-8 swap the
    axes); ``None`` on any failure. Never decodes pixels."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                return None
            if _exif_orientation(img) in _SWAPPING_ORIENTATIONS:
                w, h = h, w
            return int(w), int(h)
    except Exception:
        return None


_MAGIC_FORMAT: dict[bytes, str] = {
    b"\xff\xd8\xff": "jpeg",
    b"\x89PNG\r\n\x1a\n": "png",
    b"GIF87a": "gif",
    b"GIF89a": "gif",
}


def sniff_thumbnail_format(data: bytes) -> str | None:
    """``"jpeg"`` / ``"png"`` / ``"gif"`` / ``"webp"`` from the body signature
    (``THUMB_IMAGE_MAGIC`` plus ``RIFF....WEBP``), else ``None``."""
    head = bytes(data[:16])
    for magic in THUMB_IMAGE_MAGIC:
        if head.startswith(magic):
            return _MAGIC_FORMAT.get(magic)
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return None
