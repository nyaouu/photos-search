"""Parity harness data: the generated ``parity`` set and Google-like thumbnails.

Built only from InsightFace's bundled samples (``insightface.data.get_image``). The "owner" is
the gallery ref of ``.scratch/make_baseline.py``: ``t1`` upscaled 2x, enrollment keeps the
largest face, which is the ``t1`` face at bbox ``(466, 268, 573, 415)`` (checked with the real
engine: 0.998 against itself, <= 0.07 against every other sample face).

Everything is deterministic: image ``i`` uses ``np.random.default_rng([seed, i])``, so the
set is identical with any number of worker processes. Never reads refs/, inputs/ or eval/.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pillow_heif
from PIL import Image, ImageFilter, ImageOps

pillow_heif.register_heif_opener()

EXIF_ORIENTATION = 0x0112
OWNER_BOX = (466, 268, 573, 415)
"""The owner face in ``t1`` (original t1 pixels)."""
OTHER_BOXES = (
    (745, 338, 845, 479),
    (268, 145, 372, 266),
    (1132, 269, 1227, 397),
    (58, 258, 167, 396),
    (903, 62, 1013, 205),
)
"""The other five faces of ``t1`` (distractor identities)."""
ROTATION_OF_EXIF = {1: 0, 3: 2, 6: 1, 8: 3}
"""``imageMediaMetadata.rotation`` (clockwise quarter turns) modelled from the EXIF tag."""
MIME = {"jpg": "image/jpeg", "heic": "image/heic", "png": "image/png"}

# ------------------------------------------------------------------------------------------
# Samples
# ------------------------------------------------------------------------------------------

_SAMPLES: dict[str, Any] = {}


def _crop(img: np.ndarray, box: tuple[int, int, int, int]) -> tuple[np.ndarray, float]:
    """Face crop with context margins; returns (crop, face width inside the crop)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx1, cy1 = max(0, int(x1 - 0.7 * w)), max(0, int(y1 - 0.5 * h))
    cx2, cy2 = min(img.shape[1], int(x2 + 0.7 * w)), min(img.shape[0], int(y2 + 0.9 * h))
    return np.ascontiguousarray(img[cy1:cy2, cx1:cx2]), float(w)


def samples() -> dict[str, Any]:
    if _SAMPLES:
        return _SAMPLES
    from insightface.data import get_image

    t1 = get_image("t1", to_rgb=False)
    _SAMPLES["t1"] = t1
    _SAMPLES["owner"] = _crop(t1, OWNER_BOX)
    _SAMPLES["others"] = [_crop(t1, b) for b in OTHER_BOXES]
    tom = get_image("Tom_Hanks_54745", to_rgb=False)
    tom = cv2.copyMakeBorder(tom, 20, 16, 22, 22, cv2.BORDER_REFLECT)
    _SAMPLES["others"].append((tom, 80.0))
    _SAMPLES["masks"] = [
        get_image(n, to_rgb=False) for n in ("mask_white", "mask_blue", "mask_black", "mask_green")
    ]
    return _SAMPLES


# ------------------------------------------------------------------------------------------
# Specs
# ------------------------------------------------------------------------------------------


@dataclass(slots=True)
class Spec:
    idx: int
    kind: str
    """owner_single | owner_group | owner_t1 | owner_minface | hard_negative | others |
    others_t1 | noface"""
    width: int
    height: int
    fmt: str  # jpg | heic | png
    cmyk: bool
    orientation: int
    quality: int
    owner_px: float = 0.0
    """Owner face width in (upright) original pixels (0 = no owner)."""
    alpha: float = 1.0
    """Owner weight of an identity blend with another face (1 = pure owner)."""
    blur: float = 0.0
    contrast: float = 1.0
    noise: float = 0.0
    occlusion: float = 0.0
    n_others: int = 0
    tags: list[str] = field(default_factory=list)


ASPECTS = ((4, 3), (3, 2), (16, 9), (1, 1))


def _dims(rng: np.random.Generator, mp: float) -> tuple[int, int]:
    a, b = ASPECTS[int(rng.choice(4, p=[0.45, 0.35, 0.12, 0.08]))]
    w = round(math.sqrt(mp * 1e6 * a / b))
    h = round(mp * 1e6 / w)
    return (h, w) if rng.random() < 0.35 else (w, h)


def _dims_long(rng: np.random.Generator, long_side: int) -> tuple[int, int]:
    a, b = ASPECTS[int(rng.choice(4, p=[0.5, 0.4, 0.1, 0.0]))]
    short = round(long_side * b / a)
    return (short, long_side) if rng.random() < 0.35 else (long_side, short)


def make_spec(seed: int, idx: int) -> Spec:
    rng = np.random.default_rng([seed, idx])
    r = rng.random()
    kinds = (
        ("owner_single", 0.30),
        ("owner_group", 0.18),
        ("owner_t1", 0.10),
        ("owner_minface", 0.08),
        ("hard_negative", 0.10),
        ("others", 0.10),
        ("others_t1", 0.06),
        ("noface", 0.08),
    )
    kind = kinds[-1][0]
    acc = 0.0
    for name, p in kinds:
        acc += p
        if r < acc:
            kind = name
            break
    # original size
    if kind == "owner_minface":
        w, h = _dims_long(rng, int(rng.integers(1650, 2300)))
    else:
        m = rng.random()
        if m < 0.03:
            w, h = _dims_long(rng, int(rng.integers(1100, 1600)))  # small original
        elif m < 0.10:
            w, h = _dims(rng, float(rng.uniform(4.0, 12.0)))
        elif m < 0.72:
            w, h = _dims(rng, float(rng.uniform(12.0, 24.0)))
        else:
            w, h = _dims(rng, float(rng.uniform(24.0, 45.0)))
    mp = w * h / 1e6
    f = rng.random()
    fmt = "png" if mp <= 12 and f < 0.10 else "heic" if mp <= 20 and f > 0.88 else "jpg"
    cmyk = fmt == "jpg" and rng.random() < 0.03
    orientation = 1
    if fmt == "jpg":
        o = rng.random()
        orientation = 3 if o < 0.07 else 6 if o < 0.19 else 8 if o < 0.26 else 1
    spec = Spec(idx, kind, w, h, fmt, cmyk, orientation, int(rng.integers(80, 96)))
    long_side = max(w, h)
    if kind.startswith("owner") or kind == "hard_negative":
        if kind == "owner_minface":
            spec.owner_px = float(rng.uniform(30.0, 64.0))  # near min_face_px (40)
        else:
            # face width at 1600-px thumbnail scale: 20% in 12-40 px (at or below the
            # detector's ~16 px floor at 640 input), 80% in 40-160 px (log-uniform)
            lo, hi = (12.0, 40.0) if rng.random() < 0.2 else (40.0, 160.0)
            if kind == "owner_t1":
                hi = min(hi, 120.0)
            spec.owner_px = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            spec.owner_px *= long_side / 1600
        if kind == "hard_negative":
            spec.alpha = float(rng.uniform(0.28, 0.47))
        elif kind != "owner_t1" and rng.random() < 0.5:
            # identity blend: 0.45-0.58 spans the review band, 0.60-0.85 near-certain match
            a_lo, a_hi = (0.45, 0.58) if rng.random() < 0.7 else (0.58, 0.85)
            spec.alpha = float(rng.uniform(a_lo, a_hi))
        if rng.random() < 0.30:
            spec.blur = float(rng.uniform(0.03, 0.07))  # sigma as a fraction of face width
        if rng.random() < 0.20:
            spec.contrast = float(rng.uniform(0.25, 0.6))
        if rng.random() < 0.20:
            spec.noise = float(rng.uniform(6.0, 22.0))
        if rng.random() < 0.15:
            spec.occlusion = float(rng.uniform(0.2, 0.45))
    if kind in ("owner_group", "others"):
        spec.n_others = int(rng.integers(1, 6))
    return spec


# ------------------------------------------------------------------------------------------
# Composition
# ------------------------------------------------------------------------------------------


def _background(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    sw, sh = max(8, w // 8), max(8, h // 8)
    small = rng.integers(0, 256, size=(int(rng.integers(3, 16)), int(rng.integers(3, 16)), 3))
    low = cv2.resize(small.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_CUBIC)
    gx = np.linspace(0, 1, sw, dtype=np.float32)[None, :, None]
    gy = np.linspace(0, 1, sh, dtype=np.float32)[:, None, None]
    c0 = rng.uniform(0, 255, 3).astype(np.float32)
    c1 = rng.uniform(0, 255, 3).astype(np.float32)
    grad = c0 * (1 - 0.5 * (gx + gy)) + c1 * 0.5 * (gx + gy)
    base = np.clip(0.5 * grad + 0.5 * low, 0, 255).astype(np.uint8)
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR)
    grain = rng.integers(0, 13, size=(256, 256, 3), dtype=np.uint8)
    tile = np.tile(grain, (h // 256 + 1, w // 256 + 1, 1))[:h, :w]
    cv2.add(img, tile, dst=img)
    cv2.subtract(img, np.full(3, 6.0), dst=img)
    return img


def _scaled(img: np.ndarray, f: float) -> np.ndarray:
    w = max(4, round(img.shape[1] * f))
    h = max(4, round(img.shape[0] * f))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)


def _paste(canvas: np.ndarray, tile: np.ndarray, x: int, y: int) -> tuple[int, int]:
    """Feathered paste; returns the top-left actually used."""
    h, w = canvas.shape[:2]
    th, tw = tile.shape[:2]
    th, tw = min(th, h), min(tw, w)
    tile = tile[:th, :tw]
    x = max(0, min(x, w - tw))
    y = max(0, min(y, h - th))
    mask = np.zeros((th, tw), np.float32)
    cv2.ellipse(mask, (tw // 2, th // 2), (int(tw * 0.48), int(th * 0.48)), 0, 0, 360, 1.0, -1)
    k = max(3, (min(tw, th) // 10) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)[..., None]
    roi = canvas[y : y + th, x : x + tw].astype(np.float32)
    canvas[y : y + th, x : x + tw] = (tile * mask + roi * (1 - mask)).astype(np.uint8)
    return x, y


def _owner_tile(rng: np.random.Generator, spec: Spec, s: dict[str, Any]) -> np.ndarray:
    crop, face_w = s["owner"]
    tile = crop.astype(np.float32)
    if spec.alpha < 1.0:
        other, _ = s["others"][int(rng.integers(0, 5))]  # t1 faces share framing
        other = cv2.resize(other, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
        tile = spec.alpha * tile + (1 - spec.alpha) * other.astype(np.float32)
    f = spec.owner_px / face_w
    tile = _scaled(np.clip(tile, 0, 255).astype(np.uint8), f).astype(np.float32)
    if spec.contrast < 1.0:
        mean = tile.mean(axis=(0, 1), keepdims=True)
        tile = mean + (tile - mean) * spec.contrast
    if spec.blur > 0:
        sigma = max(0.3, spec.blur * spec.owner_px)
        tile = cv2.GaussianBlur(tile, (0, 0), sigma)
    if spec.noise > 0:
        tile = tile + rng.normal(0, spec.noise, size=tile.shape).astype(np.float32)
    if spec.occlusion > 0:
        th, tw = tile.shape[:2]
        fx1, fx2 = int(tw * 0.29), int(tw * 0.71)  # face box inside the crop
        fy1, fy2 = int(th * 0.21), int(th * 0.62)
        color = rng.uniform(0, 255, 3).astype(np.float32)
        if rng.random() < 0.5:  # lower part (scarf, hand)
            y0 = int(fy2 - (fy2 - fy1) * spec.occlusion)
            tile[y0:fy2, fx1:fx2] = color
        else:  # one side
            x0 = int(fx2 - (fx2 - fx1) * spec.occlusion)
            tile[fy1:fy2, x0:fx2] = color
    return np.clip(tile, 0, 255).astype(np.uint8)


def compose(spec: Spec, seed: int) -> np.ndarray:
    rng = np.random.default_rng([seed, spec.idx, 7])
    s = samples()
    w, h = spec.width, spec.height
    canvas = _background(rng, w, h)
    long_side = max(w, h)
    if spec.kind == "noface":
        if rng.random() < 0.5:
            src = s["t1"][::-1]
            tile = _scaled(src, w * float(rng.uniform(0.4, 0.9)) / src.shape[1])
            k = max(31, (tile.shape[1] // 12) | 1)
            _paste(canvas, cv2.GaussianBlur(tile, (k, k), 0), int(rng.integers(0, w)), 0)
        return canvas
    if spec.kind in ("owner_t1", "others_t1"):
        t1 = s["t1"].copy()
        if spec.kind == "others_t1":
            x1, y1, x2, y2 = OWNER_BOX
            t1[y1 - 30 : y2 + 20, x1 - 20 : x2 + 20] = cv2.GaussianBlur(
                t1[y1 - 30 : y2 + 20, x1 - 20 : x2 + 20], (0, 0), 25
            )
            f = long_side * float(rng.uniform(0.3, 0.9)) / t1.shape[1]
        else:
            f = spec.owner_px / (OWNER_BOX[2] - OWNER_BOX[0])
        f = min(f, 0.98 * min(w / t1.shape[1], h / t1.shape[0]))
        tile = _scaled(t1, f)
        x = int(rng.integers(0, max(1, w - tile.shape[1])))
        y = int(rng.integers(0, max(1, h - tile.shape[0])))
        canvas[y : y + tile.shape[0], x : x + tile.shape[1]] = tile
        return canvas
    tiles: list[np.ndarray] = []
    if spec.owner_px > 0:
        tiles.append(_owner_tile(rng, spec, s))
    for _ in range(spec.n_others):
        if rng.random() < 0.15:
            m = s["masks"][int(rng.integers(0, 4))]
            px = spec.owner_px or long_side * float(rng.uniform(0.01, 0.1))
            tiles.append(_scaled(m, px * 2.2 / m.shape[1]))
            continue
        other, fw = s["others"][int(rng.integers(0, len(s["others"])))]
        px = (spec.owner_px or long_side * 0.05) * float(rng.uniform(0.6, 1.5))
        tiles.append(_scaled(other, px / fw))
    # place side by side in a row (group photo), with random offsets; tiles never overlap
    xs = int(rng.integers(0, max(1, w // 4)))
    for t in tiles:
        if t.shape[1] > w or t.shape[0] > h:
            t = _scaled(t, 0.95 * min(w / t.shape[1], h / t.shape[0]))
        y = int(rng.integers(0, max(1, h - t.shape[0])))
        if xs + t.shape[1] > w:
            xs = int(rng.integers(0, max(1, w - t.shape[1])))
        _paste(canvas, t, xs, y)
        xs += t.shape[1] + int(rng.integers(0, max(1, t.shape[1] // 2)))
    return canvas


def _store_oriented(img: Image.Image, orientation: int) -> Image.Image:
    """Rotate pixels so that applying the EXIF tag restores the upright image."""
    if orientation == 3:
        return img.transpose(Image.Transpose.ROTATE_180)
    if orientation == 6:
        return img.transpose(Image.Transpose.ROTATE_90)
    if orientation == 8:
        return img.transpose(Image.Transpose.ROTATE_270)
    return img


def encode(spec: Spec, bgr: np.ndarray) -> tuple[bytes, int, int]:
    """Original bytes plus the STORED pixel width/height."""
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    if spec.fmt == "png":
        img.save(buf, format="PNG", compress_level=1)
    elif spec.fmt == "heic":
        img.save(buf, format="HEIF", quality=spec.quality)
    else:
        exif = Image.Exif()
        if spec.orientation != 1:
            img = _store_oriented(img, spec.orientation)
            exif[EXIF_ORIENTATION] = spec.orientation
        if spec.cmyk:
            img = img.convert("CMYK")
        img.save(buf, format="JPEG", quality=spec.quality, exif=exif.tobytes())
    return buf.getvalue(), img.size[0], img.size[1]


def _gen_one(args: tuple[int, int, str]) -> dict[str, Any]:
    seed, idx, out_dir = args
    spec = make_spec(seed, idx)
    data, sw, sh = encode(spec, compose(spec, seed))
    name = f"p{idx:04d}_{spec.kind}.{spec.fmt}"
    (Path(out_dir) / name).write_bytes(data)
    return {
        **asdict(spec),
        "name": name,
        "mime": MIME[spec.fmt],
        "stored_w": sw,
        "stored_h": sh,
        "bytes": len(data),
        "md5": hashlib.md5(data).hexdigest(),
    }


def generate_parity(out_dir: Path, count: int, seed: int, jobs: int) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(_gen_one, [(seed, i, str(out_dir)) for i in range(count)]))
    return rows


def describe_existing(root: Path, prefix: str) -> list[dict[str, Any]]:
    """Manifest rows for an existing folder of originals (``synth``, the personal set)."""
    from photos_search.imageio import is_image_file

    rows: list[dict[str, Any]] = []
    for i, p in enumerate(
        sorted(x for x in root.rglob("*") if x.is_file() and is_image_file(x.name))
    ):
        data = p.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            sw, sh = im.size
            exif = im.getexif()
            orientation = int(exif.get(EXIF_ORIENTATION, 1) or 1)
            fmt = (im.format or "").lower()
        mime = {"jpeg": "image/jpeg", "mpo": "image/jpeg", "png": "image/png"}.get(
            fmt, "image/heic" if fmt in ("heif", "heic") else f"image/{fmt or 'jpeg'}"
        )
        rows.append(
            {
                "idx": i,
                "name": f"{prefix}{i:04d}{p.suffix.lower()}",
                "src": str(p),
                "kind": "",
                "orientation": orientation if orientation in ROTATION_OF_EXIF else 1,
                "mime": mime,
                "stored_w": sw,
                "stored_h": sh,
                "bytes": len(data),
                "md5": hashlib.md5(data).hexdigest(),
            }
        )
    return rows


# ------------------------------------------------------------------------------------------
# Google-like thumbnails
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Rendering:
    name: str
    quality: int
    resample: str  # lanczos | bilinear | area
    unsharp: bool = False
    upright: bool = True
    """False: EXIF orientation NOT applied (the stored pixels are served)."""


RENDERINGS: dict[str, Rendering] = {
    "typical": Rendering("typical", 85, "lanczos"),
    "pessimistic": Rendering("pessimistic", 70, "bilinear"),
    "area_sharp": Rendering("area_sharp", 75, "area", unsharp=True),
    "unrotated": Rendering("unrotated", 85, "lanczos", upright=False),
}


def _open_rgb(data: bytes, upright: bool) -> Image.Image:
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        out = ImageOps.exif_transpose(im) if upright else im.copy()
    if out.mode != "RGB":
        out = out.convert("RGB")  # CMYK/alpha/palette to sRGB-ish RGB; ICC dropped
    return out


def _resize(img: Image.Image, long_side: int, how: str) -> Image.Image:
    w, h = img.size
    f = long_side / max(w, h)
    if f >= 1.0:
        return img
    size = (max(1, round(w * f)), max(1, round(h * f)))
    if how == "lanczos":
        return img.resize(size, Image.Resampling.LANCZOS, reducing_gap=3.0)
    if how == "bilinear":
        return img.resize(size, Image.Resampling.BILINEAR, reducing_gap=2.0)
    arr = cv2.resize(np.asarray(img), size, interpolation=cv2.INTER_AREA)
    return Image.fromarray(arr)


def render(img: Image.Image, long_side: int, r: Rendering) -> bytes:
    out = _resize(img, long_side, r.resample)
    if r.unsharp:
        out = out.filter(ImageFilter.UnsharpMask(radius=0.8, percent=40, threshold=2))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=r.quality, subsampling=2)  # 4:2:0, no EXIF/ICC
    return buf.getvalue()


def _thumb_one(args: tuple[str, str, list[tuple[str, int]], str]) -> list[tuple[str, int, int]]:
    src, name, jobs, out_root = args
    data = Path(src).read_bytes()
    cache: dict[bool, Image.Image] = {}
    done: list[tuple[str, int, int]] = []
    for rname, size in jobs:
        r = RENDERINGS[rname]
        dest = Path(out_root) / rname / str(size) / (Path(name).stem + ".jpg")
        if dest.is_file():
            done.append((rname, size, dest.stat().st_size))
            continue
        if r.upright not in cache:
            cache[r.upright] = _open_rgb(data, r.upright)
        blob = render(cache[r.upright], size, r)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(blob)
        tmp.replace(dest)
        done.append((rname, size, len(blob)))
    return done


def render_thumbs(
    rows: list[dict[str, Any]],
    orig_dir: Path,
    out_root: Path,
    jobs: list[tuple[str, int]],
    workers: int,
) -> None:
    tasks = [
        (
            str(Path(r["src"]) if "src" in r else orig_dir / r["name"]),
            r["name"],
            jobs,
            str(out_root),
        )
        for r in rows
    ]
    with ProcessPoolExecutor(workers) as pool:
        for _ in pool.map(_thumb_one, tasks, chunksize=2):
            pass


def thumb_path(out_root: Path, rendering: str, size: int, name: str) -> Path:
    return out_root / rendering / str(size) / (Path(name).stem + ".jpg")


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=0), encoding="utf-8")
