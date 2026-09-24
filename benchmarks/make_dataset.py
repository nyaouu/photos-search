"""Generate the deterministic synthetic benchmark set in ``benchmarks/data/synth/``.

Built only from InsightFace's bundled sample images (``insightface.data.get_image``), composited
onto procedural backgrounds and rescaled to a realistic mix of sizes and formats:

- sizes 1-48 MP: ~10% tiny (~1 MP), ~72% 3-12 MP, ~8% 12-20 MP, ~10% 24-48 MP
- formats: JPEG (majority), PNG (<= 12 MP), HEIC (<= 24 MP)
- ~15% without faces (procedural noise/gradients, or a vertically flipped, heavily blurred sample)
- ~20% group photos (several sample faces tiled)
- ~12% of the JPEGs carry an EXIF orientation tag (pixels stored rotated, tag undoes it)

Usage::

    uv run python benchmarks/make_dataset.py [--count 300] [--seed 1234] [--out DIR]

The output directory is deleted and regenerated. It is git-ignored (``benchmarks/data/``).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
from insightface.data import get_image
from PIL import Image

pillow_heif.register_heif_opener()

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "data" / "synth"
EXIF_ORIENTATION = 0x0112

# name -> BGR image, loaded once. t1 is a 6-person group photo; Tom_Hanks is a 112x112 aligned
# face; the mask_* images are faces wearing masks (the detector may or may not find them).
SAMPLE_NAMES = ("t1", "Tom_Hanks_54745", "mask_white", "mask_blue", "mask_black", "mask_green")
ASPECTS = ((4, 3), (3, 2), (16, 9), (1, 1))


@dataclass(frozen=True, slots=True)
class Spec:
    kind: str  # "single" | "group" | "noface"
    mp: float
    fmt: str  # "jpg" | "png" | "heic"
    orientation: int  # 1 = none; 3, 6, 8 = EXIF tag
    portrait: bool
    aspect: tuple[int, int]


def load_samples() -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in SAMPLE_NAMES:
        img = get_image(name, to_rgb=False)
        if img is None:
            raise SystemExit(f"insightface sample image {name!r} not found")
        out[name] = np.ascontiguousarray(img)
    return out


def pick_mp(rng: np.random.Generator) -> float:
    r = rng.random()
    if r < 0.10:
        return float(rng.uniform(0.8, 1.2))
    if r < 0.82:
        return float(rng.uniform(3.0, 12.0))
    if r < 0.90:
        return float(rng.uniform(12.0, 20.0))
    return float(rng.uniform(24.0, 48.0))


def pick_spec(rng: np.random.Generator) -> Spec:
    r = rng.random()
    kind = "noface" if r < 0.15 else ("group" if r < 0.35 else "single")
    mp = pick_mp(rng)
    f = rng.random()
    if mp <= 12.0 and f < 0.14:
        fmt = "png"
    elif mp <= 24.0 and f > 0.84:
        fmt = "heic"
    else:
        fmt = "jpg"
    orientation = 1
    if fmt == "jpg" and rng.random() < 0.12:
        orientation = int(rng.choice([3, 6, 8]))
    aspect = ASPECTS[int(rng.integers(len(ASPECTS)))]
    return Spec(kind, mp, fmt, orientation, bool(rng.random() < 0.3), aspect)


def canvas_size(spec: Spec) -> tuple[int, int]:
    a, b = spec.aspect
    px = spec.mp * 1e6
    w = round((px * a / b) ** 0.5)
    h = round(px / w)
    return (h, w) if spec.portrait else (w, h)


def background(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    """Smooth gradient + upscaled low-frequency colour noise + fine grain (BGR uint8)."""
    small = rng.integers(0, 256, size=(int(rng.integers(4, 24)), int(rng.integers(4, 24)), 3))
    low = cv2.resize(small.astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    gx = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    gy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    c0 = rng.uniform(0, 255, 3).astype(np.float32)
    c1 = rng.uniform(0, 255, 3).astype(np.float32)
    grad = c0 * (1 - 0.5 * (gx + gy)) + c1 * 0.5 * (gx + gy)
    img = 0.5 * grad + 0.5 * low.astype(np.float32)
    # Fine grain tiled from a small patch (cheap for 48 MP canvases).
    grain = rng.normal(0, 6, size=(256, 256, 1)).astype(np.float32)
    reps = (h // 256 + 1, w // 256 + 1, 1)
    img += np.tile(grain, reps)[:h, :w]
    return np.clip(img, 0, 255).astype(np.uint8)


def paste(canvas: np.ndarray, tile: np.ndarray, x: int, y: int) -> None:
    h, w = canvas.shape[:2]
    th, tw = tile.shape[:2]
    x = max(0, min(x, w - tw))
    y = max(0, min(y, h - th))
    canvas[y : y + th, x : x + tw] = tile[: h - y, : w - x]


def scaled(img: np.ndarray, target_w: int) -> np.ndarray:
    target_w = max(8, target_w)
    f = target_w / img.shape[1]
    interp = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (target_w, max(8, round(img.shape[0] * f))), interpolation=interp)


def compose(rng: np.random.Generator, spec: Spec, samples: dict[str, np.ndarray]) -> np.ndarray:
    w, h = canvas_size(spec)
    canvas = background(rng, w, h)
    short = min(w, h)
    if spec.kind == "noface":
        if rng.random() < 0.4:
            # Vertically flipped, heavily blurred sample: realistic colours, no detectable face.
            src = samples["t1"][::-1]
            tile = scaled(src, int(w * rng.uniform(0.5, 0.9)))
            k = max(31, (tile.shape[1] // 12) | 1)
            tile = cv2.GaussianBlur(tile, (k, k), 0)
            paste(canvas, tile, int(rng.integers(0, w)), int(rng.integers(0, h)))
        return canvas
    if spec.kind == "group":
        if rng.random() < 0.6:
            # The 6-person sample, once or twice, at a size where faces stay detectable.
            for _ in range(int(rng.integers(1, 3))):
                tile = scaled(samples["t1"], int(w * rng.uniform(0.45, 0.9)))
                if tile.shape[0] > h:
                    tile = scaled(samples["t1"], int(tile.shape[1] * h / tile.shape[0] * 0.95))
                paste(canvas, tile, int(rng.integers(0, w)), int(rng.integers(0, h)))
        else:
            # A grid of aligned single faces.
            n = int(rng.integers(3, 9))
            cols = int(np.ceil(np.sqrt(n)))
            size = int(short / (cols + 1))
            for i in range(n):
                name = "Tom_Hanks_54745" if i % 2 == 0 else str(rng.choice(SAMPLE_NAMES[2:]))
                tile = scaled(samples[name], size)
                cx = int((i % cols + 0.5) * w / cols - tile.shape[1] / 2)
                cy = int((i // cols + 0.5) * h / (n // cols + 1) - tile.shape[0] / 2)
                paste(canvas, tile, cx, cy)
        return canvas
    # single
    name = str(rng.choice(["Tom_Hanks_54745", "Tom_Hanks_54745", *SAMPLE_NAMES[2:]]))
    frac = rng.uniform(0.12, 0.45)
    tile = scaled(samples[name], int(short * frac))
    paste(canvas, tile, int(rng.integers(0, w)), int(rng.integers(0, h)))
    return canvas


def store_oriented(rgb: Image.Image, orientation: int) -> Image.Image:
    """Rotate pixels so that applying the EXIF ``orientation`` restores the upright image."""
    if orientation == 3:
        return rgb.transpose(Image.Transpose.ROTATE_180)
    if orientation == 6:  # viewer rotates 90 deg clockwise
        return rgb.transpose(Image.Transpose.ROTATE_90)
    if orientation == 8:  # viewer rotates 90 deg counter-clockwise
        return rgb.transpose(Image.Transpose.ROTATE_270)
    return rgb


def save(bgr: np.ndarray, spec: Spec, path: Path, quality: int) -> None:
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if spec.fmt == "png":
        img.save(path, format="PNG", compress_level=1)
    elif spec.fmt == "heic":
        img.save(path, format="HEIF", quality=quality)
    else:
        exif = Image.Exif()
        if spec.orientation != 1:
            img = store_oriented(img, spec.orientation)
            exif[EXIF_ORIENTATION] = spec.orientation
        img.save(path, format="JPEG", quality=quality, exif=exif.tobytes())


def mp_bucket(mp: float) -> str:
    for lo, hi in ((0, 2), (2, 6), (6, 12), (12, 24), (24, 49)):
        if lo <= mp < hi:
            return f"{lo:>2}-{hi:<2} MP"
    return ">=49 MP"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    out: Path = args.out.resolve()
    if ROOT / "data" not in out.parents:
        raise SystemExit(f"refusing to write outside {ROOT / 'data'}: {out}")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    rng = np.random.default_rng(args.seed)
    samples = load_samples()
    by_fmt: Counter[str] = Counter()
    by_kind: Counter[str] = Counter()
    by_mp: Counter[str] = Counter()
    n_oriented = 0
    total_bytes = 0
    t0 = time.perf_counter()
    for i in range(args.count):
        spec = pick_spec(rng)
        sub = out / f"album_{i % 7}"  # some nesting exercises the recursive scan
        sub.mkdir(exist_ok=True)
        path = sub / f"img_{i:04d}_{spec.kind}.{spec.fmt}"
        save(compose(rng, spec, samples), spec, path, quality=int(rng.integers(80, 95)))
        size = path.stat().st_size
        total_bytes += size
        by_fmt[spec.fmt] += 1
        by_kind[spec.kind] += 1
        by_mp[mp_bucket(spec.mp)] += 1
        n_oriented += spec.orientation != 1
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{args.count} ({time.perf_counter() - t0:.0f} s)", file=sys.stderr)

    print(f"wrote {args.count} images to {out} in {time.perf_counter() - t0:.1f} s")
    print("by format:", dict(sorted(by_fmt.items())))
    print("by kind:  ", dict(sorted(by_kind.items())))
    print("EXIF-oriented JPEGs:", n_oriented)
    print("MP histogram:")
    for k in sorted(by_mp):
        print(f"  {k}: {by_mp[k]:>4} {'#' * by_mp[k]}")
    print(f"total bytes: {total_bytes:,} ({total_bytes / 2**20:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
