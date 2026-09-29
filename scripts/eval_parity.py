"""Tiered-vs-full parity harness for Google Drive analysis (docs/tiered/PARITY.md).

Two levels:

1. **Offline rule sweeps** (``sweep``): originals are indexed once at full resolution and each
   Google-like thumbnail rendering/size once with the shadow detector, through ``index_records``
   with a fetch hook (thumbnails carry a ``ThumbHint`` so ``decode_thumbnail`` maps faces to
   original pixels exactly as in production). Rule configurations are then evaluated over the
   cached face matrices only: a vectorized copy of ``tiers.escalations`` for the grid, checked
   against ``tiers.escalations`` itself for the top configurations.
2. **End-to-end CLI parity** (``e2e``, in ``eval_parity_e2e.py``): ``photos-search run --drive``
   in-process against a respx fake Drive, ``--drive-tier full`` vs ``--drive-tier auto``.

Datasets: ``synth`` (``benchmarks/data/synth``), ``parity`` (generated here), and the owner's
``eval/`` set only with ``--personal`` (aggregates only, scratch outputs only).

Everything is written under ``.scratch/parity/`` (git-ignored). No network is used.

    uv run python scripts/eval_parity.py all            # generate, index, sweep, e2e, tables
    uv run python scripts/eval_parity.py sweep          # offline only (after indexing)
    uv run python scripts/eval_parity.py e2e            # CLI parity with the chosen defaults
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_parity_data as D

REPO = Path(__file__).resolve().parents[1]
SCRATCH = REPO / ".scratch" / "parity"
SYNTH = REPO / "benchmarks" / "data" / "synth"
EVAL_DIR = REPO / "eval"
SIZES = (800, 1200, 1600, 1920, 2048)
SWEEP_RENDERINGS = ("typical", "pessimistic")
EXTRA_RENDERINGS = ("area_sharp", "unrotated")
"""Rendered at ``EXTRA_SIZES`` only (see ``--extra-sizes``)."""
EXTRA_SIZES = (1600,)
SHADOWS = (0.0, 0.3, 0.4)
BANDS = (0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10)
TINIES = (0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20)
SMALL_PX = (0, 24, 32, 48, 64)
FLOORS = (0.15, 0.20, 0.25, 0.30)
NEARS = (0.0, 0.2, 0.3)
MODIFIED = "2025-07-14T09:21:33.000Z"
PX_BUCKETS = ((0, 24), (24, 48), (48, 80), (80, 112), (112, 10**6))
DET_BUCKETS = ((0.3, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------
# Datasets
# ------------------------------------------------------------------------------------------


@dataclass(slots=True)
class Dataset:
    name: str
    rows: list[dict[str, Any]]
    orig_dir: Path
    thumbs: Path
    personal: bool = False

    def orig_path(self, row: dict[str, Any]) -> Path:
        return Path(row["src"]) if "src" in row else self.orig_dir / row["name"]


def _ds_dir(name: str) -> Path:
    return SCRATCH / "data" / name


def prepare_datasets(args: argparse.Namespace) -> list[Dataset]:
    out: list[Dataset] = []
    for name in args.datasets:
        base = _ds_dir(name)
        manifest = base / "manifest.json"
        if name == "parity":
            if not manifest.is_file() or args.regen:
                log(f"generating parity set ({args.count} images, seed {args.seed})")
                t = time.perf_counter()
                rows = D.generate_parity(base / "orig", args.count, args.seed, args.jobs)
                D.write_manifest(manifest, rows)
                log(f"  done in {time.perf_counter() - t:.0f} s")
            rows = json.loads(manifest.read_text())
            out.append(Dataset(name, rows, base / "orig", base / "thumbs"))
        elif name == "synth":
            if not SYNTH.is_dir():
                import subprocess

                log("benchmarks/data/synth missing: regenerating with make_dataset.py")
                subprocess.run(
                    [sys.executable, str(REPO / "benchmarks" / "make_dataset.py")], check=True
                )
            if not manifest.is_file() or args.regen:
                D.write_manifest(manifest, D.describe_existing(SYNTH, "s"))
            rows = json.loads(manifest.read_text())
            out.append(Dataset(name, rows, SYNTH, base / "thumbs"))
    if args.personal:
        pos, neg = EVAL_DIR / "positive", EVAL_DIR / "negative"
        if not pos.is_dir() and not neg.is_dir():
            log("--personal: eval/ not present; skipped")
        else:
            base = _ds_dir("eval")
            rows = []
            for label, folder in (("pos", pos), ("neg", neg)):
                if folder.is_dir():
                    part = D.describe_existing(folder, f"e{label}")
                    for r in part:
                        r["kind"] = label
                    rows += part
            for i, r in enumerate(rows):
                r["idx"] = i
            out.append(Dataset("eval", rows, EVAL_DIR, base / "thumbs", personal=True))
    return out


def thumb_jobs(args: argparse.Namespace) -> list[tuple[str, int]]:
    jobs = [(r, s) for r in SWEEP_RENDERINGS for s in args.sizes]
    jobs += [(r, s) for r in EXTRA_RENDERINGS for s in args.extra_sizes]
    return jobs


def ensure_thumbs(ds: Dataset, args: argparse.Namespace) -> None:
    jobs = thumb_jobs(args)
    missing = [
        r
        for r in ds.rows
        if any(not D.thumb_path(ds.thumbs, rn, s, r["name"]).is_file() for rn, s in jobs)
    ]
    if missing:
        log(f"{ds.name}: rendering thumbnails for {len(missing)} originals ({len(jobs)} variants)")
        t = time.perf_counter()
        rows = [{**r, "src": str(ds.orig_path(r))} for r in missing]
        D.render_thumbs(rows, ds.orig_dir, ds.thumbs, jobs, args.jobs)
        log(f"  done in {time.perf_counter() - t:.0f} s")


# ------------------------------------------------------------------------------------------
# Items, engine, gallery
# ------------------------------------------------------------------------------------------


def file_id(ds: str, idx: int) -> str:
    return f"1{ds[:3]}{idx:05d}".ljust(28, "x")


def drive_items(ds: Dataset, meta: str = "stored") -> list[Any]:
    """One ``DriveItem`` per row. ``meta="stored"``: ``imageMediaMetadata`` width/height are the
    stored pixels and ``rotation`` comes from the EXIF tag (API_NOTES §2 'safest assumption');
    ``"display"``: upright width/height and rotation 0."""
    from photos_search.sources.base import DriveItem

    items = []
    root = file_id(ds.name, 99999).replace("x", "r")
    for r in ds.rows:
        w, h, rot = r["stored_w"], r["stored_h"], D.ROTATION_OF_EXIF.get(r["orientation"], 0)
        if meta == "display":
            if rot % 2 == 1:
                w, h = h, w
            rot = 0
        items.append(
            DriveItem(
                file_id=file_id(ds.name, r["idx"]),
                root_id=root,
                name=r["name"],
                drive_path=r["name"],
                rel_path=f"drive/{ds.name}/{r['name']}",
                mime_type=r["mime"],
                size=int(r["bytes"]),
                md5=r["md5"],
                modified_time=MODIFIED,
                resource_key=None,
                web_link="",
                width=int(w),
                height=int(h),
                rotation=int(rot),
            )
        )
    return items


def settings() -> Any:
    from photos_search.config import Settings

    return Settings()


_ENGINE: list[Any] = []


def engine() -> Any:
    if not _ENGINE:
        import onnxruntime

        onnxruntime.set_default_logger_severity(3)
        from photos_search.engine import FaceEngine

        e = FaceEngine.from_settings(settings())
        e.warmup()
        _ENGINE.append(e)
    return _ENGINE[0]


def ref_dir() -> Path:
    """The scratch ref of ``.scratch/make_baseline.py``: ``t1`` upscaled 2x (PNG)."""
    import cv2
    from insightface.data import get_image

    d = SCRATCH / "refs"
    p = d / "ref.png"
    if not p.is_file():
        d.mkdir(parents=True, exist_ok=True)
        img = get_image("t1", to_rgb=False)
        cv2.imwrite(str(p), cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2)))
    return d


def gallery() -> Any:
    from photos_search.enroll import build_gallery, enroll_ref
    from photos_search.imageio import decode_image
    from photos_search.types import ImageRecord

    p = ref_dir() / "ref.png"
    st = p.stat()
    rec = ImageRecord(p, "ref.png", st.st_size, st.st_mtime_ns)
    face = enroll_ref(engine(), decode_image(rec, settings().max_side))
    return build_gallery([face], flip_augment=False)


# ------------------------------------------------------------------------------------------
# Offline indexing
# ------------------------------------------------------------------------------------------


def _cache(ds: Dataset, label: str) -> Path:
    return SCRATCH / "cache" / ds.name / f"{label}.sqlite3"


def index_full(ds: Dataset, items: Sequence[Any]) -> Path:
    from photos_search.index import FaceIndex
    from photos_search.pipeline import index_records
    from photos_search.sources.base import FetchedBlob

    s = settings()
    paths = {it.source_id: ds.orig_path(r) for it, r in zip(items, ds.rows, strict=True)}

    def fetch(record: Any) -> FetchedBlob:
        return FetchedBlob(paths[str(record.path)].read_bytes())

    db = _cache(ds, "full")
    with FaceIndex(db, engine().model_fingerprint) as index:
        t = time.perf_counter()
        st = index_records(
            [it.to_record() for it in items],
            engine(),
            index,
            max_side=s.max_side,
            workers=s.workers,
            batch_size=s.batch_size,
            fetch=fetch,
        )
        if st.n_processed:
            log(f"{ds.name}: full index {st.n_processed} images in {time.perf_counter() - t:.0f} s")
    return db


def index_thumbs(ds: Dataset, items: Sequence[Any], rendering: str, size: int) -> Path:
    from photos_search.engine import ShadowEngine
    from photos_search.index import FaceIndex
    from photos_search.pipeline import index_records
    from photos_search.sources.base import FetchedBlob, ThumbHint

    s = settings()
    paths = {
        it.source_id: (D.thumb_path(ds.thumbs, rendering, size, r["name"]), it)
        for it, r in zip(items, ds.rows, strict=True)
    }

    def fetch(record: Any) -> FetchedBlob:
        path, it = paths[str(record.path)]
        hint = ThumbHint(
            orig_width=it.width,
            orig_height=it.height,
            rotation=it.rotation or 0,
            requested_px=size,
            orientation="upright",
        )
        return FetchedBlob(path.read_bytes(), thumb=hint)

    db = _cache(ds, f"thumb_{rendering}_{size}")
    tier1 = [it.thumb_record() for it in items if it.orig_long > size]
    with FaceIndex(db, engine().model_fingerprint) as index:
        t = time.perf_counter()
        st = index_records(
            tier1,
            ShadowEngine(engine(), 0.3),
            index,
            max_side=s.max_side,
            workers=s.workers,
            batch_size=s.batch_size,
            fetch=fetch,
        )
        if st.n_processed:
            log(
                f"{ds.name}: {rendering}@{size} index {st.n_processed} thumbnails in "
                f"{time.perf_counter() - t:.0f} s"
            )
    return db


def load_fm(db: Path, records: Sequence[Any]) -> Any:
    from photos_search.index import FaceIndex

    with FaceIndex(db, engine().model_fingerprint, create=False) as index:
        return index.load_face_matrix(list(records))


def load_rolls(db: Path, records: Sequence[Any]) -> np.ndarray:
    from photos_search.index import FaceIndex

    with FaceIndex(db, engine().model_fingerprint, create=False) as index:
        return index.load_face_rolls(list(records))


# ------------------------------------------------------------------------------------------
# Variant data (one dataset x rendering x size x shadow)
# ------------------------------------------------------------------------------------------

STATUS_NAMES = ("match", "review", "no_match", "no_face", "error")


@dataclass(slots=True)
class FullData:
    status: np.ndarray  # (n,) status index
    fm: Any
    results: list[Any]


@dataclass(slots=True)
class Variant:
    dataset: str
    rendering: str
    size: int
    shadow: float
    n: int
    tier1: np.ndarray
    """(n_t1,) item positions of the Tier 1 rows."""
    direct: np.ndarray
    """(n,) bool: straight to Tier 2 (``small_original``)."""
    t1_status: np.ndarray  # (n_t1,)
    indexed: np.ndarray  # (n_t1,) bool
    orient: np.ndarray  # (n_t1,) bool orientation_mismatch
    f_img: np.ndarray  # per face, index into tier1 rows
    f_s: np.ndarray  # rounded unmasked score
    f_side: np.ndarray
    f_px: np.ndarray
    f_dec: np.ndarray  # det >= det_thresh
    thumb_bytes: np.ndarray  # (n_t1,)
    f_roll: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fm: Any = None
    items_t1: list[Any] = field(default_factory=list)


def _status_idx(results: Iterable[Any]) -> np.ndarray:
    return np.array([STATUS_NAMES.index(str(r.status)) for r in results], dtype=np.int8)


def full_data(ds: Dataset, items: Sequence[Any], gal: Any) -> FullData:
    from photos_search.matcher import match_images

    s = settings()
    fm = load_fm(_cache(ds, "full"), [it.to_record() for it in items])
    res = match_images(
        fm,
        gal,
        threshold=s.threshold,
        review_threshold=s.review_threshold,
        min_face_px=s.min_face_px,
    )
    return FullData(_status_idx(res), fm, res)


def _subset(fm: Any, keep: np.ndarray) -> Any:
    from photos_search.sources.tiers import _subset_faces  # pyright: ignore[reportPrivateUsage]

    return _subset_faces(fm, keep)


def build_variants(
    ds: Dataset, items: Sequence[Any], gal: Any, rendering: str, size: int
) -> list[Variant]:
    from photos_search.imageio import probe_image_size
    from photos_search.matcher import face_scores
    from photos_search.sources.base import DriveSettings
    from photos_search.sources.drive import orientation_mismatch
    from photos_search.sources.tiers import thumb_scale, tier_results

    s = settings()
    pos = [i for i, it in enumerate(items) if it.orig_long > size]
    direct = np.ones(len(items), dtype=np.bool_)
    direct[pos] = False
    items_t1 = [items[i] for i in pos]
    t_recs = [it.thumb_record() for it in items_t1]
    fm_all = load_fm(_cache(ds, f"thumb_{rendering}_{size}"), t_recs)
    rolls_all = load_rolls(_cache(ds, f"thumb_{rendering}_{size}"), t_recs)
    ds_settings = DriveSettings(thumb_size=size)
    scale = np.array([thumb_scale(it, ds_settings, s.max_side) for it in items_t1])
    orient = np.zeros(len(items_t1), dtype=np.bool_)
    tbytes = np.zeros(len(items_t1), dtype=np.int64)
    for k, it in enumerate(items_t1):
        p = D.thumb_path(ds.thumbs, rendering, size, ds.rows[pos[k]]["name"])
        data = p.read_bytes()
        tbytes[k] = len(data)
        dims = probe_image_size(data)
        orient[k] = dims is not None and orientation_mismatch(dims, it)
    out: list[Variant] = []
    for shadow in SHADOWS:
        floor = shadow if shadow > 0 else s.det_thresh
        keep = fm_all.det_scores >= np.float32(floor)
        fm = _subset(fm_all, keep)
        f_roll = rolls_all[keep] if len(rolls_all) else rolls_all
        t1 = tier_results(
            fm,
            np.ones(len(items_t1), dtype=np.bool_),
            gal,
            threshold=s.threshold,
            review_threshold=s.review_threshold,
            min_face_px=s.min_face_px,
            det_thresh=s.det_thresh,
        )
        sc = face_scores(fm, gal)
        f_s = np.array(
            [round(float(x), 4) if math.isfinite(float(x)) else -math.inf for x in sc],
            dtype=np.float64,
        )
        f_img = fm.face_image.astype(np.int64)
        f_side = fm.min_side.astype(np.float64)
        out.append(
            Variant(
                dataset=ds.name,
                rendering=rendering,
                size=size,
                shadow=shadow,
                n=len(items),
                tier1=np.array(pos, dtype=np.int64),
                direct=direct,
                t1_status=_status_idx(t1),
                indexed=np.asarray(fm.indexed, dtype=np.bool_),
                orient=orient,
                f_img=f_img,
                f_s=f_s,
                f_side=f_side,
                f_px=f_side * scale[f_img] if len(f_img) else f_side,
                f_dec=fm.det_scores.astype(np.float64) >= s.det_thresh,
                thumb_bytes=tbytes,
                f_roll=f_roll.astype(np.float64),
                fm=fm,
                items_t1=items_t1,
            )
        )
    return out


# ------------------------------------------------------------------------------------------
# Rules (vectorized copy of tiers.escalations; verified against it in ``verify_config``)
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Config:
    band: float
    tiny: float
    small_px: int
    floor: float
    no_face: bool
    near: float
    shadow: float

    def key(self) -> tuple[Any, ...]:
        return (
            self.shadow,
            self.band,
            self.tiny,
            self.small_px,
            self.floor,
            self.no_face,
            self.near,
        )

    def label(self) -> str:
        sm = f"small {self.small_px}px/{self.floor:.2f}" if self.small_px else "small off"
        return (
            f"shadow {self.shadow or 'off'} · band {self.band:.2f}/{self.tiny:.2f} · "
            f"{sm} · no_face {'on' if self.no_face else 'off'} · near {self.near:.1f}"
        )

    def drive_settings(self, size: int) -> Any:
        from photos_search.sources.base import DriveSettings

        return DriveSettings(
            thumb_size=size,
            escalate_band=self.band,
            escalate_band_tiny=self.tiny,
            escalate_small_face_px=self.small_px,
            small_face_score_floor=self.floor,
            escalate_no_face=self.no_face,
            escalate_near_min_face=self.near,
            shadow_det_thresh=self.shadow,
        )


RULES = (
    "thumb_error",
    "match",
    "band",
    "shadow_face",
    "near_min_face",
    "rotated_face",
    "no_face",
    "small_face",
    "orientation_mismatch",
)


def settings_roll() -> float:
    from photos_search.sources.base import DriveSettings

    return DriveSettings().escalate_face_roll_deg


def rule_fires(v: Variant, c: Config) -> dict[str, np.ndarray]:
    """Per rule, a (n_t1,) bool of images where the rule's own condition holds."""
    s = settings()
    n1 = len(v.tier1)
    review, thr, mfp = s.review_threshold, s.threshold, float(s.min_face_px)
    frac = np.clip((112.0 - np.maximum(v.f_px, 0.0)) / 112.0, 0.0, 1.0)
    band_px = c.band + (c.tiny - c.band) * frac
    low = np.round(review - band_px, 4)
    reach = v.f_s >= low

    def any_img(mask: np.ndarray) -> np.ndarray:
        if not len(mask):
            return np.zeros(n1, dtype=np.bool_)
        return np.bincount(v.f_img[mask], minlength=n1)[:n1] > 0

    ok = v.indexed & (v.t1_status != 4)
    err = v.indexed & (v.t1_status == 4)
    fires: dict[str, np.ndarray] = {"thumb_error": err | ~v.indexed}
    fires["match"] = ok & (v.t1_status == 0)
    fires["band"] = ok & any_img(v.f_dec & (v.f_side >= mfp) & reach)
    if c.shadow > 0:
        fires["shadow_face"] = ok & any_img(~v.f_dec & (v.f_side >= mfp * (1 - c.near)) & reach)
    else:
        fires["shadow_face"] = np.zeros(n1, dtype=np.bool_)
    if c.near > 0 and mfp > 0:
        fires["near_min_face"] = ok & any_img((np.abs(v.f_side - mfp) <= c.near * mfp) & reach)
    else:
        fires["near_min_face"] = np.zeros(n1, dtype=np.bool_)
    roll_max = settings_roll()
    fires["rotated_face"] = (
        ok & ~fires["match"] & any_img(v.f_dec & (np.abs(v.f_roll) > roll_max))
        if roll_max > 0 and len(v.f_roll)
        else np.zeros(n1, dtype=np.bool_)
    )
    has_shadow = any_img(~v.f_dec)
    fires["no_face"] = ok & (v.t1_status == 3) & c.no_face & ~has_shadow
    if c.small_px > 0:
        confident = any_img(v.f_dec & (v.f_s >= np.round(thr + band_px, 4)))
        small = any_img((v.f_px < c.small_px) & (v.f_s >= round(c.floor, 4)))
        fires["small_face"] = ok & ~confident & small
    else:
        fires["small_face"] = np.zeros(n1, dtype=np.bool_)
    fires["orientation_mismatch"] = v.orient.copy()
    return fires


@dataclass(slots=True)
class Outcome:
    n: int
    n_tier1: int
    n_direct: int
    n_escalated: int
    lost_match: int
    lost_review: int
    other_diff: int
    """Final decision differs from full res, full res is no_match/no_face."""
    excess: int
    thumb_bytes: int
    media_bytes: int
    full_mr: int
    final: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    escalated: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))

    @property
    def media(self) -> int:
        return self.n_direct + self.n_escalated

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "n_tier1": self.n_tier1,
            "n_direct": self.n_direct,
            "n_escalated": self.n_escalated,
            "media": self.media,
            "lost_match": self.lost_match,
            "lost_review": self.lost_review,
            "other_diff": self.other_diff,
            "excess": self.excess,
            "thumb_bytes": self.thumb_bytes,
            "media_bytes": self.media_bytes,
            "full_match_review": self.full_mr,
        }


def outcome(v: Variant, full: FullData, esc_t1: np.ndarray, sizes: np.ndarray) -> Outcome:
    final = full.status.copy()
    t1_final = np.where(esc_t1, full.status[v.tier1], v.t1_status)
    final[v.tier1] = t1_final
    fs = full.status
    lost_m = int(np.sum((fs == 0) & (final != 0)))
    lost_r = int(np.sum((fs == 1) & (final != 1)))
    other = int(np.sum((fs >= 2) & (final != fs)))
    excess = int(np.sum(esc_t1 & (fs[v.tier1] >= 2)))
    escalated_all = v.direct.copy()
    escalated_all[v.tier1] = esc_t1
    return Outcome(
        n=v.n,
        n_tier1=len(v.tier1),
        n_direct=int(v.direct.sum()),
        n_escalated=int(esc_t1.sum()),
        lost_match=lost_m,
        lost_review=lost_r,
        other_diff=other,
        excess=excess,
        thumb_bytes=int(v.thumb_bytes.sum()),
        media_bytes=int(sizes[escalated_all].sum()),
        full_mr=int(np.sum(fs <= 1)),
        final=final,
        escalated=escalated_all,
    )


def escalated_of(fires: dict[str, np.ndarray]) -> np.ndarray:
    out = np.zeros_like(next(iter(fires.values())))
    for f in fires.values():
        out |= f
    return out


def all_configs() -> list[Config]:
    out: list[Config] = []
    for shadow, band in itertools.product(SHADOWS, BANDS):
        for tiny in (t for t in TINIES if t >= band - 1e-9):
            for small_px in SMALL_PX:
                floors = FLOORS if small_px else (0.20,)
                for floor, no_face, near in itertools.product(floors, (True, False), NEARS):
                    out.append(Config(band, tiny, small_px, floor, no_face, near, shadow))
    return out


def verify_config(v: Variant, c: Config) -> int:
    """Compare the vectorized rules with ``tiers.escalations`` (returns the mismatch count)."""
    from photos_search.sources.tiers import escalations

    s = settings()
    got = escalations(
        v.items_t1,
        v.fm,
        gallery_cached(),
        c.drive_settings(v.size),
        threshold=s.threshold,
        review_threshold=s.review_threshold,
        min_face_px=s.min_face_px,
        det_thresh=s.det_thresh,
        max_side=s.max_side,
        rolls=v.f_roll,
    )
    fires = rule_fires(v, c)
    fires.pop("orientation_mismatch")
    mine = escalated_of(fires)
    theirs = np.array([it.source_id in got for it in v.items_t1], dtype=np.bool_)
    # not-indexed rows are skipped by escalations (the caller escalates the fetch failure)
    theirs |= ~v.indexed
    bad = int(np.sum(mine != theirs))
    order = [r for r in RULES if r != "orientation_mismatch"]
    for k, it in enumerate(v.items_t1):
        if it.source_id in got:
            first = next(r for r in order if fires[r][k])
            if first != got[it.source_id].reason:
                bad += 1
    return bad


_GAL: list[Any] = []


def gallery_cached() -> Any:
    if not _GAL:
        _GAL.append(gallery())
    return _GAL[0]


# ------------------------------------------------------------------------------------------
# Face-level deltas
# ------------------------------------------------------------------------------------------


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def face_deltas(v: Variant, full: FullData, gal: Any) -> dict[str, Any]:
    """Pair thumbnail faces (det >= 0.3) with full faces by IoU >= 0.5 (same image)."""
    from photos_search.matcher import face_scores

    s = settings()
    ffm = full.fm
    f_scores = face_scores(ffm, gal)
    t_scores = v.f_s
    by_full: dict[int, list[int]] = defaultdict(list)
    for f, img in enumerate(ffm.face_image.tolist()):
        by_full[int(img)].append(f)
    by_thumb: dict[int, list[int]] = defaultdict(list)
    for f, img in enumerate(v.f_img.tolist()):
        by_thumb[int(img)].append(f)
    pairs: list[tuple[float, float, float, float, float, float, float]] = []
    unmatched_full: list[tuple[float, float]] = []  # (full score, full det) faces missed
    unmatched_thumb: list[tuple[float, float]] = []
    count_diff: Counter[int] = Counter()
    for k, pos in enumerate(v.tier1.tolist()):
        tf, ff = by_thumb.get(k, []), by_full.get(pos, [])
        n_t_dec = sum(1 for f in tf if v.f_dec[f])
        count_diff[n_t_dec - len(ff)] += 1
        if not tf or not ff:
            unmatched_full += [(float(f_scores[f]), float(ffm.det_scores[f])) for f in ff]
            unmatched_thumb += [(float(t_scores[f]), float(v.fm.det_scores[f])) for f in tf]
            continue
        iou = _iou(v.fm.bboxes[tf].astype(np.float64), ffm.bboxes[ff].astype(np.float64))
        used_t: set[int] = set()
        used_f: set[int] = set()
        for flat in np.argsort(-iou, axis=None):
            a, b = divmod(int(flat), len(ff))
            if iou[a, b] < 0.5:
                break
            if a in used_t or b in used_f:
                continue
            used_t.add(a)
            used_f.add(b)
            t, f = tf[a], ff[b]
            pairs.append(
                (
                    float(t_scores[t]),
                    float(round(float(f_scores[f]), 4)),
                    float(v.f_px[t]),
                    float(v.fm.det_scores[t]),
                    float(ffm.det_scores[f]),
                    float(v.f_side[t]),
                    float(ffm.min_side[f]),
                )
            )
        unmatched_full += [
            (float(f_scores[ff[b]]), float(ffm.det_scores[ff[b]]))
            for b in range(len(ff))
            if b not in used_f
        ]
        unmatched_thumb += [
            (float(t_scores[tf[a]]), float(v.fm.det_scores[tf[a]]))
            for a in range(len(tf))
            if a not in used_t
        ]
    arr = np.array(pairs, dtype=np.float64).reshape(-1, 7)
    d = arr[:, 0] - arr[:, 1]
    rel = arr[:, 1] >= 0.2  # faces whose full score is near the decision range

    def stats(mask: np.ndarray) -> dict[str, Any]:
        x = d[mask]
        if not len(x):
            return {"n": 0}
        return {
            "n": len(x),
            "mean": round(float(x.mean()), 4),
            "p01": round(float(np.quantile(x, 0.01)), 4),
            "p05": round(float(np.quantile(x, 0.05)), 4),
            "p95": round(float(np.quantile(x, 0.95)), 4),
            "p99": round(float(np.quantile(x, 0.99)), 4),
            "min": round(float(x.min()), 4),
            "max": round(float(x.max()), 4),
            "frac_abs_gt_0.05": round(float(np.mean(np.abs(x) > 0.05)), 4),
        }

    by_px = {
        f"{lo}-{hi if hi < 10**6 else 'inf'}": stats((arr[:, 2] >= lo) & (arr[:, 2] < hi) & rel)
        for lo, hi in PX_BUCKETS
    }
    by_det = {
        f"{lo:.1f}-{min(hi, 1.0):.1f}": stats((arr[:, 3] >= lo) & (arr[:, 3] < hi) & rel)
        for lo, hi in DET_BUCKETS
    }
    mfp = float(s.min_face_px)
    flips = int(np.sum((arr[:, 5] >= mfp) != (arr[:, 6] >= mfp)))
    det_flips = int(np.sum((arr[:, 3] >= s.det_thresh) != (arr[:, 4] >= s.det_thresh)))
    missed_rel = [x for x in unmatched_full if x[0] >= s.review_threshold - 0.1]
    return {
        "pairs": len(arr),
        "all_rel": stats(rel),
        "by_px": by_px,
        "by_det": by_det,
        "eligibility_flips": flips,
        "det_thresh_flips": det_flips,
        "full_faces_unpaired": len(unmatched_full),
        "full_faces_unpaired_score_ge_0.25": len(missed_rel),
        "thumb_faces_unpaired": len(unmatched_thumb),
        "thumb_faces_unpaired_shadow": sum(1 for x in unmatched_thumb if x[1] < s.det_thresh),
        "count_diff": {str(k): v for k, v in sorted(count_diff.items())},
    }


# ------------------------------------------------------------------------------------------
# Sweep
# ------------------------------------------------------------------------------------------


@dataclass(slots=True)
class DsState:
    ds: Dataset
    items: list[Any]
    full: FullData
    sizes: np.ndarray
    variants: dict[tuple[str, int, float], Variant] = field(default_factory=dict)


def load_state(datasets: Sequence[Dataset], args: argparse.Namespace) -> list[DsState]:
    gal = gallery_cached()
    out: list[DsState] = []
    for ds in datasets:
        items = drive_items(ds)
        index_full(ds, items)
        ensure_thumbs(ds, args)
        for rn, size in thumb_jobs(args):
            index_thumbs(ds, items, rn, size)
        full = full_data(ds, items, gal)
        st = DsState(ds, items, full, np.array([it.size for it in items], dtype=np.int64))
        for rn, size in thumb_jobs(args):
            for v in build_variants(ds, items, gal, rn, size):
                st.variants[(rn, size, v.shadow)] = v
        out.append(st)
        counts = Counter(STATUS_NAMES[i] for i in full.status)
        log(f"{ds.name}: full-res statuses {dict(counts)}")
    return out


GATE_EXCLUDE: set[str] = set()
"""Renderings reported but not used to pick the defaults (``--gate-exclude``)."""


def gate_variants(st: DsState, size: int, shadow: float) -> list[Variant]:
    return [
        v
        for (rn, sz, sh), v in st.variants.items()
        if sz == size and sh == shadow and rn not in GATE_EXCLUDE
    ]


def sweep(states: Sequence[DsState], args: argparse.Namespace) -> dict[str, Any]:
    configs = all_configs()
    log(f"sweep: {len(configs)} rule configs x {len(args.sizes)} sizes")
    rows: list[dict[str, Any]] = []
    for size in args.sizes:
        for c in configs:
            lost = 0
            worst: dict[str, Any] = {}
            media = 0
            excess = 0
            tier1 = 0
            nbytes = 0
            n_img = 0
            per: dict[str, dict[str, Any]] = {}
            for st in states:
                for v in gate_variants(st, size, c.shadow):
                    esc = escalated_of(rule_fires(v, c))
                    o = outcome(v, st.full, esc, st.sizes)
                    lost += o.lost_match + o.lost_review
                    per[f"{st.ds.name}/{v.rendering}"] = {
                        "lost": o.lost_match + o.lost_review,
                        "media": o.media,
                        "excess": o.excess,
                        "n": o.n,
                    }
                    if v.rendering == "typical":
                        media += o.media
                        excess += o.excess
                        tier1 += o.n_tier1
                        nbytes += o.thumb_bytes + o.media_bytes
                        n_img += o.n
            worst = {"lost_total": lost}
            rows.append(
                {
                    "size": size,
                    "config": c,
                    **worst,
                    "media_typical": media,
                    "excess_typical": excess,
                    "tier1_typical": tier1,
                    "bytes_typical": nbytes,
                    "n_typical": n_img,
                    "per": per,
                }
            )
    return {"rows": rows}


def margin_ok(row: dict[str, Any], by_key: dict[tuple[Any, ...], dict[str, Any]]) -> bool:
    """Robustness: the same config with band and tiny one step lower must also have zero loss."""
    c: Config = row["config"]
    bi = BANDS.index(c.band)
    lower_band = BANDS[bi - 1] if bi > 0 else None
    if lower_band is None:
        return False
    tiny_opts = [t for t in TINIES if t < c.tiny - 1e-9 and t >= lower_band - 1e-9]
    lower_tiny = tiny_opts[-1] if tiny_opts else lower_band
    k = (row["size"], replace(c, band=lower_band, tiny=max(lower_tiny, lower_band)).key())
    other = by_key.get(k)
    return other is not None and other["lost_total"] == 0


def choose(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = result["rows"]
    by_key = {(r["size"], r["config"].key()): r for r in rows}
    ok = [r for r in rows if r["lost_total"] == 0]
    ok.sort(key=lambda r: (r["media_typical"], r["bytes_typical"], -r["config"].band))
    for r in ok:
        r["margin"] = margin_ok(r, by_key)
    return ok


# ------------------------------------------------------------------------------------------
# Reports for one config
# ------------------------------------------------------------------------------------------


def agreement(full: np.ndarray, final: np.ndarray) -> list[list[int]]:
    m = [[0] * 5 for _ in range(5)]
    for a, b in zip(full.tolist(), final.tolist(), strict=True):
        m[a][b] += 1
    return m


def per_rule(v: Variant, st: DsState, c: Config) -> dict[str, dict[str, int]]:
    fires = rule_fires(v, c)
    stack = np.stack([fires[r] for r in RULES])
    n_fired = stack.sum(axis=0)
    fs = st.full.status[v.tier1]
    diff = v.t1_status != fs
    out: dict[str, dict[str, int]] = {}
    for i, r in enumerate(RULES):
        alone = stack[i] & (n_fired == 1)
        out[r] = {
            "fired": int(stack[i].sum()),
            "alone": int(alone.sum()),
            "saved": int((alone & diff).sum()),
            "saved_match_review": int((alone & diff & (fs <= 1)).sum()),
            "excess": int((stack[i] & (fs >= 2)).sum()),
        }
    return out


def config_report(states: Sequence[DsState], c: Config, size: int) -> dict[str, Any]:
    out: dict[str, Any] = {"config": c.label(), "size": size, "datasets": {}}
    for st in states:
        dsr: dict[str, Any] = {}
        for (rn, sz, sh), v in st.variants.items():
            if sz != size or sh != c.shadow:
                continue
            esc = escalated_of(rule_fires(v, c))
            o = outcome(v, st.full, esc, st.sizes)
            dsr[rn] = {
                **o.as_dict(),
                "agreement": agreement(st.full.status, o.final),
                "rules": per_rule(v, st, c),
                "verify_mismatch": verify_config(v, c),
            }
        out["datasets"][st.ds.name] = dsr
    return out


def delta_report(states: Sequence[DsState], sizes: Sequence[int]) -> dict[str, Any]:
    gal = gallery_cached()
    out: dict[str, Any] = {}
    for st in states:
        for (rn, sz, sh), v in st.variants.items():
            if sh != 0.3 or sz not in sizes:
                continue
            out[f"{st.ds.name}/{rn}/{sz}"] = face_deltas(v, st.full, gal)
    return out


def status_counts(st: DsState) -> dict[str, int]:
    c = Counter(STATUS_NAMES[i] for i in st.full.status)
    return {k: c.get(k, 0) for k in STATUS_NAMES}


def dataset_facts(st: DsState) -> dict[str, Any]:
    rows = st.ds.rows
    mp = [r["stored_w"] * r["stored_h"] / 1e6 for r in rows]
    facts: dict[str, Any] = {
        "n": len(rows),
        "status": status_counts(st),
        "mp_buckets": {
            "<4": sum(x < 4 for x in mp),
            "4-12": sum(4 <= x < 12 for x in mp),
            "12-24": sum(12 <= x < 24 for x in mp),
            "24-45+": sum(x >= 24 for x in mp),
        },
        "formats": dict(Counter(r["mime"] for r in rows)),
        "orientation": dict(Counter(str(r["orientation"]) for r in rows)),
        "bytes": int(st.sizes.sum()),
    }
    if not st.ds.personal:
        facts["kinds"] = dict(Counter(r.get("kind", "") for r in rows))
        facts["cmyk"] = sum(1 for r in rows if r.get("cmyk"))
        # owner face width at thumbnail scale (1600) for the generated set
        px = [
            r["owner_px"] * 1600 / max(r["stored_w"], r["stored_h"])
            for r in rows
            if r.get("owner_px") and r.get("stored_w") and r.get("stored_h")
        ]
        px = [x for x in px if x > 0]
        if px:
            facts["owner_px_at_1600"] = {
                "min": round(min(px), 1),
                "median": round(float(np.median(px)), 1),
                "max": round(max(px), 1),
            }
    return facts


# ------------------------------------------------------------------------------------------
# Tables
# ------------------------------------------------------------------------------------------


def md_agreement(m: list[list[int]]) -> str:
    head = "| full \\ auto | " + " | ".join(STATUS_NAMES) + " |"
    sep = "|---" * 6 + "|"
    lines = [head, sep]
    for i, row in enumerate(m):
        if sum(row) == 0:
            continue
        lines.append(f"| {STATUS_NAMES[i]} | " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def md_tables(res: dict[str, Any]) -> str:
    out: list[str] = []
    ch = res["chosen"]
    out.append(f"## Chosen: {ch['config']} @ {ch['size']} px\n")
    for ds, dsr in ch["datasets"].items():
        for rn, r in dsr.items():
            out.append(
                f"### {ds} / {rn}: n={r['n']} tier1={r['n_tier1']} direct={r['n_direct']} "
                f"escalated={r['n_escalated']} media={r['media']} lost_match={r['lost_match']} "
                f"lost_review={r['lost_review']} other_diff={r['other_diff']} "
                f"excess={r['excess']} verify_mismatch={r['verify_mismatch']}\n"
            )
            out.append(md_agreement(r["agreement"]) + "\n")
            out.append(
                "| rule | fired | alone | saved | saved m/r | excess |\n|---|---|---|---|---|---|"
            )
            for rule, x in r["rules"].items():
                out.append(
                    f"| {rule} | {x['fired']} | {x['alone']} | {x['saved']} | "
                    f"{x['saved_match_review']} | {x['excess']} |"
                )
            out.append("")
    out.append("## Top zero-loss configs\n")
    out.append("| size | config | media (typical) | excess | bytes MB | margin |")
    out.append("|---|---|---|---|---|---|")
    out.extend(
        f"| {r['size']} | {r['config']} | {r['media_typical']}/{r['n_typical']} | "
        f"{r['excess_typical']} | {r['bytes_typical'] / 1e6:.0f} | {r['margin']} |"
        for r in res["top"]
    )
    out.append("\n## Best zero-loss config per size and shadow\n")
    out.append("| size | shadow | config | media | excess | bytes MB |\n|---|---|---|---|---|---|")
    out.extend(
        f"| {r['size']} | {r['shadow']} | {r['config']} | {r['media_typical']}/"
        f"{r['n_typical']} | {r['excess_typical']} | {r['bytes_typical'] / 1e6:.0f} |"
        for r in res["best_per_size_shadow"]
    )
    out.append("\n## Deltas (thumb - full, faces with full score >= 0.2)\n")
    for k, d in res["deltas"].items():
        out.append(
            f"### {k}: pairs {d['pairs']}, eligibility flips {d['eligibility_flips']}, "
            f"det-thresh flips {d['det_thresh_flips']}, full faces unpaired "
            f"{d['full_faces_unpaired']} (score>=0.25: {d['full_faces_unpaired_score_ge_0.25']}), "
            f"thumb unpaired {d['thumb_faces_unpaired']} "
            f"(shadow {d['thumb_faces_unpaired_shadow']}), "
            f"count diff {d['count_diff']}\n"
        )
        out.append("| bucket | n | mean | p01 | p05 | p95 | p99 | min | max | >0.05 |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        for group in ("by_px", "by_det"):
            for b, x in d[group].items():
                if x["n"] == 0:
                    continue
                out.append(
                    f"| {group[3:]} {b} | {x['n']} | {x['mean']} | {x['p01']} | {x['p05']} | "
                    f"{x['p95']} | {x['p99']} | {x['min']} | {x['max']} | "
                    f"{x['frac_abs_gt_0.05']} |"
                )
        out.append("")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------------------


def run_offline(args: argparse.Namespace) -> dict[str, Any]:
    datasets = prepare_datasets(args)
    states = load_state(datasets, args)
    t = time.perf_counter()
    result = sweep(states, args)
    log(f"sweep done in {time.perf_counter() - t:.0f} s")
    ok = choose(result)
    if not ok:
        raise SystemExit("no configuration has zero lost matches/reviews on every set")
    robust = [r for r in ok if r["margin"]]
    pick = (robust or ok)[0]
    if args.force_config:
        want = json.loads(args.force_config)
        pick = next(
            r
            for r in result["rows"]
            if r["size"] == want.pop("size")
            and all(getattr(r["config"], k) == val for k, val in want.items())
        )
    c: Config = pick["config"]
    best_ss: list[dict[str, Any]] = []
    for size in args.sizes:
        for shadow in SHADOWS:
            cand = [r for r in ok if r["size"] == size and r["config"].shadow == shadow]
            if cand:
                r = cand[0]
                best_ss.append({**_row_json(r), "shadow": shadow})
    nf_false = [r for r in ok if not r["config"].no_face]
    out = {
        "datasets": {st.ds.name: dataset_facts(st) for st in states},
        "n_configs": len(result["rows"]),
        "n_zero_loss": len(ok),
        "n_zero_loss_with_margin": len(robust),
        "chosen_row": _row_json(pick),
        "chosen": config_report(states, c, pick["size"]),
        "chosen_config": {"size": pick["size"], **{k: getattr(c, k) for k in c.__slots__}},
        "top": [_row_json(r) for r in (robust or ok)[:12]],
        "best_per_size_shadow": best_ss,
        "best_no_face_off": _row_json(nf_false[0]) if nf_false else None,
        "no_face_off_by_shadow": {
            str(sh): _row_json(next(r for r in nf_false if r["config"].shadow == sh))
            if any(r["config"].shadow == sh for r in nf_false)
            else None
            for sh in SHADOWS
        },
        "current_defaults": _current_defaults(result, states),
        "deltas": delta_report(states, sorted({pick["size"], 800, 1600, 2048})),
    }
    return out


def _current_defaults(result: dict[str, Any], states: Sequence[DsState]) -> dict[str, Any]:
    from photos_search.sources.base import DriveSettings

    d = DriveSettings()
    c = Config(
        d.escalate_band,
        d.escalate_band_tiny,
        d.escalate_small_face_px,
        d.small_face_score_floor,
        d.escalate_no_face,
        d.escalate_near_min_face,
        d.shadow_det_thresh,
    )
    row = next(
        (r for r in result["rows"] if r["size"] == d.thumb_size and r["config"].key() == c.key()),
        None,
    )
    return {
        "row": _row_json(row) if row else None,
        "report": config_report(states, c, d.thumb_size),
    }


def _row_json(r: dict[str, Any]) -> dict[str, Any]:
    return {
        **{k: v for k, v in r.items() if k != "config"},
        "config": r["config"].label(),
    }


def main(argv: list[str] | None = None) -> int:
    global SCRATCH
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("command", choices=("all", "gen", "sweep", "e2e"))
    ap.add_argument("--datasets", nargs="+", default=["synth", "parity"])
    ap.add_argument("--personal", action="store_true", help="Also use eval/ (aggregates only).")
    ap.add_argument("--count", type=int, default=720)
    ap.add_argument("--seed", type=int, default=20260928)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    ap.add_argument("--extra-sizes", type=int, nargs="+", default=list(EXTRA_SIZES))
    ap.add_argument("--force-config", default="", help="JSON: pick this config instead.")
    ap.add_argument("--e2e-renderings", nargs="+", default=["typical", "pessimistic", "unrotated"])
    ap.add_argument("--scratch", type=Path, default=SCRATCH, help="Work dir (under .scratch/).")
    ap.add_argument(
        "--gate-exclude",
        nargs="*",
        default=[],
        help="Renderings reported but not used to choose the defaults (e.g. unrotated).",
    )
    args = ap.parse_args(argv)
    SCRATCH = args.scratch.resolve()
    GATE_EXCLUDE.update(args.gate_exclude)
    if REPO / ".scratch" not in [SCRATCH, *SCRATCH.parents]:
        raise SystemExit("--scratch must be inside .scratch/ (git-ignored)")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.command == "gen":
        for ds in prepare_datasets(args):
            ensure_thumbs(ds, args)
        return 0
    results_path = SCRATCH / ("results_personal.json" if args.personal else "results.json")
    if args.command in ("all", "sweep"):
        res = run_offline(args)
        results_path.write_text(json.dumps(res, indent=1, default=float))
        (results_path.with_suffix(".md")).write_text(md_tables(res))
        log(f"offline results: {results_path}")
    if args.command in ("all", "e2e"):
        import eval_parity_e2e as E

        res = json.loads(results_path.read_text())
        datasets = prepare_datasets(args)
        e2e = E.run_all(datasets, res["chosen_config"], args)
        res["e2e"] = e2e
        results_path.write_text(json.dumps(res, indent=1, default=float))
        (results_path.with_name(results_path.stem + "_e2e.md")).write_text(E.md(e2e))
    log(f"total {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
