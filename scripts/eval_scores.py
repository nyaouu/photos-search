"""Unlabelled score analysis over ``inputs/`` from the face cache only (Phase 6b step 3).

Reads ``.cache/index.sqlite3`` exactly the way ``photos-search match`` does (same fingerprint
resolution, same ``load_face_matrix`` / ``load_refs`` / ``build_gallery`` / ``match_images``). It
never decodes an image, never creates a model session, and prints aggregate numbers only (no
file names, no per-image rows). Ref photos are identified by their sorted position (``ref #k``).

Usage::

    uv run python scripts/eval_scores.py            # defaults + photos-search.toml
    uv run python scripts/eval_scores.py --json .cache/eval_scores.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from photos_search.cli import resolve_fingerprint
from photos_search.config import load_settings
from photos_search.enroll import build_gallery
from photos_search.imageio import scan_images
from photos_search.index import FaceIndex
from photos_search.matcher import SCORE_DECIMALS, match_images, summarize
from photos_search.types import FaceMatrix, Gallery, ImageResult, MatchStatus, RefFace

BIN = 0.05
MIN_FACE_GRID = (0, 20, 40, 60, 80)
THRESHOLD_GRID = tuple(round(0.35 + 0.05 * k, 2) for k in range(6))  # 0.35 .. 0.60
REVIEW_GRID = tuple(round(0.30 + 0.05 * k, 2) for k in range(4))  # 0.30 .. 0.45
QUANTILES = (0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0)


# ------------------------------------------------------------------------------------ helpers


def histogram(values: np.ndarray) -> list[tuple[str, int]]:
    """Counts per 0.05 bin on [0, 1]; values < 0 go to a '<0' bin, 1.0 into the last bin."""
    edges = np.round(np.arange(0.0, 1.0 + BIN / 2, BIN), 2)
    out: list[tuple[str, int]] = [("<0.00", int(np.count_nonzero(values < 0)))]
    for lo, hi in pairwise(edges.tolist()):
        last = hi >= 1.0
        mask = (values >= lo) & ((values <= hi) if last else (values < hi))
        out.append((f"[{lo:.2f},{hi:.2f}{']' if last else ')'}", int(np.count_nonzero(mask))))
    return out


def print_hist(title: str, values: np.ndarray) -> None:
    print(f"\n## {title} (n={len(values)})")
    print("| bin | count |\n|---|---:|")
    for label, c in histogram(values):
        if c:
            print(f"| {label} | {c} |")


def quantiles(values: np.ndarray) -> dict[str, float]:
    if len(values) == 0:
        return {}
    return {f"p{round(q * 100)}": round(float(np.quantile(values, q)), 3) for q in QUANTILES}


def image_scores(results: Sequence[ImageResult]) -> np.ndarray:
    """Rounded best scores of images that have one (the values the reports show)."""
    return np.array(
        [round(float(r.best_score), SCORE_DECIMALS) for r in results if r.best_score is not None],
        dtype=np.float64,
    )


def run_match(
    fm: FaceMatrix, gallery: Gallery, *, t: float, r: float, mfp: float
) -> list[ImageResult]:
    return match_images(fm, gallery, threshold=t, review_threshold=r, min_face_px=mfp)


def counts(results: Sequence[ImageResult]) -> dict[str, int]:
    s = summarize(results)
    return {k: s[k] for k in ("match", "review", "no_match", "no_face", "error")}


def per_face_best_ref(fm: FaceMatrix, gallery: Gallery) -> tuple[np.ndarray, np.ndarray]:
    """(F,) best score and (F,) index into gallery.refs of the gallery row that gives it."""
    s = fm.embeddings @ np.asarray(gallery.embeddings, dtype=np.float32).T
    arg = s.argmax(axis=1)
    return s.max(axis=1), np.asarray(gallery.ref_index)[arg]


# ------------------------------------------------------------------------------------ main


def analyse(settings_overrides: dict[str, Any]) -> dict[str, Any]:
    settings = load_settings(settings_overrides)
    t0, r0, m0 = settings.threshold, settings.review_threshold, float(settings.min_face_px)
    fingerprint = resolve_fingerprint(settings)
    report: dict[str, Any] = {
        "settings": {"threshold": t0, "review_threshold": r0, "min_face_px": m0},
        "fingerprint": fingerprint,
    }
    with FaceIndex(settings.cache_path, fingerprint, create=False) as index:
        ref_records = scan_images(settings.refs)
        cached = index.load_refs(ref_records)
        if any(c is None for c in cached):
            sys.exit(
                "refs are not all cached under the current fingerprint; run 'photos-search run'"
            )
        refs: list[RefFace] = [c for c in cached if c is not None]
        records = scan_images(settings.inputs)
        fm = index.load_face_matrix(records)

    g_plain = build_gallery(refs, flip_augment=False)
    g_flip = build_gallery(refs, flip_augment=True)
    gallery = g_flip if settings.flip_augment else g_plain
    base = run_match(fm, gallery, t=t0, r=r0, mfp=m0)

    # ---- 0. overview
    print("# photos-search score analysis (cache only, aggregate numbers)")
    print(
        f"\nfingerprint {fingerprint}; threshold {t0}, review {r0}, min_face_px {m0:g}, "
        f"flip_augment {settings.flip_augment}"
    )
    n_indexed = int(np.count_nonzero(fm.indexed))
    print(
        f"inputs {len(records)}, indexed {n_indexed}, faces {fm.embeddings.shape[0]}, "
        f"refs {len(refs)} (usable {g_plain.n_usable}, gallery rows plain "
        f"{g_plain.embeddings.shape[0]} / flip {g_flip.embeddings.shape[0]})"
    )
    print(f"status counts (current settings): {counts(base)}")
    report["overview"] = {
        "inputs": len(records),
        "indexed": n_indexed,
        "faces": int(fm.embeddings.shape[0]),
        "refs": len(refs),
        "usable_refs": g_plain.n_usable,
        "counts": counts(base),
    }

    # ---- 1. histograms
    img = image_scores(base)
    fs_all, _ = per_face_best_ref(fm, gallery)
    eligible = fm.min_side >= np.float32(m0)
    fs_elig = np.round(fs_all[eligible].astype(np.float64), SCORE_DECIMALS)
    print_hist("Image-level best score", img)
    print_hist(f"Face-level score, eligible faces (min_side >= {m0:g})", fs_elig)
    report["hist_image"] = histogram(img)
    report["hist_face"] = histogram(fs_elig)

    # ---- 2. gap analysis
    top = np.sort(img)[::-1]
    top30 = [round(float(x), 4) for x in top[:30]]
    print("\n## Gap analysis")
    print(f"top-30 image scores: {', '.join(f'{x:.4f}' for x in top30)}")
    region = np.sort(img[(img >= 0.25) & (img <= 0.60)])
    gap: dict[str, float] | None = None
    if len(region) >= 2:
        d = np.diff(region)
        k = int(d.argmax())
        gap = {"lower": float(region[k]), "upper": float(region[k + 1]), "gap": float(d[k])}
        print(
            f"largest gap in [0.25, 0.60]: {gap['gap']:.4f} between "
            f"{gap['lower']:.4f} and {gap['upper']:.4f} ({len(region)} scores in region)"
        )
    grey = int(np.count_nonzero((img >= 0.30) & (img <= 0.50)))
    print(f"images with score in [0.30, 0.50]: {grey}")
    for lo, hi in ((0.30, 0.35), (0.35, 0.40), (0.40, 0.45), (0.45, 0.50)):
        print(f"  [{lo:.2f}, {hi:.2f}): {int(np.count_nonzero((img >= lo) & (img < hi)))}")
    report["gap"] = {"top30": top30, "largest_gap_025_060": gap, "n_030_050": grey}

    # ---- 3. threshold sensitivity
    print("\n## Threshold sensitivity (review fixed at default unless shown)")
    print("| threshold | review | match | review | no_match |\n|---:|---:|---:|---:|---:|")
    sens: list[dict[str, Any]] = []
    combos = [(t, min(r0, t)) for t in THRESHOLD_GRID]
    combos += [(t0, r) for r in REVIEW_GRID if r <= t0 and (t0, r) not in combos]
    for t, r in combos:
        c = counts(run_match(fm, gallery, t=t, r=r, mfp=m0))
        sens.append({"threshold": t, "review": r, **c})
        print(f"| {t:.2f} | {r:.2f} | {c['match']} | {c['review']} | {c['no_match']} |")
    report["threshold_sensitivity"] = sens

    # ---- 4. min_face_px sensitivity + face-size / det_score distributions
    print("\n## min_face_px sensitivity (thresholds at default)")
    print("| min_face_px | eligible faces | match | review | no_match | no_face |")
    print("|---:|---:|---:|---:|---:|---:|")
    mfp_rows: list[dict[str, Any]] = []
    for mfp in MIN_FACE_GRID:
        c = counts(run_match(fm, gallery, t=t0, r=r0, mfp=float(mfp)))
        n_el = int(np.count_nonzero(fm.min_side >= np.float32(mfp)))
        mfp_rows.append({"min_face_px": mfp, "eligible_faces": n_el, **c})
        print(
            f"| {mfp} | {n_el} | {c['match']} | {c['review']} | {c['no_match']} | {c['no_face']} |"
        )
    report["min_face_px"] = mfp_rows

    face_q = quantiles(fm.min_side.astype(np.float64))
    det_q = quantiles(fm.det_scores.astype(np.float64))
    print(f"\nface min_side quantiles (px, all faces): {face_q}")
    print(f"det_score quantiles (all faces): {det_q}")
    # Where do high-scoring faces sit in size / det_score?
    hi = fs_all >= t0
    rv = (fs_all >= r0) & (fs_all < t0)
    for name, mask in (("faces >= threshold", hi), ("faces in review band", rv)):
        if np.any(mask):
            print(
                f"{name}: n={int(mask.sum())}, min_side "
                f"{quantiles(fm.min_side[mask].astype(np.float64))}, det_score "
                f"{quantiles(fm.det_scores[mask].astype(np.float64))}"
            )
    small = (fm.min_side < np.float32(m0)) & (fs_all >= r0)
    small_scores = sorted((round(float(x), 4) for x in fs_all[small]), reverse=True)
    small_sides = sorted((round(float(x), 1) for x in fm.min_side[small]), reverse=True)
    print(
        f"faces below min_face_px scoring >= review: {len(small_scores)}; scores {small_scores}; "
        f"min_side {small_sides}"
    )
    size_bins = (0, 20, 40, 60, 80, 120, 200, 10_000)
    print("\n| min_side bin (px) | faces | faces >= threshold | faces in review band |")
    print("|---|---:|---:|---:|")
    size_rows = []
    for lo, hi_ in pairwise(size_bins):
        m = (fm.min_side >= lo) & (fm.min_side < hi_)
        row = (int(m.sum()), int((m & hi).sum()), int((m & rv).sum()))
        size_rows.append({"lo": lo, "hi": hi_, "faces": row[0], "match": row[1], "review": row[2]})
        label = f"[{lo}, {hi_})" if hi_ < 10_000 else f">= {lo}"
        print(f"| {label} | {row[0]} | {row[1]} | {row[2]} |")
    report["face_size"] = {"min_side_q": face_q, "det_score_q": det_q, "bins": size_rows}

    # ---- 5. flip augmentation
    print("\n## Flip augmentation (gallery with flipped ref rows vs without)")
    res_p = run_match(fm, g_plain, t=t0, r=r0, mfp=m0)
    res_f = run_match(fm, g_flip, t=t0, r=r0, mfp=m0)
    cp, cf = counts(res_p), counts(res_f)
    print(f"without flip: {cp}\nwith flip:    {cf}")
    pairs = [
        (float(a.best_score), float(b.best_score))
        for a, b in zip(res_p, res_f, strict=True)
        if a.best_score is not None and b.best_score is not None
    ]
    arr = np.array(pairs, dtype=np.float64).reshape(-1, 2)
    delta = arr[:, 1] - arr[:, 0]
    order = np.argsort(-arr[:, 0])[:15]
    moved = sum(1 for a, b in zip(res_p, res_f, strict=True) if a.status != b.status)
    print(f"images whose status changes: {moved}")
    print(
        f"score delta (flip - plain) over {len(delta)} images: mean {delta.mean():.4f}, "
        f"median {np.median(delta):.4f}, max {delta.max():.4f}, "
        f"n changed {int(np.count_nonzero(delta > 1e-6))}"
    )
    print("top-15 images by plain score: plain -> flip (delta)")
    for i in order:
        print(f"  {arr[i, 0]:.4f} -> {arr[i, 1]:.4f} ({delta[i]:+.4f})")
    # Negatives-side proxy: does flip lift the low tail as much as the top?
    low = arr[:, 0] < r0
    if np.any(low):
        print(
            f"mean delta for images below review ({int(low.sum())}): {delta[low].mean():.4f}; "
            f"for images >= threshold ({int((arr[:, 0] >= t0).sum())}): "
            f"{delta[arr[:, 0] >= t0].mean() if np.any(arr[:, 0] >= t0) else float('nan'):.4f}"
        )
    report["flip"] = {
        "plain": cp,
        "flip": cf,
        "status_changes": moved,
        "delta_mean": float(delta.mean()),
        "delta_max": float(delta.max()),
        "top15": [[round(float(arr[i, 0]), 4), round(float(arr[i, 1]), 4)] for i in order],
    }

    # ---- 6. ref contribution
    print("\n## Ref contribution (ref #k = position in sorted refs; plain gallery)")
    fs_p, ref_p = per_face_best_ref(fm, g_plain)
    fs_p = fs_p.copy()
    fs_p[fm.min_side < np.float32(m0)] = -np.inf
    n_img = len(fm.records)
    best_ref_img = np.full(n_img, -1, dtype=np.int64)
    best_img = np.full(n_img, -np.inf)
    for f_i, (s, rix) in enumerate(zip(fs_p, ref_p, strict=True)):
        im = int(fm.face_image[f_i])
        if s > best_img[im]:
            best_img[im], best_ref_img[im] = float(s), int(rix)
    matched = np.array([r.status == MatchStatus.MATCH for r in res_p])
    review = np.array([r.status == MatchStatus.REVIEW for r in res_p])
    # Leave-one-out: how many matches survive if ref k is removed.
    sims = (
        fm.embeddings
        @ np.stack(
            [
                np.asarray(r.embedding, np.float32)
                if r.embedding is not None
                else np.zeros(fm.embeddings.shape[1], np.float32)
                for r in g_plain.refs
            ]
        ).T
        if fm.embeddings.shape[0]
        else np.zeros((0, len(g_plain.refs)))
    )
    print(
        "| ref | usable | det_score | face_px | mean_sim | top ref for match | "
        "top ref for review | matches if removed | own-only matches |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    ref_rows = []
    for k, ref in enumerate(g_plain.refs):
        ms = g_plain.mean_sim[k]
        n_top_m = int(np.count_nonzero(matched & (best_ref_img == k)))
        n_top_r = int(np.count_nonzero(review & (best_ref_img == k)))
        loo_matches: int | str = "-"
        if ref.usable and g_plain.n_usable > 1:
            loo = build_gallery(
                [r for j, r in enumerate(g_plain.refs) if j != k], flip_augment=False
            )
            loo_matches = counts(run_match(fm, loo, t=t0, r=r0, mfp=m0))["match"]
        own = "-"
        if ref.usable and sims.shape[0]:
            others = [j for j, r in enumerate(g_plain.refs) if r.usable and j != k]
            s_own = sims[:, k].copy()
            s_oth = sims[:, others].max(axis=1) if others else np.full(len(s_own), -np.inf)
            el = fm.min_side >= np.float32(m0)
            own = str(int(np.count_nonzero(el & (s_own >= t0) & (s_oth < t0))))
        print(
            f"| #{k} | {ref.usable} | {ref.det_score:.3f} | {ref.face_px:.0f} | "
            f"{'-' if ms is None else f'{ms:.3f}'} | {n_top_m} | {n_top_r} | {loo_matches} "
            f"| {own} |"
        )
        ref_rows.append(
            {
                "ref": k,
                "usable": ref.usable,
                "det_score": round(ref.det_score, 3),
                "face_px": round(ref.face_px),
                "mean_sim": ms,
                "top_for_match": n_top_m,
                "top_for_review": n_top_r,
                "matches_if_removed": loo_matches,
                "own_only_face_matches": own,
            }
        )
    pw = np.asarray(g_plain.pairwise, dtype=np.float64)
    u = pw.shape[0]
    if u >= 2:
        off = pw[~np.eye(u, dtype=bool)]
        print(
            f"\npairwise ref similarity (usable, off-diagonal): min {off.min():.3f}, "
            f"median {np.median(off):.3f}, max {off.max():.3f}"
        )
        print("pairwise matrix (usable refs, sorted order):")
        for row in pw:
            print("  " + " ".join(f"{v:.2f}" for v in row))
    report["refs"] = ref_rows
    report["pairwise"] = [[round(float(v), 3) for v in row] for row in pw]
    return report


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    p.add_argument("--json", type=Path, default=None, help="also write the numbers as JSON")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--review-threshold", type=float, default=None)
    p.add_argument("--min-face-px", type=int, default=None)
    p.add_argument("--max-side", type=int, default=None, help="selects the cache fingerprint")
    p.add_argument("--cache-dir", type=Path, default=None)
    args = p.parse_args(argv)
    report = analyse(
        {
            "threshold": args.threshold,
            "review_threshold": args.review_threshold,
            "min_face_px": args.min_face_px,
            "max_side": args.max_side,
            "cache_dir": args.cache_dir,
        }
    )
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
