"""Reproducible pipeline benchmark for photos-search (DESIGN §2.5, BUILD_PROMPT Phase 6a).

For a dataset directory it measures, with a fresh temporary cache under ``.cache/bench-<pid>/``
(removed afterwards):

- engine creation + warm-up (reported separately, never counted in images/sec)
- cold indexing: images/sec, per-stage busy seconds and % of wall, detector busy % of wall,
  CPU utilization ((user+sys)/wall), peak RSS
- cached re-run (index only: every record fresh)
- ``match`` from the cache: load_face_matrix + match_images, then write_reports (and optionally
  export_results into a temp outputs dir)
- a synthetic "10k-image cached match": 10,000 fake image rows x ~2 faces of random unit
  embeddings, timed through load_face_matrix + match_images + write_reports (target < 2 s)

``--runs N`` repeats the cold/cached/match measurements with a new cache each time and reports
the median. Output: one JSON line and one markdown table row on stdout.

Privacy: the dataset may be the user's real ``inputs/``. This script never prints file names,
silences library logging (which would include relative paths), never exports unless ``--export``
is given, and only emits aggregate numbers.

Usage::

    uv run python benchmarks/run_bench.py benchmarks/data/synth --runs 3 --label synth
    uv run python benchmarks/run_bench.py inputs --runs 3 --label inputs
    uv run python benchmarks/run_bench.py benchmarks/data/synth --runs 1 \\
        --profile benchmarks/profiles/baseline_synth.txt
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import logging
import os
import platform
import pstats
import resource
import shutil
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from insightface.data import get_image

from photos_search.config import default_workers
from photos_search.engine import FaceEngine, select_providers
from photos_search.enroll import build_gallery, enroll_ref
from photos_search.export import export_results, write_reports
from photos_search.imageio import decode_image, scan_images
from photos_search.index import FaceIndex
from photos_search.matcher import match_images
from photos_search.pipeline import STAGES, index_records
from photos_search.types import Face, Gallery, ImageFaces, ImageRecord, RefFace

PROJECT = Path(__file__).resolve().parent.parent
THRESHOLD = 0.45
REVIEW_THRESHOLD = 0.35
MIN_FACE_PX = 40
SETTINGS_SUMMARY = {
    "threshold": THRESHOLD,
    "review_threshold": REVIEW_THRESHOLD,
    "min_face_px": MIN_FACE_PX,
    "flip_augment": False,
}


def _quiet_logging() -> None:
    """Library warnings include relative paths; never let them reach the terminal."""
    lg = logging.getLogger("photos_search")
    lg.handlers[:] = [logging.NullHandler()]
    lg.propagate = False
    lg.setLevel(logging.CRITICAL)


def _cpu_s() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 1024


def _synthetic_ref_gallery(engine: FaceEngine, work: Path, max_side: int) -> Gallery:
    """Enroll one public sample face (the largest face of insightface's t1.jpg, upscaled)."""
    img = np.ascontiguousarray(get_image("t1", to_rgb=False), dtype=np.uint8)
    ref_path = work / "refs" / "ref.png"
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ref_path), cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2)))
    st = ref_path.stat()
    rec = ImageRecord(ref_path, "ref.png", st.st_size, st.st_mtime_ns)
    ref = enroll_ref(engine, decode_image(rec, max_side))
    if not ref.usable:
        raise SystemExit(f"synthetic ref not usable: {ref.error or ref.warnings}")
    return build_gallery([ref], flip_augment=False)


def _timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def _match_once(
    index: FaceIndex, gallery: Gallery, records: list[ImageRecord], outputs: Path, export: bool
) -> dict[str, float]:
    t0 = time.perf_counter()
    fm = index.load_face_matrix(records)
    t1 = time.perf_counter()
    results = match_images(
        fm,
        gallery,
        threshold=THRESHOLD,
        review_threshold=REVIEW_THRESHOLD,
        min_face_px=MIN_FACE_PX,
    )
    t2 = time.perf_counter()
    write_reports(
        results,
        outputs,
        model_fingerprint=index.model_fingerprint,
        settings_summary=SETTINGS_SUMMARY,
    )
    t3 = time.perf_counter()
    out = {
        "load_s": t1 - t0,
        "matmul_s": t2 - t1,
        "reports_s": t3 - t2,
        "match_total_s": t3 - t0,
    }
    if export:
        export_results(results, outputs, mode="copy")
        out["export_s"] = time.perf_counter() - t3
    return out


def one_run(
    records: list[ImageRecord],
    engine: FaceEngine,
    gallery: Gallery,
    work: Path,
    args: argparse.Namespace,
    k: int,
) -> dict[str, Any]:
    run_dir = work / f"run-{k}"
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    with FaceIndex(run_dir / "index.sqlite3", engine.model_fingerprint) as index:

        def cold() -> Any:
            return index_records(
                records,
                engine,
                index,
                max_side=args.max_side,
                workers=args.workers,
                batch_size=args.batch_size,
            )

        cpu0 = _cpu_s()
        if args.profile is not None and k == 0:
            prof = cProfile.Profile()
            stats, _ = _timed(lambda: prof.runcall(cold))
            _write_profile(prof, Path(args.profile), args)
        else:
            stats, _ = _timed(cold)
        cpu = _cpu_s() - cpu0
        if stats.interrupted:
            raise KeyboardInterrupt
        wall = stats.elapsed_s

        cached, cached_s = _timed(
            lambda: index_records(
                records,
                engine,
                index,
                max_side=args.max_side,
                workers=args.workers,
                batch_size=args.batch_size,
            )
        )
        assert cached.n_processed == 0, "cached re-run re-indexed images"
        m = _match_once(index, gallery, records, run_dir / "outputs", args.export)

    stage = {s: stats.stage_s.get(s, 0.0) for s in STAGES}
    busy = sum(stage.values())
    return {
        "n_images": stats.n_total,
        "n_processed": stats.n_processed,
        "n_errors": stats.n_errors,
        "n_faces": stats.n_faces,
        "cold_wall_s": wall,
        "images_per_s": stats.n_processed / wall if wall > 0 else 0.0,
        "stage_s": stage,
        "stage_pct": {s: 100 * v / wall for s, v in stage.items()},
        "other_s": wall - busy,
        "detector_busy_pct": 100 * stage["detect"] / wall,
        "infer_busy_pct": 100 * (stage["detect"] + stage["align"] + stage["embed"]) / wall,
        "cpu_util": cpu / wall,
        "cached_rerun_s": cached_s,
        **m,
    }


def _write_profile(prof: cProfile.Profile, path: Path, args: argparse.Namespace) -> None:
    buf = io.StringIO()
    buf.write(f"# cProfile of one cold index_records run on {args.label}\n")
    buf.write(f"# provider={args.provider} workers={args.workers} batch={args.batch_size} ")
    buf.write(f"max_side={args.max_side} det_size={args.det_size}\n\n")
    ps = pstats.Stats(prof, stream=buf).strip_dirs()
    buf.write("## top 25 by cumulative time\n")
    ps.sort_stats("cumulative").print_stats(25)
    buf.write("\n## top 25 by internal (tottime) time\n")
    ps.sort_stats("tottime").print_stats(25)
    text = buf.getvalue()
    # Defensive: strip absolute dataset paths should any appear in the profile text.
    text = text.replace(str(Path(args.dataset).resolve()), "<dataset>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"profile written to {path}", file=sys.stderr)


def synthetic_10k(
    work: Path, n_images: int = 10_000, seed: int = 7, runs: int = 3
) -> dict[str, float]:
    """10k fake cached images x ~2 faces; time load_face_matrix + match_images + reports."""
    rng = np.random.default_rng(seed)
    d = work / "synthetic-10k"
    d.mkdir(parents=True, exist_ok=True)
    root = d / "inputs"
    records = [
        ImageRecord(root / f"a{i // 500:02d}/img_{i:05d}.jpg", f"a{i // 500:02d}/img_{i:05d}.jpg",
                    100_000 + i, 1_700_000_000_000_000_000 + i)
        for i in range(n_images)
    ]  # fmt: skip
    items: list[ImageFaces] = []
    for rec in records:
        n = int(rng.choice([0, 1, 2, 2, 3, 4]))
        emb = rng.standard_normal((n, 512)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        faces = []
        for j in range(n):
            x, y, s = rng.uniform(0, 3000), rng.uniform(0, 2000), rng.uniform(20, 400)
            kps = (np.array([[0.3, 0.4], [0.7, 0.4], [0.5, 0.6], [0.35, 0.8], [0.65, 0.8]])
                   * s + [x, y]).astype(np.float32)  # fmt: skip
            faces.append(Face((x, y, x + s, y + s), kps, float(rng.uniform(0.5, 1.0)), emb[j]))
        items.append(ImageFaces(rec, tuple(faces), 4032, 3024))
    ref_emb = rng.standard_normal((5, 512)).astype(np.float32)
    ref_emb /= np.linalg.norm(ref_emb, axis=1, keepdims=True)
    refs = [
        RefFace(ImageRecord(d / f"r{i}.jpg", f"r{i}.jpg", 1, 1), 1, (0, 0, 200, 200), 0.9, 200.0,
                ref_emb[i], ref_emb[i], True)
        for i in range(5)
    ]  # fmt: skip
    gallery = build_gallery(refs, flip_augment=False)
    with FaceIndex(d / "index.sqlite3", "bench-synthetic-fp") as index:
        _, fill_s = _timed(
            lambda: [index.put_many(items[i : i + 64]) for i in range(0, n_images, 64)]
        )
        samples = [
            _match_once(index, gallery, records, d / f"outputs-{k}", export=False)
            for k in range(runs)
        ]
    n_faces = sum(len(it.faces) for it in items)
    out = {k: statistics.median(s[k] for s in samples) for k in samples[0]}
    out.update(n_images=float(n_images), n_faces=float(n_faces), fill_s=fill_s)
    return out


def _median_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    med: dict[str, Any] = {}
    for key, val in runs[0].items():
        if isinstance(val, dict):
            med[key] = {s: statistics.median(r[key][s] for r in runs) for s in val}
        else:
            med[key] = statistics.median(r[key] for r in runs)
    return med


def markdown_row(label: str, m: dict[str, Any]) -> str:
    s, p = m["stage_s"], m["stage_pct"]
    stages = " | ".join(f"{s[k]:.2f} ({p[k]:.0f}%)" for k in STAGES)
    return (
        f"| {label} | {int(m['n_processed'])} | {m['cold_wall_s']:.2f} | "
        f"{m['images_per_s']:.2f} | {stages} | {m['detector_busy_pct']:.0f}% | "
        f"{m['infer_busy_pct']:.0f}% | {m['cpu_util']:.2f} | {m['peak_rss_mb']:.0f} | "
        f"{m['cached_rerun_s'] * 1000:.1f} | {m['match_total_s'] * 1000:.1f} |"
    )


MD_HEADER = (
    "| dataset | images | cold wall s | img/s | "
    + " | ".join(f"{k} s (%)" for k in STAGES)
    + " | det busy | infer busy | CPU util | peak RSS MB | cached re-run ms | match ms |\n"
    + "|---" * (10 + len(STAGES))
    + "|"
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="photos-search pipeline benchmark")
    ap.add_argument("dataset", type=Path, help="directory of images (read-only)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--label", default=None)
    ap.add_argument("--provider", default="auto")
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-side", type=int, default=1920)
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--det-thresh", type=float, default=0.5)
    ap.add_argument("--export", action="store_true", help="also time copy export (temp dir)")
    ap.add_argument("--profile", default=None, help="cProfile the first cold run to this file")
    ap.add_argument("--skip-10k", action="store_true", help="skip the synthetic 10k match")
    ap.add_argument("--jsonl", type=Path, default=None, help="append the JSON line here")
    args = ap.parse_args(argv)
    args.label = args.label or args.dataset.name

    _quiet_logging()
    dataset = args.dataset.resolve()
    records = scan_images(dataset)
    if not records:
        raise SystemExit("no images found")
    work = PROJECT / ".cache" / f"bench-{os.getpid()}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        t = time.perf_counter()
        engine = FaceEngine(
            providers=select_providers(args.provider),
            det_size=args.det_size,
            det_thresh=args.det_thresh,
            max_side=args.max_side,
            batch_size=args.batch_size,
        )
        t_create = time.perf_counter() - t
        _, t_warm = _timed(engine.warmup)
        gallery = _synthetic_ref_gallery(engine, work, args.max_side)

        runs = []
        for k in range(args.runs):
            r = one_run(records, engine, gallery, work, args, k)
            runs.append(r)
            print(
                f"run {k + 1}/{args.runs}: {r['images_per_s']:.2f} img/s, "
                f"wall {r['cold_wall_s']:.2f} s, det busy {r['detector_busy_pct']:.0f}%",
                file=sys.stderr,
            )
            shutil.rmtree(work / f"run-{k}", ignore_errors=True)
        med = _median_runs(runs)
        med["peak_rss_mb"] = _peak_rss_mb()
        syn = None if args.skip_10k else synthetic_10k(work)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    doc = {
        "label": args.label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "machine": f"{platform.machine()} {platform.mac_ver()[0]} cpus={os.cpu_count()}",
        "settings": {
            "provider": args.provider,
            "provider_tag": engine.provider_tag,
            "workers": args.workers,
            "batch_size": args.batch_size,
            "max_side": args.max_side,
            "det_size": args.det_size,
        },
        "runs": args.runs,
        "engine_create_s": t_create,
        "engine_warmup_s": t_warm,
        "median": med,
        "per_run_images_per_s": [r["images_per_s"] for r in runs],
        "synthetic_10k": syn,
    }
    line = json.dumps(doc, default=float)
    print(line)
    if args.jsonl is not None:
        with args.jsonl.open("a") as fh:
            fh.write(line + "\n")
    print()
    print(MD_HEADER)
    print(markdown_row(args.label, med))
    if syn is not None:
        print(
            f"\nsynthetic 10k cached match: {int(syn['n_images'])} images, "
            f"{int(syn['n_faces'])} faces: load {syn['load_s'] * 1000:.0f} ms + matmul "
            f"{syn['matmul_s'] * 1000:.0f} ms + reports {syn['reports_s'] * 1000:.0f} ms = "
            f"{syn['match_total_s'] * 1000:.0f} ms (target < 2000 ms)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
