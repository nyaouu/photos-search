"""Offline thumbnail fast-path analysis (docs/drive/DESIGN.md §16.1, ADR-034).

Stand-in for Drive's ``thumbnailLink=s1600``: each synthetic image is made upright (EXIF
applied) and saved as a JPEG (quality 85) with a long side of at most 1600 px, in
``benchmarks/data/synth_thumb1600/`` (same relative paths). Both sets are indexed with the real
engine (library calls, default settings) and matched against the same gallery (the public
insightface ``t1`` sample, the ref the Drive benchmark uses). Thumbnail boxes are scaled back to
original pixels before matching (as ``decode_bytes(..., orig_size=)`` would), so ``min_face_px``
means the same thing on both sides. Full size is the ground truth.

Uses only ``benchmarks/data/synth`` (never refs/, inputs/, eval/). Prints one JSON document.

    uv run python benchmarks/thumb_offline.py [--runs 3]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import statistics
import time
from typing import Any

import numpy as np
from drive_bench import SYNTH, THUMBS, WORK, _compare_decisions, make_thumbs, prepare_work

from photos_search.config import load_settings
from photos_search.engine import FaceEngine
from photos_search.enroll import build_gallery, enroll_ref
from photos_search.imageio import decode_image, scan_images
from photos_search.index import FaceIndex
from photos_search.matcher import match_images
from photos_search.pipeline import index_records
from photos_search.types import ImageRecord


def _gallery(engine: FaceEngine, max_side: int) -> Any:
    work = prepare_work("thumb-offline", {})
    ref = work / "refs" / "ref.png"
    st = ref.stat()
    face = enroll_ref(engine, decode_image(ImageRecord(ref, "ref.png", st.st_size,
                                                       st.st_mtime_ns), max_side))  # fmt: skip
    return build_gallery([face], flip_augment=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cooldown", type=float, default=20.0)
    args = ap.parse_args()
    scales_path = THUMBS / "_scales.json"
    scales = (
        json.loads(scales_path.read_text()) if scales_path.is_file() else make_thumbs(SYNTH, THUMBS)
    )
    s = load_settings({})
    engine = FaceEngine.from_settings(s)
    engine.warmup()
    gallery = _gallery(engine, s.max_side)
    kw = {"threshold": s.threshold, "review_threshold": s.review_threshold,
          "min_face_px": s.min_face_px}  # fmt: skip
    out: dict[str, Any] = {"settings": {**kw, "max_side": s.max_side, "workers": s.workers}}
    results: dict[str, dict[str, Any]] = {}
    for label, root in (("full", SYNTH), ("s1600", THUMBS)):
        recs = scan_images(root)
        walls, decodes = [], []
        for k in range(args.runs):
            time.sleep(args.cooldown)
            db = WORK / "thumb-offline" / f"{label}-{k}.sqlite3"
            db.unlink(missing_ok=True)
            with FaceIndex(db, engine.model_fingerprint) as index:
                t = time.perf_counter()
                st = index_records(recs, engine, index, max_side=s.max_side,
                                   workers=s.workers, batch_size=s.batch_size)  # fmt: skip
                walls.append(time.perf_counter() - t)
                decodes.append(st.stage_s["decode"])
                if k == 0:
                    fm = index.load_face_matrix(recs)
            db.unlink(missing_ok=True)
        if label == "s1600":
            f = np.array(
                [max(scales[r.rel_path]["orig"]) / max(scales[r.rel_path]["thumb"]) for r in recs],
                dtype=np.float32,
            )
            per = f[fm.face_image]
            raw = {r.rel_path: r for r in match_images(fm, gallery, **kw)}
            fm = dataclasses.replace(
                fm, bboxes=fm.bboxes * per[:, None], min_side=fm.min_side * per
            )
            results["s1600_raw_boxes"] = raw
        results[label] = {r.rel_path: r for r in match_images(fm, gallery, **kw)}
        out[label] = {
            "n": len(recs),
            "bytes": sum(r.size for r in recs),
            "index_wall_s": statistics.median(walls),
            "decode_busy_s": statistics.median(decodes),
            "per_run_wall_s": walls,
        }
    out["decisions_orig_boxes"] = _compare_decisions(results["full"], results["s1600"])
    out["decisions_raw_boxes"] = _compare_decisions(results["full"], results["s1600_raw_boxes"])
    status = {}
    for r in results["full"].values():
        status[str(r.status)] = status.get(str(r.status), 0) + 1
    out["full_status_counts"] = status
    shutil.rmtree(WORK / "thumb-offline", ignore_errors=True)
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
