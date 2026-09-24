# Evaluation (Phase 6b)

Status: **no labelled eval set yet.** `eval/positive/` and `eval/negative/` are empty, so there are
no precision or recall numbers yet. This report follows BUILD_PROMPT Phase 6b step 3. It is an
unlabelled score analysis over `inputs/` that keeps the default thresholds and lists the
labelled set as an open item for the owner.

## 1. Method

- Script: `scripts/eval_scores.py`. Run it with
  `uv run python scripts/eval_scores.py [--json .cache/eval_scores.json]`.
- The script reads only the cache: `.cache/index.sqlite3`, fingerprint `5691c7e4880fa1d3`. It
  resolves the fingerprint the same way `photos-search match` does (`resolve_fingerprint` →
  `fingerprint_from_settings(download=False)`). It never decodes an image and never creates a
  model session.
- It uses the production code paths: `FaceIndex.load_face_matrix`, `FaceIndex.load_refs`,
  `enroll.build_gallery`, and `matcher.match_images` / `summarize`. Scores are rounded to 4
  decimals before thresholds are applied, exactly as in the reports (ADR-018).
- It prints aggregate numbers only. Refs are identified by their sorted position (`ref #0`–`#6`).
  No file names or per-image rows appear anywhere.
- Data: 328 inputs, all indexed, 0 errors, 17 with no face. 1,617 detected faces
  (median 3 per image, max 23). 7 refs, all usable.
- Settings under test: `threshold 0.45`, `review_threshold 0.35`, `min_face_px 40`,
  `flip_augment off`, `max_side 1920`.

Current result: **14 match, 0 review, 297 no_match, 17 no_face, 0 error.**

## 2. Score distributions

### 2.1 Image-level best score (n = 311 images with ≥ 1 eligible face)

| bin | count |
|---|---:|
| [0.00, 0.05) | 3 |
| [0.05, 0.10) | 43 |
| [0.10, 0.15) | 166 |
| [0.15, 0.20) | 54 |
| [0.20, 0.25) | 22 |
| [0.25, 0.30) | 7 |
| [0.30, 0.35) | 2 |
| [0.35, 0.60) | **0** |
| [0.60, 0.65) | 1 |
| [0.65, 0.70) | 2 |
| [0.70, 0.75) | 8 |
| [0.75, 0.80) | 3 |

### 2.2 Face-level score (eligible faces, min_side ≥ 40 px, n = 1,531)

| bin | count |
|---|---:|
| < 0.00 | 18 |
| [0.00, 0.05) | 255 |
| [0.05, 0.10) | 628 |
| [0.10, 0.15) | 494 |
| [0.15, 0.20) | 88 |
| [0.20, 0.25) | 25 |
| [0.25, 0.30) | 7 |
| [0.30, 0.35) | 2 |
| [0.35, 0.60) | **0** |
| [0.60, 0.80) | 14 |

The distribution has two separate modes. There is a large impostor mode centered around
0.10–0.15, and a small cluster at 0.60–0.78. No image or face scores anywhere in 0.35–0.60.
Every matched image has exactly **one** face at or above 0.45. That fits a single identity per
photo and suggests no double-counting, such as a mirror reflection or a look-alike in the same shot.

## 3. Gap analysis

- Top 30 image scores: 0.7793, 0.7755, 0.7541, 0.7435, 0.7430, 0.7400, 0.7394, 0.7355, 0.7219,
  0.7209, 0.7021, 0.6776, 0.6514, **0.6033** | **0.3484**, 0.3295, 0.2890, 0.2846, 0.2783, 0.2759,
  0.2629, 0.2626, 0.2555, 0.2473, 0.2469, 0.2420, 0.2380, 0.2352, 0.2332, 0.2323.
- The gap between the lowest match (0.6033) and the highest non-match (0.3484) is **0.255**. It
  contains both thresholds.
- Within [0.25, 0.60] (9 scores, all below 0.35), the largest consecutive gap is 0.0405, between
  0.2890 and 0.3295. That is only the impostor tail thinning out. The real gap is the empty band
  0.35–0.60 described above.
- Images in [0.30, 0.50]: **2** (0.3295 and 0.3484, both in [0.30, 0.35)).

## 4. Threshold sensitivity

| match threshold | review threshold | match | review | no_match |
|---:|---:|---:|---:|---:|
| 0.35 | 0.35 | 14 | 0 | 297 |
| 0.40 | 0.35 | 14 | 0 | 297 |
| **0.45** | **0.35** | **14** | **0** | **297** |
| 0.50 | 0.35 | 14 | 0 | 297 |
| 0.55 | 0.35 | 14 | 0 | 297 |
| 0.60 | 0.35 | 14 | 0 | 297 |
| 0.45 | 0.30 | 14 | 2 | 295 |
| 0.45 | 0.40 | 14 | 0 | 297 |
| 0.45 | 0.45 | 14 | 0 | 297 |

The match decision does not change for any match threshold from 0.35 to 0.60. The review band
only picks up images when its lower bound drops to 0.30. The two images it adds are the top of
the impostor tail.

## 5. Face size and det_score (min_face_px)

| min_face_px | eligible faces | match | review | no_match | no_face |
|---:|---:|---:|---:|---:|---:|
| 0 | 1,617 | 15 | 0 | 296 | 17 |
| 20 | 1,617 | 15 | 0 | 296 | 17 |
| **40** | 1,531 | **14** | 0 | 297 | 17 |
| 60 | 1,128 | 6 | 0 | 305 | 17 |
| 80 | 909 | 6 | 0 | 305 | 17 |

- Face min_side (px, all faces): p0 26.3, p5 39.6, p10 45.6, p25 56.6, p50 101, p75 175, p90 219,
  p100 303. The detector finds nothing smaller than about 26 px at `max_side 1920` and
  `det_size 640`.
- det_score (all faces): p0 0.50, p5 0.68, p10 0.74, p25 0.84, p50 0.87, p90 0.90, p100 0.93.
- Faces scoring ≥ 0.45 (n = 15): min_side p0 38.4, p25 44.7, p50 51.4, p75 152, max 160. det_score
  p0 0.75, median 0.87. About half the matches are **small faces (40–60 px)**.

| min_side bin (px) | faces | faces ≥ 0.45 | faces in review band |
|---|---:|---:|---:|
| [20, 40) | 86 | 1 | 0 |
| [40, 60) | 403 | 8 | 0 |
| [60, 80) | 219 | 0 | 0 |
| [80, 120) | 240 | 1 | 0 |
| [120, 200) | 415 | 5 | 0 |
| ≥ 200 | 254 | 0 | 0 |

- One face under the 40 px cutoff (min_side 38.4 px) scores **0.5415**. The next-best
  sub-40 px face scores 0.198. The 0.54 face is very likely a true positive that the default
  `min_face_px` filters out. The other 85 faces under 40 px all score ≤ 0.20. On this data, small
  faces did not create any false-positive pressure.
- Raising `min_face_px` to 60 would drop 8 of the 14 matches. The cutoff must not go up.

## 6. Flip augmentation (refs + flipped ref rows)

| gallery | match | review | no_match |
|---|---:|---:|---:|
| plain (7 rows, default) | 14 | 0 | 297 |
| + flip (14 rows) | 14 | **1** | 296 |

- 1 image changes status: the top impostor-tail image moves from 0.3484 to 0.3551, which puts it
  in review.
- Score delta (flip − plain) over 311 images: mean +0.0060, median 0, max +0.0503. 155 images
  change.
- Top 15 by plain score, plain → flip: 10 of the 14 matches are unchanged, and the rest gain at
  most +0.0055 (0.7021 → 0.7067, 0.6033 → 0.6088). The tail image gains +0.0067 (0.3484 → 0.3551).
- Mean delta for the 297 images below review is +0.0062. For the 14 matches it is +0.0007.
  **Flip lifts the impostor side about 9× more than the matches.** In this data it adds review
  noise and no recall.

## 7. Ref contribution (plain gallery, min_face_px 40)

| ref | det_score | face_px | mean_sim | top ref for match | matches if removed | own-only face matches |
|---|---:|---:|---:|---:|---:|---:|
| #0 | 0.909 | 209 | 0.710 | 1 | 14 | 0 |
| #1 | 0.907 | 1015 | 0.666 | 0 | 14 | 0 |
| #2 | 0.873 | 1064 | 0.700 | 0 | 14 | 0 |
| #3 | 0.874 | 1031 | 0.691 | 0 | 14 | 0 |
| #4 | 0.846 | 1152 | **0.524** | 1 | 14 | 0 |
| #5 | 0.858 | 560 | 0.721 | 0 | 14 | 0 |
| #6 | 0.799 | 471 | 0.700 | **12** | 14 | 0 |

- Pairwise similarity among refs (off-diagonal): min 0.471, median 0.712, max 0.807. Ref #4 is
  the least consistent with the others (0.47–0.62). It is still well above the 0.30 outlier
  warning, so it is probably the same person under a different pose, lighting, or age.
- Ref #6 gives the maximum score for 12 of the 14 matches. It is probably the ref closest to the
  typical capture conditions in `inputs/`.
- Leave-one-out: removing any single ref still gives 14 matches. No matched face depends on one
  ref alone ("own-only" = 0). That means the gallery is redundant and robust. It also means that,
  for this input set, refs #1, #2, #3 and #5 add nothing over the others. They are harmless under
  max-over-refs scoring, so keep them for coverage on other photo sets.

## 8. Interpretation

- **Margin around 0.45.** There is a clear margin. The nearest scores are 0.3484 below and 0.6033
  above, so there is 0.10 of headroom on the negative side and 0.15 on the positive side. Every
  threshold from 0.35 to 0.60 gives the same 14 matches. The default decision is stable.
- **False-positive risk (low).** The impostor distribution over about 1,500 other faces tops out at
  0.35. ArcFace (w600k_r50) impostor cosine is usually below 0.30, and 0.45 sits well above it.
  The residual risk is a close relative or look-alike, which this unlabelled set cannot measure.
- **False-negative risk (moderate, unmeasured).** Two known mechanisms:
  1. Size filtering. One face of 38 px scores 0.54 and is dropped by `min_face_px 40`.
  2. Detector misses. Faces that are too small, blurred, occluded, or in extreme profile are never
     detected, so they never get a score. 17 images have no face at all, and the detector floor
     is about 26 px at `max_side 1920`. About half the matches are already 40–60 px faces, so
     smaller or harder instances of the owner probably exist and are invisible here. Only a
     labelled positive set can quantify this.
- There are no scores in 0.35–0.60, so the review folder is empty. That is consistent with good
  separation. It also means review currently catches nothing.

## 9. Recommendation

| setting | default | recommendation | basis |
|---|---|---|---|
| `threshold` | 0.45 | **keep 0.45** | Clear gap from 0.35 to 0.60; the decision does not change anywhere in that range. |
| `review_threshold` | 0.35 | **keep 0.35** | Lowering it to 0.30 only adds the top of the impostor tail. |
| `min_face_px` | 40 | **keep 40 for now**; candidate: 32 | Lowering it recovers 1 likely true positive (0.54 at 38 px) with no new review or impostor pressure (the next sub-40 px face scores 0.20). Only one data point, with no labelled negatives. Re-test with the eval set; if it holds, change it via an ADR (pipeline-engineer owns `config.py`). Owners can use `--min-face-px 32` now with `match` (no re-index). |
| `flip_augment` | off | **keep off** | +0 matches, +1 impostor-tail review. It lifts impostors about 9× more than matches. |

With these numbers, no change to `config.py` defaults and no ADR are needed.

## 10. Mitigations that need re-indexing (proposed, not run)

`max_side` is part of the model fingerprint (DESIGN §3.5). Re-indexing at a different value
writes a second full set of rows and switches the cache's current fingerprint, so these experiments
were **not** run. Run them into a separate cache and output folder so the production cache and
`outputs/` stay untouched:

```bash
# max_side 2560 vs 1920 (decode more pixels -> more/larger small faces)
uv run photos-search run --max-side 2560 --cache-dir .cache/exp_ms2560 --outputs outputs_exp_ms2560
uv run python scripts/eval_scores.py --max-side 2560 --cache-dir .cache/exp_ms2560 \
    --json .cache/exp_ms2560/eval_scores.json
# compare with the baseline
uv run python scripts/eval_scores.py --json .cache/eval_scores.json
```

What to compare: faces detected, faces in [20, 60) px, matches, reviews, the highest non-match
score, and time per image. Keep 2560 only if it adds matches and does not add scores in 0.35–0.45.
Without labels, "adds matches" can only be judged by the gap: new matches should land above 0.55.

A **high-resolution re-detect fallback** (re-run detection at a larger `det_size`, or on tiles, for
large images with no face or no face ≥ review) is not implemented. It needs vision-engineer and
pipeline-engineer work plus a `PIPELINE_VERSION` bump. The 17 no-face images are the candidate
set. A cheap proxy is `--det-size 1024` into a separate cache:

```bash
uv run photos-search run --det-size 1024 --cache-dir .cache/exp_det1024 --outputs outputs_exp_det1024
```

Then compare the no_face count and matches as above. The script does not take `--det-size` yet.
Add it, or put it in a `photos-search.toml` in a scratch working directory.

## 11. Open items (owner)

1. **Labelled eval set (blocking for real precision and recall).** Put about **30 or more photos
   that contain you** in `eval/positive/` (vary them: group shots, small or distant faces,
   sunglasses, profile, different years) and about **100 or more photos without you** in
   `eval/negative/` (ideally including relatives or look-alikes). Then run:

   ```bash
   uv run photos-search evaluate --json outputs/eval.json
   ```

   This sweeps thresholds 0.20–0.70 and recommends `match` (the best recall with precision ≥ 0.98)
   and `review` (the lowest threshold with precision ≥ 0.80). Update `docs/EVAL.md` and, if the
   defaults change, `config.py` through an ADR.
2. Re-test `min_face_px` 32 against 40 on the labelled set (§9).
3. Run the `max_side 2560` and `det_size 1024` experiments (§10), ideally on the labelled set,
   where the effect on recall can be measured.
