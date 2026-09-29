# Parity: tiered (`--drive-tier auto`) vs full resolution (`--drive-tier full`)

Harness: `scripts/eval_parity.py` (offline rule sweep), `scripts/eval_parity_e2e.py` (end-to-end
CLI), `scripts/eval_parity_data.py` (generated set and Google-like thumbnails). Everything was
run on 2026-09-29 on the Apple M5 with the real engine (CoreML) against a respx fake Drive. There
was no network traffic, and all outputs went to `.scratch/parity/`. The quality-evaluator agent
built the harness; after it stalled, the orchestrator finished and ran it (the log is in
`docs/tiered/PROGRESS.md`).

## Result

- **Zero lost matches and zero lost reviews** on every dataset and every *upright* thumbnail
  rendering, in the offline sweep and in the end-to-end CLI runs, with the chosen defaults.
- With **unrotated** thumbnails (EXIF not applied by Google; not expected, but not documented
  either, see ADR-044): no loss on `synth`, but **4 of 100 matches lost on `parity`** (sideways
  faces that the thumbnail detector misses completely, so they become `no_face`). This case gets
  a separate configuration (below), and Phase 7 checks which case the real thumbnails are.
- One rule was added because of the harness: `rotated_face`. A decision face whose up-vector
  (eyes → mouth) is more than 45° from vertical escalates. Before this rule, an unrotated
  180° thumbnail hid a match (score 0.97 at full resolution, 0.005 on the thumbnail). On the
  upright renderings, the largest up-vector angle of any face was 33°, so the rule never fires
  there.

## Datasets

| set | images | full-res status | sizes | formats | EXIF orientation |
|---|---|---|---|---|---|
| `synth` (`benchmarks/data/synth`) | 300 | 25 match · 0 review · 115 no_match · 160 no_face | <4 MP 58 · 4–12 181 · 12–24 32 · 24–45 29 | JPEG 224 · HEIC 37 · PNG 39 | 1: 272 · 3: 9 · 6: 12 · 8: 7 |
| `parity` (generated, seed 20260928) | 240 | 100 match · 3 review · 72 no_match · 65 no_face | <4 MP 31 · 4–12 10 · 12–24 133 · 24–45 66 | JPEG 216 (7 CMYK) · HEIC 20 · PNG 4 | 1: 193 · 3: 12 · 6: 24 · 8: 11 |

`parity` is built only from InsightFace samples:
- 74 owner singles, 33 owner group photos, 27 owner-in-`t1`, and 23 owner faces near `min_face_px`
- 21 hard negatives, 42 other people, and 20 faceless images
- owner face width at 1600 px thumbnail scale: 12–158 px (median 56)

Statistical power: 0 lost matches out of 125 match/review images bounds the loss rate at about
2.4% (95%). Across all runs (5 renderings × 2 sets at 1200 px) that is 0 out of 640 decisions
checked. The real-folder sample in Phase 7 adds evidence from real photos.

## Thumbnail renderings (Google-like)

EXIF applied (upright), EXIF/ICC stripped with sRGB conversion, long side = min(size, original),
4:2:0 JPEG. The resize filter and JPEG quality vary:

| rendering | filter | JPEG q | used to choose defaults |
|---|---|---|---|
| `typical` | Lanczos | 85 | yes |
| `pessimistic` | bilinear (reducing gap) | 70 | yes |
| `area_sharp` | INTER_AREA + light unsharp | 85 | yes |
| `unrotated` | Lanczos, **EXIF not applied** | 85 | reported separately |

## Offline sweep

14,688 rule configurations × 5 thumbnail sizes (800, 1200, 1600, 1920, 2048) × shadow {off, 0.3,
0.4}. 41,901 of 73,440 have zero loss on the upright renderings, and 31,929 of those keep zero
loss when band and band_tiny drop one step (the margin). The vectorized rules were checked
against `tiers.escalations` itself: 0 mismatches.

Best zero-loss configuration per size (the `alt=media` count is the primary metric; `synth` +
`parity` typical, 540 images, 128 of them match/review):

| size | shadow | config | alt=media | excess | bytes MB |
|---|---|---|---|---|---|
| **1200** | **0.4** | **band 0.06 · small 48 px/0.15 · no_face off** | **149** | **12** | **445** |
| 1200 | off | band 0.06/0.20 · small 32/0.15 · no_face **on** | 360 | 223 | 1312 |
| 1600 | 0.4 | band 0.06 · small off · no_face off | 162 | 4 | 482 |
| 1920 | off | band 0.03 · small off · no_face off | 167 | 1 | 519 |
| 2048 | 0.4 | band 0.05 · small off · no_face off | 180 | 3 | 570 |

Excess = escalated images that full resolution calls no_match or no_face. Without the shadow
detector, zero loss needs `no_face` escalation at 1200 and 1600 px, which more than doubles
`alt=media`. With it, `no_face` can stay off (quality review QE-10).

## Chosen defaults (ADR-047 amendment)

`thumb_size 1200`, `shadow_det_thresh 0.4`, `escalate_band 0.06`, `escalate_band_tiny 0.10` (the
sweep's minimum is 0.06; 0.10 costs nothing extra here and adds margin for small faces),
`escalate_small_face_px 48`, `small_face_score_floor 0.15`, `escalate_near_min_face 0.2` (costs
nothing here, kept for the eligibility-flip risk QE-4), `escalate_no_face false`,
`escalate_face_roll_deg 45`, `escalate_orientation_mismatch true`.

## End-to-end CLI parity (chosen defaults)

`photos-search run --drive` in-process, fake Drive serving the real bytes and the rendered
thumbnails, `--drive-tier full` vs `--drive-tier auto`. Every row of `report.csv` is compared.

| set / rendering | lost match | lost review | other diff | alt=media | thumbnails | bytes (auto vs full) |
|---|---|---|---|---|---|---|
| synth / typical | 0 | 0 | 0 | 34 / 300 (11.3%) | 288 | 97 MB vs 1247 MB |
| synth / pessimistic | 0 | 0 | 0 | 34 / 300 | 288 | 81 MB |
| synth / unrotated | 0 | 0 | 1 (no_match→no_face) | 51 / 300 | 288 | 153 MB |
| parity / typical | 0 | 0 | 1 | 115 / 240 | 240 | 347 MB vs 803 MB |
| parity / pessimistic | 0 | 0 | 3 | 115 / 240 | 240 | 357 MB |
| parity / unrotated | **4** | 0 | 7 | 124 / 240 | 240 | 372 MB |

Requests per `auto` run: 1 `files.get` + 1 `files.list` + one thumbnail per image + `alt=media` for
the escalated images. Full mode: one `alt=media` per image. The exports came from the spool: 0
`media_export` requests in every run.

`alt=media` share: on `synth` (8% owner photos) it is 11.3%, and every escalation is a match or a
band case (excess 0). On `parity` (43% owner photos by design) it is 48%. The lower bound there
is 43%, because every match must be downloaded for export anyway. The spec's "≤ 10%" is
reachable only when the owner appears in fewer than about 8% of the folder's photos.

## Score deltas (thumbnail − full), parity / typical / 1200 px

| face size at thumbnail scale | n | mean | p01 | p99 | share with abs Δ > 0.05 |
|---|---|---|---|---|---|
| < 24 px | 4 | −0.234 | −0.304 | −0.180 | 100% |
| 24–48 px | 44 | −0.099 | −0.289 | +0.016 | 73% |
| 48–80 px | 40 | −0.015 | −0.058 | +0.023 | 8% |
| 80–112 px | 16 | +0.003 | −0.013 | +0.037 | 0% |
| ≥ 112 px | 5 | +0.000 | −0.005 | +0.006 | 0% |

Small faces lose a lot of score on a thumbnail. That is why the small-face rule (48 px, own score
≥ 0.15) matters at 1200 px, and why a size-independent band would not be enough. The shadow
detector finds 40 faces between 0.4 and 0.5 that the normal detector misses. Detector-threshold
flips: 1 (a face at 0.5 in one tier and not the other); eligibility flips around
`min_face_px`: 0.

## If Google's thumbnails turn out not to be rotated (Phase 7 check)

- If `imageMediaMetadata.rotation` reflects the EXIF orientation: set `thumb_orientation =
  "metadata"`.
- Otherwise: set `escalate_no_face = true`. In the sweep, zero loss including `unrotated` at 1200
  px needs `no_face` on (356/540 `alt=media`).

## Limitations

- The images are synthetic composites of a few InsightFace identities. Real event photos (motion
  blur, profiles, crowds) may shift the delta distribution. Hence the paced real-folder sample in
  Phase 7.
- The thumbnails are simulated. Google's resampler and JPEG settings are unknown until Phase 7;
  two quite different renderings (q85 Lanczos, q70 bilinear) give the same result.
- The owner's `eval/` set was not used. It holds only 3 files, too few to add real evidence,
  and it is personal data (opt-in with `--personal`, aggregates only). The paced real-folder
  sample in Phase 7 is the real-photo check.

## Reproduce

```bash
caffeinate -i uv run python scripts/eval_parity.py all --count 240 \
  --extra-sizes 800 1200 1600 1920 2048 --gate-exclude unrotated --scratch .scratch/parity
# results: .scratch/parity/results.md, results.json, results_e2e.md
```
