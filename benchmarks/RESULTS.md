# photos-search benchmark results

Phase 6a performance loop. This file holds the baseline, the profile findings, the ranked
experiment hypotheses, the experiment log, and the final numbers.

## Environment

| | |
|---|---|
| Machine | Apple M5, 10 cores, 16 GB, macOS 26.6.2 |
| Python / libs | Python 3.12 (uv), onnxruntime 1.30.0, Pillow 12.3.0, pillow-heif 1.8.0, numpy 2.5.3, opencv 5.0.0 |
| Providers | `det=coreml;rec=coreml` (`--provider auto`) |
| Settings | defaults: `max_side=1920`, `det_size=640`, `batch_size=32`, `workers=8` |
| Commits | baseline: `9e78080` (sequential pipeline); experiments: on top of `ec6020f` |

## How to reproduce

```bash
uv run python benchmarks/make_dataset.py                                   # ~2.5 min, 1.2 GB
uv run python benchmarks/run_bench.py benchmarks/data/synth --runs 3 --label synth
uv run python benchmarks/run_bench.py inputs --runs 3 --label inputs --skip-10k
uv run python benchmarks/run_bench.py benchmarks/data/synth --runs 1 --skip-10k \
    --profile benchmarks/profiles/baseline_synth.txt
# Phase 6a A/B protocol: 45 s idle before each run (the M5 throttles under sustained load)
benchmarks/sweep.sh 45 3 inputs inputs "--workers 4" "--workers 8"
```

Flags added in Phase 6a:
- `--cooldown S`: idle seconds before each run.
- `--limit N`: only the first N images.
- `--save-reference`: save the match signature.
- `--jsonl`: append the JSON line to a file.

**Match regression check.** `--save-reference` (run on the baseline code) stores the per-image
`(rel_path, status, round(best_score, 4), n_faces)` in `.cache/bench-reference/<label>.json`.
That directory is personal-derived for inputs, so it is never committed. Every later run compares
against it and reports only `results_match`, `n_result_diffs` and `max_score_diff`. The gallery is
one public sample face (insightface `t1`), so almost every image carries a score, and any
embedding change shows up.

**Current RSS.** A sampler thread reads `ps -o rss=` every 0.2 s during the cold run
(`rss_peak_current_mb`). `ru_maxrss` stays saturated by the CoreML warm-up.

`run_bench.py` uses a fresh cache under `.cache/bench-<pid>/` for every run and deletes it
afterwards. Engine creation and warm-up are timed separately and are not counted in images/sec.
Each run measures a cold index, then a cached re-run (`index_records` with every record fresh),
then `match` (`load_face_matrix` + `match_images` + `write_reports`, no export). The table shows
the median of 3 runs. Every run also appends a JSON line to `benchmarks/results.jsonl`.

Metric definitions:
- **img/s** = processed images / `index_records` wall time.
- **stage s** = busy seconds from `PipelineStats.stage_s`; **%** = share of the cold wall time.
- **det busy** = detect / wall. **infer busy** = (detect + align + embed) / wall
  (DESIGN §2.5; the Phase 6 target is ≥ 80%).
- **CPU util** = (user + sys CPU seconds) / wall for the cold run (1.0 = one core).
- **peak RSS** = `ru_maxrss` for the whole process (see the RSS note below).

## Datasets

**synth** (`benchmarks/data/synth`, git-ignored, made by `make_dataset.py --seed 1234`):
300 images, 1.19 GiB, in 7 sub-folders. They are built only from InsightFace's bundled sample
images (`t1` group photo, `Tom_Hanks_54745`, the four `mask_*` images), pasted onto procedural
gradient/noise backgrounds.
- Formats: 224 JPEG, 39 PNG (≤ 12 MP), 37 HEIC (≤ 24 MP).
- Sizes: 30 at 0–2 MP, 73 at 2–6 MP, 136 at 6–12 MP, 32 at 12–24 MP, 29 at 24–48 MP.
- Content: 186 single-face, 64 group, 50 (17%) no-face (noise/gradients or a vertically flipped,
  heavily blurred sample). 28 JPEGs carry an EXIF orientation tag (3, 6 or 8).
- The pipeline detects 369 faces in total.

**inputs** (the user's real `inputs/`, read in place, never copied or modified): 328 images,
254 MB on disk. Aggregate numbers only: 1,617 faces detected, 0 errors.

## Baseline (median of 3 runs)

| dataset | images | cold wall s | img/s | decode s (%) | detect s (%) | align s (%) | embed s (%) | write s (%) | det busy | infer busy | CPU util | peak RSS MB | cached re-run ms | match ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| synth | 300 | 26.80 | **11.20** | 21.96 (82%) | 4.07 (15%) | 0.04 (0%) | 0.71 (3%) | 0.01 (0%) | 15% | 18% | 1.42 | 1199 | 0.2 | 2.8 |
| inputs | 328 | 11.52 | **28.48** | 4.08 (36%) | 3.80 (33%) | 0.13 (1%) | 3.50 (30%) | 0.01 (0%) | 33% | 64% | 1.39 | 1207 | 0.3 | 6.1 |

- Per-run img/s: synth 11.20 / 10.92 / 11.27; inputs 27.01 / 28.48 / 28.71.
- Engine creation 1.5–1.9 s; warm-up (CoreML compile of both models) 4.1–4.8 s. Both are paid
  once per process and are excluded from the rates above.
- Match breakdown, synth: `load_face_matrix` 1.0 ms, matmul + status 0.3 ms, reports 1.6 ms.
- **Synthetic 10k cached match** (10,000 images, 19,987 faces, 5 gallery rows): load 102 ms +
  matmul 12 ms + reports 34 ms = **156 ms** (target < 2 s: met with 13× headroom).
  Filling the cache (157 `put_many` calls of 64 images) took 0.26 s.
- The "cached re-run" row times only `index_records` (a single `split_fresh` lookup). A real
  `photos-search match` adds the directory scan and interpreter start-up.
- An earlier synth attempt measured 7.39 img/s (41/41/31 s). It ran while other agents were
  using the machine, so it was discarded. The re-run above was quiet and consistent (±2%).

### Peak RSS note

`ru_maxrss` right after `FaceEngine` creation + `warmup()` is already **1196 MB**, so the model
sessions and the CoreML compile set the process peak. Indexing adds ≤ 11 MB on top of that. This
suggests the pipeline itself is small and bounded, but a process-wide high-water mark cannot show
growth hidden below the warm-up peak. A current-RSS sampler is needed before we claim
"RSS does not grow with input count" (see Open issues).

## Profile findings (`profiles/baseline_synth.txt`, one cold synth run, 26.8 s)

1. **Decode is the bottleneck on synth: 21.9 s of 26.8 s (82%).** The inference stages are idle
   most of the time (detector busy 15%).
2. **HEIC dominates decode.** 37 HEIC files (12% of images) take 11.9 s in `pillow_heif`
   `heif.load`. That is 54% of decode time and 44% of wall time. Per format (sequential
   `decode_image`):

   | format | n | ms/image | ms/MP | avg MP |
   |---|---|---|---|---|
   | JPEG | 224 | 30 | 2.6 | 11.9 |
   | PNG | 39 | 65 | 11.6 | 5.6 |
   | HEIC | 37 | 336 | 43.9 | 7.6 |

   JPEG is cheap because `Image.draft` decodes at a reduced DCT scale. HEIC and PNG always decode
   at full resolution. Each HEIC is decoded only once: the second `heif.load` call per file in
   the profile is a no-op from `stride`.
3. PIL `ImagingDecoder.decode` (JPEG + PNG) takes 6.8 s. `cv2.resize` (INTER_AREA from full
   resolution, mostly PNG/HEIC and drafted JPEGs) takes 2.0 s. `exif_transpose`, `tobytes` and
   copies add ≈ 1 s together.
4. ORT `run` totals 4.9 s: SCRFD 300 × ~13.6 ms = 4.1 s, and ArcFace 15 batched calls = 0.9 s.
   SCRFD post-processing (`distance2bbox/kps`, NMS) takes < 0.1 s. `norm_crop` (align) takes
   0.05 s, and SQLite writes take 0.01 s. The Python glue is negligible.
5. CPU utilization is only 1.4 cores out of 10, and the stages run strictly one after another.
   On **inputs** (all JPEG, many faces) the work is balanced: decode 36%, detect 33% and embed
   30%. Overlapping decode with inference there is capped at about 1.55× (wall ≥ inference
   time ≈ 7.4 s).

## Ranked hypotheses (from BUILD_PROMPT 6a step 4), with expected impact

| # | Experiment | Expected impact | Rationale from the measurements |
|---|---|---|---|
| 1 | **Threaded pipeline (DESIGN §2.2): decode pool (8) overlapping one inference thread** | **synth ≈ 3–5× (→ ~35–50 img/s); inputs ≈ 1.4–1.5× (→ ~40 img/s)** | 8 decode threads cover synth's 22 s of decode, which is GIL-free in libheif/libjpeg/cv2. The wall then approaches the 4.8 s of inference plus the HEIC tail. On inputs, the inference thread (7.4 s) becomes the floor. This is the only change that moves CPU util off 1.4. |
| 2 | Reduced-size decode for non-draftable formats: pillow-heif options, `cv2.IMREAD_REDUCED_*`, PyTurboJPEG | synth: HEIC 336 ms/image is the long pole even when threaded; potentially −30–50% of decode CPU. inputs: small (JPEG already drafted). | Need an orientation-correctness check. libheif cannot decode at reduced scale, so options are limited to thread settings and the decode path. |
| 3 | Recognizer batch-size sweep 8/16/32/64 | inputs: up to −10–20% of embed time (3.5 s = 30% of wall); synth ≈ 0 | Padding waste at the final flush. Per-crop cost vs batch shape on CoreML. |
| 4 | Execution provider per model (CoreML vs CPU, measured separately) | ±5–15% of inference | The Phase 1 micro-benchmark favoured CoreML for both models. Worth re-checking with pipelining, where CPU cores are shared with decode. |
| 5 | `SessionOptions` thread tuning (intra-op threads) | small unless the CPU EP is used; matters with #1 to avoid oversubscribing decode threads | CPU util is low now. It becomes relevant once decode threads compete. |
| 6 | `det_size` 480 vs 640 (quality sign-off required) | detect −30–45% → inputs +10–15% after #1 | Detector cost scales with input area. Needs the quality loop's approval. |
| 7 | Process pool (one session per process) vs threads | likely negative on 16 GB: +1.2 GB RSS per process | Only if #1 shows the GIL starving the inference thread (R3). The profile shows little Python-side work, so threads should suffice. |
| 8 | SQLite batch size / float16 embeddings | ≈ 0 for indexing (write = 0.01 s); the 10k match is already 156 ms | Only if 100k-image match times matter. |
| 9 | `hardlink` export mode | export only; not on the indexing path | Measure with `--export` on synth. |

Stop rule: after two consecutive kept experiments that each give < 5%, or after 12 experiments.

# Phase 6a: optimization loop

## Protocol

- One hypothesis at a time, median of 3 runs on **both** datasets.
- Keep an experiment only if it gains ≥ 3% on its primary dataset, the other dataset loses no more
  than 3%, `uv run pytest -q` passes (plus `-m integration`), and the match regression check shows
  0 diffs.
- Stop after 12 experiments or after two consecutive kept experiments that each gain < 5%.

**Noise.** The M5 throttles under sustained all-core load. Back-to-back runs drifted from 38 to
31 img/s for identical code. From experiment 3 on, every run starts after a 45 s idle cool-down,
and close calls were A/B'd in the same session (variant, control, variant). Same-code repeats
still spread about ±4% on synth (41–44 img/s) and ±3% on inputs.

**Baseline B0** (sequential, committed `ec6020f`; measured with the Phase 6a harness): synth
**10.59** img/s, inputs **27.38** img/s.

## Experiment log

| # | Hypothesis | Primary | Result (median of 3, img/s) | Δ | Decision |
|---|---|---|---|---|---|
| 1 | Threaded pipeline per DESIGN §2.2–2.6: feeder + decode pool (`workers`), 1 inference thread, 1 writer, bounded queues, polling ADR-016 stop, 50 ms idle flush; `workers=0` stays sequential | synth | synth 10.59 → **38.38**; inputs 27.38 → **35.34**; 0 result diffs | **+262% / +29%** | **KEPT** |
| 2 | Worker count 4/6/8/10 (cool-down protocol) | synth | synth 34.85 / 40.79 / **41.01** / 37.65; inputs (no cool-down) 34.1 (4), 33.5 (6), 35.3 (8) | 8 best (6 is −0.5%, within noise) | **KEPT default `workers = min(8, cpu−2)` = 8** (no code change) |
| 3 | JPEG reduced decode with `cv2.IMREAD_REDUCED_COLOR_{2,4,8}` instead of PIL `draft` (straight to BGR; `PIPELINE_VERSION` 2) | inputs | Pixel-identical on 222/224 synth JPEGs; sequential JPEG decode −9% (7.24 → 6.56 s). inputs 37.48 vs same-session control 37.38; synth 41.59 vs 41.01 | +0.3% / +1.4% (noise) | **REVERTED** (< 3%; decode is not on the critical path for inputs, where inference is 99% busy) |
| 3b | PyTurboJPEG | – | Not installable via uv alone: the wheel needs the system `libturbojpeg` (Homebrew). Pillow already bundles libjpeg-turbo. | – | **SKIPPED** |
| 4 | HEIC: `pillow_heif.options.DECODE_THREADS` 1/2/4/8 | synth | 37 HEICs, sequential: 12.66 / 12.51 / 12.55 / 12.44 s. libheif has no reduced-size decode, and the synth HEICs are single-tile (iPhone HEICs are 512 px grids and may differ). | ≤ 1.7% | **REVERTED** (no code change; nothing to gain) |
| 5 | Recognizer batch size 8/16/64 vs 32 | inputs | 32.44 / 33.28 / 34.37 vs 32: 37.38 (control 35.54 later) | −3% to −13% | **REVERTED** (32 stays; each shape costs a CoreML compile) |
| 6 | Provider per model (CoreML vs CPU) | inputs | Micro-benchmark on a 1920 px image: detector CoreML 9.9 ms vs CPU 37.5 ms; recognizer batch-32 CoreML 46.6 ms (1.45 ms/face) vs CPU 730 ms (22.8 ms/face) | CPU 3.8× / 16× slower | **REVERTED** (CoreML for both, as before; no code change) |
| 7 | `SessionOptions.intra_op_num_threads` 2/4 vs default (interleaved 0,2,4,0,2) | inputs | 0: 34.99, 37.84; 2: 32.19, 38.47; 4: 37.94 | within drift (±8% between repeats of the same setting) | **REVERTED** (CoreML runs off the ORT CPU pool; no effect beyond noise) |
| 8 | `det_size` 480 vs 640, **speed only; not adopted** (needs quality sign-off) | both | inputs 640: 37.69, 38.76 → 480: 41.98, 43.01 (+11%); synth 44.04 → 45.88 (+4%). Faces found: inputs 1617 → 1580 (−2.3%), synth 369 → 367; 311/328 inputs results differ | +11% / +4% | **NOT ADOPTED** (accuracy change) |
| 9 | SQLite batch size / float16 embeddings | – | Write is 0.01–0.02 s per run (< 0.3% of wall), so the batch size cannot matter. float16 storage changes `round(score, 4)` for 7% of faces (max \|Δ\| 4.9e-5) in a 21k-face simulation, which fails the identical-at-4-decimals rule. The 10k match is already 155 ms. | – | **REVERTED** (not implemented) |
| 10 | `run` skips engine creation when every ref is enrolled and every input is fresh under `resolve_fingerprint` (the fingerprint `match` uses) | fully cached `run` | wall of `photos-search run` (synth project, fully cached): **5.8 s → 0.23 s**; report.csv and report.json byte-identical (report.json has no timestamp; verified by the orchestrator) | **−96%** latency | **KEPT** |
| 11 | Full-batch flush: at ≥ `batch_size` crops embed only whole batches and carry the remainder (fewer padded recognizer calls: inputs 75 → 51 batches, fill 67% → 99%, embed 3.74 → 2.64 s) | inputs | inputs 39.77, 39.68 vs control 37.58 (+5.6%); synth 41.39 vs control 43.32 and 44.22 (−6.4%, reproduced) | +5.6% / −6.4% | **REVERTED** (the other dataset regressed by > 3%) |

The loop stopped after 11 experiments: the list was exhausted. The kept experiments were
experiment 1 (+262% / +29%) and experiment 10 (fully cached latency −96%). The only remaining lever that moves the
floor is `det_size` (#8), which needs the quality loop.

## Final results (median of 3, 45 s cool-down; code = baseline + #1 + #10)

| dataset | images | cold wall s | img/s | decode s (%) | detect s (%) | align s (%) | embed s (%) | write s (%) | det busy | infer busy | CPU util | peak RSS MB (ru_maxrss) | peak current RSS MB | cached re-run ms | match ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| synth (B0) | 300 | 28.33 | 10.59 | 23.23 (82%) | 4.31 (15%) | 0.05 (0%) | 0.72 (3%) | 0.01 (0%) | 15% | 18% | 1.47 | 1200 | – | 0.4 | 3.1 |
| **synth (final)** | 300 | 6.82 | **44.00** | 40.92 (603%*) | 5.37 (79%) | 0.10 (2%) | 1.09 (16%) | 0.01 (0%) | **79%** | 98% | 6.89 | 1559 | 1509 | 0.6 | 4.7 |
| inputs (B0) | 328 | 11.98 | 27.38 | 4.30 (36%) | 3.92 (33%) | 0.13 (1%) | 3.55 (30%) | 0.01 (0%) | 33% | 64% | 1.40 | 1200 | – | 0.4 | 6.6 |
| **inputs (final)** | 328 | 8.66 | **37.87** | 6.11 (70%*) | 4.46 (52%) | 0.16 (2%) | 3.90 (45%) | 0.02 (0%) | 52% | **99%** | 2.08 | 1200 | 663 | 0.8 | 14.3 |

\* Decode busy time is summed over the 8 decode threads, so it can exceed 100% of wall.

- **Speed-up:** synth 4.2× (10.59 → 44.00 img/s), inputs 1.38× (27.38 → 37.87 img/s). Match
  results are identical on both datasets (0 diffs at 4 decimals).
- Engine creation 1.5 s + warm-up 3.8 s (once per process, excluded from img/s). A fully cached
  `run` no longer pays it (#10).
- **Synthetic 10k cached match:** 110 ms load + 12 ms matmul + 33 ms reports = **155 ms**.

### Targets

| Target | Result | Verdict |
|---|---|---|
| Detector busy ≥ 80% of wall | synth 79–88% across runs (median 79%); inputs **52%** detector, but the inference thread is **99%** busy (detect 52% + embed 45% + align 2%) | Met on synth (borderline). On inputs, decode is no longer the bottleneck. The one inference thread is saturated, and embed (many faces per photo: 4.9/image) takes the rest. Raising detector share further needs a faster recognizer or detector, not more decode. |
| Cached `match` over 10k images < 2 s | 155 ms | **Met** (13× headroom) |
| Peak RSS bounded | Peak current RSS: 1481 MB at 300 images vs 1487 MB at 900 (synth ×3 via symlinks); 1314 MB at 100. Inputs: 663 MB. Queues are bounded (§2.3). | **Met.** It does not grow with input count; the level is set by CoreML (~800 MB after warm-up) plus in-flight large decodes. |
| Zero test regressions | 308 passed / 1 skipped; integration 13 passed; ruff, pyright and doctor all clean | **Met** |

## Final defaults

`workers = min(8, cpu_count − 2)` (8 on the M5), `batch_size = 32`, `det_size = 640`,
`max_side = 1920`, providers CoreML for both models, ORT thread settings at their defaults.
Nothing in `config.py` changed.

## Open issues

- **Tests (test-engineer).** The suite pins `workers=0`, so the threaded path is only partly
  covered (pipeline.py 80%). A scratchpad copy of the suite run at `workers=4` passes 294/295. The
  one failure, `test_stop_from_progress_callback`, is a timing artefact: with the fake engine,
  all 6 images finish inside one 100 ms progress poll, so the stop arrives after everything has
  committed. Suggested tests: parametrize the pipeline tests over `workers ∈ {0, 4}` and make that
  test use a slow fake engine; add a test for experiment #10 (a fully cached `run` does not call
  `_make_engine`).
- **Experiment #10 semantics.** The fully cached shortcut trusts the provider tag cached from the
  last engine run, as `match` does. If CoreML later becomes unavailable, the first `run` still
  uses the cached rows and does not reindex on the CPU fingerprint. That matches ADR-008 for
  `match`; the architect may want an ADR note.
- **HEIC.** The synth HEICs are single-tile. Real iPhone grid HEICs could respond to
  `DECODE_THREADS`, so re-test when a real HEIC library is available.
- **`det_size` 480** (+11% on inputs) and a faster recognizer are the remaining throughput levers.
  Both need the quality loop's sign-off.
