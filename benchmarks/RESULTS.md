# photos-search benchmark results

Phase 6a performance loop. This file holds the baseline, the profile findings, the ranked
experiment hypotheses and (later) the experiment log.

## Environment

| | |
|---|---|
| Machine | Apple M5, 10 cores, 16 GB, macOS 26.6.2 |
| Python / libs | Python 3.12 (uv), onnxruntime 1.30.0, Pillow 12.3.0, pillow-heif 1.8.0, numpy 2.5.3, opencv 5.0.0 |
| Providers | `det=coreml;rec=coreml` (`--provider auto`) |
| Settings | defaults: `max_side=1920`, `det_size=640`, `batch_size=32`, `workers=8` (passed, but the pipeline is still **sequential**; the threaded model in DESIGN §2.2 is not built yet) |
| Commit | `9e78080` on `feat/face-search` |

## How to reproduce

```bash
uv run python benchmarks/make_dataset.py                                   # ~2.5 min, 1.2 GB
uv run python benchmarks/run_bench.py benchmarks/data/synth --runs 3 --label synth
uv run python benchmarks/run_bench.py inputs --runs 3 --label inputs --skip-10k
uv run python benchmarks/run_bench.py benchmarks/data/synth --runs 1 --skip-10k \
    --profile benchmarks/profiles/baseline_synth.txt
```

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

## Experiment log

_No experiments yet (baseline only)._

## Open issues

- Add a current-RSS sampler (for example, a background thread reading `task_info` or `psutil`,
  which is not a dependency) to prove bounded memory. `ru_maxrss` is saturated by the CoreML
  warm-up.
- Benchmark runs must use a quiet machine. Concurrent agent work skewed the first synth attempt
  by about 35%.
