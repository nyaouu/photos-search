# photos-search

A fast, local, offline face-based photo finder for your machine. Put 2-10 reference photos of yourself in `refs/`, point it at your photo library in `inputs/`, and it finds every photo containing your face. Everything runs on your machine—100% offline. Photos and face embeddings never leave the machine; the models are downloaded once from the InsightFace GitHub release to `~/.insightface`.

## Requirements

- **Python 3.12** or later
- **`uv`** (package manager; see [uv.astral.sh](https://docs.astral.sh/uv/))
- **macOS with Apple Silicon:** CoreML acceleration is used automatically
- **Linux/Windows with NVIDIA GPU:** Install `onnxruntime-gpu` for CUDA support (optional; CPU fallback works)

## Supported formats

JPEG (.jpg, .jpeg, .jfif, .jpe), HEIC/HEIF, PNG, WebP, BMP, AVIF (.avif, .avifs), TIFF (.tif, .tiff), GIF, MPO. Multi-frame files (GIF, AVIFS, multi-page TIFF, MPO) decode the first frame only. Extensions are case-insensitive. Camera RAW is not supported; convert to JPEG or TIFF first.

## Install

```bash
uv sync
```

## Quick start

1. **Add reference photos.** Put 2-10 clear, frontal photos of your face in `refs/`. Check that your face is the main face in each photo and varies in lighting, age, or glasses.

2. **Add photos to search.** Point `inputs/` to your photo library (or create a copy):

   ```bash
   # Option A: Use a symlink to your library (safe, no copy)
   ln -s ~/Pictures inputs
   
   # Option B: Copy photos to inputs/
   cp -r ~/Pictures/* inputs/
   ```

3. **Enroll your face** (validates ref photos and shows their quality):

   ```bash
   uv run photos-search enroll
   ```

   Look for:
   - `quality_ok = True` for all refs
   - `det_score >= 0.6` (face detection confidence)
   - `face_px >= 80` (face bounding box minimum side)
   - `mean_sim` (pairwise similarity to other refs): warning if < 0.30

4. **Run the full search** (enroll refs, scan and index inputs, match, and export results):

   ```bash
   uv run photos-search run
   ```

5. **Find results:**

   - **Matched photos:** `outputs/matched/` (score >= 0.45)
   - **Review folder:** `outputs/_review/` (score in [0.35, 0.45); worth a second look)
   - **Report:** `outputs/report.csv` and `outputs/report.json`

6. **Report columns** (CSV and JSON):
   - `path`: relative path from `inputs/` root
   - `status`: `match` (>= threshold), `review` (in review band), `no_match` (below review), `no_face` (no faces detected), `error` (corrupt file)
   - `best_score`: highest similarity to any reference face (cosine, 0–1; or null if no eligible face)
   - `n_faces`: total faces detected in the image (including ineligible ones)
   - `best_bbox`: bounding box of the best-scoring face (`x1,y1,x2,y2` in original pixels, or empty if null)
   - `error`: error message if status is `error`

## Google Drive

Search photos directly from public Google Drive folders (or files) without downloading them first. Create a free API key, authenticate, and run:

```bash
uv run photos-search run --drive "https://drive.google.com/drive/folders/<folder_id>?usp=sharing"
```

Photos are processed locally, matched against your reference faces, and matched/borderline results are exported. Everything is cached, so re-runs are instant. See the [Google Drive section in USAGE.md](docs/USAGE.md#google-drive) for full setup and commands.

**Few downloads, gentle on Google.** Every photo is first analysed from its small Drive thumbnail (about 1200 px). The full original is downloaded only when a photo matches, or when the thumbnail leaves any doubt (a score near the thresholds, tiny faces, a sideways face, a thumbnail that failed). Each original is downloaded at most once per run and is reused for the export. Requests are paced per host. If Google blocks one host, nothing more is sent to it, and the unfinished photos are marked `deferred` and taken first on the next run. The summary shows `complete: N/N analysed` and a line with the request counts. See [docs/tiered/USAGE.md](docs/tiered/USAGE.md) for how this works, the tuning flags, and what to do if Google blocks your network.

## Commands

| Command | Purpose |
|---------|---------|
| `run` | Enroll refs, scan inputs, match, export results (default workflow) |
| `enroll` | Validate and print ref quality table and pairwise similarity |
| `scan` | Index inputs only (no matching); incremental; fills cache |
| `match` | Re-match from cache only; no image decoding; instant re-tuning |
| `evaluate --positives DIR --negatives DIR` | Sweep thresholds 0.20-0.70; precision/recall/F1; recommend thresholds |
| `bench [--limit N]` | Benchmark indexing pipeline; throughput, per-stage timings, peak memory |
| `doctor` | Report environment, providers, models, fingerprint, cache stats |
| `cache clear` | Delete all cached faces and refs (all fingerprints); run again to re-index |
| `drive ls URL` | List a Drive folder without caching or downloading (read-only preview) |
| `drive stats [--runs N]` | Google request counts of the last Drive runs (from the local request ledger) |

## Choosing good ref photos

- **Frontal to 3/4 pose.** Straight-on or slightly turned. Extreme profile (full side) is harder for the detector.
- **One person per photo, or you as the largest face.** If there are multiple faces, the largest is chosen. Multiple similar-sized faces trigger an "ambiguous" warning.
- **Varied conditions.** Include different lighting, ages (if possible), with and without glasses, indoor and outdoor.
- **Face ≥ 80 pixels.** Check the `face_px` column in the `enroll` output. Smaller faces may be rejected.
- **Varied angles but clear faces.** Blurry, tilted, or heavily occluded faces get lower `det_score` and may fail quality checks.
- **Check the quality table.** After `enroll`, inspect the per-ref table. All should have `quality_ok = True`. If one has `mean_sim < 0.30`, it may be a different person—review it visually.

## Event folders and folder structure

Inputs are scanned recursively and the folder structure is mirrored to outputs. For example:
```
inputs/
  event1/
    photo1.jpg  →  outputs/matched/event1/photo1.jpg
  event2/
    photo1.jpg  →  outputs/matched/event2/photo1.jpg
```

Same file names in different folders never collide. Borderline scores go to `outputs/_review/<same path>`.

## Tuning thresholds

Default thresholds (calibrated on unlabelled data; see `docs/EVAL.md`):
- `--threshold 0.45`: images with the best face ≥ 0.45 go to `matched/`
- `--review-threshold 0.35`: images with the best face in [0.35, 0.45) go to `_review/` for manual review

**Instant re-tuning** (no re-scan needed):

```bash
uv run photos-search match --threshold 0.50 --review-threshold 0.30
```

This re-matches from the cache in < 2 seconds.

**Tuning strategy:**
1. Start with defaults and inspect `_review/` photos (edge cases).
2. If you want fewer false positives, raise `--threshold`.
3. If you want to catch more matches, lower `--threshold`.
4. Use `--min-face-px` to filter out tiny faces (default 40 px); small faces can be unreliable but may be true positives.
5. Use `--flip-augment` to add horizontally flipped reference embeddings to the gallery (marginal gain; trades matching speed for recall on rotated/profile poses).
6. Use `--workers 0` to run the sequential pipeline (no threading); useful for debugging or on low-memory machines.

**Labelled evaluation (if you have a positive and negative eval set):**

```bash
mkdir -p eval/positive eval/negative
# Add ~30+ photos of you to eval/positive/
# Add ~100+ photos without you to eval/negative/
uv run photos-search evaluate --positives eval/positive --negatives eval/negative --json outputs/eval.json
```

This sweeps thresholds and recommends the best match and review thresholds based on precision and recall.

## Config file

Create `photos-search.toml` in the current working directory to set defaults. CLI flags override the file.

```toml
refs = "refs"
inputs = "~/Pictures"
outputs = "outputs"
threshold = 0.47
review_threshold = 0.32
min_face_px = 40
workers = 6
batch_size = 32
max_side = 1920
provider = "auto"
export_mode = "hardlink"
prune_exports = false
flip_augment = false
verbose = false
```

**Precedence:** CLI flags > `photos-search.toml` > built-in defaults.

## Privacy and data safety

- **Never modifies** `refs/` or `inputs/`. Only reads from them.
- **Writes only to** `outputs/` and `.cache/`. All other files and directories are untouched.
- **Cache safety:** The cache in `.cache/index.sqlite3` contains face embeddings (biometric data). Run `uv run photos-search cache clear` to delete all embeddings and refresh the cache. The cache is safe to delete anytime; the next run will re-index.
- **Export modes:**
  - `copy` (default): copies files to `outputs/matched` and `outputs/_review` (safe; original is never modified)
  - `hardlink`: links files (faster on the same filesystem)
  - `symlink`: symlinks to files (fastest; no duplicate storage, but symlinks can break if inputs move)
- **Export safety:**
  - If inputs folder is empty, nothing is written or deleted; previous exports are kept.
  - An export is only deleted when its source still exists and no longer matches (or moved between matched/_review).
  - Exports of missing, unscanned or moved sources are kept. Renaming an event folder leaves the old export in place; delete it yourself.
  - Large cleanups (> 50% of exports and > 20 files) require `--prune-exports` to proceed (guards against wrong `--inputs` or unmounted drives).
- **Git safety:** `.gitignore` covers `refs/`, `inputs/`, `outputs/`, `eval/`, `.cache/`, and `.venv/` to prevent accidental commits of personal photos or embeddings.

## Troubleshooting

**First run is slow (1-2 minutes on a folder of hundreds of photos)**

The CoreML model compiles on first run (macOS Apple Silicon) and is cached. Subsequent runs are faster. Model download happens once (< 30 seconds).

**"refs changed; run 'photos-search enroll'"**

You modified or added ref photos since the last `enroll`. Run `uv run photos-search enroll` to re-validate them.

**"no cache at .cache; run 'photos-search run' or 'scan' first"**

The cache is missing or empty. Run `uv run photos-search scan` or `uv run photos-search run` to index your photos.

**"refs changed" on `match` command**

`match` is read-only and requires refs to be enrolled and stable. If you added, removed, or edited a ref photo, run `uv run photos-search enroll` first, then `match` again.

**Cache is busy/locked**

Another process is writing to the cache. Wait a few seconds or close other photo-search instances.

**HEIC support missing**

On macOS/Linux, pillow-heif is installed by default. On Windows, you may need to install it separately or convert HEIC to JPEG first.

**Ctrl+C during a run**

It is safe. The next run resumes from where it stopped. Cached images are complete and consistent.

**Where are the logs?**

Logs are in `.cache/logs/run-<timestamp>-<pid>.log`. Each run gets a new file. Use `--verbose` to see full tracebacks on stderr.

**"images/sec" is low on large images**

The detector is the bottleneck. Use `--max-side 1280` to decode smaller images (trades precision for speed). On GPU, increase `--batch-size` if memory allows.

**How do I compare my output to a previous run?**

`outputs/report.json` and `outputs/report.csv` are stable and idempotent. Diff them to see changes. Use `--cache-dir` to maintain separate caches for different experiments.

## Development

**Quality gates** (all must pass):

```bash
uv run ruff format --check .
uv run ruff check .
uv run pyright src
uv run pytest -q --cov=photos_search --cov-report=term-missing
uv run photos-search doctor
```

**Test markers:**
- `-m integration`: real models on InsightFace sample images (slow, optional)
- `-m personal`: opt-in tests on real ref/inputs (only if you've added them)

**Full documentation:**
- `docs/DESIGN.md`: architecture, pipeline, cache, matching, export
- `docs/EVAL.md`: threshold calibration and score analysis
- `docs/DECISIONS.md`: ADRs (architecture decision records)

## Performance

Measured on macOS Apple M5 (10 cores, 16 GB) with CoreML for both detector and recognizer.

| Scenario | Throughput | Notes |
|----------|-----------|-------|
| Real photos (328 JPEGs, ~2.8 MP) | 37–38 images/s | 1.4× faster than the sequential baseline (27.4 images/s) |
| Synthetic mixed set (300 images, 1–48 MP) | 44 images/s | 4.2× faster than baseline (10.6 images/s); HEIC is slowest (~336 ms per image) |
| Fully cached `run` | 0.2 s | skips model loading; instant results |
| `match` re-tune from cache | 0.2 s | 10,000-image set: 155 ms |
| Peak memory | ~1.5 GB bounded | 1481 MB at 300 images vs 1487 MB at 900 (memory-independent of input count) |

- **First run** is slower (one-time model download ~280 MB and CoreML compilation a few seconds).
- **Defaults:** workers 8 (threaded decode pool), batch-size 32 (fixed shape avoids CoreML recompiles).
- For details, experiments, and ADRs (ADR-019, ADR-020, ADR-021), see `benchmarks/RESULTS.md` and `docs/DECISIONS.md`.
