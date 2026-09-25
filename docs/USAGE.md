# CLI Reference

## Supported formats

- **Raster:** JPEG (.jpg, .jpeg, .jfif, .jpe), HEIC/HEIF, PNG, WebP, BMP, AVIF (.avif, .avifs), TIFF (.tif, .tiff), GIF, MPO
- **Multi-frame:** GIF, AVIFS, multi-page TIFF, and MPO files decode the first frame only
- **Case-insensitive:** Extensions are matched case-insensitively (.JPG, .jpeg, etc.)
- **Not supported:** Camera RAW formats; convert to JPEG or TIFF first

---

## Event folders and folder structure

Inputs are scanned recursively. The folder structure is mirrored to `outputs/matched/` and `outputs/_review/`, so files with the same name in different event folders never collide.

**Example:**
```
inputs/
  vacation-2024/
    day1/
      photo.jpg     →  outputs/matched/vacation-2024/day1/photo.jpg
      photo2.jpg    →  outputs/matched/vacation-2024/day2/photo2.jpg
  trip-2023/
    photo.jpg       →  outputs/matched/trip-2023/photo.jpg
```

Same `rel_path` (including subdirectories) is always preserved. Borderline-score photos go to `outputs/_review/<same rel_path>`.

---

## Config precedence

Settings are resolved in this order:
1. **CLI flags** (e.g., `--threshold 0.50`)
2. **`photos-search.toml`** in the current working directory
3. **Built-in defaults** (see below)

Example:
```bash
# Uses built-in defaults
uv run photos-search run

# Overrides threshold and review-threshold from CLI
uv run photos-search run --threshold 0.50 --review-threshold 0.30

# Loads defaults from photos-search.toml, then overrides one flag
uv run photos-search run --threshold 0.50
```

## Exit codes

- **0:** Success (even if some images had errors)
- **1:** Fatal error (invalid settings, model missing, refs changed, etc.)
- **2:** Usage error (invalid flag syntax; from Typer)
- **130:** Interrupted by Ctrl+C

## Report columns

### `report.csv` and `report.json`

Both files contain the same data. Columns:

| Column | Type | Notes |
|--------|------|-------|
| `path` | string | Relative path from `inputs/` root; preserves subdirectory structure |
| `status` | string | One of: `match`, `review`, `no_match`, `no_face`, `error` |
| `best_score` | float or null | Highest cosine similarity to any reference face (0–1); null if no eligible face |
| `n_faces` | integer | Total faces detected in the image, including ineligible ones (< min_face_px) |
| `best_bbox` | string | Bounding box of the best-scoring face as `x1,y1,x2,y2` in original image pixels; empty if null |
| `error` | string or empty | Error message if status is `error`; empty otherwise |

**Status meanings:**

| Status | Condition |
|--------|-----------|
| `match` | best_score >= threshold |
| `review` | review_threshold <= best_score < threshold |
| `no_match` | 0 <= best_score < review_threshold or all faces ineligible |
| `no_face` | No faces detected |
| `error` | Image could not be decoded or processed (see `error` column) |

---

## Export safety rules

### When exports are deleted

An exported copy is removed **only when**:
1. Its source file still exists under the scanned `--inputs` folder
2. The file has not been edited by you (identity check on size, mtime, and file inode)
3. The file no longer matches the current thresholds (moves from matched to _review, or falls below review threshold)

### When exports are kept

An exported copy is **never deleted** if:
- Its source file is missing (the photo was deleted or the drive was unmounted)
- Its source exists but outside the current `--inputs` folder (e.g., a different event folder was renamed)
- Its source exists but was not scanned this run
- You manually edited or moved the export file (different inode/size/mtime than originally created)

### Empty scan

If the inputs scan finds zero images:
- A WARNING is logged
- Previous reports, exports and manifest are **kept untouched**
- Exit code is 0
- This prevents data loss if a drive was unplugged or wrong `--inputs` was given

### Mass-removal guard

If a cleanup would remove more than 50% of the existing manifest entries **and** more than 20 files:
- Cleanup is **skipped entirely** unless you pass `--prune-exports` (or `prune_exports = true` in `photos-search.toml`)
- A WARNING suggests using `--prune-exports` to proceed
- This guards against large, accidental data loss from wrong `--inputs` or threshold changes

**Note:** `--prune-exports` only bypasses the mass-removal guard. It does **not** override rule 2 above: exports of missing or unscanned sources are always kept.

### Folder renaming

If you rename an event folder (e.g., `inputs/trip/` → `inputs/trip-2024/`):
- Photos are exported under the new path: `outputs/matched/trip-2024/...`
- The old exports at `outputs/matched/trip/...` are kept (source is now "missing")
- You can delete the old folder manually; the next `run` will drop those entries from the manifest

---

## Command reference

### `photos-search run [OPTIONS]`

**Purpose:** Full workflow: enroll refs, scan inputs, match, and export results.

**Flags:**

| Flag | Type | Default | Notes |
|------|------|---------|-------|
| `--refs PATH` | path | `refs` | Reference photos folder |
| `--inputs PATH` | path | `inputs` | Folder to search |
| `--outputs PATH` | path | `outputs` | Output folder (matched/ and _review/) |
| `--cache-dir PATH` | path | `.cache` | Cache folder for embeddings |
| `--threshold FLOAT` | float | `0.45` | Match threshold (cosine); images >= this go to matched/ |
| `--review-threshold FLOAT` | float | `0.35` | Review threshold; images in [review, threshold) go to _review/ |
| `--min-face-px INT` | int >= 0 | `40` | Min face side (original pixels) to consider for matching |
| `--det-size INT` | int | `640` | Detector input size; one of 320, 480, 640, 800, 960, 1024, 1280 |
| `--det-thresh FLOAT` | float | `0.5` | Detector threshold (0–1); lower = find more faces, higher = higher confidence |
| `--max-side INT` | int >= 320 | `1920` | Decode long side limit; larger images are resized to this |
| `--batch-size INT` | int (1–256) | `32` | Fixed recognizer batch size; larger = faster, higher memory |
| `--workers INT` | int >= 0 | auto | Decode workers (0 = sequential/no threading); default is CPU count - 2 (clamped 1–8) |
| `--provider STR` | str | `auto` | Execution provider: `auto` (CoreML/CUDA/CPU), `coreml`, `cuda`, or `cpu` |
| `--export-mode STR` | str | `copy` | Export mode: `copy` (safe, duplicates files), `hardlink` (faster, same FS), `symlink` (fastest) |
| `--prune-exports` / `--no-prune-exports` | flag | off | Allow stale cleanup to remove more than 50% of previous exports if needed (guards against wrong `--inputs`) |
| `--flip-augment` / `--no-flip-augment` | flag | `off` | Add horizontally flipped ref embeddings to the gallery (rarely helps) |
| `--verbose / -v` | flag | off | Debug logging and tracebacks |

**Output:**
- `outputs/matched/`: files with best_score >= threshold
- `outputs/_review/`: files with best_score in [review_threshold, threshold)
- `outputs/report.csv`, `outputs/report.json`: detailed results per image
- `.cache/index.sqlite3`: embedded face vectors and metadata
- `.cache/logs/run-<timestamp>-<pid>.log`: run log at INFO level (DEBUG if --verbose)

**Example:**
```bash
uv run photos-search run
uv run photos-search run --inputs ~/Pictures --threshold 0.50 --workers 4
uv run photos-search run --cache-dir /tmp/cache --verbose
```

---

### `photos-search enroll [OPTIONS]`

**Purpose:** Validate reference photos, enroll faces, print quality table and pairwise similarity matrix.

**Flags:**

| Flag | Type | Default | Notes |
|------|------|---------|-------|
| `--refs PATH` | path | `refs` | Reference photos folder |
| `--cache-dir PATH` | path | `.cache` | Cache folder |
| `--det-size INT` | int | `640` | Detector input size |
| `--det-thresh FLOAT` | float | `0.5` | Detector threshold |
| `--max-side INT` | int >= 320 | `1920` | Decode long side limit |
| `--batch-size INT` | int (1–256) | `32` | Recognizer batch size |
| `--provider STR` | str | `auto` | Execution provider |
| `--flip-augment` / `--no-flip-augment` | flag | `off` | Store flipped embeddings |
| `--verbose / -v` | flag | off | Debug logging |

**Output:**
- Console table with per-ref stats: rel_path, n_faces, det_score, face_px, quality_ok, mean_sim, warnings
- Pairwise similarity matrix over all usable refs
- Exit code 1 if 0 usable refs

**Example:**
```bash
uv run photos-search enroll
uv run photos-search enroll --refs ~/my-refs --verbose
```

---

### `photos-search scan [OPTIONS]`

**Purpose:** Index inputs only (no matching); incremental.

**Flags:**

| Flag | Type | Default | Notes |
|------|------|---------|-------|
| `--inputs PATH` | path | `inputs` | Folder to search |
| `--cache-dir PATH` | path | `.cache` | Cache folder |
| `--det-size INT` | int | `640` | Detector input size |
| `--det-thresh FLOAT` | float | `0.5` | Detector threshold |
| `--max-side INT` | int >= 320 | `1920` | Decode long side limit |
| `--batch-size INT` | int (1–256) | `32` | Recognizer batch size |
| `--workers INT` | int >= 0 | auto | Decode workers |
| `--provider STR` | str | `auto` | Execution provider |
| `--verbose / -v` | flag | off | Debug logging |

**Output:**
- `.cache/index.sqlite3`: face vectors for all images in inputs/
- `.cache/logs/run-<timestamp>-<pid>.log`: log file
- Console summary table: counts per status, elapsed time, images/sec, cache hit rate

**Example:**
```bash
uv run photos-search scan
uv run photos-search scan --workers 2 --max-side 1280
```

---

### `photos-search match [OPTIONS]`

**Purpose:** Re-match from cache only; no image decoding or model sessions; instant re-tuning.

**Flags:**

| Flag | Type | Default | Notes |
|------|------|---------|-------|
| `--refs PATH` | path | `refs` | Reference photos folder |
| `--inputs PATH` | path | `inputs` | Folder to search |
| `--outputs PATH` | path | `outputs` | Output folder |
| `--cache-dir PATH` | path | `.cache` | Cache folder |
| `--threshold FLOAT` | float | `0.45` | Match threshold |
| `--review-threshold FLOAT` | float | `0.35` | Review threshold |
| `--min-face-px INT` | int >= 0 | `40` | Min face side |
| `--det-size INT` | int | `640` | Detector input size (for fingerprint) |
| `--det-thresh FLOAT` | float | `0.5` | Detector threshold (for fingerprint) |
| `--max-side INT` | int >= 320 | `1920` | Decode long side (for fingerprint) |
| `--provider STR` | str | `auto` | Execution provider (for fingerprint) |
| `--export-mode STR` | str | `copy` | Export mode |
| `--prune-exports` / `--no-prune-exports` | flag | off | Allow stale cleanup to remove more than 50% of previous exports if needed |
| `--flip-augment` / `--no-flip-augment` | flag | `off` | (for fingerprint) |
| `--verbose / -v` | flag | off | Debug logging |

**Prerequisites:**
- Cache must exist (run `scan` or `run` first)
- Refs must be enrolled and unchanged

**Output:**
- `outputs/matched/`, `outputs/_review/`: results
- `outputs/report.csv`, `outputs/report.json`: report
- Console summary table

**Errors:**
- Exit 1: refs changed (run `enroll` first)
- Exit 1: cache missing (run `scan` or `run` first)
- Exit 1: models missing (run `run` first)

**Example:**
```bash
# Fast re-tune after scan
uv run photos-search match --threshold 0.50 --review-threshold 0.30

# Change export mode without re-scanning
uv run photos-search match --export-mode hardlink
```

---

### `photos-search evaluate [OPTIONS]`

**Purpose:** Score labelled positive and negative folders; sweep thresholds 0.20–0.70; recommend best thresholds.

**Flags:**

| Flag | Type | Default | Notes |
|------|------|---------|-------|
| `--positives PATH` | path | `eval/positive` | Folder of photos containing the owner |
| `--negatives PATH` | path | `eval/negative` | Folder of photos without the owner |
| `--json PATH` | path | none | Optional: write sweep table and recommendation as JSON |
| `--refs PATH` | path | `refs` | Reference photos folder |
| `--cache-dir PATH` | path | `.cache` | Cache folder |
| `--det-size INT` | int | `640` | Detector input size |
| `--det-thresh FLOAT` | float | `0.5` | Detector threshold |
| `--max-side INT` | int >= 320 | `1920` | Decode long side limit |
| `--batch-size INT` | int (1–256) | `32` | Recognizer batch size |
| `--workers INT` | int >= 0 | auto | Decode workers |
| `--provider STR` | str | `auto` | Execution provider |
| `--min-face-px INT` | int >= 0 | `40` | Min face side |
| `--flip-augment` / `--no-flip-augment` | flag | `off` | Gallery mode |
| `--verbose / -v` | flag | off | Debug logging |

**Output:**
- Console table: for each threshold 0.20–0.70 (step 0.01), counts of TP/FP/FN at that threshold, precision, recall, F1
- Recommendation line: suggested match threshold (best recall with precision >= 0.98) and review threshold (lowest threshold with precision >= 0.80)
- If `--json` is given, also writes detailed JSON

**Example:**
```bash
# Requires positive/ and negative/ folders populated
mkdir -p eval/positive eval/negative
# ... add ~30+ photos of you to eval/positive/
# ... add ~100+ photos without you to eval/negative/
uv run photos-search evaluate --json outputs/eval.json
```

---

### `photos-search bench [OPTIONS]`

**Purpose:** Benchmark indexing pipeline; measure throughput, per-stage timings, and memory.

**Flags:**

| Flag | Type | Default | Notes |
|------|------|---------|-------|
| `--limit INT` | int >= 1 | all | Only benchmark the first N inputs |
| `--repeat INT` | int >= 1 | 1 | Number of cold runs to time |
| `--warm` | flag | off | Also time a cached `match` run |
| `--refs PATH` | path | `refs` | Reference photos folder |
| `--inputs PATH` | path | `inputs` | Folder to search |
| `--cache-dir PATH` | path | `.cache` | Cache folder (temporary bench cache created here) |
| `--det-size INT` | int | `640` | Detector input size |
| `--det-thresh FLOAT` | float | `0.5` | Detector threshold |
| `--max-side INT` | int >= 320 | `1920` | Decode long side limit |
| `--batch-size INT` | int (1–256) | `32` | Recognizer batch size |
| `--workers INT` | int >= 0 | auto | Decode workers |
| `--provider STR` | str | `auto` | Execution provider |
| `--min-face-px INT` | int >= 0 | `40` | Min face side |
| `--verbose / -v` | flag | off | Debug logging |

**Output:**
- Console table: per-stage timings (decode, detect, align, embed, write, match, export), images/sec, peak RSS
- If `--warm`: also report cached match time
- Temporary cache at `<cache_dir>/bench-<pid>/` is deleted after the run

**Example:**
```bash
uv run photos-search bench
uv run photos-search bench --limit 100 --repeat 3 --warm
```

---

### `photos-search doctor [OPTIONS]`

**Purpose:** Report environment, ONNX providers, models, fingerprint, and cache stats.

**Flags:**

| Flag | Type | Default | Notes |
|------|------|---------|-------|
| `--cache-dir PATH` | path | `.cache` | Cache folder |
| `--det-size INT` | int | `640` | Detector input size (for fingerprint) |
| `--det-thresh FLOAT` | float | `0.5` | Detector threshold (for fingerprint) |
| `--max-side INT` | int >= 320 | `1920` | Decode long side (for fingerprint) |
| `--batch-size INT` | int (1–256) | `32` | Recognizer batch size (for fingerprint) |
| `--provider STR` | str | `auto` | Execution provider (for fingerprint) |
| `--verbose / -v` | flag | off | Debug logging |

**Output:**
- Console report: OS, arch, Python version, package versions (onnxruntime, insightface, numpy, cv2, PIL)
- Available ONNX providers
- Effective providers for detector and recognizer
- Model paths and file sizes
- PIPELINE_VERSION and current model fingerprint
- Cache stats (rows per table, stale rows, total size)

**Exit codes:**
- 0: success
- 1: models missing or no session can be created

**Example:**
```bash
uv run photos-search doctor
uv run photos-search doctor --verbose
```

---

### `photos-search cache clear [OPTIONS]`

**Purpose:** Delete all cached images, faces, and refs (all fingerprints); VACUUM database.

**Flags:**

| Flag | Type | Default | Notes |
|------|------|---------|-------|
| `--cache-dir PATH` | path | `.cache` | Cache folder |
| `--yes / -y` | flag | off | Skip confirmation prompt |
| `--verbose / -v` | flag | off | Debug logging |

**Behavior:**
- Prompts for confirmation unless `--yes` is given
- Deletes all rows from `images`, `faces`, and `refs` tables (all fingerprints)
- Runs SQLite VACUUM to reclaim space
- `.cache/index.sqlite3` structure remains; new cache rows are created on the next run

**Example:**
```bash
uv run photos-search cache clear
uv run photos-search cache clear --yes
```

---

## Config file format (`photos-search.toml`)

Create this file in the current working directory to set default settings. All fields are optional.

```toml
# Paths (relative to cwd or absolute; ~ expands to home directory)
refs = "refs"
inputs = "~/Pictures"
outputs = "outputs"
cache_dir = ".cache"

# Thresholds
threshold = 0.45
review_threshold = 0.35

# Face filtering and tuning
min_face_px = 40
det_size = 640
det_thresh = 0.5
max_side = 1920
flip_augment = false

# Performance
batch_size = 32
workers = 6

# Export and providers
export_mode = "copy"
provider = "auto"
prune_exports = false

# Logging
verbose = false
```

**Rules:**
- Unknown keys cause a fatal error
- All types are validated (path strings, numbers, booleans)
- CLI flags override TOML settings
- TOML settings override built-in defaults

---

## Default settings

| Setting | Default | Valid range |
|---------|---------|-------------|
| `refs` | `refs` | any readable folder path |
| `inputs` | `inputs` | any readable folder path |
| `outputs` | `outputs` | any writable folder path |
| `cache_dir` | `.cache` | any writable folder path |
| `threshold` | `0.45` | 0 < x <= 1 |
| `review_threshold` | `0.35` | 0 < x <= threshold |
| `min_face_px` | `40` | >= 0 |
| `det_size` | `640` | one of: 320, 480, 640, 800, 960, 1024, 1280 |
| `det_thresh` | `0.5` | 0 < x < 1 |
| `max_side` | `1920` | >= 320 |
| `batch_size` | `32` | 1–256 |
| `workers` | auto | >= 0; default: max(1, min(8, cpu_count - 2)) |
| `provider` | `auto` | `auto`, `coreml`, `cuda`, `cpu` |
| `export_mode` | `copy` | `copy`, `hardlink`, `symlink` |
| `prune_exports` | `false` | `true`, `false` |
| `flip_augment` | `false` | `true`, `false` |
| `verbose` | `false` | `true`, `false` |
