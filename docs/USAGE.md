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

## Google Drive

Search a public Google Drive folder or file without downloading it first. Matched photos are exported, everything is cached locally, and re-runs are instant.

### Create a free API key

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create or select a project
3. Go to **APIs & Services** → **Library**
4. Search for and enable **Google Drive API**
5. Go to **APIs & Services** → **Credentials**
6. Click **Create Credentials** → **API Key**
7. (Optional but recommended) Click the new key and restrict it:
   - **API restrictions:** Select "Google Drive API" only
   - **Application restrictions:** Select "None" or add your IP/hostname
8. Copy the API key

**No billing or credit card required.** The Google Drive API is free for normal use and has a generous quota (10 requests per second per key).

### Where to put the API key

Set the environment variable `PHOTOS_SEARCH_DRIVE_API_KEY`:

```bash
export PHOTOS_SEARCH_DRIVE_API_KEY="AIza..."
uv run photos-search run --drive "https://drive.google.com/drive/folders/<id>?usp=sharing"
```

Or create a `.env` file in the directory you run the command from:

```bash
# .env (git-ignored, never commit this)
PHOTOS_SEARCH_DRIVE_API_KEY=AIza...
```

The environment variable takes precedence over `.env`. Never commit the API key or the `.env` file. Use `uv run photos-search doctor` to check if a key is configured (it shows only whether a key exists, never the value).

### Supported link formats

| Link | Supported |
|------|-----------|
| `https://drive.google.com/drive/folders/<id>` | Yes (folder) |
| `https://drive.google.com/drive/folders/<id>?usp=sharing` | Yes (folder, `usp` ignored) |
| `https://drive.google.com/drive/folders/<id>?resourcekey=0-abc` | Yes (folder + resource key for old shared links) |
| `https://drive.google.com/drive/u/<n>/folders/<id>` | Yes (folder) |
| `https://drive.google.com/file/d/<id>/view` | Yes (single file) |
| `https://drive.google.com/file/d/<id>/view?usp=sharing` | Yes (single file) |
| `https://drive.google.com/open?id=<id>` | Yes (folder or file; resolved automatically) |
| `https://drive.google.com/uc?id=<id>&export=download` | Yes (single file) |
| `<id>` (bare id, 10+ alphanumeric characters) | Yes (resolved automatically) |
| `https://photos.google.com/...` | **No** (use the Google Drive share link instead) |
| `https://docs.google.com/...` (Docs/Sheets/Slides) | **No** (not images) |

**Resource keys:** Links shared before 2021 include a `resourcekey` parameter. They work with or without it; include it for better reliability on old links.

### Commands

#### `photos-search run --drive URL`

Full workflow: enroll refs, scan the Drive folder and local `inputs/`, match, and export results. Repeatable (use multiple `--drive` arguments for multiple folders).

```bash
uv run photos-search run --drive "https://drive.google.com/drive/folders/1XyZ..."
uv run photos-search run --drive URL1 --drive URL2 --inputs ~/Pictures
uv run photos-search run --drive URL --threshold 0.50
```

Behavior:
- If `--inputs` is not explicitly set and `inputs/` does not exist: Drive-only run (local scan is skipped with an info message)
- If `--inputs` is explicitly set but missing: fatal error (same as local behavior)
- Results are exported to `outputs/matched/drive/<folder>__<id>/<path>` and `outputs/_review/drive/...`
- Local and Drive exports are separate namespaces and never interfere
- Cache is incremental: unchanged Drive files are never re-downloaded

#### `photos-search scan --drive URL`

Index a Drive folder only (no matching, no export). Use this to pre-cache before running `match`.

```bash
uv run photos-search scan --drive URL
```

#### `photos-search match --drive URL`

Re-match Drive results from cache only. No network calls to Google Drive for downloads, only for list-since-last-run checks if needed. If a key is configured, matched/review results are exported; if no key is available, results are report-only.

```bash
uv run photos-search match --drive URL --threshold 0.50
```

#### `photos-search drive ls URL`

List a Drive folder or file without caching or downloading. Shows folder structure, image count, skipped items, and completeness.

```bash
uv run photos-search drive ls "https://drive.google.com/drive/folders/1XyZ..."
uv run photos-search drive ls URL --json
```

Output: folder name, kind (folder or file), total images, total size, skipped items by reason, listing errors, and whether the listing was complete. Use `--json` for JSON output. Exit code 0 if complete, 2 if incomplete, 1 on error.

#### Drive-specific flags

| Flag | Type | Default | Note |
|------|------|---------|------|
| `--drive URL` | string | none | Public Google Drive link (repeatable) |
| `--drive-concurrency N` | int (1–32) | 8 | Parallel downloads (higher = faster, uses more bandwidth) |
| `--drive-max-files N` | int (≥ 0) | 0 | Stop after N images per folder (0 = unlimited) |
| `--drive-max-depth N` | int (0–1000) | 100 | Folder nesting levels to explore (0 = root only) |
| `--drive-timeout SECONDS` | float (0.5–20) | 20 | Google Drive request timeout |

All flags work with `run`, `scan`, `match`, and `drive ls`. They can be set in `.toml` under `[drive]` (see below).

### Config file (`photos-search.toml`)

```toml
[drive]
concurrency = 8
max_files = 0
max_depth = 100
timeout_s = 20.0
```

CLI flags override the `[drive]` table, which overrides defaults. The API key is **never** stored in `photos-search.toml`; use an environment variable or `.env` file only.

### Output layout

Drive results go to `outputs/matched/drive/<folder>__<short_id>/...` and `outputs/_review/drive/...`, where `<folder>__<short_id>` is the folder name plus the first 8 characters of its id (to prevent collisions when searching multiple Drive folders).

Example:
```
outputs/
  matched/
    drive/
      Wedding__1XyZabcd/
        Day1/
          photo.jpg
        Day2/
          photo.jpg
  _review/
    drive/
      Wedding__1XyZabcd/
        ...
  .drive/
    1XyZabcd....json  (per-root manifest, for incremental updates)
  report.csv
  report.json
```

Folder structure from Drive is preserved under the root dir. File names with `/`, spaces, emoji, Thai, and other Unicode are supported. Duplicate names in the same folder are disambiguated with a short id suffix (e.g., `photo__1ABC.jpg` and `photo__2XYZ.jpg`).

**Hardlink and symlink modes:** `--export-mode hardlink` and `--export-mode symlink` fall back to copy for Drive files (stored as "copy-fallback" in the manifest) because hardlinks and symlinks cannot cross the local-to-Google boundary.

### Re-runs and cleanup

**Incremental:** When you run `photos-search run --drive URL` again:
- Unchanged files (same Drive id, same modification time or md5) are never re-downloaded
- Changed files are re-downloaded and re-analyzed
- New files are downloaded and analyzed
- Deleted or inaccessible files are kept in exports (not deleted) but marked in the report

**Cleanup:** Exports are only deleted when:
1. A complete listing was fetched in this run (not from the cache)
2. The file no longer matches the current thresholds
3. The file is still accessible on Drive

If a listing is incomplete (due to network error, timeout, or hitting the `--drive-max-files` limit), cleanup is skipped for that Drive folder (to avoid accidental deletion). Use `uv run photos-search cache clear` to reset when done.

### Report columns

When Drive sources are included, the report has four additional columns:

| Column | Value | Note |
|--------|-------|------|
| `source_kind` | `local` or `drive` | Where the photo came from |
| `source_id` | `/path` or `drive:<id>` | Local path or Drive file id |
| `web_link` | URL or empty | Google Drive link to view/download the file |
| `error_reason` | reason or empty | `decode_failed`, `not_indexed`, `download_disabled`, `download_quota_exceeded`, etc. |

Local-only reports are unchanged (these columns don't appear).

### Limits

- **Public links only.** The API key can only access photos shared as "Anyone with the link" or files in public folders.
- **Owner-disabled downloads.** Some files have downloads disabled by the owner; they are skipped with error `download_disabled`.
- **Quotas.** Google Drive API has quotas: 10 requests per second per key, 1 TB per day per project. Normal use (a few thousand photos) uses less than 1% of the daily quota. Rate-limiting is automatic with exponential backoff; if you hit a limit, wait a few hours.
- **Google-native files.** Google Docs, Sheets, Slides, and other Google-native files are skipped (they cannot be downloaded as images).
- **File size cap.** Individual files larger than 200 MB are skipped by default (configurable in code, not via CLI). The in-flight byte budget is 512 MB (all downloads in progress combined).

### Privacy

- **Local processing only:** Images are never sent to Google; they are downloaded locally to `~/.cache/photos-search/` and processed on your machine.
- **Face embeddings:** Embeddings of faces in Drive photos, and other people's file names and Drive links, are stored in the local `.cache/` database. They are not sent to Google or any external service.
- **Report links:** The `web_link` column in `report.csv` and `report.json` includes Google Drive links and may include resource keys. Treat reports as private documents.
- **Cache cleanup:** When you are done, run `uv run photos-search cache clear` to delete all cached embeddings and Drive metadata. This is optional but recommended for shared machines or sensitive folders.

### Troubleshooting

#### No Google Drive API key configured

**Error:** `no Google Drive API key configured; set PHOTOS_SEARCH_DRIVE_API_KEY in the environment or in a .env file`

**Cause:** The environment variable and `.env` file are both missing or empty.

**Fix:** Set `PHOTOS_SEARCH_DRIVE_API_KEY` in your shell or create a `.env` file (see "Where to put the API key" above).

#### The Google Drive API key is not valid

**Error:** `the Google Drive API key is not valid; check for typos or create a new key`

**Cause:** The key is malformed or has been deleted/revoked.

**Fix:** Check for typos, or create a new API key in the Google Cloud Console (see "Create a free API key" above).

#### The Google Drive API is not enabled

**Error:** `the Google Drive API is not enabled for the key's Cloud project; enable 'Google Drive API' in the Google Cloud console and retry in a few minutes`

**Cause:** The API is disabled in the Google Cloud project.

**Fix:** Go to Google Cloud Console → APIs & Services → Library → search for "Google Drive API" → click "Enable". Wait a few minutes for the change to propagate.

#### The API key is restricted

**Error:** `the API key is restricted and does not allow the Google Drive API (or this machine); edit the key's API restrictions to include the Google Drive API`

**Cause:** The key has API restrictions or application restrictions that exclude Google Drive or your IP.

**Fix:** Go to Google Cloud Console → APIs & Services → Credentials → click the key → under "API restrictions" select "Google Drive API only" (or "Unrestricted").

#### Not found or access denied

**Error:** `not found: check that the link is correct and shared as 'Anyone with the link'`

**Error:** `access denied: the item is not shared as 'Anyone with the link'`

**Cause:** The link is wrong, the file/folder has been deleted, or it is not shared publicly.

**Fix:** Double-check the link, ensure it is shared as "Anyone with the link" (not "Private" or "Specific people"), and try again.

#### The owner has disabled downloads

**Error:** `the owner has disabled downloads for this file`

**Cause:** The file owner has restricted downloading.

**Fix:** You cannot download this file with the API. Contact the owner if you need access.

#### Daily API quota is used up

**Error:** `the daily Google API quota for this key's project is used up; try again tomorrow`

**Cause:** You have made too many API requests today (the daily quota is about 1 TB per project, but check your actual quota in Google Cloud Console).

**Fix:** Wait until tomorrow for the quota to reset. Alternatively, create a new API key in a different project.

#### Google's download quota is exceeded for a file

**Error:** `Google's download quota for this file is exceeded; try again in a few hours`

**Cause:** Too many users have downloaded this file recently.

**Fix:** Try again in a few hours. If it persists, ask the file owner to check Drive's quotas.

#### Google Drive kept rate-limiting requests

**Error:** `Google Drive kept rate-limiting requests after several retries; try again later or lower --drive-concurrency`

**Cause:** Your IP or key is hitting the API rate limit.

**Fix:** Wait a few minutes and try again. Alternatively, lower `--drive-concurrency` (default 8) to reduce request rate, or wait during off-peak hours.

#### Google Drive returned server errors

**Error:** `Google Drive returned server errors after several retries`

**Cause:** Google Drive is having temporary issues.

**Fix:** Wait a few minutes and try again.

#### Cannot reach Google Drive (offline or DNS failure)

**Error:** `cannot reach Google Drive (offline or DNS/connection failure)`

**Cause:** No internet connection or DNS is not resolving.

**Fix:** Check your internet connection and DNS settings.

#### Google Drive did not respond in time

**Error:** `Google Drive did not respond in time (raise --drive-timeout)`

**Cause:** The network is slow or Google Drive is slow.

**Fix:** Try again later, or lower `--drive-concurrency` so each download gets more bandwidth. `--drive-timeout` is the per-request timeout; it defaults to its maximum (20 seconds), so it cannot be raised further.

#### Outputs folder is locked

**Error:** `another photos-search process is exporting Google Drive files into <outputs>; wait for it to finish (lock: <outputs>/.drive/.lock)`

**Cause:** Two runs are exporting Drive files into the same outputs folder at the same time. Only one may write there at once, so neither deletes the other's in-progress downloads.

**Fix:** Wait for the other run to finish. The lock is released automatically when that process exits, even after a crash, so there is no stale lock file to delete.

#### Cache is busy

**Error:** `cache is busy/locked; is another photos-search running? (...)`

**Cause:** Another `photos-search` process is writing to the same cache.

**Fix:** Wait for the other process to finish, or close it.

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

# Google Drive (optional)
[drive]
concurrency = 8
max_files = 0
max_depth = 100
timeout_s = 20.0
```

**Rules:**
- Unknown keys cause a fatal error
- All types are validated (path strings, numbers, booleans)
- CLI flags override TOML settings
- TOML settings override built-in defaults
- The API key is never stored in TOML; use an environment variable or `.env` file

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
