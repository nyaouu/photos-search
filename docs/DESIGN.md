# photos-search design

Status: **frozen at the end of Phase 2** (revision 2, after design review). The shared interfaces
live in `src/photos_search/types.py`. Changing `types.py` or any signature in
[Module APIs](#9-module-apis) requires an ADR in `docs/DECISIONS.md`.

Binding spec: `BUILD_PROMPT.md` §1, §3, §5. Verified environment and API facts: `CLAUDE.md`.

Measured facts that shaped this revision (orchestrator, this machine):
- CoreML recompiles the recognizer whenever the input batch shape changes (2–7 s each) and keeps
  only the most recent shape. Same shape repeated: batch 16 = 24 ms, batch 64 = 98 ms.
  → the recognizer always runs at one fixed batch size (§2.6, ADR-013).
- CoreML vs CPU embedding cosine ≥ 0.9974: small but non-zero drift.
  → the effective providers are part of the model fingerprint (§3.5, ADR-014).

---

## 1. Overview

```
refs/   ──► enroll ──► refs table ──► Gallery (R×512) ──────────────────┐
inputs/ ──► scan ──► prune_missing ──► split_fresh ──► pipeline ──► SQLite cache
                                                                         │
                         load_face_matrix(current records) ◄─────────────┘
                                   │
                                   ▼
                     matcher ──► export + reports
```

- `run` = enroll (cached) + scan (incremental) + **match via `load_face_matrix`** + export.
- `match` = the same match + export step alone. It never decodes and never creates ORT sessions.
  If refs changed since they were enrolled, it fails with a clear message (§6.5, ADR-008).
- `run` never matches from in-memory pipeline results. It always reloads from the cache through
  the same `load_face_matrix` → `match_images` → `write_reports` path that `match` uses, so both
  commands produce byte-identical reports.

### 1.1 Data flow (Mermaid)

```mermaid
flowchart LR
    subgraph CLI["cli.py (main thread)"]
        CFG["config.load_settings<br/>flags > toml > defaults<br/>paths resolved + nesting check"]
    end

    REFS[("refs/")] --> SCANR["imageio.scan_images"]
    INPUTS[("inputs/")] --> SCANI["imageio.scan_images"]

    SCANR --> ENR["enroll.enroll_refs<br/>largest face, quality, flip"]
    ENR <--> REFT[("refs table")]
    REFT --> GAL["enroll.build_gallery<br/>Gallery R×512"]

    SCANI --> PRUNE["index.prune_missing"]
    PRUNE --> SPLIT{"index.split_fresh"}
    SPLIT -- todo --> FEED

    subgraph PIPE["pipeline.index_records (workers > 0)"]
        FEED["feeder thread<br/>semaphore 2×workers<br/>owns pool shutdown"] --> DEC["decode pool<br/>ThreadPoolExecutor(workers)<br/>imageio.decode_image"]
        DEC -- "decoded_q (max 2×workers)" --> INF["inference thread<br/>detect → align → EmbedBatcher<br/>fixed-batch embed"]
        INF -- "write_q (max 4×batch_size)" --> WR["cache-writer thread<br/>index.put_many per ≤64 images"]
    end

    WR --> DB[("SQLite WAL<br/>.cache/index.sqlite3<br/>images · faces · refs · meta")]
    SPLIT -- "fresh (already in DB)" --> DB
    DB --> LOAD["index.load_face_matrix<br/>current records only<br/>FaceMatrix F×512"]
    LOAD --> MATCH["matcher.match_images<br/>one matmul F×R"]
    GAL --> MATCH
    MATCH --> EXP["export.export_results<br/>matched/ _review/ + manifest"]
    MATCH --> REP["export.write_reports<br/>report.csv · report.json (atomic)"]
    EXP --> OUT[("outputs/")]
    REP --> OUT
```

### 1.2 Module map and owners

| Module | Owner | Depends on |
|---|---|---|
| `types.py` | architect | stdlib, numpy |
| `engine.py` | vision-engineer | types, insightface, onnxruntime, cv2 |
| `imageio.py` | vision-engineer | types, PIL, pillow_heif, cv2 |
| `enroll.py` | vision-engineer | types, imageio (decode), engine via `EngineProtocol` |
| `config.py` | pipeline-engineer | stdlib (`tomllib`) |
| `index.py` | pipeline-engineer | types, sqlite3 |
| `pipeline.py` | pipeline-engineer | types, imageio.decode_image, `EngineProtocol`, `IndexProtocol` |
| `matcher.py` | pipeline-engineer | types, numpy |
| `export.py` | pipeline-engineer | types, stdlib |
| `cli.py` | pipeline-engineer | everything |

Rule: `pipeline`, `matcher`, `index`, `export` never import `engine` or `enroll` directly; they take
`EngineProtocol` / `Gallery` arguments. Only `cli.py` wires concrete classes. This lets the two
engineers work in parallel and lets tests use fakes.

---

## 2. Pipeline

### 2.1 Stages

| # | Stage | Runs on | Input → output | Notes |
|---|---|---|---|---|
| 0 | scanner | main thread | root → `list[ImageRecord]` | `os.scandir` walk + `stat`; sorted by `rel_path` |
| 1 | prune + split | main thread | records → `(fresh, todo)` | `prune_missing` then one lookup (`split_fresh`) |
| 2 | feeder | feeder thread | `todo` → submits decode jobs | acquires `inflight` semaphore (polling) before each submit |
| 3 | decode | `ThreadPoolExecutor(max_workers=workers)` | `ImageRecord` → `DecodeResult` | PIL/cv2 release the GIL; the job puts its result into `decoded_q` (polling) |
| 4 | detect | inference thread | `DecodedImage` → `list[Detection]` | SCRFD at fixed `det_size` |
| 5 | align | inference thread | detections → 112×112 crops | `norm_crop` in decoded coordinates |
| 6 | recognize (batched) | inference thread | crops of many images → `(N,512)` | flush policy §2.6; engine pads to fixed batch |
| 7 | cache writer | writer thread | `ImageFaces` → SQLite | one transaction per ≤ 64 images or per 1.0 s, whichever first |

### 2.2 Threading model (workers > 0)

Constants in `pipeline.py`: `POLL_S = 0.1`, `IDLE_FLUSH_S = 0.05`, `WRITE_BATCH_IMAGES = 64`,
`WRITE_MAX_DELAY_S = 1.0`, `JOIN_TIMEOUT_S = 30.0`, `MAX_PENDING_IMAGES = 64`.

Shared state: `stop_event: threading.Event` (a stop request: Ctrl+C or a thread error),
`decode_done` and `infer_done` (`threading.Event`, "upstream finished"), and
`errors: list[BaseException]` behind a lock.

**Deadlock-freedom rule.** No thread ever blocks without a timeout. Every `Semaphore.acquire`,
`Queue.put`, and `Queue.get` uses `timeout=POLL_S` (or `IDLE_FLUSH_S`) in a loop that re-checks
`stop_event` on every timeout. End-of-stream is signalled with an **Event set in a `finally`
block** (the `_DONE` signal), never with an in-queue sentinel that might itself block on a full
queue. A consumer finishes when `upstream_done.is_set()` and its queue is empty, or when
`stop_event` is set.

Each thread body looks like:

```python
def _thread_main(...):
    try:
        ...                                # stage loop
    except BaseException as exc:           # includes errors raised by engine/index
        with errors_lock: errors.append(exc)
        stop_event.set()
    finally:
        my_done_event.set()                # _DONE downstream, always
```

- **Main thread** (inside `index_records`): scans have already happened. Starts the three threads
  below, then loops `for t in threads: t.join(POLL_S)` while any is alive, calling `progress`.
  It is the only thread that receives `KeyboardInterrupt`: it catches it, sets `stop_event`, and
  keeps joining (up to `JOIN_TIMEOUT_S`). A second `KeyboardInterrupt` during that join is
  re-raised. After the joins, if `errors` is non-empty, it re-raises `errors[0]` (wrapped in
  `PipelineError` with the original as `__cause__`). Otherwise it returns `PipelineStats`, with
  `interrupted = stop_event.is_set()`.
- **Feeder thread** (1): **the only owner of the decode pool.** It creates the
  `ThreadPoolExecutor(max_workers=workers, thread_name_prefix="decode")`. For each record it
  polls `inflight.acquire(timeout=POLL_S)` until it gets a permit or sees `stop_event`, then calls
  `pool.submit(_decode_job, record)`. `inflight` is a `threading.Semaphore(2 × workers)`.
  In `finally` it calls `pool.shutdown(wait=True, cancel_futures=stop_event.is_set())` and then
  sets `decode_done`.
- **`_decode_job(record)`** (pool threads):
  1. If `stop_event` is set, it releases its permit and returns.
  2. Otherwise it calls `imageio.decode_image(record, max_side)`. A defensive
     `except BaseException` turns anything that escapes into `DecodeFailure`.
  3. It polls `decoded_q.put(result, timeout=POLL_S)`. If `stop_event` becomes set, it drops the
     result and releases its permit.
  Permits for futures cancelled by `shutdown` are never released. That is harmless, because
  nothing waits on the semaphore after a stop.
- **Inference thread** (exactly 1): the only caller of the engine.
  1. `item = decoded_q.get(timeout=IDLE_FLUSH_S if batcher has pending work else POLL_S)`.
  2. When it gets an item: `inflight.release()`.
     - A `DecodeFailure` goes to `batcher.add_failure(...)`.
     - A `DecodedImage` goes through `detect_and_align` and then `batcher.add(...)`.
     - If `batcher.n_crops >= batch_size` or `batcher.n_images >= MAX_PENDING_IMAGES`, it
       flushes.
  3. On `queue.Empty`:
     - Pending work and no new image for `IDLE_FLUSH_S` → it flushes.
     - `decode_done` set and the queue empty → it does a final flush and exits the loop.
  4. Flushing: the `ImageFaces` from `batcher.flush()` go onto `write_q`, using the polling put.
  5. On `stop_event`, it **does not flush** the partial batch (those images stay todo). It
     **drains** `decoded_q` with `get_nowait()` until empty, releasing one permit per item, then
     exits.
  6. `finally`: it sets `infer_done`.
- **Cache-writer thread** (exactly 1): the only thread that writes SQLite. It collects `ImageFaces`
  from `write_q` (`get(timeout=POLL_S)`) into a list. It calls `index.put_many(batch)` when:
  - the list reaches `WRITE_BATCH_IMAGES`, or
  - `WRITE_MAX_DELAY_S` has passed since the first item, or
  - `infer_done` is set and `write_q` is empty.
  On `stop_event` it drains `write_q` with `get_nowait()` and commits what it has. Those images are
  complete, so committing them is safe. Then it exits. If `put_many` raises, the transaction was
  rolled back (§3.2); the error is recorded, `stop_event` is set, and the thread exits.

Why this shape: ONNX Runtime sessions are thread-safe, but CoreML gains nothing from concurrent
`Run` calls, and the recognizer needs full fixed-size batches. SQLite has one writer at a time
anyway. See ADR-003 and ADR-016.

### 2.3 Queue sizes and memory bound

| Buffer | Bound | Worst-case memory (1920 max side) |
|---|---|---|
| in-flight decodes (semaphore) | `2 × workers` (16 at workers=8) | covers pool + `decoded_q` |
| `decoded_q` | `maxsize = 2 × workers` | 16 × 1920×1440×3 ≈ 133 MB |
| decoding originals (PIL buffers) | `workers` | JPEG `draft` keeps it at ≤ 2× the target size. Large non-JPEG images decode under imageio's big-image semaphore (2), so ≤ 2 × 150 MB. |
| `EmbedBatcher` | `batch_size` crops + the faces of one image, and ≤ `MAX_PENDING_IMAGES` pending images | 32 × 37 KB + ≤ 64 pending images (released at flush) |
| padded recognizer input | `batch_size` × 112×112×3 | < 2 MB |
| `write_q` | `maxsize = 4 × batch_size` `ImageFaces` | ~2 KB per face → < 1 MB |

Memory therefore does not depend on the number of inputs. `todo` is a list of `ImageRecord`,
about 200 B each, so 100k files take about 20 MB.

### 2.4 Sequential mode (`workers == 0`)

Used by the Phase 3 MVP, by unit tests, and for debugging. It uses the same stage functions and
the same `EmbedBatcher`, with no threads:

```python
stop = stop_event or threading.Event()
pending_out: list[ImageFaces] = []
try:
    for record in todo:
        if stop.is_set():
            break
        result = decode_image(record, max_side)
        if isinstance(result, DecodeFailure):
            batcher.add_failure(result)
        else:
            batcher.add(result, *detect_and_align(engine, result))
        if batcher.n_crops >= batch_size or batcher.n_images >= MAX_PENDING_IMAGES:
            pending_out += batcher.flush()
        if len(pending_out) >= WRITE_BATCH_IMAGES:
            index.put_many(pending_out)
            pending_out.clear()
    else:
        pending_out += batcher.flush()      # end of input: final flush
except KeyboardInterrupt:
    stop.set()                              # partial batch discarded (stays todo)
finally:
    if pending_out:
        index.put_many(pending_out)         # complete images only
```

The results are the same as in threaded mode: the same rows and the same face order. Embeddings
are also identical, because the recognizer always runs at the same padded batch shape
(§2.6). Batch composition can still cause ≤ 1e-5 noise, so tests compare with `atol=1e-4`.

### 2.5 Stage timings

Every stage adds its busy time, measured with `time.perf_counter()`, to `PipelineStats.stage_s`.
The keys are:
- `decode` (summed across workers)
- `detect`
- `align`
- `embed`
- `write`

`bench` also reports `match` and `export`, measured in `cli.py`.

Inference-thread utilization = `(detect + align + embed) / elapsed_s`. The Phase 6 target is ≥ 0.8.

### 2.6 Recognizer batching: fixed shape and flush policy

- **Fixed shape (required).**
  - `FaceEngine.embed(crops)` splits the input into chunks of exactly
    `engine.batch_size` (= `Settings.batch_size`, default 32).
  - It pads the last chunk with zero crops (`np.zeros((112,112,3), uint8)`) and runs
    `rec.get_feat` on each full chunk.
  - It keeps only the first `len(crops)` output rows, then L2-normalizes them.
  - The recognizer therefore sees exactly one input shape per process, so CoreML compiles once.
    The compile happens in `warmup()`, and the compiled model is cached across runs.
- **Flush policy** (inference thread): flush when
  1. pending crops ≥ `batch_size`, or
  2. no new decoded image has arrived for `IDLE_FLUSH_S` (50 ms) and there is pending work, or
  3. the number of pending images (`batcher.n_images`, including failures and faceless images)
     reaches `MAX_PENDING_IMAGES` (64), or
  4. the end of input is reached.

  Rule 3 is a **final-review fix**. Without it, a long run of faceless or failed images arriving
  faster than 50 ms apart never reaches `batch_size` crops. Those images then stay uncommitted,
  and their decoded arrays pile up in the batcher. The cap commits them promptly and bounds the
  batcher's memory. A flush with zero crops runs no model.
  Padding makes small flushes cheap: a batch of 32 takes about 24–50 ms, with no recompile.
- **Enrollment** uses the same engine, so the 2 crops per ref (plain + flipped) are padded to the
  same shape.
- **Changing `--batch-size`** costs a single recompile at warmup. `bench` sweeps pay it once per
  value, before timing starts.
- **Detector**: SCRFD runs at a fixed `(det_size, det_size)` and is created with
  `_coreml_detector_input_size=(det_size, det_size)`, so it also has one static shape.

---

## 3. Cache

### 3.1 Location

The cache is `<cache_dir>/index.sqlite3`, by default `.cache/index.sqlite3`.
- `cache_dir` is resolved to an absolute path at config load and created on demand.
- Logs go to `<cache_dir>/logs/run-<YYYYmmdd-HHMMSS>-<pid>.log`. The PID keeps concurrent runs
  that start in the same second from sharing a file.
- `bench` uses a temporary cache at `<cache_dir>/bench-<pid>/index.sqlite3` and removes that
  directory in a `finally` block.

### 3.2 Connection settings

```
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;      -- durable at checkpoint; each txn still atomic
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;
```

Each `FaceIndex` has one `sqlite3.Connection`:
- opened with `check_same_thread=False` and `isolation_level=None` (explicit `BEGIN IMMEDIATE` /
  `COMMIT`);
- guarded by a `threading.Lock`.

During a pipeline run only the writer thread uses it. The main thread does not touch the index
between `split_fresh` and the joins. This is the only write connection in the process.

Every write method runs its transaction as:

```python
with self._lock:
    self._conn.execute("BEGIN IMMEDIATE")
    try:
        ...
        self._conn.execute("COMMIT")
    except BaseException:                 # includes KeyboardInterrupt
        self._conn.execute("ROLLBACK")
        raise
```

`close()` runs `PRAGMA wal_checkpoint(TRUNCATE)` and then closes the connection.

### 3.3 Schema DDL

```sql
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
-- rows: ('schema_version', '1'), ('created_at', ISO-8601), ('last_fingerprint', <16 hex>),
--       ('provider_tag:<auto|coreml|cuda|cpu>', 'det=coreml;rec=coreml')   (§3.5)

CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY,
    abs_path    TEXT    NOT NULL,             -- absolute, not symlink-resolved
    rel_path    TEXT    NOT NULL,             -- informational; matcher uses the current scan
    size        INTEGER NOT NULL,
    mtime_ns    INTEGER NOT NULL,
    fingerprint TEXT    NOT NULL,             -- model_fingerprint, 16 hex chars
    status      TEXT    NOT NULL CHECK (status IN ('ok', 'error')),
    width       INTEGER NOT NULL DEFAULT 0,   -- original oriented
    height      INTEGER NOT NULL DEFAULT 0,
    n_faces     INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    scanned_at  REAL    NOT NULL,             -- time.time()
    UNIQUE (abs_path, fingerprint)
);
CREATE INDEX IF NOT EXISTS images_fp ON images (fingerprint);

CREATE TABLE IF NOT EXISTS faces (
    image_id  INTEGER NOT NULL REFERENCES images (id) ON DELETE CASCADE,
    face_idx  INTEGER NOT NULL,               -- 0-based, det_score descending
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,  -- original coords
    det_score REAL NOT NULL,
    kps       BLOB NOT NULL,                  -- float32[5*2] little-endian, original coords
    embedding BLOB NOT NULL,                  -- float32[512] little-endian, L2-normalized
    PRIMARY KEY (image_id, face_idx)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS refs (
    id             INTEGER PRIMARY KEY,
    abs_path       TEXT    NOT NULL,
    rel_path       TEXT    NOT NULL,
    size           INTEGER NOT NULL,
    mtime_ns       INTEGER NOT NULL,
    fingerprint    TEXT    NOT NULL,
    n_faces        INTEGER NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,       -- chosen face, NULL when none
    det_score      REAL    NOT NULL,
    face_px        REAL    NOT NULL,
    embedding      BLOB,                      -- float32[512] or NULL
    flip_embedding BLOB,                      -- float32[512] or NULL
    quality_ok     INTEGER NOT NULL,          -- 0/1
    warnings       TEXT    NOT NULL,          -- JSON array of strings
    error          TEXT,
    enrolled_at    REAL    NOT NULL,
    UNIQUE (abs_path, fingerprint)
);
```

Blobs:
- Write with `arr.astype('<f4', copy=False).tobytes()`.
- Read with `np.frombuffer(blob, dtype='<f4')`.
- `load_face_matrix` joins all embedding blobs with `b"".join(...)` and does one
  `np.frombuffer(...).reshape(-1, 512)`, so it creates no per-row array objects.

### 3.4 Keys, lookup and invalidation

- **Cache key**: `(abs_path, size, mtime_ns, model_fingerprint)`.
- **Fresh**: a row with `(abs_path, fingerprint = current)` exists and its `size` and `mtime_ns`
  equal the current `stat`. Otherwise the record is **todo**.
- **Stale**: a row with the same `(abs_path, fingerprint)` but a different `size` or `mtime_ns`.
  `put_many` replaces it in the same transaction: it `DELETE`s the old `images` row (the delete
  cascades to its faces) and `INSERT`s the new one.
- **Fingerprint change**: all old rows become invisible, because every query filters on
  `fingerprint = ?`. They stay on disk until `cache clear`.
  `CacheStats.n_stale_rows` counts `images` + `refs` rows whose fingerprint is not the current one.
- **Missing files**: `run` and `scan` call `index.prune_missing(inputs_root, records)` right after
  the scan. It deletes `images` rows under **any** fingerprint whose `abs_path` starts with
  `str(inputs_root) + os.sep` and is not among the scanned records. Refs are handled the same way:
  `get_gallery` calls `prune_missing(refs_root, ref_records)`, which also prunes the `refs` table.
  Prefix matching uses `substr(abs_path, 1, length(?)) = ?`, not `LIKE`, so `%` and `_` in paths are
  safe. `match` does not prune; it is read-only apart from reports and exports. Exception: when
  the inputs scan finds 0 images, `run` stops before any pruning (§6.3.1 (e), ADR-023); `scan`
  still prunes.
- **`cache clear`**: deletes every row in `images`, `faces` and `refs` under all fingerprints,
  keeps `meta`, and runs `VACUUM`.
- **Cached errors**: an `error` row is fresh, so a corrupt file is not re-decoded on every run.
  Editing or replacing the file (new size or mtime) retries it; `cache clear` retries everything.
- **`refs`**: same key and rules.
- **Lookups touch only requested paths.**
  1. `split_fresh`, `load_face_matrix` and `load_refs` insert the requested records into a
     connection-local `TEMP TABLE want(pos INTEGER PRIMARY KEY, abs_path TEXT, size INTEGER,
     mtime_ns INTEGER)` with one `executemany`.
  2. They `JOIN` it against `images` (or `refs`) on `abs_path`, `fingerprint`, `size`, `mtime_ns`,
     which uses the `UNIQUE (abs_path, fingerprint)` index.
  3. `load_face_matrix` then joins `faces` and orders by `want.pos, face_idx`, so `face_image`
     already follows `records` order.
  4. They `DELETE FROM want` afterwards.
  The cache is never scanned in full, which keeps the cost proportional to the current inputs even
  when the cache holds other folders or old fingerprints.
- **Atomicity**: an image's `images` row and all its `faces` rows are written in the same
  transaction as the rest of its `put_many` batch. A crash or Ctrl+C can lose at most uncommitted
  batches, and never leaves an image with partial faces.

### 3.5 Model fingerprint

```
PIPELINE_VERSION = 1            # engine.py; bump when imageio or engine output changes
NMS_THRESH = 0.4                # engine.py; set explicitly on the detector

canonical = (f"v{PIPELINE_VERSION}|{det_sha256}|{rec_sha256}|{det_size}|{max_side}"
             f"|{det_thresh:.4f}|{NMS_THRESH:.4f}|{provider_tag}")
model_fingerprint = sha256(canonical.encode()).hexdigest()[:16]
```

The components are:
- `det_sha256` and `rec_sha256`: full sha256 hex digests of `det_10g.onnx` and `w600k_r50.onnx`.
- `provider_tag` = `"det=<ep>;rec=<ep>"`, where `<ep>` is `coreml`, `cuda` or `cpu`. It is the
  **effective** first provider of each session (`session.get_providers()[0]`), after any CoreML→CPU
  fallback. The cache never mixes embeddings from different providers (ADR-014).
- `PIPELINE_VERSION` must be bumped in the same PR as any change to decode (orientation, resize
  filter, color conversion, draft policy), detection post-processing, alignment, or embedding
  normalization or padding. The code reviewer checks this.

The following are **not** part of it, because they do not change what is stored:
- `min_face_px`, `threshold` and `review_threshold`: applied at match time.
- `flip_augment`: flip embeddings are always stored.
- `batch_size`: padding makes the output independent of it, to within float noise.
- `workers` and `export_mode`.
Keeping these out is what makes `match` a cheap re-tune.

**Computing it without sessions** (for `match`, `cache`, `doctor`):
1. `cli` reads `meta['provider_tag:<settings.provider>']`, which the last `run`/`scan`/`enroll`
   wrote after creating its engine. `index.read_meta` opens a short read-only connection and does
   not need a fingerprint.
2. If that key is absent, `cli` uses `engine.expected_provider_tag(settings.provider)`, which
   checks availability only.
3. It then calls `engine.fingerprint_from_settings(settings, provider_tag=...)`.
4. Commands that create an engine always use `engine.model_fingerprint` (effective providers) to
   open the index, and they write the meta key.

`file_sha256` memoizes per process by `(path, size, mtime_ns)`. Hashing about 180 MB takes about
0.1 s.

---

## 4. Matching

### 4.1 Score

Definitions, for image *i* with faces *F(i)* and gallery rows *G* (the usable refs, plus their
flipped rows when `flip_augment` is on):

```
eligible(f)   = min(x2 - x1, y2 - y1) >= min_face_px        (original pixels)
face_score(f) = max_{g in G} dot(e_f, e_g)
score(i)      = max_{f in F(i), eligible(f)} face_score(f)  (None if no eligible face)
```

The score is the max over refs, not a mean template (ADR-005).

**One code path.** Both `run` and `match` compute results as
`match_images(index.load_face_matrix(current_records), gallery, ...)` and then call
`write_reports` and `export_results`. `run` never feeds pipeline outputs to the matcher directly.
That is why their reports are byte-identical (the Phase 5 regression test).

### 4.2 Status rules (evaluated in this order)

| Condition | status | best_score | best_bbox |
|---|---|---|---|
| not indexed (no fresh cache row; only in `match`, or after an interrupted `run`) | `error`, error = `"not indexed; run 'photos-search scan'"` | null | "" |
| cached error | `error`, error = cached message | null | "" |
| `n_faces == 0` | `no_face` | null | "" |
| faces exist but none eligible | `no_match` | **null** | "" |
| `score >= threshold` | `match` | score | bbox of best face |
| `review_threshold <= score < threshold` | `review` | score | bbox |
| `score < review_threshold` | `no_match` | score | bbox |

Details:
- `n_faces` always counts all detected faces, including ineligible ones.
- Status is decided on the **rounded** score `round(float(score), 4)`, which is exactly the
  value written to the reports. Both thresholds are compared with `>=` against that rounded value,
  so the status and the reported score always agree. For example, a float32 score of 0.44999999
  is reported as 0.45 and gets `match` at threshold 0.45 (ADR-018).
- `evaluate`'s threshold sweep uses the same rounded scores.
- A score equal to a threshold gets the higher status (`>=`).
- When two faces have the same score, the one with the lowest `face_idx` wins.

### 4.3 Vectorized implementation

```
S = fm.embeddings @ gallery.embeddings.T          # (F, R) float32, one BLAS call
fs = S.max(axis=1)                                 # (F,)
fs[fm.min_side < min_face_px] = -inf
has = fm.n_faces > 0 (and indexed, no error)       # images that own a face segment
starts = np.searchsorted(fm.face_image, np.flatnonzero(has))
img_best = np.maximum.reduceat(fs, starts)         # per-image max
order = np.lexsort((np.arange(F), -fs, fm.face_image))  # best face first within each image
best_face = order[starts]
```

This relies on `face_image` being non-decreasing and every image in `has` having ≥ 1 face row.
Images with `img_best == -inf` get `no_match` and a null score.
- Cost: 10k images × ~3 faces × 10 refs is a 30k×512 by 512×20 matmul, which takes < 10 ms.
- The `match` budget (< 2 s for 10k images) is dominated by the scan `stat` calls and the
  temp-table SQLite read. Both are O(n).

### 4.4 Evaluate

`evaluate --positives DIR --negatives DIR`:
1. Indexes both directories through the normal pipeline and cache.
2. Matches them against the gallery.
3. Sweeps thresholds from 0.20 to 0.70 in steps of 0.01 over the 4-decimal rounded scores (the
   same values `match` uses, ADR-018). Images with `best_score is None` count as score −1, so they
   are predicted negative.

Recommendations:
- `match` = the threshold with the highest recall among those with precision ≥ 0.98.
- `review` = the lowest threshold with precision ≥ 0.80.
- Either can be None when no threshold qualifies.

---

## 5. Error handling

### 5.1 Policy

| Class | Examples | Behavior |
|---|---|---|
| Per-file | unreadable, corrupt, truncated, zero-byte, unsupported, too many pixels (> 300 MP), detector/recognizer failure on one image | Recorded as `images.status = 'error'` with a short message and counted. **Never aborts the run.** Logged at WARNING with the rel_path. |
| Per-batch recognizer failure | ORT error in `embed` for a batch | Retry each image's crops alone. Images that still fail become per-file errors. |
| Ref problems | ref decode error, no face, low quality | Recorded on the `RefFace`, shown in the `enroll` table, and excluded from the gallery (§7). |
| Fatal (exit code 1) | Model files missing and download fails. ORT session creation fails on every provider. `inputs`/`refs` dir missing. Zero usable refs. Refs changed when running `match` (§6.5). Outputs or cache dir not writable. Unsafe path nesting (§8.3). SQLite schema version newer than supported. Invalid settings. | A clear one-line error via `rich`. No traceback unless `--verbose`. |
| Pipeline thread failure | An unexpected exception outside a per-file guard, including a `put_many` failure | Captured in `errors` and `stop_event` set. All threads wind down (§2.2). The main thread re-raises it as `PipelineError` after the joins (exit code 1). Batches already committed stay. |

Exit codes:
- `0`: success, even with per-file errors.
- `1`: fatal.
- `2`: usage error (Typer).
- `130`: interrupted.

### 5.2 Ctrl+C

`index_records` catches `KeyboardInterrupt` itself, in both modes.
1. **Threaded mode.** The main thread, which is joining inside `index_records`, catches it, sets
   `stop_event`, and keeps joining with a limit of `JOIN_TIMEOUT_S`. The threads then shut down
   as follows:
   - The feeder stops acquiring permits and shuts the pool down with `cancel_futures=True`.
   - Running decode jobs finish, then drop their results once `stop_event` is set.
   - The inference thread discards its partial batch and drains `decoded_q`.
   - The writer drains `write_q` and commits it.
   - Every thread sets its done event in `finally`.
2. **Sequential mode.** The loop's `except KeyboardInterrupt` sets `stop`. The `finally` block
   commits `pending_out`, which holds complete images only.
3. `index_records` returns `PipelineStats(interrupted=True)` instead of re-raising. `cli` sees
   `interrupted`, prints the partial summary, skips match and export (outputs stay as they were
   from the previous run), and exits 130.
4. A second Ctrl+C during the join propagates immediately. SQLite still holds only complete
   transactions: `put_many` rolls back on `BaseException`, and WAL is atomic.
5. The next run resumes: committed images are fresh and the rest are todo.

If Ctrl+C arrives outside `index_records` (during enroll, match or export), `cli` catches it and
exits 130.
- Every cache write is a whole transaction.
- Reports and the manifest are written atomically.
- An export interrupted midway leaves only whole files, because of the temp file + `os.replace`
  pattern. The next run finishes the export.

---

## 6. Export and reports

### 6.1 Layout

```
outputs/
  matched/<rel_path>        # status == match
  _review/<rel_path>        # status == review
  report.csv
  report.json
  .manifest.json            # files this tool created
```

`rel_path` is mirrored exactly (POSIX → native), so duplicate file names in different subfolders
never collide. The full relative path is kept, including every event folder: for example
`inputs/event1/photo1.jpg` → `outputs/matched/event1/photo1.jpg`. The owner confirmed this layout
after considering and rejecting exporting directly under `outputs/`.

### 6.2 Modes and idempotency

| Mode | Create | "Already done" check (skip) |
|---|---|---|
| `copy` (default) | `shutil.copy2` to `<dest>.tmp-<pid>`, then `os.replace` | dest is a regular file (not a link) with the same `size` and the same `mtime_ns // 1_000_000_000` as the source |
| `hardlink` | `os.link`. On `OSError` (EXDEV, EPERM), fall back to copy with one WARNING per run. | `os.path.samefile(dest, src)` |
| `symlink` | `os.symlink(abs_src)` via a temp name + `os.replace` | `os.path.islink(dest) and os.readlink(dest) == str(abs_src)` |

If the dest exists but fails the check (a different source, or a different mode), it is replaced
atomically. Sources in `inputs/` are only ever read.

### 6.3 Manifest and stale cleanup

`outputs/.manifest.json`:

```json
{"version": 1,
 "entries": {"matched/2024/a.jpg": {"src": "/abs/inputs/2024/a.jpg", "mode": "copy",
                                    "size": 123456, "mtime_ns": 1700000000000000000,
                                    "ino": 987654}}}
```

Keys are POSIX paths relative to `outputs/`, sorted. Each entry records the identity of the export
as created (ADR-023 amendment): `size` and `mtime_ns` from `lstat`, plus `ino` (copy, hardlink) or
`target` (the `readlink` value, symlink). Old manifests without these fields remain valid: such an
entry is trusted as before and gains the fields the next time its dest is created or verified.

**Identity rules** (apply to every step below):
- **Source identity.** "Source exists" and "source was scanned" are decided by file identity
  `(st_dev, st_ino)` (via `os.stat`, following links), not by path string equality. `scanned` is a
  set of identities. This is robust to Unicode NFC/NFD differences, APFS case-insensitivity and
  `--inputs` being given through a symlink alias. A path comparison is used only as a fallback when
  `stat` fails.
- **Dest identity.** Before replacing or removing a manifest-tracked dest, its current `lstat`
  (and `readlink` for symlinks) is compared with the recorded fields. If it no longer matches
  (the user edited, replaced or re-created the file), the dest is treated as **user-owned**: it is
  never replaced or removed, a WARNING is logged, it is counted in `ExportStats.failed`, and its
  entry is dropped from the manifest.
- **Dest gone.** A manifest entry whose dest no longer exists (for example the owner deleted it) is
  dropped from the manifest and is not counted as kept.
- **Case aliases.** Stale-key removal skips any dest that is the same file (`samefile`) as a
  desired dest, so on a case-insensitive volume `matched/A.jpg` and `matched/a.jpg` never delete
  each other. `export_results` is never called with zero
results: when the scan finds 0 images, `run` and `match` stop before export (§6.3.1 (e)). As a
backstop, `export_results([])` itself logs a WARNING and returns all-zero stats without reading or
writing the manifest. Otherwise, on every export (ADR-023):

1. Build `desired` = {dest → src} from this run's `match` and `review` results, and `scanned` =
   the absolute source paths of **all** this run's results (any status).
2. Create or verify every desired entry (§6.2).
3. Classify each manifest entry that is not in `desired` (and was not re-recorded in step 2):
   - Key not under `matched/` or `_review/`, or unsafe: ignored (dropped from the manifest, file
     untouched).
   - Dest no longer exists: dropped from the manifest (nothing to do on disk).
   - Dest exists but no longer matches its recorded identity: user-owned, dropped from the
     manifest, file untouched, WARNING, counted in `failed`.
   - **Source file missing** (`stat(src)` fails): **kept**. The file stays on disk and the
     entry stays in the manifest, counted in `ExportStats.kept_missing` (one WARNING with the
     count). The export may be the only remaining copy of that photo.
   - **Source exists but its identity is not in `scanned`** (for example it now lives outside `--inputs`, or a
     different `--inputs` was given): **kept**, entry carried over, counted in
     `kept_unscanned` (INFO).
   - Source scanned but "not indexed" (§6.3.1 (c)): kept, entry carried over (not counted).
   - Otherwise (source exists, was scanned, and now belongs in no bucket or a different one):
     a removal candidate.
4. **Mass-removal guard.** If the candidates number more than 20 **and** more than 50 % of the old
   manifest's entries, and `settings.prune_exports` is false, nothing is removed: all candidates
   stay on disk and in the manifest, their count goes to `ExportStats.cleanup_skipped`, and a
   WARNING suggests `--prune-exports`. With `prune_exports` true the guard is bypassed.
5. Remove each remaining candidate if it still exists, is a file or link this tool made (it is in
   the manifest and still matches its recorded identity), **and** is not the same file as any
   desired dest (case alias), counted in `removed`. Then remove parent directories that became empty,
   stopping at `matched/` or `_review/`.
6. Write the new manifest atomically.

`--prune-exports` (or `prune_exports = true`) overrides **only** the mass-removal guard (step 4).
It never removes exports whose source is missing or was not scanned (step 3); those are only ever
deleted by the owner. Consequence: renaming an event folder (for example `inputs/trip` →
`inputs/trip-2024`) exports the photos under the new path, while the old `matched/trip/...`
copies are kept as `kept_missing` until the owner deletes the old folder by hand. After that
deletion the next export drops those entries (dest gone, see identity rules above), so the
manifest and the `kept_missing` count no longer include them.

Kept entries remain in the manifest, so a kept file is still tool-owned: it may be replaced if
the same dest becomes desired again, and it becomes a removal candidate (step 3) if its source
reappears, is scanned, and no longer qualifies.

The manifest is written in a `finally` block, so it is saved even when export is interrupted
(Ctrl+C) or fails midway. It records every file created so far, so every tool-created file on disk
is always listed in the manifest and can be cleaned up by a later run.

Files in `matched/` or `_review/` that are not in the manifest (for example, ones the user added)
are never touched. If the manifest is missing or unreadable, cleanup is skipped with a WARNING and
a fresh manifest is written.

### 6.3.1 Export safety rules (Phase 3 review)

- **(a) Mode switches are honoured.**
  - The "already done" check is specific to each mode: copy needs a regular file that is not
    `samefile` with the source, hardlink needs `samefile`, and symlink needs `readlink` to equal
    the source.
  - Switching mode between runs therefore replaces the dest atomically.
  - `copy` never leaves a hardlink to the source in place, because a user editing the copy would
    modify the input.
- **(b) Pre-existing files are never replaced.**
  - This applies to a dest path that already exists but is not in the manifest (user-made or
    unknown origin).
  - Such a path is skipped, logged at WARNING, and counted in `ExportStats.failed`.
  - Only manifest-tracked dests that still match their recorded identity (§6.3) may be replaced
    or removed; a tracked dest that no longer matches is handled the same way as a pre-existing
    file.
- **(c) "Not indexed" results do not trigger cleanup.**
  - A result whose status is `error` with the "not indexed" message (§4.2) never removes that
    input's existing export.
  - Its manifest entry is carried over unchanged, so a partial cache cannot wipe previous exports.
- **(d) No writes or deletes through symlinked directories.**
  - Before creating, replacing or deleting a dest, every existing path component between
    `outputs/` and the dest's parent must be a real directory (`not is_symlink()`).
  - Otherwise the entry is skipped and counted as failed, and empty-dir pruning stops there.
  - This stops a symlink planted inside `outputs/` from redirecting writes into `inputs/`, `refs/`
    or anywhere else.
- **(e) An empty scan writes nothing (ADR-023).**
  - When the inputs scan finds 0 images, `run` and `match` stop right after the scan. They log a
    WARNING (`no images found under <inputs>; keeping N previous exports (stale cleanup
    skipped)`), print `nothing written: previous reports and exports kept` and an empty summary,
    and exit 0.
  - Previous reports, the manifest and every export are left untouched.
  - `run` does not create model sessions and does not prune the cache (neither `refs` nor
    `images` rows), so a temporarily missing or unmounted inputs folder costs nothing.
  - `match` has already loaded the gallery at that point, so a refs change still exits 1 (§6.5).
  - This supersedes the earlier rule that an empty inputs folder writes empty reports.
- **(f) Exports of missing or unscanned sources are never deleted (ADR-023).** See §6.3 step 3.
- **(g) Mass-removal guard (ADR-023).** See §6.3 step 4.

### 6.4 Reports

Rows:
- One row per current input record, sorted by `rel_path`.
- Produced by `ImageResult.to_row()`, which returns plain Python types only.
- Columns: `path,status,best_score,n_faces,best_bbox,error`.

`report.csv`: written with `csv.writer`, UTF-8, `\n` line endings, and a header row. None becomes
an empty field.

`report.json`: UTF-8, `indent=2`, `sort_keys=False`, `ensure_ascii=False`, and a trailing `\n`.

```json
{"version": 1,
 "model_fingerprint": "…",
 "settings": {"threshold": 0.45, "review_threshold": 0.35, "min_face_px": 40, "flip_augment": false},
 "summary": {"match": 0, "review": 0, "no_match": 0, "no_face": 0, "error": 0, "total": 0},
 "results": [ {row}, … ]}
```

It contains no timestamps or timings. Together with the single match path (§4.1), this makes
`match` after `run` **byte-identical**.

Atomic write (both reports as a pair):
1. Write `report.csv.tmp-<pid>` and `report.json.tmp-<pid>` in the same directory. `flush` and
   `os.fsync` each one.
2. Only after both temp files are complete, run the two `os.replace` calls back to back (CSV, then
   JSON).
3. On failure, remove the temp files. The previous reports are then left untouched.
This keeps the window in which the two reports disagree down to two renames.

The console summary (counts per status, elapsed time, images/sec, cache hit rate) is printed by
`cli` and is not written to the files.

### 6.5 `match` and refs

`match` loads the gallery with `get_gallery(..., allow_enroll=False)`. That call:
- scans `refs/` (stat only);
- calls `index.load_refs`;
- if **any** ref record is not fresh (new, changed, or never enrolled under this fingerprint),
  raises `RefsChangedError` and exits 1 with:
  `refs changed; run 'photos-search enroll' or 'photos-search run'`;
- lets a ref file that was removed simply drop out of the gallery. This needs no decoding, so it is
  allowed, and it logs an INFO message.

`match` never decodes images and never creates ORT sessions (ADR-008). It also never **creates**
the cache or **downloads** models:
- If `<cache_dir>/index.sqlite3` does not exist, `match` exits 1 with
  `no cache at <path>; run 'photos-search run' or 'scan' first`. It opens the index without
  `mkdir` or schema creation.
- If the model files are missing, it exits 1 with
  `models not found in <dir>; run 'photos-search doctor' or 'run'`.
  It computes the fingerprint with the non-downloading `engine.model_paths`, via
  `fingerprint_from_settings(..., download=False)`.

---

## 7. Enrollment

Scanning:
- Refs are scanned with `imageio.scan_images(refs_dir)`, with the same extensions and skip rules as
  inputs.

Choosing the face:
- Each ref is decoded at `max_side`, then `detect` runs on it.
- The **largest** face by bbox area, in original coordinates, is chosen.
- If the second-largest face has ≥ 50 % of the largest's area, the ref gets the warning
  `"ambiguous: several large faces"`.

Quality:
- A ref passes when `det_score >= 0.6` and `face_px` (the bbox min side) `>= 80` original pixels.
- Failing either check sets `quality_ok = False` with a warning, and the ref is **excluded** from
  the gallery. Under max-over-refs scoring, a poor embedding mainly adds false positives
  (ADR-009).
- A ref with zero faces gets `error = "no face detected"`.

Embeddings:
- The aligned crop and its horizontal mirror (`crop[:, ::-1]`) are embedded in one `embed` call,
  which pads them to the fixed batch.
- Both embeddings are stored.
- `flip_augment` only decides whether the flipped rows join the gallery, so toggling it never
  re-decodes refs.

Consistency:
- Over the usable refs, `pairwise = E @ E.T`.
- `mean_sim[k]` is the mean of row *k*, excluding the diagonal.
- A ref with `mean_sim < 0.30` gets the gallery warning
  `"<rel_path>: mean similarity 0.21 to other refs; may be a different person"`.
- That ref stays in the gallery, because the check cannot tell which side is wrong. The user
  decides.
- The check is skipped when there are fewer than 2 usable refs.

Usable-ref count:
- 0 usable refs → fatal `EnrollmentError`.
- 1 usable ref → gallery warning `"only 1 usable ref; add more"`.

Storage:
- Enrollment results are cached in the `refs` table (ADR-008), so `match` needs no decoding.
- `run` and `enroll` re-enroll only refs that are not fresh.

Output:
- `enroll` prints a per-ref table (rel_path, n_faces, det_score, face_px, quality, mean_sim,
  warnings) and the pairwise similarity matrix.
- It never prints image content.

---

## 8. CLI

`photos-search [COMMAND] [OPTIONS]` (Typer). `photos_search.main()` calls `cli.app()`.

### 8.1 Commands

| Command | Does | Creates ORT sessions |
|---|---|---|
| `run` | Scan inputs; 0 images → stop, write nothing (§6.3.1 (e)). (Fully cached: no engine, ADR-020.) Otherwise: engine → enroll (only refs that are not fresh) → scan + prune + index (incremental) → `load_face_matrix` → match → export → reports → summary | yes, unless fully cached |
| `enroll` | Enroll the refs that are not fresh, then print the quality table and the pairwise matrix. Exits 1 if there are 0 usable refs. | yes (always; it is the explicit validation command) |
| `scan` | Scan + prune + index inputs only | yes |
| `match` | Load the gallery → scan (stat only; 0 images → stop, write nothing, §6.3.1 (e)) → `load_face_matrix` → match → export → reports. Fails if refs changed (§6.5). | **never** |
| `evaluate --positives PATH --negatives PATH [--json PATH]` | §4.4. Prints the sweep table and the recommendation. | yes |
| `bench [--limit N] [--repeat K] [--warm]` | Details below. | yes |
| `doctor` | Environment report, details below. Exits 1 if models are missing or no session can be created. | yes (to verify session creation) |
| `cache clear [--yes]` | Delete all image, face and ref rows (all fingerprints) and VACUUM. Asks for confirmation unless `--yes`. | no |

`bench`:
- Indexes the first N inputs (default: all) into a temporary cold cache at
  `<cache_dir>/bench-<pid>/`, K times (default 1).
- Calls `engine.warmup()` before timing starts.
- Prints per-stage timings, images/sec and peak RSS (`resource.getrusage`).
- With `--warm`, it also times a cached `match` against that temporary cache.
- It always removes `bench-<pid>/` in `finally`.

`doctor` reports:
- OS, arch, CPU count and RAM.
- Python, onnxruntime, insightface, numpy, cv2 and PIL versions.
- Available providers, and the effective det/rec providers.
- Model paths, sizes and whether they are present.
- `PIPELINE_VERSION`, the model fingerprint, and cache stats.

### 8.2 Options

Global flags are accepted by every command that uses them. They are declared once as shared
`Annotated` aliases in `cli.py` and placed after the command, for example
`photos-search match --threshold 0.5` (ADR-011):

| Flag | Settings field | Type |
|---|---|---|
| `--refs PATH` | `refs` | Path |
| `--inputs PATH` | `inputs` | Path |
| `--outputs PATH` | `outputs` | Path |
| `--threshold FLOAT` | `threshold` | float |
| `--review-threshold FLOAT` | `review_threshold` | float |
| `--workers INT` | `workers` | int ≥ 0 |
| `--batch-size INT` | `batch_size` | int ≥ 1 |
| `--max-side INT` | `max_side` | int ≥ 320 |
| `--provider [auto\|coreml\|cuda\|cpu]` | `provider` | str |
| `--export-mode [copy\|hardlink\|symlink]` | `export_mode` | str |
| `--verbose / -v` | `verbose` | bool |

Additional flags:
- `--cache-dir PATH`
- `--min-face-px INT`
- `--det-size INT`
- `--det-thresh FLOAT`
- `--flip-augment/--no-flip-augment`
- `--prune-exports` (`run` and `match` only; Settings field `prune_exports`, toml
  `prune_exports = true`, default false). Bypasses only the mass-removal guard of stale cleanup
  (§6.3 step 4, ADR-023); exports whose source is missing or unscanned are still kept. It is a
  plain flag with no `--no-` form: absent means "not given", so it cannot turn off a toml
  `prune_exports = true`.

Unset flags are `None` in the command and are not passed as overrides.

### 8.3 Config precedence, path safety, threshold consistency

Precedence: CLI flag > `photos-search.toml` in the current working directory > dataclass defaults.

`photos-search.toml` uses top-level keys named exactly like the `Settings` fields:

```toml
refs = "refs"
inputs = "~/Pictures/export"
threshold = 0.47
workers = 6
export_mode = "hardlink"
```

Validation rules:
- Unknown keys, wrong types or invalid values → fatal `ConfigError` naming the key.
- A value is **explicit** if it comes from the TOML file or a CLI flag.

**Paths.** `load_settings` resolves every path: `Path(p).expanduser()`, relative paths against the
cwd, then `.resolve()`. It then checks the nesting (`a ⊆ b` means a equals b or is inside b). Any
of the following is a fatal `ConfigError` whose message names both paths:
- `outputs ⊆ inputs`
- `outputs ⊆ refs`
- `cache_dir ⊆ inputs`
- `cache_dir ⊆ refs`
- `inputs ⊆ outputs`
- `refs ⊆ outputs`

This guarantees we never write inside `inputs/` or `refs/` and never scan our own exports.

**Thresholds.** `load_settings` applies these rules in order:

| threshold | review_threshold | Result |
|---|---|---|
| explicit | default | If `threshold < 0.35` (the default review), clamp `review_threshold = threshold` and log INFO. |
| default | explicit | If `review_threshold > 0.45` (the default threshold), clamp `threshold = review_threshold` and log INFO. |
| explicit | explicit | If `review_threshold > threshold`, raise `ConfigError("review_threshold (0.50) must be <= threshold (0.40)")`. |

`Settings.__post_init__` then checks `0 < review_threshold <= threshold <= 1`. This is a
backstop for direct construction.

### 8.4 Output

- A `rich` progress bar on stderr: images done/total, images/sec, ETA.
- A `rich` summary table on stdout:
  - counts per status
  - elapsed seconds
  - images/sec (processed images only)
  - cache hit rate (`n_cached / n_total`)
  - export counts; plus, only when non-zero, `kept (source missing)`, `kept (source not
    scanned)` and `cleanup skipped (use --prune-exports)`
- `--verbose` sets logging to DEBUG and shows tracebacks.
- Every run also logs to `<cache_dir>/logs/run-<YYYYmmdd-HHMMSS>-<pid>.log` at INFO.

---

## 9. Module APIs

All signatures below are frozen; private helpers are free.
- Every module uses `logging.getLogger(__name__)`.
- Shared types are imported with `from photos_search.types import ...`.

### 9.1 `config.py` (pipeline-engineer)

```python
PROVIDERS: tuple[str, ...] = ("auto", "coreml", "cuda", "cpu")
EXPORT_MODES: tuple[str, ...] = ("copy", "hardlink", "symlink")
DET_SIZES: frozenset[int] = frozenset({320, 480, 640, 800, 960, 1024, 1280})
CONFIG_FILENAME = "photos-search.toml"

class ConfigError(ValueError): ...

def default_workers() -> int:
    """max(1, min(8, (os.cpu_count() or 4) - 2))"""

@dataclass(frozen=True, slots=True)
class Settings:
    refs: Path = Path("refs")
    inputs: Path = Path("inputs")
    outputs: Path = Path("outputs")
    cache_dir: Path = Path(".cache")
    threshold: float = 0.45
    review_threshold: float = 0.35
    min_face_px: int = 40
    det_size: int = 640
    det_thresh: float = 0.5
    max_side: int = 1920
    batch_size: int = 32
    workers: int = field(default_factory=default_workers)
    provider: str = "auto"
    export_mode: str = "copy"
    flip_augment: bool = False
    verbose: bool = False
    prune_exports: bool = False  # bypass the stale-cleanup mass-removal guard (ADR-023)

    def __post_init__(self) -> None:
        """Validate scalar fields and raise ConfigError. Rules:
        0 < review_threshold <= threshold <= 1; min_face_px >= 0; det_size in DET_SIZES;
        0 < det_thresh < 1; max_side >= 320; 1 <= batch_size <= 256; workers >= 0;
        provider in PROVIDERS; export_mode in EXPORT_MODES.
        Does NOT resolve paths or check nesting; load_settings does that."""

    @property
    def cache_path(self) -> Path:      # cache_dir / "index.sqlite3"
    @property
    def log_dir(self) -> Path:         # cache_dir / "logs"
    @property
    def matched_dir(self) -> Path:     # outputs / "matched"
    @property
    def review_dir(self) -> Path:      # outputs / "_review"

def load_settings(
    overrides: Mapping[str, Any] | None = None,
    *,
    config_path: Path | None = None,   # default: Path.cwd() / CONFIG_FILENAME (optional file)
) -> Settings:
    """Precedence: defaults < toml < overrides. Keys whose value is None are ignored.
    Then: resolve all paths (§8.3), apply the threshold clamping rules, construct Settings, and
    call check_paths. Returns absolute paths."""

def check_paths(settings: Settings) -> None:
    """Raise ConfigError on unsafe nesting (§8.3). Paths must already be resolved."""

def settings_to_dict(settings: Settings) -> dict[str, Any]:
    """JSON-safe dict (paths as str) for logs and doctor."""
```

### 9.2 `imageio.py` (vision-engineer)

```python
IMAGE_EXTENSIONS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".jfif", ".jpe", ".mpo",   # JPEG family (MPO = multi-picture JPEG)
    ".png", ".webp", ".bmp",
    ".heic", ".heif",                           # pillow-heif
    ".avif", ".avifs", ".tif", ".tiff", ".gif", # Pillow built-in (ADR-022)
})
MAX_IMAGE_PIXELS: int = 300_000_000     # larger → DecodeFailure("image too large: …")

def is_image_file(name: str) -> bool:
    """Case-insensitive extension check. False for hidden names ('.x') and AppleDouble ('._x')."""

def iter_images(root: Path) -> Iterator[ImageRecord]:
    """Recursive walk with os.scandir. Unordered.
    - Skips hidden files and dirs (name starts with '.'), '._*' files, and non-regular files.
    - Follows symlinks to files (stat follows them). Does NOT descend into symlinked directories.
    - rel_path is POSIX, relative to root. path = root.absolute() / rel.
    - Files that vanish or cannot be stat'ed are skipped with a DEBUG log."""

def scan_images(root: Path) -> list[ImageRecord]:
    """sorted(iter_images(root), key=rel_path).
    Raises FileNotFoundError / NotADirectoryError if root is missing (fatal for the caller).
    An empty dir returns []."""

def decode_image(record: ImageRecord, max_side: int) -> DecodeResult:
    """Never raises (except KeyboardInterrupt). Steps:
    1. Open with PIL (pillow_heif is registered at import). The format is detected from the
       content, not the extension. Multi-frame formats (GIF, AVIFS, multi-page TIFF, MPO) are
       seek(0)'d before the size guard: frame 0 only, other frames are never loaded.
    2. Draft fast path, Image.draft(mode, target) so the long side stays >= max_side, when
       the content is JPEG (any suffix, incl. .jfif/.jpe) or MPO. Exception (ADR-022): an
       MPO-structured file with a .jpg/.jpeg suffix (phone JPEGs with gain maps) keeps the
       full decode it had before, so cached output is unchanged.
    3. ImageOps.exif_transpose (all 8 orientations).
    4. Convert to RGB. Handles L, LA, P, RGBA (alpha composited on white), CMYK, I;16,
       LAB (ImageCms LAB -> sRGB), F (float TIFF, scaled by its finite value range), and
       GIF keyed transparency (info['transparency'] on P/L/RGB, composited on white).
       Embedded colour profiles are ignored.
    5. Resize with LANCZOS / INTER_AREA so the long side is <= max_side.
    6. np.ascontiguousarray BGR uint8.
    orig_width / orig_height are the ORIENTED full-resolution size, before draft.
    scale = decoded_long / orig_long.
    Images over 40 MP that cannot use draft decode under a module-level BoundedSemaphore(2).
    Any change to this output requires bumping engine.PIPELINE_VERSION."""

def load_bgr(path: Path, max_side: int) -> tuple[UInt8Array, float, int, int]:
    """Same as decode_image but raises. Returns (image, scale, orig_w, orig_h). For tests."""
```

### 9.3 `engine.py` (vision-engineer)

```python
PIPELINE_VERSION: int = 1
NMS_THRESH: float = 0.4
DEFAULT_MODEL_DIR: Path = Path.home() / ".insightface" / "models" / "buffalo_l"
DET_MODEL_NAME = "det_10g.onnx"
REC_MODEL_NAME = "w600k_r50.onnx"

class EngineError(RuntimeError): ...

def available_providers() -> list[str]:
    """onnxruntime.get_available_providers()."""

def select_providers(preference: str) -> tuple[str, ...]:
    """'auto' → CoreML if available, else CUDA if available, else CPU.
    The result always ends with 'CPUExecutionProvider'.
    'coreml' / 'cuda' → that EP + CPU; EngineError if it is unavailable.
    'cpu' → ('CPUExecutionProvider',)."""

def provider_short_name(provider: str) -> str:
    """'CoreMLExecutionProvider' → 'coreml', 'CUDAExecutionProvider' → 'cuda', else 'cpu'."""

def expected_provider_tag(preference: str) -> str:
    """'det=<x>;rec=<x>' from select_providers(preference)[0]. No sessions."""

def model_paths(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[Path, Path]:
    """Return (det_path, rec_path) WITHOUT downloading; EngineError if either is missing.
    Used by match and cache."""

def ensure_models(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[Path, Path]:
    """Return (det_path, rec_path). Downloads buffalo_l via
    insightface.utils.storage.ensure_available if missing; EngineError on failure."""

def file_sha256(path: Path) -> str:
    """Full hex sha256, memoized per process by (path, size, mtime_ns)."""

def compute_model_fingerprint(
    det_path: Path, rec_path: Path, *,
    det_size: int, max_side: int, det_thresh: float, provider_tag: str,
) -> str:
    """DESIGN §3.5 (includes PIPELINE_VERSION and NMS_THRESH). 16 hex chars. No sessions."""

def fingerprint_from_settings(
    settings: Settings, *, provider_tag: str, model_dir: Path = DEFAULT_MODEL_DIR,
    download: bool = True,
) -> str:
    """(ensure_models if download else model_paths) + compute_model_fingerprint.
    Used by match (download=False), cache and doctor."""

class FaceEngine:  # implements EngineProtocol
    def __init__(
        self,
        *,
        model_dir: Path = DEFAULT_MODEL_DIR,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        det_size: int = 640,
        det_thresh: float = 0.5,
        max_side: int = 1920,
        batch_size: int = 32,
    ) -> None:
        """1. Calls onnxruntime.set_default_logger_severity(3) first.
        2. Loads both models with insightface.model_zoo.get_model(path, providers=list(providers)),
           never FaceAnalysis. The detector also gets
           _coreml_detector_input_size=(det_size, det_size).
        3. det.prepare(0, input_size=(det_size, det_size), det_thresh=det_thresh);
           det.nms_thresh = NMS_THRESH; rec.prepare(0).
        4. SessionOptions: graph_optimization_level=ORT_ENABLE_ALL.
           Thread counts are left to Phase 6.
        5. If CoreML session creation fails for a model, logs a WARNING and retries that model on
           CPU. Raises EngineError if CPU also fails."""

    @classmethod
    def from_settings(cls, settings: Settings, model_dir: Path = DEFAULT_MODEL_DIR) -> FaceEngine:
        """providers = select_providers(settings.provider); batch_size = settings.batch_size."""

    providers: tuple[str, ...]          # property: det session's effective providers
    det_providers: tuple[str, ...]      # property: session.get_providers()
    rec_providers: tuple[str, ...]      # property
    provider_tag: str                   # property: 'det=<x>;rec=<x>' (effective)
    batch_size: int                     # property: fixed recognizer batch
    model_fingerprint: str              # property: compute_model_fingerprint(..., provider_tag)
    det_path: Path; rec_path: Path      # properties

    def detect(self, img: UInt8Array) -> list[Detection]:
        """det.detect(img, input_size=(det_size, det_size)). Drops score < det_thresh, clips the
        bbox to the image bounds, sorts by det_score descending. kps as float32 (5,2)."""
    def align(self, img: UInt8Array, kps: FloatArray) -> UInt8Array:
        """face_align.norm_crop(img, kps, 112)."""
    def embed(self, crops: Sequence[UInt8Array]) -> FloatArray:
        """Fixed-shape batching (§2.6): chunk into groups of batch_size, zero-pad the last one,
        rec.get_feat per chunk, keep the first len(crops) rows, cast to float32, L2-normalize
        (eps 1e-12). An empty input returns np.zeros((0, 512), float32) without running the
        model."""
    def warmup(self) -> None:
        """One detect on a (det_size, det_size) zero image plus one embed of a zero crop (padded
        to the full batch). Absorbs CoreML compile/first-call latency before any timing."""
```

`Settings` is imported from `photos_search.config` only for type hints, under `TYPE_CHECKING`.

### 9.4 `enroll.py` (vision-engineer)

```python
REF_MIN_DET_SCORE: float = 0.6
REF_MIN_FACE_PX: float = 80.0
CONSISTENCY_MIN_SIM: float = 0.30
AMBIGUOUS_AREA_RATIO: float = 0.5

class EnrollmentError(ValueError): ...

def enroll_ref(engine: EngineProtocol, decoded: DecodeResult) -> RefFace:
    """Enroll one ref.
    - DecodeFailure → RefFace(error=...).
    - No face → error "no face detected".
    - Otherwise: the largest face (area in original coords), quality checks, then embed
      [crop, flipped crop] in one call.
    Never raises for per-image problems."""

def enroll_refs(
    engine: EngineProtocol, records: Sequence[ImageRecord], *, max_side: int
) -> list[RefFace]:
    """decode_image + enroll_ref for each record, sequentially, in the same order as records."""

def build_gallery(refs: Sequence[RefFace], *, flip_augment: bool) -> Gallery:
    """Pure (no engine).
    - Sorts refs by rel_path.
    - Stacks the usable embeddings into (R,512) float32, then the flipped rows if flip_augment.
    - Fills ref_index, pairwise, mean_sim and warnings.
    Raises EnrollmentError when there are 0 usable refs."""
```

### 9.5 `index.py` (pipeline-engineer)

```python
SCHEMA_VERSION = 1

class CacheError(RuntimeError): ...

def read_meta(path: Path, key: str) -> str | None:
    """Read-only lookup (sqlite URI mode=ro). None if the file, table or key is missing.
    Needs no fingerprint; used before the fingerprint is known (§3.5)."""

class FaceIndex:  # implements IndexProtocol
    def __init__(self, path: Path, model_fingerprint: str, *, create: bool = True) -> None:
        """With create=False (used by match), raise CacheError if the file is missing, and
        do not mkdir or create the schema. Otherwise: mkdir parents; connect; PRAGMAs (§3.2);
        create schema.
        Checks schema_version (newer → CacheError) and sets meta last_fingerprint.
        Path(':memory:') is allowed for tests."""
    def __enter__(self) -> FaceIndex: ...
    def __exit__(self, *exc: object) -> None: ...     # close()

    model_fingerprint: str   # property
    path: Path               # property

    def split_fresh(self, records: Sequence[ImageRecord]) -> tuple[list[ImageRecord], list[ImageRecord]]: ...
    def put_many(self, items: Sequence[ImageFaces]) -> None: ...      # rollback on BaseException
    def load_face_matrix(self, records: Sequence[ImageRecord]) -> FaceMatrix: ...  # temp-table JOIN
    def put_refs(self, refs: Sequence[RefFace]) -> None: ...
    def load_refs(self, records: Sequence[ImageRecord]) -> list[RefFace | None]: ...
    def prune_missing(self, root: Path, present: Sequence[ImageRecord]) -> int: ...  # images + refs
    def stats(self) -> CacheStats: ...        # n_stale_rows = images + refs rows, other fingerprints
    def clear(self) -> None: ...              # all rows in images/faces/refs, all fingerprints; VACUUM
    def get_meta(self, key: str) -> str | None: ...
    def set_meta(self, key: str, value: str) -> None: ...
    def close(self) -> None: ...              # wal_checkpoint(TRUNCATE) + close

def encode_array(arr: FloatArray) -> bytes: ...          # '<f4' bytes
def decode_array(blob: bytes, shape: tuple[int, ...]) -> FloatArray: ...
```

`load_face_matrix` details (§3.4):
1. Fill `want` with the records.
2. Run `SELECT want.pos, images.id, status, n_faces, error FROM want JOIN images ON ...` to fill
   `indexed`, `n_faces` and `errors`.
3. Run `SELECT want.pos, x1, y1, x2, y2, det_score, embedding FROM want JOIN images ... JOIN faces
   ... ORDER BY want.pos, face_idx`.
4. Compute `min_side = min(x2-x1, y2-y1)`.
An empty input returns correctly shaped zero-length arrays.

### 9.6 `pipeline.py` (pipeline-engineer)

```python
POLL_S: Final = 0.1
IDLE_FLUSH_S: Final = 0.05
WRITE_BATCH_IMAGES: Final = 64
WRITE_MAX_DELAY_S: Final = 1.0
JOIN_TIMEOUT_S: Final = 30.0
MAX_PENDING_IMAGES: Final = 64     # batcher flush cap on pending images (§2.6, final-review fix)

class PipelineError(RuntimeError): ...   # wraps a thread's exception (__cause__)

class EmbedBatcher:
    """Accumulates (decoded image, detections, crops) across images, plus failures.
    flush() embeds all pending crops with engine.embed (which pads/chunks to the fixed batch)
    and returns ImageFaces in insertion order."""
    def __init__(self, engine: EngineProtocol) -> None: ...
    @property
    def n_crops(self) -> int: ...
    @property
    def n_images(self) -> int: ...    # pending images incl. failures and zero-face images
    def add(self, decoded: DecodedImage, detections: Sequence[Detection], crops: Sequence[UInt8Array]) -> None: ...
    def add_failure(self, failure: DecodeFailure) -> None: ...
    def flush(self) -> list[ImageFaces]: ...   # per-batch failure → per-image retry (§5.1)
    def discard(self) -> int: ...              # drop pending work (stop); returns #images dropped

def detect_and_align(
    engine: EngineProtocol, decoded: DecodedImage
) -> tuple[list[Detection], list[UInt8Array]]: ...

def process_image(engine: EngineProtocol, decoded: DecodeResult) -> ImageFaces:
    """Single-image convenience (detect, align, embed). Used by tests."""

def index_records(
    records: Sequence[ImageRecord],
    engine: EngineProtocol,
    index: IndexProtocol,
    *,
    max_side: int,
    workers: int,
    batch_size: int,
    progress: Callable[[int], None] | None = None,   # called with #images completed (delta)
    stop_event: threading.Event | None = None,
) -> PipelineStats:
    """1. split_fresh, then process todo sequentially (workers == 0, §2.4) or with the threaded
          model (§2.2).
    2. progress(n_cached) is called once up front.
    3. Catches KeyboardInterrupt in both modes: sets stop, joins or flushes committed work, and
       returns PipelineStats(interrupted=True).
    4. Re-raises a thread failure as PipelineError after the joins.
    Installs no signal handlers. Does not prune (the caller calls prune_missing first)."""
```

### 9.7 `matcher.py` (pipeline-engineer)

```python
def match_images(
    fm: FaceMatrix,
    gallery: Gallery,
    *,
    threshold: float,
    review_threshold: float,
    min_face_px: float,
) -> list[ImageResult]:
    """§4. One result per fm.records entry, in the same order. Pure and deterministic.
    All numeric fields of ImageResult are Python float/int (not numpy scalars)."""

def face_scores(fm: FaceMatrix, gallery: Gallery) -> FloatArray:
    """(F,) max over gallery rows per face, before min_face_px masking."""

def assign_status(
    best_score: float | None, n_faces: int, *, threshold: float, review_threshold: float
) -> MatchStatus:
    """Compares round(float(best_score), 4) >= threshold / review_threshold (ADR-018)."""

def summarize(results: Sequence[ImageResult]) -> dict[str, int]:
    """Counts for every MatchStatus value (zeros included) plus 'total'. Fixed key order."""

@dataclass(frozen=True, slots=True)
class SweepRow:
    threshold: float; tp: int; fp: int; tn: int; fn: int
    precision: float; recall: float; f1: float

def sweep_thresholds(
    pos_scores: Sequence[float | None],
    neg_scores: Sequence[float | None],
    *, start: float = 0.20, stop: float = 0.70, step: float = 0.01,
) -> list[SweepRow]:
    """Inclusive of stop; use round(start + i*step, 2) to avoid float drift.
    Scores are compared after round(float(s), 4), as in assign_status.
    None is never positive. precision = 1.0 when tp+fp == 0."""

def recommend_thresholds(rows: Sequence[SweepRow]) -> tuple[float | None, float | None]:
    """(match, review) per §4.4."""
```

### 9.8 `export.py` (pipeline-engineer)

```python
MANIFEST_NAME = ".manifest.json"

@dataclass(frozen=True, slots=True)
class ExportStats:
    created: int; skipped: int; replaced: int; removed: int; failed: int
    kept_missing: int = 0      # stale exports kept: source file no longer exists (ADR-023)
    kept_unscanned: int = 0    # stale exports kept: source exists but was not scanned
    cleanup_skipped: int = 0   # removals withheld by the mass-removal guard

MASS_REMOVAL_FRACTION = 0.5
MASS_REMOVAL_MIN_FILES = 20

def dest_for(result: ImageResult, outputs: Path) -> Path | None:
    """outputs/matched/<rel> for MATCH, outputs/_review/<rel> for REVIEW, else None."""

def export_results(
    results: Sequence[ImageResult], outputs: Path, *, mode: str, prune: bool = False
) -> ExportStats:
    """§6.2 + §6.3. Per-file export failures are logged and counted, never raised.
    Empty results: WARNING, touch nothing, return zero stats. prune bypasses only the
    mass-removal guard. Raises OSError only if outputs itself is not writable (fatal)."""

def read_manifest_count(outputs: Path) -> int: ...  # 0 if missing or unreadable

def write_reports(
    results: Sequence[ImageResult],
    outputs: Path,
    *,
    model_fingerprint: str,
    settings_summary: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Sort by rel_path, write report.csv and report.json atomically (§6.4), return both paths."""

def atomic_write_text(path: Path, text: str) -> None: ...
```

### 9.9 `cli.py` and `__init__.py` (pipeline-engineer)

```python
app: typer.Typer                 # commands: run, enroll, scan, match, evaluate, bench, doctor
cache_app: typer.Typer           # sub-app "cache" with command "clear"

class RefsChangedError(RuntimeError): ...

def setup_logging(settings: Settings) -> Path: ...   # returns the log file path

def resolve_fingerprint(settings: Settings) -> str:
    """No sessions: provider_tag from index.read_meta(settings.cache_path,
    f"provider_tag:{settings.provider}") or engine.expected_provider_tag(settings.provider),
    then engine.fingerprint_from_settings (§3.5)."""

def get_gallery(
    settings: Settings,
    index: IndexProtocol,
    *,
    engine: EngineProtocol | None,
    allow_enroll: bool,
) -> Gallery:
    """1. Scan refs, then prune_missing(refs root) (only when allow_enroll), then load_refs.
    2. Refs that are not fresh:
       - allow_enroll → enroll_refs(engine, ...) + put_refs. engine must not be None.
       - otherwise → raise RefsChangedError (§6.5).
    3. build_gallery(flip_augment=settings.flip_augment).
    Used by run/enroll/evaluate (allow_enroll=True) and match (False)."""

def match_and_export(
    settings: Settings, index: IndexProtocol, gallery: Gallery, records: Sequence[ImageRecord]
) -> list[ImageResult]:
    """THE single match path (§4.1): load_face_matrix → match_images → write_reports →
    export_results. Used by both run and match. With empty `records` it writes nothing
    (no reports, no manifest, no exports) and returns [], consistent with the CLI (§6.3.1 (e))."""

# __init__.py
def main() -> None:
    from photos_search.cli import app
    app()
```

Order of work in `run` (revised by ADR-020):
1. `load_settings`
2. `setup_logging`
3. `resolve_fingerprint(settings)` (no sessions)
4. Scan inputs. If 0 images: stop here and write nothing (§6.3.1 (e), ADR-023). Then scan refs.
5. **Fast path.** If a cache exists and every ref (`load_refs`) and every input (`split_fresh`) is
   fresh under that fingerprint:
   - skip engine creation;
   - `prune_missing` + `match_and_export`;
   - print the summary.
6. **Otherwise:**
   1. `FaceEngine.from_settings` + `warmup`
   2. `FaceIndex(settings.cache_path, engine.model_fingerprint)`
   3. `set_meta(provider_tag:…)`
   4. `get_gallery(allow_enroll=True)`
   5. `prune_missing`
   6. `index_records`. If interrupted, exit 130.
   7. `match_and_export`
   8. Print the summary.

Error handling: each command body catches `ConfigError`, `EngineError`, `EnrollmentError`,
`RefsChangedError`, `CacheError`, `PipelineError` and fatal `OSError`, then exits 1 with a one-line
message. `KeyboardInterrupt` exits 130.

### 9.10 Test seams

- **Fake engine.** A `FakeEngine` satisfies `EngineProtocol`. It returns fixed detections and
  deterministic unit embeddings (for example, seeded by a pixel value), and uses
  `provider_tag = "det=cpu;rec=cpu"`. With it, every module except the vision ones can be unit
  tested without models. It should record the batch sizes `embed` receives, so tests can assert
  that the batcher's flush policy is used.
- **In-memory index.** `FaceIndex(Path(":memory:"), "fp")` for index and matcher tests.
- **Pipeline modes.** `index_records(..., workers=0)` gives deterministic pipeline tests;
  `workers=2` exercises the threaded path.
- **Shutdown.** Ctrl+C and thread failure are tested by setting `stop_event` from the `progress`
  callback, and by a `FakeEngine` that raises. The test asserts that `index_records` returns
  (`interrupted=True`) or raises `PipelineError` within 5 s. It also asserts the DB is consistent:
  no `faces` rows without their `images` row, and `PRAGMA integrity_check` returns `ok`.
- **Engine padding.** An integration test checks that `embed(k crops)` for k ∈ {1, 5, 32, 33} equals
  the same crops embedded inside a full batch (`atol=1e-4`), and that the output has k rows.
