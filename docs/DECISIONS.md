# Architecture decision records

Format: Context / Decision / Consequences. Status is Accepted unless noted. Add new ADRs at the end;
never renumber. Any change to `src/photos_search/types.py` or to a frozen signature in
`docs/DESIGN.md` §9 needs an ADR here.

---

## ADR-001: Load models directly with insightface 2.0 `get_model` (no `FaceAnalysis`)

**Context.** BUILD_PROMPT §3 forbids `FaceAnalysis` on the hot path: it loads five models
(landmarks, gender/age) and embeds one face at a time. insightface 2.0 differs from 0.7.x (manifest
packages, CoreML compile cache, static SCRFD shapes); Phase 1 verified the 2.0 API (CLAUDE.md).

**Decision.** `engine.FaceEngine` loads `det_10g.onnx` and `w600k_r50.onnx` from
`~/.insightface/models/buffalo_l` via `insightface.model_zoo.get_model(path, providers=[...])`, calls
`det.prepare(0, input_size=(det_size, det_size), det_thresh=...)` and `rec.prepare(0)`, aligns with
`face_align.norm_crop(img, kps, 112)`, and embeds batches with `rec.get_feat(crops)`, then
L2-normalizes (2.0 does not). Missing models are fetched with
`insightface.utils.storage.ensure_available("models", "buffalo_l")`.

**Consequences.** Only two sessions; batched recognition across images. We own normalization and
detection post-filtering. We depend on insightface internals that may change between minor versions;
`uv.lock` pins the version and integration tests catch drift. Never call `rec.prepare(-1)`: a
negative ctx_id forces CPU.

## ADR-002: CoreML-first provider selection with CPU fallback

**Context.** The machine is an Apple M5 without NVIDIA. Phase 1: CoreML detect 10.5 ms vs CPU 37.7 ms;
embed ×6 9.8 ms vs 166 ms. CoreML session creation costs ~4 s on first run (model compile, then
cached).

**Decision.** `provider="auto"` resolves to `[CoreML, CPU]` when CoreML is available, else
`[CUDA, CPU]`, else `[CPU]`. Explicit `coreml|cuda|cpu` are honored or fail fast. If creating a
session with CoreML raises, the engine logs a WARNING and retries on CPU. The effective provider of
each session is part of the model fingerprint (amended by ADR-014).

**Consequences.** Fast by default on this hardware; still works anywhere. A ~4 s startup cost on every
command that creates sessions, so `match` avoids creating them. Per-model provider choice (for
example CPU detector + CoreML recognizer) is left to Phase 6 measurement. CoreML vs CPU numeric
drift was measured (cosine ≥ 0.9974) and is handled by ADR-014. CoreML's per-shape recompilation is
handled by ADR-013.

## ADR-003: Threading model: decode pool, one inference thread, one writer thread

**Context.** Decoding (PIL/cv2) releases the GIL and parallelizes well on threads. ORT sessions are
thread-safe, but CoreML gains nothing from concurrent `Run` calls and the recognizer benefits from
large batches. SQLite allows one writer at a time.

**Decision.** A `ThreadPoolExecutor(workers)` decodes; a feeder thread bounds in-flight decodes with a
`BoundedSemaphore(2×workers)`; exactly one inference thread owns both sessions and batches
recognition across images (flush at `batch_size` crops or when the decoded queue is empty); exactly
one writer thread owns the only SQLite write connection and commits every ≤ 64 images or 1 s.
All queues are bounded. Shutdown and failure handling follow ADR-016. `workers=0` runs the same stage functions sequentially (MVP, tests).
Defaults: `workers = min(8, cpu_count − 2)`, `batch_size = 32`.

**Consequences.** Memory is flat regardless of input count. No multiprocessing pickling or duplicate
model loads. If profiling shows GIL contention in the inference thread's Python code (alignment,
NMS), Phase 6 may try a process pool, which needs its own ADR.

## ADR-004: SQLite (WAL) cache keyed by path, size, mtime, and model fingerprint

**Context.** Incremental scans and near-instant `match` require persisting per-face embeddings.
Settings that change what is detected or embedded must invalidate the cache; settings applied at
match time must not.

**Decision.** `.cache/index.sqlite3` in WAL mode, tables `images`, `faces`, `refs`, `meta` (DESIGN
§3.3). Key `(abs_path, size, mtime_ns, model_fingerprint)`. Fingerprint = first 16 hex of sha256 over
`PIPELINE_VERSION`, the det and rec file hashes, `det_size`, `max_side`, `det_thresh`, `NMS_THRESH`
and the effective provider tag (ADR-014). `min_face_px`, thresholds, `batch_size` and
`flip_augment` are excluded. Rows under an old fingerprint are invisible until `cache clear`. Each
`put_many` is one transaction containing whole images and rolls back on any `BaseException`. Errors
are cached (retried when the file changes). Lookups use a temp table JOIN over only the requested
paths. `run`/`scan` prune rows (all fingerprints) for files that disappeared under the scanned root;
`cache clear` deletes all rows.

**Consequences.** Re-tuning thresholds or `min_face_px` needs no decoding. Changing `det_size`,
`max_side`, the provider, or bumping `PIPELINE_VERSION` rescans everything. Old-fingerprint rows use disk until cleared; `doctor` reports them.
Embeddings (2 KB per face) are stored locally and never leave the machine; `.cache/` is gitignored.

## ADR-005: Image score = max over faces of max over refs (not a mean template)

**Context.** BUILD_PROMPT §3 specifies max-over-refs. A mean template (average of ref embeddings) is
more robust to one bad ref but loses pose and age diversity across refs.

**Decision.** Score each face against every gallery row and take the max; image score is the max
over eligible faces. Guard against bad refs at enrollment instead: quality gate (det_score ≥ 0.6,
face ≥ 80 px) excludes weak refs, and the pairwise consistency check warns when a ref's mean
similarity to the others is < 0.30.

**Consequences.** Better recall on varied poses. One wrong-person ref directly adds false positives,
so the consistency warning is prominent in `enroll` and `run` output. Phase 6 may evaluate a
mean-template or top-k variant with eval data; switching needs an ADR.

## ADR-006: Export manifest for idempotency and stale cleanup

**Context.** Re-running with new thresholds changes statuses; files exported earlier into `matched/`
or `_review/` must disappear when they no longer qualify, but user-added files in those dirs must
never be deleted.

**Decision.** `outputs/.manifest.json` lists every file this tool created (dest → src, mode). Export
creates or verifies desired files (skip when identical), deletes manifest entries that are no longer
desired, prunes empty dirs up to `matched/` and `_review/`, then writes the manifest atomically.
Reports are written atomically, sorted by `rel_path`, with no timestamps.

**Consequences.** Idempotent, deterministic outputs; `match` after `run` is byte-identical. A lost
manifest means stale files are not removed (warning logged) until the user clears `outputs/`.
Amended by ADR-023: exports whose source is missing or unscanned are never deleted, an empty scan
writes nothing, and mass removals need `--prune-exports`.

## ADR-007: Project subagents are not loadable mid-session; general-purpose agents adopt role files

**Context.** The subagents in `.claude/agents/*.md` were created during Phase 1 of the same Claude
Code session. Claude Code loads project subagent definitions at session start, so they cannot be
invoked by `subagent_type` in the session that created them.

**Decision.** The orchestrator launches general-purpose agents whose prompt first instructs them to
read `.claude/agents/<role>.md` and adopt it fully (responsibility, file ownership, definition of
done, report format). Tool restrictions in the role's frontmatter are honored by convention, not
enforced.

**Consequences.** Same role separation and ownership rules; weaker enforcement (an agent could in
principle write outside its files), so the orchestrator checks `git status` against the ownership map
after each delegation. In a fresh session the named subagents can be used directly.

## ADR-008: Store the enrolled gallery in the cache (`refs` table)

**Context.** `match` must work "from cache only, with no image decoding" (BUILD_PROMPT §5).
Recomputing the gallery would decode refs and create ORT sessions (~4 s CoreML).

**Decision.** Per-ref enrollment results (chosen face bbox, det_score, face_px, embedding, flipped
embedding, quality flag, warnings, error) are stored in a `refs` table with the same key and
freshness rules as `images`. `build_gallery` is a pure function over cached `RefFace`s. `run` and
`enroll` re-enroll only refs that are not fresh. **`match` never decodes and never creates sessions:
if any ref is new or changed (not fresh in the cache), it fails with exit 1 and the message
"refs changed; run 'photos-search enroll' or 'photos-search run'".** A removed ref simply drops out
of the gallery (no decoding needed). Flip embeddings are always stored, so `flip_augment` is a
match-time switch. (Revised after design review; the first draft re-enrolled changed refs lazily
inside `match`.)

**Consequences.** `match` is always near-instant and has a strict "no decoding" guarantee; a user
who edits refs must run `enroll` or `run` once. Re-tuning `flip_augment` is free. Slightly more
schema.

## ADR-009: Ref quality failures exclude the ref; consistency outliers only warn

**Context.** BUILD_PROMPT §5 asks for quality checks and a consistency warning but does not say
whether a failing ref is used.

**Decision.** Refs with no face, a decode error, `det_score < 0.6`, or face min side < 80 px
(original pixels) are excluded from the gallery and flagged in the `enroll` table. A ref whose mean
similarity to other usable refs is < 0.30 stays in the gallery with a warning, since the check cannot
tell which ref is wrong. Zero usable refs is fatal; one usable ref is a warning.

**Consequences.** Poor refs do not silently add false positives. A user with only low-quality refs
gets a clear failure listing the reasons.

## ADR-010: `min_face_px` in original pixels; ineligible-only images are `no_match` with null score

**Context.** Faces are detected on a downscaled image but reported in original coordinates. An image
may contain faces that are all smaller than `min_face_px`.

**Decision.** Bboxes, kps and `min_face_px` all use original (EXIF-oriented, full-resolution) pixel
units. An image with ≥ 1 face but no eligible face gets status `no_match`, `best_score = null`,
`best_bbox = ""`, and `n_faces` counts all faces. Zero faces → `no_face`.

**Consequences.** The report is resolution-independent and `min_face_px` can be re-tuned from the
cache. A face that is large in a 48 MP original but small after downscaling to 1920 px may still be
eligible; the Phase 6 quality loop evaluates `max_side` for this.

## ADR-011: Global flags are per-command options

**Context.** BUILD_PROMPT §5 lists "global flags". Typer callback options would have to appear before
the command name (`photos-search --threshold 0.5 match`), which is error-prone.

**Decision.** Global flags are shared `Annotated` option aliases added to every command that uses
them, placed after the command (`photos-search match --threshold 0.5`). Precedence: CLI flag >
`photos-search.toml` in cwd > defaults.

**Consequences.** Natural CLI usage and `--help` per command shows the flags. Commands that do not
use a flag (for example `cache clear` and `--threshold`) do not accept it.

## ADR-012: `match` reports un-indexed inputs as `error`

**Context.** Reports must contain one row per input image. `match` never decodes, so inputs added
since the last `scan`/`run` have no cache row.

**Decision.** Such inputs get status `error` with message `"not indexed; run 'photos-search scan'"`,
and `cli` prints the count as a warning.

**Consequences.** The one-row-per-input invariant holds and the gap is visible. After `run`, all
inputs are indexed, so `match` output equals `run` output.

## ADR-013: Recognizer always runs at one fixed, padded batch size

**Context.** Measured on this machine: CoreML recompiles the recognizer whenever the batch shape
changes (2–7 s each time) and keeps only the most recent shape; a sequence of batch sizes
5 → 7 → 32 → 5 recompiled every time. With a repeated shape, batch 16 takes 24 ms and batch 64
98 ms. Variable-size flushes (the natural result of batching across images) would therefore be
catastrophically slow. This closes PLAN risk R1.

**Decision.** `FaceEngine.embed` always calls the recognizer with exactly `batch_size` crops
(`Settings.batch_size`, default 32): inputs are chunked into groups of `batch_size`, the last group
is zero-padded (`np.zeros((112,112,3), uint8)`), and only the real rows are kept. This is part of the
`EngineProtocol.embed` contract (types.py docstring). The detector likewise runs only at
`(det_size, det_size)` and is created with `_coreml_detector_input_size=(det_size, det_size)`.
`warmup()` triggers the single compile before any timing. The inference thread's flush policy is:
pending crops ≥ `batch_size`, or 50 ms without a new decoded image, or end of input (DESIGN §2.6).

**Consequences.** One compile per process (cached by insightface across runs); small flushes cost a
full-batch run (~24–50 ms), which is acceptable and far below a recompile. Wasted compute on padding
is bounded by one partial batch per flush. Changing `--batch-size` costs one recompile; Phase 6
sweeps must warm up per value. `batch_size` does not enter the fingerprint because padding makes the
output independent of it (within float noise, verified by an integration test).

## ADR-014: Effective providers, NMS threshold and a pipeline version in the fingerprint

**Context.** Measured: CoreML vs CPU embedding cosine ≥ 0.9974, small but non-zero drift. A cache
that mixes providers could make results depend on which provider happened to index which image. The
review also noted that detector NMS and decode/embedding code changes alter cached output without
changing any model file.

**Decision.** The fingerprint canonical string adds `PIPELINE_VERSION` (int constant in `engine.py`,
bumped in the same PR as any change to decode, detection post-processing, alignment, or embedding
normalization/padding), `NMS_THRESH` (0.4, set explicitly on the detector), and
`provider_tag = "det=<ep>;rec=<ep>"` built from each session's effective first provider after any
CoreML→CPU fallback. Commands that create an engine use `engine.model_fingerprint` and store
`meta['provider_tag:<preference>']`; `match`, `cache` and `doctor` resolve the tag from that meta key
(falling back to the expected tag from `select_providers`) so they need no sessions. Amends ADR-002
and ADR-004.

**Consequences.** The cache never mixes providers or pipeline versions; switching `--provider`
triggers a full rescan (by design). A silent CoreML→CPU fallback also changes the fingerprint; `cli`
logs a WARNING when the effective tag differs from the expected one.

## ADR-015: Pre-freeze `types.py` revisions after design review

**Context.** The design review requested changes to the frozen interfaces before sign-off. Changes to
`types.py` require an ADR even though these precede the freeze.

**Decision.**
1. `ImageResult.to_row()` coerces every value to a plain Python type: `str` path/status/error,
   `int(n_faces)`, `round(float(score), 4)`, and `round(float(v))` (a Python int) per bbox value.
   numpy scalars never reach `csv`/`json`, so the reports are byte-stable.
2. `EngineProtocol.embed` documents the fixed padded batch contract (ADR-013).
3. `IndexProtocol` gains `prune_missing(root, present) -> int`; `put_many` documents rollback on
   `BaseException`; `load_face_matrix` documents requested-paths-only lookup.
4. `CacheStats.n_stale_rows` counts image and ref rows under other fingerprints.

**Consequences.** Implementers get these guarantees from the frozen contract; FakeEngine and the
real engine must both honor the padding contract (the fake just returns rows for real crops).

## ADR-016: Deadlock-free pipeline shutdown

**Context.** Review blocker: with blocking `put`/`get`/`acquire` and in-queue sentinels, Ctrl+C or a
thread dying could leave other threads blocked forever (for example a decode worker blocked on a full
`decoded_q` after the inference thread died).

**Decision.** Every blocking call polls with a timeout (`POLL_S = 0.1`, or `IDLE_FLUSH_S = 0.05` for
the inference get) and re-checks `stop_event`. End-of-stream is an `Event` set in each thread's
`finally` (never an in-queue sentinel that could itself block). After a stop, the inference thread
discards its partial batch and drains `decoded_q`, releasing a semaphore permit per item; decode jobs
that see the stop drop their result and release their permit. Only the feeder thread creates and
shuts down the decode pool (`cancel_futures` on stop). Thread exceptions are captured, set
`stop_event`, and are re-raised on the main thread as `PipelineError` after the joins.
`index_records` catches `KeyboardInterrupt` in both modes and returns
`PipelineStats(interrupted=True)`; `put_many` rolls back on `BaseException`.

**Consequences.** Every exit path terminates within about `POLL_S` plus one in-flight decode/batch;
the cache contains only complete images. Slightly more code than sentinel queues; tests cover stop
and thread-failure paths with a 5 s deadline.

## ADR-017: Resolved paths with a nesting check; threshold clamping

**Context.** Review: relative or overlapping paths could make the tool write inside `inputs/` or
`refs/` (violating the data-safety rules) or re-scan its own exports. Also, `--threshold 0.30` alone
would conflict with the default `review_threshold = 0.35`.

**Decision.** `load_settings` resolves all paths (expanduser, cwd-relative, `resolve()`) and raises
`ConfigError` if `outputs` or `cache_dir` equals or is inside `inputs` or `refs`, or if `inputs` or
`refs` equals or is inside `outputs`. For thresholds: if only `threshold` is explicit and it is below
the default review threshold, `review_threshold` is clamped to it (and symmetrically when only
`review_threshold` is explicit and above the default threshold); a `ConfigError` naming both values is
raised only when both are explicit and `review_threshold > threshold`.

**Consequences.** Data-safety rules are enforced by construction. Single-flag threshold tuning just
works; the review band is empty when clamped (logged at INFO).

## ADR-018: Status thresholds compare the 4-decimal rounded score

**Context.** Phase 3 code review found that a float32 score of 0.44999999 compared below the float64
threshold 0.45. The image got status `review` while the report showed `best_score` 0.45, so the
report contradicted itself.

**Decision.** Status is decided on `round(float(score), 4)`, which is exactly the value written to
`report.csv` and `report.json`. The comparisons are `rounded >= threshold` → `match` and
`rounded >= review_threshold` → `review`. The `evaluate` threshold sweep uses the same rounded
scores. This supersedes the "compare the float32 score" wording in the first DESIGN §4.2.

**Consequences.** Status and reported score always agree, and users can reason about thresholds
from the report alone. The effective resolution is 1e-4, far below both embedding noise and CoreML
vs CPU drift. `match` and `evaluate` stay consistent.

The same review also decided the export safety rules in DESIGN §6.3.1 and a `match` that never
creates the cache or downloads models (§6.5). These refine ADR-006 and ADR-008 and change no
product behavior.

## ADR-019: Threaded pipeline is the default (workers = 8)

**Context.** Phase 6a (`benchmarks/RESULTS.md`, experiments 1, 2, 5, 6). With the sequential
baseline, decode took 82% of wall time on the synthetic set, and CPU utilization was 1.4 cores.

**Decision.** The threaded pipeline (DESIGN §2.2–2.6) is the default, with
`workers = min(8, cpu_count − 2)`, which is 8 on the M5. `workers = 0` remains the sequential mode
for tests and debugging. The other settings keep their defaults:
- `batch_size = 32`: the sweep measured 8 / 16 / 64 at 3–13% slower.
- CoreML for both models: CPU is 3.8× slower for the detector (37.5 vs 9.9 ms) and 16× slower for
  the recognizer (22.8 vs 1.45 ms per face).

Measured, median of 3 runs with a 45 s cool-down:

| | sequential | threaded (8) | speed-up |
|---|---|---|---|
| synth (300 images, mixed JPEG/PNG/HEIC, 1–48 MP) | 10.59 img/s | 44.00 img/s | **4.2×** |
| real inputs (328 JPEGs) | 27.38 img/s | 37.87 img/s | **1.38×** |

Worker sweep on synth (4 / 6 / 8 / 10): 34.85 / 40.79 / **41.01** / 37.65 img/s.

**Consequences.**
- The inference thread is now 98–99% busy, so decode is no longer the bottleneck. Further gains
  need a faster detector or recognizer (see ADR-021, `det_size`).
- Match results are identical to sequential mode (0 diffs at 4 decimals).
- Peak current RSS stays flat with input count (see PLAN R5).
- No change to `config.py` defaults was needed.

## ADR-020: A fully cached `run` skips engine creation

**Context.** `run` used to create the engine first (1.5 s creation plus 3.8 s CoreML warm-up), even
when every ref was enrolled and every input was fresh. Phase 6a experiment 10 measured a fully
cached `run` at 5.8 s.

**Decision.**
1. `run` first resolves the fingerprint without sessions (`resolve_fingerprint`), exactly as
   `match` does (ADR-014).
2. If every ref and every input is fresh under that fingerprint, it goes straight to
   `match_and_export` without creating an engine.
3. Otherwise it creates the engine and continues as before, using `engine.model_fingerprint`.

The result is 5.8 s → **0.23 s**, and `report.csv` stays byte-identical.

**Consequences.**
- **Trade-off:** the shortcut trusts the provider tag cached in `meta`. If the effective provider
  would change (for example, CoreML becomes unavailable), a fully cached `run` still reports from
  the old-provider cache. It is only corrected when something needs indexing: then the engine is
  created, its effective fingerprint differs, and everything is rescanned under the new provider.
  This matches the `match` semantics of ADR-008 and ADR-014.
- **Mitigation:** `doctor` shows the effective providers and the fingerprint. `cache clear` forces
  re-indexing.
- **Sticky CPU fallback (final review):** the fully cached `run` reads the provider tag stored in
  `meta`, as `match` does. Suppose an earlier run fell back from CoreML to CPU and stored
  `det=cpu;…`. Later fully cached runs keep using that CPU-tag cache and never retry CoreML,
  because no engine is created to refresh the tag.
  - Results stay valid: the CPU embeddings are consistent with each other.
  - To return to CoreML, run `photos-search cache clear` and then `run`, or any `run` that needs
    indexing under the CoreML fingerprint.
- DESIGN §9.9 "Order of work in `run`" is updated accordingly.

## ADR-021: Rejected optimizations (Phase 6a)

**Context.** BUILD_PROMPT 6a keeps an experiment only if it improves throughput by ≥ 3% without
regressing the other dataset by > 3%, and keeps match results identical at 4 decimals. The numbers
come from `benchmarks/RESULTS.md` (median of 3 runs).

**Decision.** The following were measured and not adopted:

| # | Experiment | Measurement | Why rejected |
|---|---|---|---|
| 3 | JPEG decode with `cv2.IMREAD_REDUCED_COLOR_{2,4,8}` instead of PIL `draft` | Sequential JPEG decode −9%. End to end: inputs 37.48 vs 37.38 (+0.3%), synth +1.4%. | Below 3%. Decode is off the critical path, because inference is 99% busy. It would also need a `PIPELINE_VERSION` bump. |
| 3b | PyTurboJPEG | Not installable with uv alone: it needs the system `libturbojpeg` (Homebrew). Pillow already bundles libjpeg-turbo. | Skipped: an external dependency outside uv. |
| 4 | HEIC `pillow_heif` `DECODE_THREADS` 1/2/4/8 | 37 HEICs: 12.66 / 12.51 / 12.55 / 12.44 s | At most 1.7%. The synth HEICs are single-tile. |
| 5 | Recognizer batch size 8/16/64 vs 32 | inputs 32.44 / 33.28 / 34.37 vs 37.38 img/s | 3–13% slower. Each shape also costs a CoreML compile (ADR-013). |
| 6 | CPU EP for the detector and/or recognizer | detector 37.5 vs 9.9 ms; recognizer 22.8 vs 1.45 ms per face | CPU is 3.8× / 16× slower. |
| 7 | `intra_op_num_threads` 2/4 vs default | Within the ±8% repeat drift | No effect: CoreML runs off the ORT CPU pool. |
| 9 | float16 embedding storage / SQLite batch size | Writes are < 0.3% of wall. float16 changes `round(score, 4)` for **7%** of faces (max \|Δ\| 4.9e-5). | It violates the identical-at-4-decimals rule, and writes are not a bottleneck. |
| 11 | Full-batch-only embed (carry the remainder; batch fill 67% → 99%) | inputs +5.6%, synth **−6.4%** (reproduced) | The other dataset regressed by more than 3%. |

**Deferred (not rejected):** `det_size` 480 instead of 640 (experiment 8).
- Speed: +11% on inputs, +4% on synth.
- Accuracy: 2.3% fewer faces detected on inputs (1617 → 1580), and 311 of 328 results differ.
- This is an accuracy change. It needs quality-loop sign-off on a labelled eval set, and `eval/` is
  empty. Adopting it later requires an ADR; it changes the fingerprint through `det_size`.

**Consequences.** The shipped pipeline is the baseline plus ADR-019 and ADR-020. The remaining
throughput levers (`det_size`, a faster recognizer) are quality decisions, tracked in PLAN R16.

## ADR-022: More input formats without new dependencies

**Context.** The owner asked for broader input format support. Camera RAW was explicitly declined:
it would need rawpy/LibRaw, a new native dependency. Pillow 12.3 already reads several more formats.

**Decision.** `IMAGE_EXTENSIONS` adds `.jfif .jpe .mpo .avif .avifs .tif .tiff .gif`, with no new
dependencies (HEIC/HEIF stay on pillow-heif). Decode rules (DESIGN §9.2):
- Multi-frame formats (GIF, AVIFS, multi-page TIFF, MPO) always decode frame 0 (`seek(0)` before
  the size guard).
- `.jfif`, `.jpe` and `.mpo` use the JPEG `draft` fast path. Exception: MPO-structured files with a
  `.jpg`/`.jpeg` suffix (many phone JPEGs are MPO because of gain maps) keep their previous full
  decode, so their cached output does not change.
- LAB TIFFs are converted to sRGB with ImageCms; float (`F`) TIFFs are scaled by their value range;
  GIF transparency is composited on white.
- `PIPELINE_VERSION` is not bumped: output for every previously supported format is byte-identical
  (verified).

**Consequences.**
- No re-index is needed; existing caches stay valid.
- The MPO-`.jpg` exception is to be removed at the next `PIPELINE_VERSION` bump.
- An AVIF with the `mif1` brand may be opened by pillow-heif instead of Pillow's AVIF plugin. Both
  decode correctly.
- Embedded colour profiles are still ignored.

**Amendment (code review, feat/more-formats).** Two rare misnamed-file cases now decode
differently than before: a float (`F`) TIFF saved with a `.png`/`.jpg` name (now range-scaled), and
a GIF with keyed transparency named `.jpg` (now composited on white). `PIPELINE_VERSION` is still
not bumped: such files are rare and at worst their fresh cached rows differ from what a re-decode
would produce; they are refreshed at the next version bump or when the file changes.

## ADR-023: Stale cleanup never deletes exports whose source is missing

**Context.** The inputs folder was emptied between sessions. The next `run` found no images,
matched nothing, and the ADR-006 stale cleanup deleted two previously exported copies from
`outputs/matched/`. Their sources were gone, so those exports may have been the only remaining
copies. The old rules (an empty inputs folder writes empty reports; every manifest entry that is
no longer desired is deleted) treated "the source disappeared" the same as "the photo no longer
matches".

**Decision.** (DESIGN §6.3, §6.3.1 (e)–(g); amends ADR-006.)
1. **Empty scan writes nothing.** If the inputs scan finds 0 images, `run` and `match` stop right
   after the scan: a WARNING is logged, the previous reports, manifest and exports are kept, and
   the exit code is 0. `run` does not load models or prune the cache. This supersedes the earlier
   "empty inputs writes empty reports" rule. `export_results([])` is also a no-op as a backstop.
2. **Only provably stale exports are removed.** An export is removed only if its source still
   exists, was part of this scan, and now belongs in no bucket or a different one. Exports whose
   source is missing (`kept_missing`) or exists but was not scanned (`kept_unscanned`) are kept
   on disk and in the manifest.
3. **Mass-removal guard.** If a cleanup would remove more than 50 % of the manifest **and** more
   than 20 files, it is skipped entirely (`cleanup_skipped`, WARNING) unless `--prune-exports` or
   toml `prune_exports = true` is set.
4. `export.ExportStats` gains `kept_missing`, `kept_unscanned` and `cleanup_skipped` (default 0),
   shown in the summary when non-zero. `types.py` is unchanged.

**Consequences.**
- Safer: no run can delete the only copy of a photo, and a wrong `--inputs`, an unmounted drive or
  a mass threshold change cannot wipe `outputs/` silently.
- Stale duplicates after renames: renaming or moving an event folder exports the photos under the
  new path and keeps the old copies (`kept_missing`). The owner deletes them manually; the next
  export then drops their manifest entries (amendment below).
- `--prune-exports` bypasses only the mass-removal guard (rule 3). It does **not** override rule
  2: exports of missing or unscanned sources are never deleted by the tool.
- `outputs/` can grow with orphaned exports over time; this is accepted in exchange for never
  losing data.
- The public `pipeline.match_and_export` with empty records writes nothing (no reports, manifest
  or exports) and returns `[]`, matching the CLI's empty-scan behaviour (rule 1).

**Amendment (code review, feat/more-formats): identity-based checks.** (DESIGN §6.3.)
- **Context.** Path-string checks misfired: a source seen through Unicode NFC vs NFD names, APFS
  case-insensitive spellings or a symlinked `--inputs` looked "missing" or "unscanned"; a
  tracked dest the user had edited or replaced could still be overwritten or deleted; entries for
  dests the owner deleted persisted forever; on case-insensitive volumes, removing a stale key
  could delete the file that a differently-cased desired key points to.
- **Decision.**
  - "Source exists and was scanned" is decided by file identity `(st_dev, st_ino)`.
  - Manifest entries record `size`, `mtime_ns` and `ino` (copy/hardlink) or `target` (symlink)
    of each export. A dest that no longer matches its recorded identity is user-owned: never
    replaced or removed, WARNING, counted in `failed`, entry dropped.
  - Entries whose dest no longer exists are dropped.
  - Stale-key removal skips dests that are `samefile` with a desired dest (case aliases).
  - Old manifests without the new fields remain valid (entries trusted, fields added on the next
    create or verify). Manifest `version` stays 1.
- **Consequences.** This replaces the earlier "kept entries persist (harmless)" wording. A user's
  edit to an export is never lost. `kept_missing` now counts only kept files that still exist.
  `types.py` is unchanged.

## ADR-024: Source abstraction; Drive files are ordinary `ImageRecord`s

**Context.** DRIVE_PROMPT §5b asks for a `Source` protocol shared by local folders and public
Google Drive links, with zero change to local behaviour. RECON §9 shows that everything after
discovery works on `ImageRecord`s keyed by `str(path)`, `size` and `mtime_ns`, and that about 500
tests build `ImageRecord` and `ImageResult` positionally.

**Decision.** (docs/drive/DESIGN.md §4.)
- Contracts live in `src/photos_search/sources/base.py` (stdlib + `types` only, never httpx):
  `Source`, `DriveSourceProtocol`, `DriveClientProtocol`, `DriveIndexProtocol`,
  `DriveDownloader`, callable Protocols for every cross-module function, frozen dataclasses
  (`SourceItem`, `DriveItem`, `DriveRoot`, `DriveLink`, `ListingResult`, ...), enums, constants
  and exceptions.
- `SourceItem` wraps an `ImageRecord` (plus `DriveItem` metadata for Drive) instead of replacing
  it. `LocalSource(root).records()` is `imageio.scan_images(root)`; local records are unchanged.
- A Drive file is `ImageRecord(path=Path("drive:<fileId>"), rel_path="drive/<root dir>/<path>",
  size=<files.size>, mtime_ns=0, version_key=<md5 or size+modifiedTime>)`. `drive:` paths are
  never absolute, so no filesystem-prefix logic (`prune_missing`, local export identity) can
  match them.
- `types.py`, additive only: `ImageRecord.version_key: str = ""` (trailing, defaulted) and
  `PipelineStats.n_fetch_failed: int = 0`. `types.IndexProtocol` gets no new methods (Drive
  methods are in `DriveIndexProtocol`, so existing fakes still satisfy it).

**Consequences.** Matcher, face matrix, status rules, and `ImageResult` need no change; a Drive
result's `abs_path` is `Path("drive:<id>")`. Code must decide "is Drive" from
`is_drive_source_id(str(abs_path))`, never from `rel_path` (a local folder can be named `drive`).
Using `Path` for a non-path is a deliberate, documented trade-off to avoid changing a frozen type
used everywhere; only the decode step ever touches `record.path` as a file, and Drive records
never reach it (ADR-026). Refs stay local.

## ADR-025: Additive cache migration tracked by `schema_revision`; `SCHEMA_VERSION` stays 1

**Context.** Existing local rows must stay fresh without a re-scan, `match` opens the cache with
`create=False`, and there is no migration mechanism (RECON §3.3). The orchestrator recommended a
`schema_version` 1 → 2 migration, but `tests/test_index.py` asserts `SCHEMA_VERSION == 1` and
`meta.schema_version == "1"`, and all existing tests must pass unchanged. A version bump would
also make older binaries refuse the file, although the change is backward compatible.

**Decision.** (DESIGN §6.)
- `SCHEMA_VERSION` keeps meaning "readers older than this cannot use the file" and stays 1. A new
  `meta.schema_revision` (`index.SCHEMA_REVISION = 1`) tracks additive migrations.
- Revision 1, in one `BEGIN IMMEDIATE` transaction on every open (including `create=False` and
  new databases, which run the unchanged v1 DDL first): `ALTER TABLE images ADD COLUMN
  version_key TEXT NOT NULL DEFAULT ''` (guarded by `PRAGMA table_info`), `CREATE TABLE IF NOT
  EXISTS drive_roots` and `drive_items`, two indexes, and `schema_revision = '1'`. Idempotent,
  rolled back on any error.
- Freshness adds `images.version_key = want.version_key`. Local rows and local records both have
  `''`, so local freshness is unchanged. Drive freshness = same `drive:<id>` + same `version_key`
  + same fingerprint (`mtime_ns` is always 0 and `size` is implied by the version key).
- Mapping Drive's version into `size`/`mtime_ns` alone was rejected: an md5 does not fit an
  integer column without hashing tricks, and a separate column keeps the local semantics provably
  untouched.
- `clear()` also deletes `drive_items` and `drive_roots` (other people's file names).

**Consequences.** No re-scan; old binaries can still open a migrated cache (they ignore the new
column and tables). `match` gains one write on the first open of an old cache (it already wrote
`last_fingerprint`). A future non-additive change bumps `SCHEMA_VERSION` as before. Drive
renames re-use cached embeddings (the version key does not change).

**Amendment (design review 1).**
- The migration runs after the existing `schema_version > 1` refusal.
- `drive_items` gains `skip_reason` (so `match` can rebuild the reported-skip rows) and
  `complete_listing_id`. `drive_roots` gains `last_complete_listing_id` and `link_ids` (link ids
  of shortcut roots).
- An incomplete listing never replaces the last complete snapshot: `load_drive_items` returns
  the rows of the last listing merged with the rows of the last complete listing (one per file;
  on a `rel_path` collision the newer listing wins). `run` always uses its own listing.

## ADR-026: Bytes decoding and an optional `fetch` hook; fetch failures are never cached

**Context.** Decoding is path-based (`_decode(path)` with a suffix-dependent MPO draft rule) and
runs inside the decode pool threads, where `inflight = 2*workers` already bounds work (RECON §6).

**Decision.** (DESIGN §4.6, §4.7.)
- vision-engineer adds `imageio.decode_bytes(record, data, max_side, *, suffix=None,
  orig_size=None)` sharing one core with `_decode`, with the same empty-file message and the MPO
  rule driven by the suffix of `record.rel_path` (the sanitizer keeps image suffixes).
- `index_records(..., fetch: FetchFn | None = None)`. `fetch=None` runs today's code. With a
  fetch, each pool thread calls `fetch(record) -> FetchedBlob`, decodes the bytes, and closes the
  blob, which releases its reservation in the client's byte budget (512 MB), so bytes are bounded
  through decode.
- Local and Drive records are indexed in two sequential `index_records` calls (local first,
  unchanged; Drive with `workers = drive concurrency`), so Drive downloads run in the decode pool
  and overlap with inference.
- `FetchError` (per item) is logged, counted in `PipelineStats.n_fetch_failed`, and **not
  written** to the cache: transient failures (quota, rate limit, offline) must be retried next
  run, while cached errors would count as fresh forever. Only failures of fully downloaded,
  verified bytes (decode/detect errors) are cached, as for local files. Other exceptions from
  `fetch` abort with `PipelineError`.

**Consequences.** Pixel identity between local and Drive decoding is testable with one matrix.
Local and Drive indexing do not overlap each other (a Phase 6 experiment). A file that always
fails to download is re-attempted every run (visible as `error` with an `error_reason`).

**Amendment (design review 1).**
- `index_records(..., decode_limit=None)`: in fetch mode a per-call `BoundedSemaphore(decode_limit)`
  (default `workers`; the CLI passes `settings.workers`) wraps `decode_bytes`. Download
  concurrency therefore no longer multiplies full-resolution decodes.
- Fetch-mode queues are sized by `decode_limit`: `decoded_q = 2*decode_limit` and
  `inflight = workers + 2*decode_limit`.
- The sequential path (`workers == 0`) handles fetch failures inline with the same rules.
- `FetchError(suppressed=True)` (breaker open, ADR-036) is logged at DEBUG.
- `decode_bytes` has no `orig_size` parameter (ADR-034).

## ADR-027: Report columns and JSON keys only when a Drive source is present

**Context.** DRIVE_PROMPT §5b asks for `source_kind, source_id, web_link, error_reason`; the local
reports must stay byte-identical (locked by tests and the Phase 0 baseline).

**Decision.** (DESIGN §12.)
- `write_reports(..., sources: ReportSources | None = None)`. `None` executes today's code.
- With Drive: CSV header `REPORT_COLUMNS + SOURCE_REPORT_COLUMNS`; each row gets the four extra
  keys after `error`; report.json gets `"sources"` (one summary per source, no timestamps)
  between `"summary"` and `"results"`; `"version"` stays 1 (additive).
- Order: `(rel_path, kind_rank, source_id)`, which equals today's `rel_path` order for local-only
  data.
- Drive image candidates skipped as `too_large` or `cannot_download` get `error` rows; other
  skips (non-images, Google-native, duplicates, hidden) appear only in `sources[].skipped`.
- `error_reason`: `""`, `decode_failed`, `not_indexed`, a `DriveErrorReason`, or a reported
  `SkipReason`; a fetch failure's plain message replaces the `error` text.

**Consequences.** Consumers of local reports see no change. A mixed report has ten columns;
re-running an unchanged Drive folder reproduces the same bytes.

## ADR-028: Separate Drive export namespace with a per-root manifest; cleanup needs a complete listing

**Context.** Local export identity is `(st_dev, st_ino)` of a source file, which Drive items do not
have; sharing `outputs/.manifest.json` would let one source's run classify the other's entries
(RECON §10 risk 3). DRIVE_PROMPT §2 rule 2 forbids cleanup after an incomplete listing.

**Decision.** (DESIGN §11.)
- `export.export_results` receives only local results and is unchanged.
- New `export_drive.export_drive_results` per root writes `outputs/{matched,_review}/drive/<root
  dir>/...`, with its manifest at `outputs/.drive/<rootId>.json` (outside `matched/`). Download to
  `.<name>.tmp-<pid>` in the dest dir, size + md5 verified, `os.replace`. Idempotent by version
  key and dest identity. A dest not in the manifest, or changed by the user, is never
  overwritten or removed.
- `hardlink`/`symlink` modes fall back to copy (`mode: "copy-fallback"`) with one WARNING per run.
- Cleanup for a root runs only when that root's listing in THIS run is complete and its old
  manifest was readable; ADR-023 rules apply per root (files missing from Drive are kept, error
  and not-indexed results are carried over, mass-removal guard per manifest, `--prune-exports`
  bypasses only the guard). `match` never cleans Drive exports (no listing).
- Cache pruning follows the same gate: `prune_drive_root(root_id, present_ids)` only after a
  complete listing; local `prune_missing` can never see `drive:` rows.
- A local inputs folder named `drive/`: both writers refuse files not in their own manifest; a
  WARNING is logged only in runs that include Drive.
- `match` without network (or without a key) exports nothing new for Drive: `report_only`,
  WARNING.

**Consequences.** Drive and local exports cannot delete each other's files. An interrupted or
failing listing blocks deletions, never additions. Stale Drive exports can accumulate when
listings keep failing, the same trade-off as ADR-023.

**Amendment (design review 1, security).**
- **Manifest keys are untrusted input.** An entry is used only if its key passes `_safe_rel` and
  starts with `<bucket>/drive/<root.dir_name>/` (`dir_name` from the resolved root, never from
  the manifest), its `file_id` is a valid id, and its types are right. The manifest's `root_id`
  must equal the root's. Rejected entries are counted (`ignored_entries`) and never acted on. A
  root whose dir name changed (renamed on Drive) leaves its old tree in place and exports anew.
- `_guard` (no-symlink `lstat` walk plus a realpath-inside check) runs before every temp create,
  rename, unlink and rmdir. rmdir is never recursive.
- Each root's export starts by sweeping orphaned `.<name>.tmp-<pid>` files
  (`DRIVE_TEMP_NAME_RE`) under its dirs. Sanitized names never start with `.`. Temp files are
  created with `O_CREAT|O_EXCL|O_NOFOLLOW`.
- Our own export with the same file id and version key is **moved** (`os.rename`, `moved`) to its
  new key instead of re-downloaded. This covers Drive renames, new duplicate suffixes and bucket
  changes, and needs no complete listing because no data is lost.
- Every per-file `OSError` (including `ENAMETOOLONG`) counts as `failed` and never aborts.
- In a Drive run with 0 local records, `export_results` is not called (no misleading "keeping N
  previous exports" warning). Local-only runs are unchanged.

## ADR-029: Name sanitizer keeps Unicode; duplicates get an id suffix on every member

**Context.** Drive names may contain `/`, control characters, `.`/`..`, trailing dots, and
duplicates in one folder; APFS is case-insensitive and limits names to 255 bytes. The user's
folders are largely Thai.

**Decision.** (DESIGN §10.2, exact steps and examples.) NFC; replace `/`, `\`, NUL, `Cc`
controls, line/paragraph separators and bidi controls with `_`; strip trailing dots and spaces;
a leading `.` becomes `_`; empty → `_`; cap at 200 UTF-8 bytes keeping an extension of ≤ 16 bytes.
In one folder, names that collide after `casefold()` **all** get `__<first 8 id chars>` before the
extension (full id if the prefixes collide). Folders and files share one namespace. Root dirs are
`<sanitized name>__<rootId[:8]>`. Containment is proven lexically and re-checked with realpath
and a no-symlink walk before every write.

**Consequences.** Output is deterministic and independent of listing order. Suffixing every member
(instead of all but the "first") avoids depending on Drive's unspecified order, at the cost that a
new duplicate appearing later renames the existing file's export (handled by the normal
move/cleanup path after a complete listing). Emoji and Thai names are preserved.

**Amendment (design review 1).**
- Unicode `Cf` (except U+200C ZWNJ and U+200D ZWJ) and `Cs` are also replaced. Emoji tag
  sequences (subdivision flags) lose their tags; ZWJ emoji are kept.
- The collision key is `NFC(casefold(NFC(x)))`.
- After suffixing, the whole folder is re-checked. Colliding suffixed members escalate to the
  full id, then to `__<id>_<n>`, until unique (a real file named `IMG_1__1AbCdEfG.jpg` keeps its
  name). The result depends only on the set of `(id, name)`.
- Only folders to enqueue, image candidates and reported skips are named; other skipped
  children take no name.
- A renamed export caused by a new duplicate is a same-version move, not a re-download
  (ADR-028 amendment).

## ADR-030: Drive settings live outside `Settings`; the API key is never a setting

**Context.** `Settings` is logged at INFO on every command, and its TOML loader rejects unknown
keys. Adding Drive fields would change every local run's log line; the key must never be logged.

**Decision.** (DESIGN §13.3, §14.) A frozen `DriveSettings` (in `sources/base.py`) is loaded from
a `[drive]` TOML table plus `--drive-*` flags by `config.load_drive_settings`; `_read_toml` pops
the table before coercing top-level keys. It is logged only in Drive runs. The key is read by
`sources.drive_client.load_api_key` from `PHOTOS_SEARCH_DRIVE_API_KEY`, else `.env` via
`dotenv_values` (which never modifies `os.environ`, a stricter form of "load without overriding
the environment"), wrapped in `SecretStr` and registered for `redact()`. A `[drive]` key whose
name contains `key` is rejected with a specific message.

**Consequences.** Local runs log and validate exactly as before. A TOML with a `[drive]` table is
rejected by older binaries (acceptable). The key cannot leak through settings dumps.

**Amendment (design review 1, security).**
- An empty or whitespace-only env or `.env` value counts as missing.
- `register_secret` ignores values shorter than `MIN_SECRET_LEN` (8).
- `SecretStr.__copy__`/`__deepcopy__` return the same object; pickling raises.
- `RedactingFilter` (in `sources/base.py`) is installed on every handler in Drive commands and
  redacts the message, `exc_text` and `stack_info`.
- `DriveSettings` loses the thumbnail fields (ADR-034), and `timeout_s` is capped at 20 s.

## ADR-031: HTTP client policy follows the Drive documentation where it differs from the prompt

**Context.** API_NOTES records nine disagreements between DRIVE_PROMPT and the official docs.

**Decision.** (DESIGN §7.)
1. Always send `pageSize=1000` (no single server default).
2. Backoff uses Google's documented `min(2^n + U(0, 1 s), max_backoff)` rather than "full jitter";
   `Retry-After` is honoured when present, capped at `max_backoff` (default 32 s).
3. Rate-limit defaults from the quota-unit model: a shared token bucket at 10 requests/s
   (burst 10), a concurrency cap of 8, and per-file download quotas handled as item errors.
4. The error parser accepts both the legacy `errors[]` shape and `status`/`details[]` ErrorInfo;
   undocumented reasons (`downloadQuotaExceeded`, `cannotDownloadFile`, `keyInvalid`,
   `accessNotConfigured`, `API_KEY_SERVICE_BLOCKED`, `forbidden`) are matched by name,
   best-effort, with status-code fallback.
5. Blob vs Google-native is decided by `mimeType`, never by `size`.
6. Only validated ids are interpolated into `q` (no backslash escaping).
7. `acknowledgeAbuse` is never sent.
8. Redirects are followed manually and never carry the key; an "offline breaker" makes all
   later calls fail fast once a transport failure exhausts its retries.
9. Default `timeout_s = 20` (max 25), below the pipeline's 30 s join deadline (ADR-016).

**Consequences.** Retries are bounded and interruptible. Unverified behaviours are listed in
DESIGN §17 for the Phase 7 live check.

**Amendment (design review 1).**
- Item 8's "offline breaker" is generalized into the `CircuitBreaker` of ADR-036.
- Item 9: `timeout_s` ≤ 20 s and connect ≤ 5 s, so one blocking step is at most 25 s
  (`MAX_BLOCKING_S`), below the 30 s join deadline. Every request is streamed with a per-request
  wall deadline. DNS resolution is not bounded by httpx (documented in DESIGN §7.6).
- The key is added per request by `_api_get` only after `httpx.URL` host and scheme checks, never
  as a client default header.
- Redirect hops use a separate path: https only, `*.googleusercontent.com` only, relative
  `Location` resolved against the response URL, and never the key or resource-key headers.
- `verify=True` and `trust_env=False` (environment proxies and CA overrides are ignored).

## ADR-032: CLI semantics for `--drive`

**Context.** DRIVE_PROMPT §5b leaves open whether `--drive` without `--inputs` still scans local
inputs, and how `match` finds Drive items offline.

**Decision.** (DESIGN §5, §13.)
- `run/scan --drive URL` still scan local inputs as today (default behaviour must not change
  silently). If `inputs` was not set explicitly and the default folder does not exist, the run
  is Drive-only with an INFO line; an explicit missing `--inputs` stays fatal.
- `match` includes Drive roots only with `--drive URL`; the listing comes from the cache (the
  root's last listing), with no network except optional export downloads. Without `--drive`,
  `match` is today's local `match`.
- Root-level failures (missing/invalid key, root not found or not public, invalid URL) are fatal
  (exit 1) before anything is written. Incomplete listings and per-file failures exit 0 with
  warnings. `drive ls` exits 2 when the listing is incomplete.
- New `drive ls URL` (read-only), `--drive-concurrency`, `--drive-max-files`, `--drive-max-depth`,
  `--drive-thumbnails`, `--drive-timeout`. Existing options and help texts are untouched.
- `doctor` adds a Drive section (key configured yes/no and source; one `files.get` probe that
  expects 404); it never changes doctor's exit code and is offline tolerant.

**Consequences.** A user who adds `--drive` keeps their local results in the same run. Scripts
see the existing exit codes.

**Amendment (design review 1).**
- `run`/`scan` exit 1 (after writing reports and local exports) when the circuit breaker opened
  during indexing (ADR-036). `match` stays exit 0 when Drive exports become report-only.
- `--drive-thumbnails` is not added in Phase 3 (ADR-034).
- `--drive-timeout` accepts 0.5–20 s.
- `DriveError` and `DriveUrlError` join `cli._fatal_types`.
- `RedactingFilter` is installed on all handlers in Drive commands only.

## ADR-033: Traversal rules and the definition of a complete listing

**Context.** DRIVE_PROMPT §2 rule 2 and §5b traversal requirements; API_NOTES checklist 5–13.

**Decision.** (DESIGN §9.) Breadth-first from the root with a visited set of folder ids, a file-id
dedupe, `max_depth` (default 100) and `max_files` (default unlimited). Each folder is fully paged
before its children are named and yielded; children are sorted by (NFC casefold name, id). An
image candidate is a downloadable blob whose name passes `is_image_file` **or** whose MIME type
is a supported image type (Drive may label HEIC as `application/octet-stream`). Dot names are
skipped (parity with local discovery). Skips carry a `SkipReason`. A listing is complete only if
every page of every folder succeeded, no page had `incompleteSearch`, nothing was truncated by
depth or file limits, no shortcut target lookup failed, and the iterator was not interrupted.

**Consequences.** Strictness blocks cleanup for folders with a permanently dangling shortcut
(safe; revisit after the live check). Results are deterministic for an unchanged folder.

## ADR-034: Thumbnail analysis is experimental and off by default

**Context.** DRIVE_PROMPT §5b asks for a `--drive-thumbnails` design, adopted only if Phase 6 shows
equal decisions and a large speed-up. API_NOTES: `thumbnailLink` is short-lived, `=sN` sizing is
undocumented.

**Decision.** `DriveSettings.thumbnails = False`. When enabled, analysis fetches the thumbnail
(`fetch_thumbnail`, no API key, host allow-list), passes `orig_size` from `imageMediaMetadata` so
boxes and `min_face_px` stay in original pixels, and uses a distinct version key
(`...|thumb:s<N>`) so thumbnail rows never pass for full-size rows. Missing metadata or a failed
thumbnail falls back to the full download. Exports always use the original.

**Consequences.** No effect unless enabled. Switching the mode re-analyses affected files once.

**Amendment (design review 1): not part of the frozen interfaces.** To avoid over-engineering,
none of the following exist in Phase 3:
- `DriveSettings.thumbnails`/`thumbnail_size`;
- the `--drive-thumbnails` flag;
- `fetch_thumbnail`;
- `FetchedBlob.orig_size` and `decode_bytes(orig_size=)`;
- `thumbnail_version_key`;
- the `DriveItem`/`DriveFileMeta` thumbnail and `imageMediaMetadata` fields;
- `thumbnailLink`/`imageMediaMetadata` in `LIST_FIELDS`.

The design above moves to DESIGN §16.1 as Phase 6 experiment 11. Trying it requires a new ADR
that adds those interfaces, with the thumbnail download also capped by `max_file_bytes`.

## ADR-035: One analysis per Drive file across roots; reports and exports per root

**Context.** Two `--drive` links can overlap (a folder and its subfolder, or a shortcut to the same
file), so the same file id can appear in several roots.

**Decision.** Cache rows are keyed by `drive:<id>` only, so a file is indexed once (the Drive
`index_records` call receives records deduplicated by `source_id`, first root wins for the fetch).
Matching, report rows and exports keep one record per (root, item), each with its own `rel_path`
under its root dir. `prune_drive_root` deletes an image row only when no root still lists the
file. Within one root, a file reached twice is a `duplicate` skip.

**Consequences.** Overlapping roots cost one download per file for analysis and one per export
location. `load_face_matrix` must accept duplicate `abs_path`s (it does; tested).

**Amendment (design review 1).** "First root" means the first in ascending `root_id` order
(ADR-037), not flag order. The owning source records the fetch failure. The CLI merges
`fetch_failures` of all sources by `source_id` (disjoint by construction), and every root's row of
that file uses the merged entry.

## ADR-036: A shared circuit breaker for run-scope Drive errors

**Context.** Design review 1. An invalid key, a disabled API, the daily limit, persistent rate
limiting, or losing the network in the middle of indexing would otherwise become thousands of
identical per-file failures, each with full retries, or a `PipelineError` that writes no reports.

**Decision.** (DESIGN §7.7.)
- One `CircuitBreaker` per `DriveClient`, shared by every root and by the index and export
  phases. RUN scope covers `missing_key`, `invalid_key`, `api_not_enabled`, `key_restricted`,
  `daily_limit`, and, after retries, `rate_limited` and `network`.
- The client trips the breaker right before raising the first RUN-scope error. Every later call
  raises `DriveCircuitOpen` without touching the network. The breaker never closes within a
  command.
- **Discovery**: RUN-scope errors abort the command (exit 1) before anything is written.
- **Indexing**: the fetch adapter turns `DriveCircuitOpen` into `FetchError(suppressed=True)`
  (DEBUG, not cached). The opening error is logged once as a WARNING, plus an ERROR summary from
  the CLI. Matching, reports and local exports still run, and `run`/`scan` then exit 1.
- **Export**: the remaining downloads become `report_only`, with one WARNING per root.
- Report rows of files not downloaded carry the breaker's reason in `error_reason`.

**Consequences.** A systemic failure costs one retry sequence, not one per file. Users still get
reports for everything already cached. The scripted exit code signals the problem. A transient
blip that exhausted `max_attempts` stops the remaining downloads of this run; the next run retries
them.

## ADR-037: All roots are resolved before any source is built; root dirs are assigned as a set

**Context.** Design review 1: root-dir names were computed inside each source, so two roots
whose dir names collide had no resolution, and any fix based on flag order would make paths
depend on argument order.

**Decision.** (DESIGN §4.2, §5.1, §10.1.)
1. The CLI first calls `resolve_link(client, link)` for every `--drive` link (a shortcut root
   resolves to its target; the link id is kept in `DriveRoot.link_id` / `drive_roots.link_ids`).
2. It dedupes the roots by resolved id.
3. It computes `assign_root_dirs([(root_id, name), ...])`: normally `<sanitized
   name>__<id[:8]>`, and `__<full id>` for every member of a colliding group, re-checked until
   unique. The result depends only on the set.
4. It constructs `DriveSource(link, client, settings, *, root_meta, dir_name, cancel)`.
5. Sources are processed in ascending `root_id` order.

`DriveSourceProtocol` has no `resolve_root`; `root` is available at construction.

**Consequences.** Paths do not depend on flag order. A root's dir name can change only if a
colliding root is added to or removed from the command (practically never); the old tree is
then kept, never deleted (ADR-028 amendment).

## ADR-038: Google's anti-automation block is its own error reason (from the live run)

**Status.** Accepted (orchestrator, Phase 7, 2026-09-26).

**Context.** The first live run downloaded all 401 images (713 MB) successfully. About 30 minutes
later, a second run from the same network needed 13 of those files for export. Every media GET
returned HTTP 403 with Google's HTML "Sorry..." page ("your computer or network may be sending
automated queries"). Metadata GETs still returned 200 with `capabilities.canDownload: true`.
The body is not a JSON error, so the classifier fell back to the status code and reported
FORBIDDEN ("the item is not shared as 'Anyone with the link'"). That was wrong and misleading:
the owner would have gone to check the sharing settings.

**Decision.** Add `DriveErrorReason.AUTOMATED_TRAFFIC`: any 403 whose (capped) body contains
`automated queries`. It is **not** retried (retrying makes the block last longer), it has **RUN**
scope (the breaker opens, so the remaining files fail fast with no further requests to Google),
and its plain-language message says to wait and re-run, noting that files already analysed stay
cached. It uses the `DriveRateLimitError` class. A JSON 403 is classified exactly as before. The
live HTML page is pinned as a fixture (`tests/drive/fixtures/error_403_automated_traffic_live.html`).

**Consequences.** A blocked run writes its reports, keeps every existing export, and exits 1
with an accurate message. No partial files are left (verified live: 0 temp files, and the
manifest had 0 entries). Open: the block is keyed to the network, not the API key, and lasts for
a period Google does not document. A future option is to stop re-downloading for export
altogether by keeping the analysed bytes for matched files (see the final report's next steps).

## ADR-039: Frozen interface additions for tiered Drive analysis (supersedes ADR-034)

**Status.** Accepted (architect, tiered Phase 2b, 2026-09-28).

**Context.** TIERED_PROMPT asks for thumbnail-first analysis, pacing and breakers per host class,
a download-once spool, a `deferred` state and a request ledger. ADR-034 kept thumbnails off
because they had been checked only on synthetic data and the fixed rate limit hid the time gain.
The live run then showed that media volume, not request rate, triggers Google's block
(docs/tiered/RECON.md §3).

**Decision.** `sources/base.py` gains the additions listed in docs/tiered/DESIGN.md §10:
`HostClass`, `AnalysisTier`, `DriveTier`, `ThumbHint`, `FetchedBlob.thumb`, image fields on
`DriveFileMeta`/`DriveItem`, the new `DriveSettings` fields with range checks, the reasons
`thumbnail_unavailable`, `bad_thumbnail` and `request_budget`, `TIER_REPORT_COLUMNS`, and
`SourceRowInfo.analysis_tier/deferred_reason/status`. All of them are additive with defaults, so
existing callers and fakes keep working. `types.py` is not changed.

**Consequences.** Thumbnails are the default (`tier = "auto"`), with parity validated in
Phase 5. `tier = "full"` reproduces the previous analysis exactly (a fallback, and the parity
baseline). ADR-034 is superseded.

## ADR-040: A thumbnail analysis is a version-key variant, not a new cache column

**Context.** Tier 1 rows must be told apart from full-resolution rows. `--drive-tier full` must
not accept them, and a later Tier 2 row must replace them. Changing `images` or `IndexProtocol`
would touch `types.py` and every fake.

**Decision.** A Tier 1 row is cached with `version_key = <full key> + "|tier:thumb"`
(`thumb_version_key`). Faces are stored in original pixels (`decode_thumbnail` sets the scale
against the original size), so matching, bboxes and `min_face_px` need no change. The planner
calls `split_fresh` with full-variant records first, then with thumbnail-variant records.
Offline `match` resolves each Drive record to whichever variant is fresh. The thumbnail size is
not part of the key.

**Consequences.** There is no schema change for `images`. A row of each variant never coexists
for one file (same `abs_path` and fingerprint), so the highest tier reached wins. Local
`version_key` stays `""`.

## ADR-041: `deferred` exists only in Drive reports; tier columns are appended

**Context.** `export._summary` iterates `MatchStatus`. A new member would add a key to every local
`report.json` and break local byte-identity.

**Decision.** `MatchStatus` is unchanged. A Drive row that is not finished carries
`SourceRowInfo.status = "deferred"`, and `_source_row` writes that status. Reports of runs with a
Drive source append `analysis_tier` and `deferred_reason` after `SOURCE_REPORT_COLUMNS`, and
their JSON `summary` gets `"deferred"`. Local-only reports are byte-identical.

**Consequences.** Consumers of Drive reports see two more columns (append-only) and a new status
value. Export treats `deferred` like "not indexed" (carried over, never cleaned up).

## ADR-042: Circuit breakers per host class; what counts as a hard block

**Context.** One breaker per client means a media block also stops listing, which was still
working live (ADR-038). A 200 HTML page where image bytes were expected was retried as an md5
mismatch.

**Decision.** There are three class breakers (API, MEDIA, THUMB) plus the existing global breaker
(key, project, daily limit, network). A hard block opens its class breaker at once, with no
retry: an HTML body with a block marker on any status, `downloadQuotaExceeded` (now RUN scope,
MEDIA), or `rate_limited` after retries. A THUMB block never escalates to MEDIA; those items are
deferred. `--drive-wait-on-block` allows one cancellable wait, one probe, and a resume at reduced
rate per class.

**Consequences.** After a block, the only requests are those already in flight (at most the class
concurrency). Tests assert the exact request counts.

## ADR-043: OR'ed-parents listing is implemented but off by default

**Context.** Listing several sibling folders in one `files.list` saves requests on deep trees.
It needs each file's `parents`, which API_NOTES marks as to be verified for API-key callers.

**Decision.** `list_batch_folders` defaults to 1 (one folder per query, today's behavior). With
a value above 1, a batch whose files lack usable `parents` is re-listed one folder at a time.
Phase 7 decides the default.

**Consequences.** There is no behavior change until verified. The real folder has one folder,
so it gains nothing either way.

## ADR-044: Thumbnails are trusted to be upright unless configured otherwise

**Context.** The docs do not say whether `thumbnailLink` images have EXIF orientation applied.

**Decision.** `thumb_orientation = "upright"` (default) uses the thumbnail as displayed.
`"metadata"` first rotates it clockwise by `imageMediaMetadata.rotation × 90°`. The scale is
computed from the long sides, which a 90° rotation does not change. Both paths are tested. Phase 7
checks a handful of real files and sets the default.

**Consequences.** A wrong orientation mostly shows up as `no_face`, which escalates by default
(`escalate_no_face`).

## ADR-045: Pacing defaults are conservative and per host class

**Decision.** Each class has a token bucket with jitter on waits, AIMD concurrency (the limit
halves on 429/rate-limit and grows by 1 after 20 healthy responses), and class-wide
`Retry-After` pauses. Defaults: API 5/s burst 5 concurrency 2→4; THUMB 8/s burst 4 concurrency
4→8; MEDIA 1/s burst 2 concurrency 2→3. There is a global retry budget of 50 per command and an
optional `--drive-max-requests`. The legacy `rate_per_s`/`burst` now apply to the API class
only. Phase 6 tunes these values, and changes are recorded here as amendments.

## ADR-046: Download once through a per-run spool; resume deferred files first

**Decision.** Tier 2 downloads stream to `<cache>/spool/<run>/` (0700, flock, `.part` + rename,
md5 verified) and are read from there for analysis. Match/review files stay spooled for the
export, which links or copies them into the export temp path; the others are deleted after
their chunk. Tier 2 runs in chunks sized to the spool budget (2 GiB), and that chunking is the
backpressure. Cleanup runs in `finally` and at start (stale run dirs whose lock is free). The
deferred set of a run is stored in the ledger database, and the next run puts those files first
in each tier queue.

## ADR-047: Escalation rules (defaults finalized after the parity sweeps)

**Decision.** Escalation rules and defaults, in order: match → band `[review − 0.05, match +
0.05]` → thumbnail error / too small → no face (`escalate_no_face = true`) → small face
(`escalate_small_face_px = 0`, off). Phase 5/6 tune the defaults for zero lost matches first,
then the lowest escalation rate. The final values are recorded here as an amendment.

## ADR-048: The request ledger records shape, never identity

**Decision.** Every HTTP request adds one record with `host_class`, `purpose`, `status`, `bytes`,
`latency_ms`, `retry` and `outcome`, and nothing else: no URL, query, header, file id or name. The
records go to `<cache>/drive_ledger.sqlite3` once per command (also on errors and Ctrl+C). The
`deferred` table stores `drive:<fileId>` plus the reason, only so that deferred files can be
resumed first.

## ADR-049: Thumbnails are fetched only from `lh<N>.googleusercontent.com`

**Context.** Security review: `*.googleusercontent.com` also serves user-controlled content
(Compute Engine hosts, Sites, Apps Script, Colab). A strange `thumbnailLink` or redirect could
make us fetch attacker content and run it through the image decoders.

**Decision.** The THUMB class accepts a first request and every hop only when the host fully
matches `lh[0-9]{1,2}\.googleusercontent\.com`, over https on the default port, with no userinfo
and no fragment. The size suffix is rewritten only at the end of the path. The response must be
`image/jpeg|png|webp|gif` with a matching signature, at most 8 MB, and at most
`(2 × thumb_size)²` pixels. The MEDIA hop rule (`*.googleusercontent.com`) is unchanged. Any
new thumbnail host (for example one observed in Phase 7) needs an amendment to this ADR. A link
whose host does not match is treated as "no thumbnail" (Tier 2).

## ADR-050: Planned changes to existing tests

**Decision.** These existing tests change with the spec's new behavior. They are updated, never
deleted, so the test count does not drop:
- Header assertions for Drive runs gain `TIER_REPORT_COLUMNS`.
- `download_quota_exceeded` is now a MEDIA hard block (ADR-042): the remaining files are
  `deferred`, not per-file errors.
- A fetch that times out after its retries is `deferred`, not `error`.
- Exact sleep lists allow class pauses.
- The export of a file analysed in the same run comes from the spool (one media request, not
  two).
The shared test helpers set fast per-class rates, so the suite does not slow down.

### ADR-047 amendment (Phase 5, 2026-09-29): defaults from the parity sweep

These defaults come from `docs/tiered/PARITY.md`: 14,688 configurations × 5 thumbnail sizes, and
zero lost matches or reviews on every upright rendering of both sets.
- `thumb_size 1200`, `shadow_det_thresh 0.4`
- `escalate_band 0.06`, `escalate_band_tiny 0.10`
- `escalate_small_face_px 48`, `small_face_score_floor 0.15`
- `escalate_near_min_face 0.2`
- `escalate_no_face false`: allowed only because the shadow detector is on (QE-10)
- new rule `rotated_face` with `escalate_face_roll_deg 45`

End to end on `synth`: 34 of 300 images go to `alt=media` (11.3%, all of them matches or band
cases), and bytes drop 13×. The tier-mechanics tests pin the earlier rule values
(`tests/drive/__init__.py` `LEGACY_RULES`).

### ADR-044 amendment (Phase 5): a rule that does not trust orientation metadata

`rotated_face` escalates when a decision face's up-vector is more than 45° off vertical. It
catches an unrotated 180° thumbnail whatever `imageMediaMetadata` says, and it never fires on
upright thumbnails (their largest angle was 33°). Sideways faces that the thumbnail detector
misses completely are not caught. If Phase 7 shows that Google serves thumbnails without EXIF
applied, the default changes to `thumb_orientation = "metadata"` (when `rotation` reflects EXIF)
or to `escalate_no_face = true`.

### ADR-045 amendment (Phase 6, 2026-09-29): pacing defaults confirmed

Simulated-Google benchmark (`benchmarks/TIERED_RESULTS.md`): with the defaults, 0 blocks and 0
429s on 300 images, 34 `alt=media` requests. Full mode was blocked in every run, with either pacing.
- Media at 2/s (22% faster) is not adopted, because of the real block pace.
- Thumbnails at 16/s were blocked.
- Changes to jitter and the AIMD step are under 1%.

The defaults are unchanged.
