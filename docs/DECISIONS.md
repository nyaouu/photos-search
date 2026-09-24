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
