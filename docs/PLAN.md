# photos-search plan

Spec: `BUILD_PROMPT.md`. Design: `docs/DESIGN.md`. Decisions: `docs/DECISIONS.md`.
Progress and metrics: `docs/PROGRESS.md` (orchestrator).

## Milestones

### Phase 2: Plan & design (this document)
- Deliverables: `PLAN.md`, `DESIGN.md` (data flow, threading, schema, APIs), `DECISIONS.md`
  (ADR-001..017), frozen `types.py`.
- Exit: code-reviewer approves the design against BUILD_PROMPT §1/§3/§5; `ruff` + `pyright` clean.

### Phase 3: MVP (parallel, disjoint ownership)
| Track | Owner | Scope | Done when |
|---|---|---|---|
| M3.1 vision | vision-engineer | `engine.py`, `imageio.py`, `enroll.py` per DESIGN §9.2–9.4, including fixed-batch padded `embed` (ADR-013) and the fingerprint with `PIPELINE_VERSION`/NMS/provider tag (ADR-014) | integration smoke: detect + embed on `insightface.data.get_image("t1")` on CoreML and CPU; `embed(k)` for k ∈ {1,5,32,33} matches full-batch rows and triggers no recompile after warmup |
| M3.2 pipeline | pipeline-engineer | `config` (path resolution + nesting check, threshold clamping), `index` (temp-table lookups, `prune_missing`, rollback), `matcher`, `export`, `cli` (single match path, `match` never decodes), `__init__`; `pipeline.py` with `workers=0` only (catches KeyboardInterrupt) | `run` works end to end with a FakeEngine in tests and the real engine on a smoke set; `match` after `run` byte-identical |
| M3.3 tests | test-engineer | unit tests against `types.py` and §9 signatures with FakeEngine and `:memory:` index | coverage ≥ 85 % on config/imageio/index/matcher/export/enroll |
- Exit: `uv run photos-search run` on a smoke dataset; all gates green.

### Phase 4: Harden
- Threaded pipeline (§2.2) with the deadlock-free shutdown protocol (ADR-016) and Ctrl+C
  semantics (§5.2); tests for stop and thread failure with a 5 s deadline.
- Decode edge cases: EXIF orientations 1–8, HEIC, PNG alpha, grayscale, CMYK, 16-bit, truncated,
  zero-byte, ≥ 50 MP, unicode/space paths, symlinks, duplicate names in subfolders, empty inputs,
  refs with 0 or 2+ faces.
- Structured logs in `.cache/logs/`.
- Exit: one test per case; `workers=0` and `workers=2` produce the same rows.

### Phase 5: Test & verify
- Integration tests with real models (`-m integration`): enroll a crop, match a rotated/rescaled
  copy, reject other faces; CoreML vs CPU drift measurement (R2).
- Regression: `match` after `run` is byte-identical.
- Opt-in `-m personal` test on real refs/inputs (counts only).

### Phase 6: Optimize
- 6a perf loop (perf-engineer, exclusive `src/` lock): benchmark set, baseline, one hypothesis at a
  time, keep ≥ 3 % wins, stop rule per BUILD_PROMPT. Targets: detector busy ≥ 80 % of wall time;
  cached `match` over 10k images < 2 s; flat RSS.
- 6b quality loop (quality-evaluator): threshold sweep if eval data exists, else score histogram;
  error analysis; each adopted change gets an ADR.

### Phase 7: Real run & release
- `enroll` + `run` on real data (counts and scores only), README/USAGE, final review, final gates.

## Dependency graph

```
Phase 2 (types.py frozen) ─┬─► M3.1 vision ──┐
                           ├─► M3.2 pipeline ─┼─► Phase 3 exit ─► 4 ─► 5 ─► 6a ─► 6b ─► 7
                           └─► M3.3 tests ────┘
```

M3.1 and M3.2 meet only at `EngineProtocol`, `DecodeResult`, `RefFace`/`Gallery` and the
`engine.fingerprint_from_settings` / `enroll.*` / `imageio.*` signatures in DESIGN §9.

## Risks and mitigations

| # | Risk | Impact | Likelihood | Mitigation | Owner / phase |
|---|---|---|---|---|---|
| R1 | **CoreML compile time and first-run cache.** Session creation ~4 s. **Measured:** CoreML recompiles the recognizer on every batch-shape change (2–7 s) and keeps only the latest shape. | Would make variable-size flushes catastrophically slow | **Closed (mitigated by design)** | ADR-013: `embed` always runs at exactly `batch_size` (zero-padded, chunked); detector fixed at `(det_size, det_size)` with `_coreml_detector_input_size`; `warmup()` absorbs the one compile; `match`/`cache` never create sessions (ADR-008). Residual: verify in M3.1 that the insightface CoreML cache survives across runs, and that `--batch-size` sweeps in 6a warm up per value. | vision M3.1, perf 6a |
| R2 | **CoreML numeric drift vs CPU** (fp16 compute on ANE/GPU). **Measured:** cosine ≥ 0.9974. | Scores differ slightly by provider; threshold calibration not perfectly portable | Low (after mitigation) | ADR-014: effective provider tag is in the fingerprint, so the cache never mixes providers. Integration test asserts CoreML vs CPU cosine ≥ 0.995 on sample faces (regression guard). Calibrate thresholds on the provider used in production (CoreML here). | test 5, quality 6b |
| R3 | **GIL and threads.** Alignment, NMS and Python glue in the inference thread; PIL resize in decode threads. | Inference thread starved | **Closed (Phase 6a)** | Measured: the threaded pipeline gives 4.2× (synth) and 1.38× (inputs), and the inference thread is 98–99% busy, so it is not starved. Python glue is negligible in the profile (align 0.05 s, NMS < 0.1 s). A process pool is not needed (ADR-019). | perf 6a |
| R4 | **HEIC decode speed.** `pillow-heif` decodes at full resolution (no draft), 10–20× slower than JPEG draft decode. | Decode becomes the bottleneck for iPhone libraries | Medium (none in current inputs; all JPG) | Decode pool parallelism; measure HEIC throughput in the benchmark set; try pillow-heif thumbnail/`convert_hdr_to_8bit` options; document expected throughput. | vision 4, perf 6a; **still open**: see R17 |
| R5 | **Huge images and memory** (≥ 50 MP, decompression bombs). | RSS spikes, OOM on 16 GB | **Closed (Phase 6a)** | Measured: peak current RSS is 1481 MB at 300 images vs 1487 MB at 900, so it does not grow with input count. The level is set by CoreML (~800 MB after warm-up) plus bounded in-flight decodes. Mitigations stay in place: JPEG `draft`, `MAX_IMAGE_PIXELS = 300 MP`, the big-image semaphore, bounded queues (DESIGN §2.3). | perf 6a |
| R6 | **SQLite concurrency.** Writer thread vs main-thread reads; `database is locked`; WAL growth. | Crashes or lost writes | Low | Single connection, single writer thread, reads only before/after the pipeline (DESIGN §3.2); `busy_timeout=5000`; batched transactions that roll back on `BaseException`; lookups via temp-table JOIN over requested paths only; `wal_checkpoint(TRUNCATE)` on close. Test: threaded run + Ctrl+C simulation leaves a consistent DB (`PRAGMA integrity_check`, no faces without images). | pipeline 3–4 |
| R7 | **EXIF orientation correctness.** Wrong rotation → detector misses faces; `draft` + `exif_transpose` ordering; orig width/height must be post-orientation. | Silent recall loss on phone photos | Medium | `exif_transpose` after `draft`, before resize; orig size computed with orientation swap for 5–8. Test all 8 orientations with a synthetic face image: same detection count and embedding cosine ≥ 0.95 vs the upright original. | vision 4, test 4 |
| R8 | **Ref quality: wrong person in refs**, group photos where the largest face is someone else, low-res refs. | False positives (max-over-refs amplifies one bad ref) | Medium | Largest-face rule + ambiguity warning; quality gate excludes weak refs (ADR-009); pairwise consistency warning < 0.30; `enroll` table shows per-ref mean similarity; README explains choosing refs. | vision 3, docs 7 |
| R9 | Threshold defaults (0.45/0.35) not calibrated; `eval/` is empty. | Precision/recall unknown | High | Phase 6b sweep if eval data appears; otherwise score histogram in `docs/EVAL.md` and an open item for the owner. `match` makes re-tuning free. | quality 6b |
| R10 | insightface 2.0 API drift (session pool, `get_feat` behavior, static shapes). | Engine breakage on upgrade | Low | Versions pinned in `uv.lock`; integration tests use the real models; ADR-001 notes the dependency on internals. | env, test 5 |
| R11 | Small faces in large images lost after downscale to `max_side=1920`. | Recall loss for group/landscape photos | Medium | Phase 6b tests `max_side` 2560 and a high-resolution re-detect fallback when no face is found. | quality 6b |
| R12 | Ctrl+C or a dying thread leaves partial state or **deadlocks** the pipeline. | Hang, corrupt cache, half-written outputs | Medium | ADR-016: every blocking call polls with a timeout and checks `stop_event`; done-signals are Events set in `finally`; inference drains `decoded_q` and releases permits; only the feeder owns the pool; thread errors re-raised as `PipelineError`; `index_records` catches KeyboardInterrupt in both modes. Per-transaction whole images; atomic report/manifest writes; interrupted runs skip export. Tests with a 5 s deadline. | pipeline 4, test 4 |
| R13 | Privacy: embeddings or photos leaking into git or logs. | Personal data exposure | Low | `.cache/`, `outputs/`, `refs/`, `inputs/`, `eval/` gitignored; logs contain rel paths and scores only; tests never print image content. | all |
| R14 | **Writing into `inputs/`/`refs/` via overlapping paths**, or scanning our own exports. | Data-safety violation | Low | ADR-017: all paths resolved; `ConfigError` on nesting of outputs/cache_dir inside inputs/refs or inputs/refs inside outputs. | pipeline 3 |
| R15 | **Stale cache semantics drift**: code changes to decode/detect/embed without a fingerprint change silently mix old and new rows. | Non-reproducible results | Medium | `PIPELINE_VERSION` in the fingerprint (ADR-014); code-reviewer checks for a bump on any such change. | vision, reviewer |
| R16 | **Remaining speedups need quality sign-off.** `det_size` 480 gives +11% on inputs and +4% on synth, but detects 2.3% fewer faces. A faster recognizer is the other lever. | Throughput is capped by the saturated inference thread | Open | Deferred until a labelled eval set exists (`eval/` is empty). Adoption requires quality-loop sign-off and an ADR (ADR-021). | quality 6b, owner |
| R17 | **Real iPhone HEIC throughput is unmeasured.** The synth HEICs are single-tile, and iPhone HEICs are 512 px grids. HEIC decodes at 336 ms/image (44 ms/MP), full resolution only. | Decode could become the bottleneck again on HEIC-heavy libraries | Open | The decode pool (8 threads) already overlaps it. Re-test `DECODE_THREADS` and throughput on a real HEIC library (ADR-021 #4). | perf, owner |
