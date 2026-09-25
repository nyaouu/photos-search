# Progress log

## Phase 1: Recon & setup (done)

**Machine:** macOS 26 (Darwin 25.6) arm64, Apple M5, 10 cores, 16 GB RAM, no NVIDIA GPU,
Xcode CLT present. uv 0.12.13, Python 3.12 (pinned).

**Data present:** `refs/` 7 images (6 JPG, 1 PNG); `inputs/` 328 JPGs (254 MB). `eval/` empty.

**Checklist**
- [x] Branch `feat/face-search`
- [x] `.gitignore` excludes refs/inputs/outputs/eval/.cache/.venv/benchmarks/data (keeps `.gitkeep`)
- [x] Runtime deps: insightface 2.0, onnxruntime 1.30, numpy, opencv-python-headless, pillow,
      pillow-heif, typer, rich. Dev: pytest, pytest-cov, ruff, pyright.
- [x] insightface built/installed on Python 3.12 on the first attempt (no 3.11 fallback needed)
- [x] Ruff (line 100, E,F,I,B,UP,SIM,PERF,RUF), pyright standard, pytest markers configured
- [x] `buffalo_l` downloaded to `~/.insightface/models/buffalo_l`
- [x] det_10g (SCRFD) and w600k_r50 (ArcFaceONNX) load via `get_model` on CoreML and CPU
- [x] `.claude/agents/*` (9 agents), `CLAUDE.md`

**Providers available:** CoreMLExecutionProvider, AzureExecutionProvider, CPUExecutionProvider.

| Micro-benchmark (insightface sample `t1`, 6 faces) | detect @640 | embed ×6 |
|---|---|---|
| CoreML EP | 10.5 ms | 9.8 ms |
| CPU EP | 37.7 ms | 166.0 ms |

**Notes**
- The orchestrator did the Phase 1 environment work (deps, config) directly: it was a
  prerequisite for recon and too small to be worth a delegation round trip.
- insightface 2.0 differs from 0.7.x (manifest packages, a CoreML compile cache, static SCRFD
  shapes). CLAUDE.md records the verified API.

## Phase 2: Plan & design (done)

- architect wrote PLAN.md, DESIGN.md, DECISIONS.md (ADR-001..007), types.py.
- **Custom agents:** `.claude/agents/*` are not loadable mid-session (`Agent type 'architect' not
  found`). From here on every delegation is a general-purpose agent that adopts the role file
  (ADR-007).
- **Orchestrator measurement (R1):** CoreML recompiles the recognizer on every new batch shape
  (2–7 s each) and keeps only the latest shape. With a stable shape: batch 16 = 24 ms,
  batch 64 = 98 ms. Decision: always pad to a fixed batch (ADR-013).
- CoreML vs CPU embedding cosine ≥ 0.9974, so the provider joins the fingerprint (ADR-014).
- code-reviewer design review: 12 findings (1 blocker: pipeline deadlock on Ctrl+C or thread
  death; 4 major). **FIX iteration 1:** all 12 addressed (ADR-013..017). Gates: ruff format, ruff
  check, and pyright clean (orchestrator re-run).
- Interfaces frozen. Further `types.py` changes need an ADR.

## Phase 3: MVP (VERIFY green, REVIEW pending)

- BUILD (parallel, disjoint ownership): vision-engineer (engine, imageio, enroll),
  pipeline-engineer (config, index, sequential pipeline, matcher, export, cli), test-engineer
  (257 tests, incl. 7 integration tests on the real models).
- Orchestrator gate run: ruff check ✔, pyright 0 errors ✔, pytest 257 passed ✔, doctor ✔
  (CoreML on det + rec). `ruff format --check` initially failed on Python blocks inside
  `docs/DESIGN.md` (ruff 0.16 formats Markdown code blocks). Those are signature stubs, so
  `docs/` is excluded from ruff.
- Coverage: matcher 100, config 96, index 95, enroll 94, imageio 90, export 89 (all ≥ 85 ✔);
  pipeline 85, engine 77, cli 35; total 78.
- **Smoke run on real data** (counts only): 7/7 refs usable (mean_sim 0.52–0.72).
  `run`: 328 images → 14 match, 0 review, 297 no_match, 17 no_face, 0 error.
  26.3 img/s cold (sequential pipeline), 19.4 s wall, peak RSS 1.27 GB.
  Score gap: lowest match 0.603, highest non-match 0.348.
- `match` from cache: 0.16 s in-process (0.47 s including interpreter start). Reports are
  byte-identical to `run` ✔.
- REVIEW: code-reviewer found 0 blockers, 3 majors (float32 threshold boundary; hardlink
  surviving a switch to copy mode; replacing unmanaged user files in outputs/), and 8 minors.
- FIX iteration 1: all routed to owners (pipeline 9, vision 2, tests 8+, architect ADR-018).
  Orchestrator re-verify: ruff ✔, pyright ✔, **280 passed**, doctor ✔; real-data `run` has the
  same counts; the re-run export was idempotent (14 unchanged); `match` is byte-identical ✔.
- Carried forward: "images/sec 0.0" on a fully cached run (Phase 4); a fully cached `run`
  still loads the CoreML engine, 6.4 s (Phase 6).

## Phase 4: Harden (done)

- test-engineer audited all 16 hardening cases (EXIF ×8, HEIC/HEIF, alpha, grayscale, CMYK,
  truncated, corrupt, zero-byte, ≥ 50 MP, unicode/spaces, symlinks (incl. loops and dangling),
  duplicate names, empty inputs, ref 0/2+ faces, all refs unusable, Ctrl+C in the pipeline, CLI,
  and export, run logs). 13 were already covered; 18 tests added in `tests/test_hardening.py`,
  plus the opt-in `tests/test_personal.py` (`-m personal`; passes on the real data; asserts
  structure only).
- pipeline-engineer: exit 130 on Ctrl+C with no partial reports, empty-inputs handling,
  all-refs-unusable exit 1, "n/a (all cached)" throughput, run logs at
  `.cache/logs/run-<ts>-<pid>.log`.
- REVIEW: 1 major (Ctrl+C mid-export left exported files outside the manifest, reproduced),
  5 minors. FIX iteration 1: the manifest is written on interrupt, report temp files are written
  before both renames, the PID is in the log name, a warning was shown twice, and a vacuous
  export-interrupt test was rewritten to exercise the real export.
- Orchestrator gates: ruff ✔, pyright ✔, **300 passed / 1 skipped (personal)**, total coverage
  84%, doctor ✔; real-data counts unchanged (14/297/17/0).

## Phase 5: Test & verify (done)

- test-engineer: `tests/integration/test_pipeline_real.py`, 6 real-model tests on CoreML:
  - one enrolled face matches its EXIF-rotated (3/6/8), rescaled (0.5×/2×), and PNG/WebP/HEIC
    copies at > 0.6, with correct oriented-coordinate bboxes (IoU > 0.5);
  - other faces score < 0.35; face-removed and no-face negatives don't match;
  - the CLI `run` → `match` output is byte-identical with the real engine.
  Plus a reduceat grouping test with empty, error, and not-indexed images between face images.
- Gates (orchestrator): ruff format ✔, pyright ✔, **308 passed / 1 skipped**, coverage 85% total
  (config 96, imageio 93, index 94, matcher 100, export 86, enroll 94), doctor ✔.
  `ruff check` is clean on everything except the in-progress `benchmarks/` files (not in this
  commit). Integration suite: 24.6 s; unit suite: 1.9 s.
- REVIEW: the Phase 5 diff is tests only. The orchestrator reviewed it directly (no separate
  code-reviewer run), confirming the real-model tests use tmp_path fixtures only.

## Phase 6b: Quality loop (unlabelled analysis)

- No labelled eval set, so `docs/EVAL.md` is a cache-only score analysis:
  - lowest match 0.603, highest non-match 0.348; no image scores between 0.35 and 0.60;
  - every match threshold from 0.35 to 0.60 gives the same 14 matches;
  - `min_face_px` 20 would add 1 match (a 38 px face scoring 0.54); flip augmentation adds no
    matches and raises non-match scores more than match scores.
- Decision: keep 0.45/0.35, min_face_px 40, flip off (no ADR needed: defaults unchanged).
  Open item for the owner: a labelled eval set.

## Phase 6a: Performance loop (done)

11 experiments; 2 kept; 9 reverted or reported only (details and numbers in
`benchmarks/RESULTS.md`).
- **Kept #1: threaded pipeline** (DESIGN §2.2–2.6: 8 decode threads, 1 inference thread, 1
  writer). synth 10.6 → 44.0 img/s (4.2×); inputs 27.4 → 37.9 img/s (1.38×). The inference
  thread is 98–99% busy; the detector is 79% busy on synth and 52% on inputs (the rest is embed,
  which runs on the same thread).
- **Kept #10:** a fully cached `run` skips engine creation: 5.8 s → 0.23 s.
- Reverted with numbers: cv2 reduced decode (+1%), HEIC threads (≤ 2%), batch 8/16/64 (−3 to
  −13%), CPU EP (3.8–16× slower), intra-op threads (noise), float16 (changes 7% of 4-decimal
  scores), full-batch-only embed (−6% synth). PyTurboJPEG skipped (needs a system libturbojpeg).
  det_size 480 is +4–11% but finds 2.3% fewer faces: not adopted without a labelled eval set.
- Targets: 10k cached match 155 ms (< 2 s ✔); peak RSS 1481 MB at 300 images vs 1487 MB at 900
  (bounded ✔); detector ≥ 80% busy is borderline on synth and not met on inputs (the inference
  thread is saturated, and embed takes about 45% of it); zero test regressions ✔.
- Orchestrator verification: gates green (308 passed); a cold threaded run on real data gives a
  report.csv byte-identical to the sequential baseline; cached `run` 0.22 s and `match` 0.21 s
  wall.
- Open: the threaded path is only partly tested (the suite pins workers=0), so a test follow-up
  is needed; ADRs for the threaded default and for #10.

## Phase 7: Real-world run & release (done)

- docs-writer: README.md (orchestrator fixed a wrong "3.5×" speedup → 1.4×) and docs/USAGE.md.
  Every documented flag was cross-checked against `--help`, and the README toml example loads
  via `load_settings`.
- Final code-reviewer pass (whole codebase, focused on the threaded pipeline): 1 major (the
  batcher never flushed faceless images while the queue was busy, so nothing was committed until
  the end; reproduced with 0 put_many calls on 700 images) and 4 minors (progress over-count on
  stop, thread start outside try, double refs scan in the engine-free run, provider-tag
  stickiness).
  FIX iteration 1: FLUSH_MAX_IMAGES = 64 in both modes plus FLUSH_MAX_AGE_S = 1 s in threaded
  mode, progress counted per committed image, thread start inside the try, a single refs
  snapshot, ADR-020 note. Tests were verified to fail with the fix disabled.
- **Final gates (orchestrator):** ruff format ✔, ruff check ✔, pyright 0 errors ✔,
  **336 passed / 1 skipped**, coverage 87% total (config 96, imageio 93, index 94, matcher 100,
  export 86, enroll 94, pipeline 95), doctor ✔ (CoreML det + rec, fingerprint 5691c7e4880fa1d3).
- **Real run (counts only):** 7/7 refs usable. Cold `run` over 328 images: 14 match, 0 review,
  297 no_match, 17 no_face, 0 error; 37.4 img/s; 14.4 s wall including model load; peak RSS
  1.27 GB. Cached `run` and `match` 0.21 s wall. The cold report is byte-identical to the
  production report.

## Follow-up: more formats, event folders, export safety (branch feat/more-formats)

- **Owner request:** support more image types, and recursive "event" folders mirrored in the
  outputs. Owner decisions: keep the `outputs/matched/<rel>` layout (not directly under
  outputs/); add common formats only (camera RAW declined).
- vision-engineer: added `.jfif .jpe .mpo .avif .avifs .tif .tiff .gif`, no new dependencies.
  Frame 0 for multi-frame files; LAB/float TIFF handling; GIF alpha on white; the JPEG draft path
  for JFIF/JPE/MPO. MPO-structured `.jpg` files keep their old path, so output for all existing
  formats is byte-identical and PIPELINE_VERSION is not bumped (no re-index). ADR-022.
- test-engineer: `test_formats.py`, `test_event_folders.py` (`inputs/event1/photo1.jpg` →
  `outputs/matched/event1/photo1.jpg`, nested folders, HEIC, Thai/space folder names,
  idempotency), and real-model format tests (AVIF/TIFF/GIF/MPO → 6 faces, cosine > 0.95).
  The tests were confirmed to fail against the old code.
- **Incident (orchestrator error):** a verification `run` against the real `outputs/` found
  `inputs/` emptied by the owner outside this session (their own 187-image run at 19:40 on
  09-24). Stale cleanup deleted 2 previously exported copies. The orchestrator now uses scratch
  outputs for verification (saved as memory).
- **Product fix (ADR-023):** an empty scan writes nothing, never prunes the cache, and keeps
  exports and reports. Exports whose source is missing or unscanned are never deleted. A
  mass-removal guard (> 50% and > 20 files) needs `--prune-exports/--no-prune-exports` (toml
  `prune_exports`). Tests updated and extended (`test_export_safety.py`).
- **Gates (orchestrator):** ruff ✔, pyright ✔, 477 passed / 1 skipped over 10 full runs,
  integration 17 passed, coverage 87%, doctor ✔. A scratch run on the empty inputs wrote
  nothing.
- **Resolved: the "hang" was system sleep.** Two stalled pytest runs lined up exactly with macOS
  sleep in `pmset -g log` (Sleep 14:54:29 → Wake 15:04:03; Clamshell Sleep 15:16:08 → Wake 15:38:12
  on 09-25). pytest's monotonic clock reported 39 s for a run whose wall time was > 5 min, and
  `sample` showed the threads idle in timed lock waits. There is no deadlock and no code change.
  `faulthandler_timeout = 120` stays in the pytest config as a safety net (after a sleep it may
  print a harmless stack dump).
