# Mission: Build `photos-search`, a fast, local, face-based photo finder

You are the **orchestrator** (tech lead) for this project. Plan, design, implement, test, run, and optimize a production-quality Python CLI end to end, using specialized subagents and an explicit engineering loop. Work autonomously. Stop and ask me only in the situations listed under "When to stop and ask".

## 1. Product goal

Given:
- `refs/`: 2–10 photos of ME (the owner). Each ref photo should contain my face as the main face.
- `inputs/`: any number of photos (recursive, may contain thousands of files, mixed formats and sizes).

Produce:
- `outputs/matched/`: every input photo that contains my face (at least one face matches).
- `outputs/_review/`: borderline photos (score in the uncertain band) for manual review.
- `outputs/report.csv` and `outputs/report.json`: one row per input image with path, status (`match` | `review` | `no_match` | `no_face` | `error`), best score, number of faces, best face bbox, and error message if any.

All paths are relative to the project root and overridable via CLI flags. Processing is 100% offline and local. No image or embedding ever leaves the machine.

## 2. Current repository state

A fresh `uv init --package` project:
- `pyproject.toml` (name `photos-search`, `requires-python >=3.12`, build backend `uv_build`, script `photos-search = "photos_search:main"`)
- `src/photos_search/__init__.py` containing a hello-world `main()`
- `.python-version`, `.gitignore`, empty `README.md`

Inspect the machine first (OS, CPU arch, Apple Silicon or not, NVIDIA GPU or not, Python version available, free RAM) because it decides the ONNX execution providers and parallelism strategy.

## 3. Core technical approach (non-negotiable)

- **Do not train a model.** Use pretrained face embeddings (few-shot enrollment). Ref photos are enrolled; inputs are compared by cosine similarity.
- **Face stack:** InsightFace `buffalo_l` model pack: SCRFD detector (`det_10g.onnx`) + ArcFace recognizer (`w600k_r50.onnx`), executed through `onnxruntime`.
- **Do not use `FaceAnalysis` on the hot path.** Load the detector and recognizer directly via `insightface.model_zoo.get_model(...)`, align faces with `insightface.utils.face_align.norm_crop` (112×112), and embed crops in **batches** with the recognizer's `get_feat(list_of_crops)`. `FaceAnalysis` loads extra models and embeds one face at a time.
- Embeddings are L2-normalized `float32` 512-d vectors. Similarity is a dot product.
- An image's score = max over its faces of (max over ref embeddings of similarity).
- Default thresholds (to be calibrated in Phase 6): `match >= 0.45`, `review` in `[0.35, 0.45)`.
- Ignore faces whose shorter bbox side is below `min_face_px` (default 40) for matching; still count them in the report.

## 4. Tech stack

Runtime: `insightface`, `onnxruntime` (or `onnxruntime-gpu` only on NVIDIA Linux/Windows), `numpy`, `opencv-python-headless`, `pillow`, `pillow-heif`, `typer`, `rich`.
Dev: `pytest`, `pytest-cov`, `ruff`, `pyright`.
Stdlib: `sqlite3`, `concurrent.futures`, `queue`, `threading`, `dataclasses`, `pathlib`, `logging`, `time.perf_counter`.

Candidates that the perf-engineer must **benchmark before adopting** (adopt only with measured evidence, recorded as an ADR): `PyTurboJPEG` (requires libjpeg-turbo), `cv2.IMREAD_REDUCED_COLOR_2/4/8`, process pool vs thread pool, CoreML/CUDA EP vs CPU EP per model, `buffalo_s` vs `buffalo_l` detector.

Manage everything with `uv` (`uv add`, `uv add --dev`, `uv run`). Never use bare `pip`.
If `insightface` fails to build on Python 3.12 after 2 attempts (check that Xcode Command Line Tools / a C++ toolchain are present first), pin Python 3.11 with `uv python pin 3.11`, adjust `requires-python`, and record an ADR.

## 5. Architecture

### Module layout (`src/photos_search/`)

| Module | Responsibility |
|---|---|
| `types.py` | Frozen dataclasses and Protocols shared by all modules: `ImageRecord`, `Face` (bbox, kps, det_score, embedding), `ImageResult`, `MatchStatus` enum, `EngineProtocol` |
| `config.py` | `Settings` dataclass: paths, thresholds, `min_face_px`, `det_size`, `max_side`, batch size, worker counts, provider preference, export mode. Loaded from CLI flags and an optional `photos-search.toml` |
| `imageio.py` | Recursive scan (case-insensitive extensions `.jpg .jpeg .png .webp .bmp .heic .heif`, skip hidden files and macOS `._*`), fast decode with EXIF orientation fix, reduced-size JPEG decode (`Image.draft`), resize to `max_side` (default 1920), RGB→BGR ndarray. Never raises on a bad file: returns an error result |
| `engine.py` | Loads detector and recognizer once, selects execution providers (CoreML on Apple Silicon, CUDA if available, CPU fallback) with tuned `SessionOptions` (graph optimization ALL, thread counts), exposes `detect(img)` and `embed(crops) -> np.ndarray`. Exposes a `model_fingerprint` string (model file hashes + det_size + max_side) |
| `enroll.py` | Builds the ref gallery: exactly one chosen face per ref (largest), quality checks (det_score ≥ 0.6, face ≥ 80 px), optional horizontal-flip augmentation, pairwise consistency check that warns when a ref looks like a different person |
| `index.py` | SQLite cache (WAL mode, batched `executemany`). Key: `(abs_path, size, mtime_ns, model_fingerprint)`. Stores per-face bbox, det_score, embedding blob (float32). Supports incremental scans and invalidation when the fingerprint changes |
| `pipeline.py` | Staged, bounded-queue pipeline: scanner → decode worker pool → detector → aligner → batched recognizer → cache writer. Skips files already cached. Backpressure via bounded queues so memory stays flat |
| `matcher.py` | Vectorized matching: stack all cached face embeddings into one matrix, a single matmul against the ref matrix, per-image max via `np.maximum.reduceat` or grouped indices, status assignment |
| `export.py` | Mirrors the relative directory structure into `outputs/matched` and `outputs/_review`. Modes: `copy` (default, `shutil.copy2`), `hardlink`, `symlink`. Idempotent. Writes CSV + JSON reports atomically |
| `cli.py` | Typer app. Commands below |
| `__init__.py` | `main()` calls the Typer app |

### CLI commands

- `photos-search run`: enroll + scan (incremental) + match + export. The default workflow.
- `photos-search enroll`: validate refs and print a per-ref quality table and pairwise similarity matrix.
- `photos-search scan`: index only (fill the cache).
- `photos-search match`: match + export from cache only, with no image decoding. Must be near-instant, which makes re-tuning thresholds cheap.
- `photos-search evaluate --positives eval/positive --negatives eval/negative`: ROC sweep, precision/recall table, recommended thresholds.
- `photos-search bench`: throughput benchmark with per-stage timings.
- `photos-search doctor`: environment report (OS, arch, Python, onnxruntime version, available and selected providers, model paths, cache stats).
- `photos-search cache clear`

Global flags: `--refs`, `--inputs`, `--outputs`, `--threshold`, `--review-threshold`, `--workers`, `--batch-size`, `--max-side`, `--provider`, `--export-mode`, `--verbose`. Progress bars with `rich`; a final summary table (counts per status, elapsed time, images/sec, cache hit rate).

### Safety rules for data

- Never modify, move, or delete anything inside `refs/` or `inputs/`.
- Only write to `outputs/`, `.cache/`, and project source/test/doc files.
- Add `refs/`, `inputs/`, `outputs/`, `eval/`, `.cache/`, `.venv/` to `.gitignore`. Never commit personal photos or embeddings.

## 6. Subagent team

In Phase 1, create these project subagents as Markdown files with YAML frontmatter (`name`, `description`, `tools`, `model`) in `.claude/agents/`. Each agent's system prompt must include its responsibility, its **file ownership**, its definition of done, and the required report format.

| Agent | Owns (may write) | Tools | Model | Role |
|---|---|---|---|---|
| `architect` | `docs/PLAN.md`, `docs/DESIGN.md`, `docs/DECISIONS.md`, `src/photos_search/types.py` | Read, Grep, Glob, Write, Edit | inherit | Plans phases, defines interfaces and data contracts, writes ADRs |
| `env-engineer` | `pyproject.toml`, `uv.lock`, `.gitignore`, `.python-version`, `CLAUDE.md` | Read, Write, Edit, Bash | inherit | Dependencies, toolchain, model download verification, `doctor` data sources |
| `vision-engineer` | `engine.py`, `imageio.py`, `enroll.py` | Read, Write, Edit, Bash, Grep, Glob | inherit | Detection, alignment, embedding, decoding correctness |
| `pipeline-engineer` | `config.py`, `index.py`, `pipeline.py`, `matcher.py`, `export.py`, `cli.py`, `__init__.py` | Read, Write, Edit, Bash, Grep, Glob | inherit | Concurrency, cache, matching, export, CLI |
| `test-engineer` | `tests/**`, `conftest.py` | Read, Write, Edit, Bash, Grep, Glob | inherit | Unit, integration, and regression tests and fixtures |
| `perf-engineer` | `benchmarks/**`; may edit any `src/` file **only during Phase 6 with exclusive lock** | Read, Write, Edit, Bash, Grep, Glob | inherit | Profiling (`cProfile`, per-stage timers), benchmarks, optimizations |
| `quality-evaluator` | `scripts/eval_*.py`, `docs/EVAL.md` | Read, Write, Edit, Bash, Grep, Glob | inherit | Threshold calibration, error analysis, accuracy reports |
| `code-reviewer` | nothing (read-only; returns findings) | Read, Grep, Glob, Bash | inherit | Reviews diffs for bugs, races, resource leaks, typing, and spec compliance |
| `docs-writer` | `README.md`, `docs/USAGE.md` | Read, Write, Edit, Grep, Glob | haiku | User-facing documentation |

Delegation rules:
1. Subagents share no context with you or each other. Every delegation prompt must be self-contained: goal, relevant file paths, interface contracts from `types.py`, acceptance criteria, commands to verify, and the report format.
2. Required report format from every subagent (≤ 250 words): `Summary`, `Files changed`, `Commands run + results`, `Open issues/risks`.
3. Run subagents **in parallel only when their file ownership is disjoint** (for example `vision-engineer` and `pipeline-engineer` after interfaces are frozen; `test-engineer` writing tests against frozen interfaces). Otherwise run them sequentially.
4. You (the orchestrator) run every quality gate yourself. Never accept a subagent's "tests pass" claim without re-running the command.
5. Subagents cannot spawn subagents. All coordination goes through you and the files in `docs/`.

## 7. The engineering loop

Every phase runs this loop:

```
PLAN     → write/refresh the phase checklist in docs/PROGRESS.md (use your todo list too)
BUILD    → delegate to owning subagents (parallel where ownership is disjoint)
VERIFY   → run the quality gates yourself
REVIEW   → code-reviewer audits the phase diff (git diff since the phase start)
FIX      → route each finding to the owning subagent; re-run VERIFY
COMMIT   → git commit (conventional commits) when all gates pass
LOG      → append iteration results, metrics, and decisions to docs/PROGRESS.md
```

Loop limits: max **3** FIX iterations per phase. If gates still fail, record the blocker in `docs/PROGRESS.md`, choose the simplest viable fallback, write an ADR, and continue. Never loop forever. Never weaken a test to make it pass unless the test itself is proven wrong (document why).

Quality gates (all must pass to exit a phase from Phase 3 onward):
```
uv run ruff format --check .
uv run ruff check .
uv run pyright src
uv run pytest -q --cov=photos_search --cov-report=term-missing
uv run photos-search doctor
```
Coverage target: ≥ 85% on `config`, `imageio`, `index`, `matcher`, `export`, `enroll`; the model-dependent paths are covered by integration tests.

Work on a branch `feat/face-search`. Commit after each green phase. Do not push.

## 8. Phases

### Phase 1: Recon & setup
- Inspect the repo and machine. Create `.claude/agents/*` (Section 6) and `CLAUDE.md` (project purpose, commands, conventions, file ownership map, gate commands).
- `env-engineer`: add dependencies, configure ruff (line length 100, rules `E,F,I,B,UP,SIM,PERF,RUF`) and pyright (standard mode) in `pyproject.toml`, update `.gitignore`, create `refs/ inputs/ outputs/ eval/positive eval/negative` with `.gitkeep`, verify `buffalo_l` downloads and both ONNX sessions load, and list available providers.
- Exit: `uv run python -c "import insightface, onnxruntime"` works and both models load on the chosen provider.

### Phase 2: Plan & design
- `architect`: write `docs/PLAN.md` (milestones, risks, mitigations), `docs/DESIGN.md` (data flow diagram in Mermaid, pipeline stages, queue sizes, threading model, cache schema DDL, cache invalidation rules, error handling policy, CLI spec), `docs/DECISIONS.md` (ADR-001 onward), and `types.py` with frozen interfaces.
- `code-reviewer` reviews the design against this prompt.
- Exit: interfaces frozen. Later changes to `types.py` require an ADR.

### Phase 3: Implement the MVP
- In parallel: `vision-engineer` (`engine.py`, `imageio.py`, `enroll.py`) and `pipeline-engineer` (`config.py`, `index.py`, `matcher.py`, `export.py`, `cli.py`, a simple sequential `pipeline.py` first), with `test-engineer` writing unit tests against the frozen interfaces at the same time.
- Exit: `uv run photos-search run` works end to end on a smoke dataset; gates pass.

### Phase 4: Harden
- EXIF orientation (all 8 values), HEIC, PNG with alpha, grayscale, CMYK JPEG, truncated/corrupt files, zero-byte files, huge images (≥ 50 MP), unicode and spaces in paths, symlinks, duplicate filenames in different subfolders, empty `inputs/`, refs with 0 or 2+ faces, Ctrl+C mid-run (cache stays consistent, next run resumes).
- Structured logging to `.cache/logs/run-<timestamp>.log`.
- Exit: every case above has a test; gates pass.

### Phase 5: Test & verify
- `test-engineer` completes the suite:
  - Unit tests: pure logic with synthetic embeddings (matcher math, thresholds, grouping, cache keys and invalidation, export path mirroring and idempotency, config precedence).
  - Integration tests (`@pytest.mark.integration`): real models on InsightFace bundled sample images (`insightface.data.get_image`), plus images generated in `tmp_path` (rotated with EXIF tags, resized, re-encoded as PNG/WebP/HEIC). Include a test that enrolls a face cropped from one sample image and confirms it matches the same person in a rotated or rescaled copy and does not match other faces.
  - Regression test: `match` from cache produces results byte-identical to `run`.
  - If the user's real `refs/` and `inputs/` contain images, an opt-in test (`-m personal`) runs on them but never prints or stores image content.
- Exit: gates pass, including integration tests.

### Phase 6: Optimize (performance loop + quality loop)

**6a. Performance loop** (`perf-engineer`, with exclusive `src/` edit lock during this sub-phase):
1. Build a benchmark set in `benchmarks/data/` (generated, not committed): ~300 images from the sample faces, mixed sizes 1–48 MP, JPEG/PNG/HEIC, some with no faces and some group photos. If `inputs/` has real photos, also benchmark on a copy-free read of them.
2. Baseline with `photos-search bench`: images/sec cold, per-stage time (decode, detect, align, embed, cache write, match, export), peak RSS, CPU utilization, and time for a cached re-run.
3. Profile, form ONE hypothesis at a time, implement it, re-benchmark 3 runs (report the median), and keep it only if it improves throughput ≥ 3% without breaking tests or changing match results. Record every experiment (kept or reverted) in `benchmarks/RESULTS.md` with numbers.
4. Experiments to try, in expected-impact order: pipelined decode/infer overlap with bounded queues; reduced-size JPEG decode (`draft`, `cv2.IMREAD_REDUCED_*`, PyTurboJPEG) with an orientation-correctness check; batched recognition batch-size sweep (8/16/32/64); execution provider per model (CoreML/CUDA vs CPU, measured separately for detector and recognizer); `SessionOptions` thread tuning; `det_size` 480 vs 640 (only with the quality loop's sign-off); process pool with one session per process vs threads; SQLite batch size and float16 embedding storage (only if match results stay identical at 4 decimals); `hardlink` export mode.
5. Stop when two consecutive kept experiments each yield < 5% improvement, or after 12 experiments.
- Targets (report actual numbers against them; if a target is unreachable on this hardware, explain why with profiler evidence): decode is not the bottleneck (the detector is busy ≥ 80% of wall time); a cached re-run (`match`) over 10,000 images completes in < 2 s; peak RSS stays bounded (does not grow with input count); zero regressions in tests.

**6b. Quality loop** (`quality-evaluator`):
1. If `eval/positive` and `eval/negative` contain images, run `evaluate`: sweep thresholds 0.20–0.70 (step 0.01), report precision, recall, F1, and the confusion matrix; recommend `match` = the highest recall with precision ≥ 0.98, and `review` = the lower bound where precision ≥ 0.80. Write the results to `docs/EVAL.md` and update defaults in `config.py` via an ADR.
2. Error analysis of false negatives/positives by face size, det_score, and pose (kps geometry). Test mitigations one at a time (`min_face_px`, `max_side` 1920 vs 2560, flip augmentation for refs, a high-resolution re-detect fallback for large images where no face was found) and keep only the ones that improve recall without hurting precision.
3. If no eval set exists, produce a score histogram over `inputs/` in `docs/EVAL.md`, keep the default thresholds, and list this as an open item for me.

### Phase 7: Real-world run & release
- If `refs/` has ≥ 2 images and `inputs/` is not empty: run `uv run photos-search enroll`, then `uv run photos-search run`, and report the summary table (counts per status, images/sec, elapsed time). Do not open or describe the content of my personal photos beyond the counts and scores.
- `docs-writer`: `README.md` (what it does, install, quick start, commands, how to choose good ref photos, how to tune thresholds, privacy notes, troubleshooting) and `docs/USAGE.md`.
- Final `code-reviewer` pass over the entire codebase. Fix findings via the loop.
- Final gates green, final commit, then print the final report (Section 10).

## 9. When to stop and ask me

- `refs/` has fewer than 2 usable face images when Phase 7 starts (ask me to add photos; everything else can proceed without them).
- The model download or toolchain installation fails in a way you cannot fix after the fallbacks above.
- A decision would change the product behavior described in Section 1.
Otherwise, make a reasonable decision, record it as an ADR, and keep going.

## 10. Final report (print at the end)

1. What was built (modules, commands) and the final architecture diagram (Mermaid).
2. Gate results (ruff, pyright, pytest with coverage).
3. Performance: baseline vs final per-stage table, images/sec, cached re-run time, peak RSS, chosen providers and settings.
4. Quality: chosen thresholds and how they were derived (eval metrics or defaults).
5. Real run summary (if performed).
6. ADR list, open issues, and recommended next steps.
7. Exact commands for me to use day to day.

Begin with Phase 1 now.
