# photos-search

Local, offline, face-based photo finder. Enrolls 2–10 photos of the owner from `refs/`, scans
`inputs/` recursively, and exports photos that contain the owner's face to `outputs/matched/`
(borderline scores go to `outputs/_review/`), plus `outputs/report.csv` and `outputs/report.json`.
No image or embedding ever leaves the machine.

Full spec: `BUILD_PROMPT.md`. Design: `docs/DESIGN.md`. Decisions: `docs/DECISIONS.md`.
Progress log: `docs/PROGRESS.md`.

## Environment facts (verified in Phase 1)

- macOS arm64 (Apple M5, 10 cores, 16 GB). No NVIDIA GPU. Python 3.12 via uv.
- `insightface==2.0`, `onnxruntime==1.30` with providers `CoreMLExecutionProvider`, `CPUExecutionProvider`.
- Models: `~/.insightface/models/buffalo_l/{det_10g.onnx,w600k_r50.onnx}`. Download with
  `insightface.utils.storage.ensure_available("models", "buffalo_l")`.
- Load directly: `insightface.model_zoo.get_model(path_to_onnx, providers=[...])` returns `SCRFD` /
  `ArcFaceONNX`. Then `det.prepare(0, input_size=(640, 640), det_thresh=0.5)` and `rec.prepare(0)`.
  - `det.detect(img_bgr, input_size=(640, 640)) -> (bboxes (N,5) [x1,y1,x2,y2,score], kps (N,5,2))`
  - `insightface.utils.face_align.norm_crop(img_bgr, kps, 112)` returns a 112×112 aligned crop.
  - `rec.get_feat(list_of_crops) -> (N, 512) float32` (NOT normalized; L2-normalize yourself).
  - Note: `rec.prepare(ctx_id)` with `ctx_id < 0` forces the CPU provider.
- ORT prints a harmless `VerifyOutputSizes` warning on every batched recognizer call. Silence it with
  `onnxruntime.set_default_logger_severity(3)` before creating sessions.
- Phase 1 micro-benchmark (one 6-face image): CoreML detect 10.5 ms, embed ×6 9.8 ms; CPU detect
  37.7 ms, embed ×6 166 ms. CoreML session creation takes ~4 s (first run compiles and caches).

## Commands

```bash
uv sync                                   # install
uv run photos-search run                  # enroll + scan + match + export
uv run photos-search match                # re-match from cache (no decoding)
uv run photos-search doctor               # environment report
```

## Quality gates (all must pass from Phase 3 on)

```bash
uv run ruff format --check .
uv run ruff check .
uv run pyright src
uv run pytest -q --cov=photos_search --cov-report=term-missing
uv run photos-search doctor
```

Integration tests (real models): `-m integration`. Personal-data test (opt-in): `-m personal`.

## Conventions

- `uv` for everything (`uv add`, `uv add --dev`, `uv run`). Never bare `pip`.
- Ruff: line length 100, rules `E,F,I,B,UP,SIM,PERF,RUF`. Pyright: standard mode.
- Frozen dataclasses for data passed between modules; interfaces live in `types.py`.
  Changes to `types.py` require an ADR.
- Conventional commits on branch `feat/face-search`. Never push.

## Data safety

- Never modify, move, or delete anything in `refs/`, `inputs/`, or `eval/`.
- Write only to `outputs/`, `.cache/`, and project source, test, and doc files.
- Never commit personal photos or embeddings; never print or describe personal photo content.

## File ownership map

| Agent | Owns |
|---|---|
| architect | `docs/PLAN.md`, `docs/DESIGN.md`, `docs/DECISIONS.md`, `src/photos_search/types.py` |
| env-engineer | `pyproject.toml`, `uv.lock`, `.gitignore`, `.python-version`, `CLAUDE.md` |
| vision-engineer | `engine.py`, `imageio.py`, `enroll.py` |
| pipeline-engineer | `config.py`, `index.py`, `pipeline.py`, `matcher.py`, `export.py`, `cli.py`, `__init__.py` |
| test-engineer | `tests/**`, `conftest.py` |
| perf-engineer | `benchmarks/**`; any `src/` file only in Phase 6 with the exclusive lock |
| quality-evaluator | `scripts/eval_*.py`, `docs/EVAL.md` |
| code-reviewer | nothing (read-only) |
| docs-writer | `README.md`, `docs/USAGE.md` |

The orchestrator owns `docs/PROGRESS.md` and runs every quality gate.
