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
