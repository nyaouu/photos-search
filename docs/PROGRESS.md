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
