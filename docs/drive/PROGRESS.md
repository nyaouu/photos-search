# Google Drive source: progress log

Branch `feat/drive-source`, created from `main` at `b02908d`. Spec: `DRIVE_PROMPT.md` (untracked).

## Phase 0: Preflight (done, 2026-09-25)

- `git status`: clean except the untracked `DRIVE_PROMPT.md`.
- Branches: `feat/face-search` (cd0147b) and `feat/more-formats` (285a640) are both fully merged
  into `main` (PR #1, b02908d). Nothing is unmerged, and `main`'s tree matches `feat/more-formats`,
  so the base is `main` with no open question. Nothing was merged or pushed.
- **Baseline gates (orchestrator):**

  | Gate | Result |
  |---|---|
  | `ruff format --check .` | ✔ 47 files |
  | `ruff check .` | ✔ |
  | `pyright src` | ✔ 0 errors |
  | `pytest -q --cov` | ✔ **500 passed, 1 skipped**, coverage **87%** |
  | `pytest -m integration` | ✔ 17 passed, 1 skipped |
  | `photos-search doctor` | ✔ CoreML det + rec, fingerprint `5691c7e4880fa1d3`, PIPELINE_VERSION 1 |

- **Local byte-identity baseline** (scratch only): `.scratch/make_baseline.py` builds
  `.scratch/baseline/` from public InsightFace samples (one upscaled `t1` ref, and 60 files from
  `benchmarks/data/synth` plus `t1.jpg`). A cold `run` gives 4 match / 0 review / 22 no_match /
  35 no_face / 0 error. `report.csv`, `report.json`, and export SHA-1s are saved in
  `.scratch/baseline_ref/`. A second (cached) run produces byte-identical reports.
- Agents: added `drive-engineer` and `security-reviewer` to `.claude/agents/`, and extended the
  ownership of `architect` (`sources/base.py`, `docs/drive/RECON.md`, `docs/drive/DESIGN.md`),
  `pipeline-engineer` (`sources/local.py`, `export_drive.py`), and `docs-writer` (`.env.example`).
  The new agent files are not registered in this session, so they run as `general-purpose` with
  their definitions inlined in the prompt.
- Early decision (to become an ADR): the new report columns (`source_kind`, `source_id`,
  `web_link`, `error_reason`) are appended **only when a run includes a Drive source**, so
  local-only reports stay byte-identical, as the spec requires.

## Phase 1: Recon (done)

- architect wrote `docs/drive/RECON.md`: the module map, data flow, cache DDL, export safety rules
  with their tests, concurrency, 7 seams, a file:line table of every place that assumes a local
  path, and ranked risks. §0 lists places where the docs disagree with the code (for example
  `ImageRecord.path` vs `abs_path`, `match` writing `meta.last_fingerprint`, and ADR-023 naming a
  function that lives in cli.py).
- Top risks: no cache migration mechanism; local report byte-identity; stale-export
  classification treating non-path sources as `kept_missing` forever.
- The new agents are now registered in the session (the Phase 0 inlining note no longer applies).

## Phase 2a: API research (done)

- drive-engineer wrote `docs/drive/API_NOTES.md` from the official docs only (no API calls).
  Contradicted claims: `pageSize` max is 1000 (default varies); quotas are in quota units, not
  queries; the Drive docs never mention `Retry-After`; the newer `status`/`details` error shape
  is Google-wide, not Drive-specific. Seven error reasons are undocumented on Drive's error page.
  Five points need a live check (key-only listing of public folders, shared drives, resource-key
  propagation, the download-disabled error, and thumbnails).
