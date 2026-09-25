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

## Phase 2b: Design (done)

- architect wrote `docs/drive/DESIGN.md`, ADR-024..035, and the frozen interfaces
  (`sources/base.py`, plus additive `types.py` fields `ImageRecord.version_key = ""` and
  `PipelineStats.n_fetch_failed = 0`). Gates were green after the change (500 passed).
- REVIEW 1: code-reviewer found 0 blockers, 4 majors (the fetch behavior on key or quota
  errors, duplicate-suffix collisions, root-dir collisions, decode concurrency equal to download
  concurrency) and 8 minors, and flagged the thumbnail interfaces as over-engineering.
  security-reviewer found 0 blockers, 3 majors (tampered manifest keys, a symlinked parent at
  delete time, orphan temp files) and 7 minors (the key in client default headers across
  redirects, traceback redaction, SecretStr copy, the sanitizer Cf class, ENAMETOOLONG, TLS and
  trust_env).
- FIX iteration 1 (architect): all of them resolved; ADR-036 (circuit breaker) and ADR-037 (root
  dir assignment) added; thumbnails moved to the design doc only. Gates were green.
- REVIEW 2: both reviewers APPROVE. Three clarifications were settled by the orchestrator in
  DESIGN §19 (the fetch adapter converts every DriveError; a RUN-scope listing error marks the
  listing incomplete instead of aborting; `validate_key` is offline-tolerant).
- Dependencies: `uv add httpx python-dotenv` and `uv add --dev respx`.
- Commit 019b257.

## Phase 3: Implement (in progress)

- Ownership grant: each implementer may create new test files for their own module
  (`tests/test_decode_bytes.py`, `tests/test_migration.py`, `tests/test_pipeline_fetch.py`,
  `tests/test_local_source.py`, `tests/test_reports_sources.py`, `tests/drive/**`).
  test-engineer owns the cross-cutting, hardening, and equivalence tests. Existing tests are not
  edited.
- Running in parallel (disjoint files): vision-engineer (`decode_bytes`), pipeline-engineer
  (step 1: migration, fetch hook, LocalSource, report sources), and drive-engineer (http_client,
  drive_url, drive_names, drive_client, drive).
- vision-engineer: `imageio.decode_bytes` shares a core with the path decode (`_decode_opened`);
  182 equivalence tests. The bytes path rewrites Pillow's "cannot identify" message to the same
  text as the path decode.
- pipeline-engineer (step 1): the additive migration (`schema_revision` 1, tables `drive_roots`
  and `drive_items`, column `version_key`), `version_key` in freshness, the Drive index methods,
  the `fetch`/`decode_limit` hook, `LocalSource`, and `write_reports(sources=None)`. 67 tests.
- drive-engineer: http_client, drive_url, drive_names, drive_client, drive. 285 respx tests, run
  offline in about 1 s; coverage 98–100%. Backoff follows Google's formula (`2^n + U(0,1)`,
  capped, Retry-After honored) per ADR-031.
- **Orchestrator verification:**
  - Gates: ruff format ✔, ruff check ✔, pyright 0 ✔, **1034 passed / 1 skipped**, coverage
    92% (all pre-existing tests are unedited).
  - Byte identity: a cold scratch run matches the Phase 0 baseline (report.csv, report.json,
    and export hashes).
  - Migration: a cache created by `main` (no `version_key`) opens with the new code, gets
    `schema_revision=1`, 100% cache hits, 0 indexed, and identical reports.
  - HTTP audit: the only two request builders use the literal `"GET"`.
- Orchestrator added the `fatal` property to `DriveSourceProtocol` (the drive-engineer found a
  contract gap; this implements DESIGN §19.1).
