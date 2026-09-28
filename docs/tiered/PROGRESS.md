# Request-efficient Google Drive source: progress log

Branch `feat/drive-tiered`, created from `feat/drive-source` at `6836c34`. Spec:
`TIERED_PROMPT.md` (untracked; read at the start of the session). Nothing is merged or pushed.

## Phase 0: Preflight (done, 2026-09-28)

- `git status` on `feat/drive-source`: clean except the untracked `DRIVE_PROMPT.md` and
  `TIERED_PROMPT.md`. No stashes. `OAUTH_PROMPT.md` does not exist (OAuth is out of scope anyway).
- Between two turns the working tree was switched from `feat/drive-source` to `main`, and
  `feat/drive-source` was pushed to `origin` (by the owner; the reflog shows the checkout). The
  first `git switch -c feat/drive-tiered` therefore started from `main` (`b02908d`, which has no
  Drive code). The branch had no commits, so it was re-pointed to `6836c34` with
  `git branch -f`. No other branch was touched. Both prompt files were no longer on disk
  afterwards (they were untracked; nothing in this session removed them).
- Branch decision: the base is `feat/drive-source` HEAD. There was no pending work to commit, and
  the mission is to improve that branch's Drive source.
- **Baseline gates (orchestrator):**

  | Gate | Result |
  |---|---|
  | `ruff format --check .` | ✔ 81 files |
  | `ruff check .` | ✔ |
  | `pyright src` | ✔ 0 errors |
  | `pytest -q --cov` | ✔ **1249 passed, 3 skipped**, coverage **93%** (741 s) |
  | `photos-search doctor` | ✔ exit 0, CoreML det + rec, fingerprint `5691c7e4880fa1d3` |

  Process note: run from the repository root, `doctor` found the key in `.env` and sent one
  `files.get` metadata probe (id `"0"`, no download) to `www.googleapis.com`. From now on the
  doctor gate runs from a scratch working directory without `.env`, so no gate touches the
  network before Phase 7.
- **Local byte-identity baseline** (scratch only): `.scratch/make_baseline.py .scratch/tiered/base`
  (public InsightFace samples: one upscaled `t1` ref, 60 synth files plus `t1.jpg`). A cold local
  `run` gives 4 match / 0 review / 22 no_match / 35 no_face / 0 error. `report.csv`, `report.json`
  and the export SHA-1 list are saved in `.scratch/tiered/baseline_ref/`. Both reports are
  byte-identical to the `feat/drive-source` Phase 0 reference (`.scratch/baseline_ref/`), and the
  four exported files have the same hashes.
- Agents: `drive-engineer` and `security-reviewer` are defined in `.claude/agents/` but not
  registered in this session, so they run as `general-purpose` with their definitions inlined.

## Phase 1: Recon (done)

- `docs/tiered/RECON.md`: the end-to-end Drive flow with file:line references, the root cause of
  every symptom in the spec, the request ledger of the real 689-image run (1 get, 1 list, 86
  successful `alt=media` = 836 MB in about 69 s, then a block; 603 records fast-failed without a
  request; 5 exports report-only), and the seams.
- Finding: after the block, the old breaker **did** stop network traffic. The real defect was that
  603 files were reported as failed rather than deferred, and that the one breaker also stopped
  listing and metadata calls.

## Phase 2: Research and design (done)

- 2a: drive-engineer (running as general-purpose) wrote `docs/tiered/API_NOTES.md` from the
  official docs only. Media cannot be batched. Whether thumbnail fields are returned to API-key
  callers, the `=sN` suffix, orientation, `parents` visibility and the block pages are not
  documented: 9 minimal live checks are planned for Phase 7.
- 2b: `docs/tiered/DESIGN.md` and ADR-039..050. All three reviewers returned **APPROVE WITH
  CHANGES**: code (1 blocker, 7 major), security (4 major), quality (1 blocker, 5 major). Every
  finding is resolved in DESIGN §14. The key additions: deferred rows reach export as "not
  indexed", the shadow detector, a band that widens for small faces, a THUMB failure-rate breaker,
  `/sorry/` redirects treated as blocks, an `lh<N>.googleusercontent.com`-only allow-list,
  `CapabilityUrl`, and copy (never hardlink) from the spool.

## Phase 3: Implement (checkpoint)

- Sequential: T9 URL normalization (+26 tests); T10 ledger (`sources/ledger.py`); T4 spool
  (`sources/spool.py`); frozen interfaces in `sources/base.py`.
- Parallel: vision-engineer built `decode_thumbnail`, `probe_image_size`, `sniff_thumbnail_format`
  and the shadow detector (`FaceEngine.detect(min_score=)`, `ShadowEngine`). Local decoding is
  bit-for-bit unchanged, locked by a hash test.
- Orchestrator: `http_client.HostController` (bucket + jitter + AIMD + class pause + breaker gate
  with wait-on-block probe + failure-rate trip + byte throttle), `RetryBudget`, `RequestBudget`;
  `DriveClient` rework (per-class controllers and breakers, the composite global breaker, HTML
  and `/sorry/` block detection on every status, `fetch_thumbnail`, `list_children_multi`, the
  ledger on every request and hop); `sources/tiers.py` (pure rules); `tiered.py` (`run_tiers`);
  `DriveSource` hooks (thumbnail fetch with the too-small and orientation guards, T8 refresh,
  spool-backed fetch, spool-first export, OR'ed-parents batching); cache revision 2; the report
  columns and `deferred`; the CLI flags, `drive stats`, thumbnail counts in `drive ls`, the T7
  summary lines.
- Existing tests updated per ADR-050. On the fake Drive, a `run --drive` now sends 4 media
  requests instead of 7: the exports are served from the spool.
- **Gates:** ruff format ✔, ruff check ✔, pyright 0 ✔, **1359 passed / 3 skipped** (baseline
  1249 / 3), coverage 87%. Doctor exit 0 (run from a scratch directory without `.env`: no
  network). **Local run byte-identical** to the Phase 0 baseline (both reports and all 4
  exports).
