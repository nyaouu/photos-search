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

### Phase 3 REVIEW → FIX (round 1)

- security-reviewer: **SHIP WITH FIXES** (1 major, 7 minor). code-reviewer: **SHIP WITH FIXES**
  (2 major, 8 minor). Fixed:
  - Probe: the wait-on-block probe is no longer blocked by its own class breaker at a redirect
    hop.
  - Admission: `admit` re-checks the breakers after the slot and token wait, so nothing is sent
    after a hard block, even by queued callers. The probe resets its breaker before leaving the
    probing state.
  - Thumbnails: no T8 refresh after the THUMB breaker opened. The too-small and orientation
    checks run inside the client call, so they count toward the failure breaker. Thumbnail
    bodies have a read deadline. A hop to a non-thumbnail Google host is a block.
  - Rate buckets: the legacy `rate_per_s` bucket applies to API requests only.
  - Ledger: requests that were never sent are not recorded. A `/sorry/` hop is recorded once. The
    ledger refuses a symlinked path. `load_deferred` skips runs that never reached the tiers.
  - Spool: the stale sweep spares young lockless or `.tmp` dirs. Identity checks include
    ino/dev. The root dir is fd-based with `fchmod`. `room_for` is honoured, and failed items'
    spool files are discarded.
  - Redaction: `redact_urls` also catches `googleusercontent.com?...`.
- Not fixed (minor, documented): with `list_batch_folders > 1`, `n_folders`/`n_entries` counts
  can include a batch folder skipped by `max_files`. The feature is off by default.

## Phase 4: Harden (done)

- test-engineer: `FakeDrive` now serves Google-shaped thumbnails with 11 failure behaviors,
  OR'ed-parents answers, canary links and per-kind request counts. It added 9 new test files
  covering pacing and budgets, the ledger, the spool, tiers, thumbnails, class breakers, OR'ed
  parents, `run_tiers` with exact request counts, and 17 CLI end-to-end runs. The tests found 2
  bugs, both fixed:
  - With `thumb_orientation="metadata"`, raw thumbnails of rotated originals were refused.
  - A thumbnail redirect without a `Location` header was re-requested instead of refused.
- The agents stalled several times while the Mac slept. Long commands now run under
  `caffeinate -i`.
- **Gates:** ruff ✔, pyright 0 ✔, **1613 passed / 3 skipped**, coverage **94%**. New modules:
  http_client 100, tiers 100, ledger 97, drive_client 97, drive 96, spool 94, tiered 94. The
  local run is byte-identical to the baseline.

## Phase 5: Parity and verification (done)

- The quality-evaluator built the harness (`scripts/eval_parity*.py`) but stalled three times. The
  orchestrator finished and ran it (two report crashes and invalid e2e pacing values fixed).
- **Finding → new rule `rotated_face`:** an unrotated 180° thumbnail hid a match (0.97 at full
  resolution vs 0.005 on the thumbnail). A face up-vector more than 45° off vertical now escalates.
  Its angle on upright renderings is at most 33°.
- The sweep covered 14,688 configurations × 5 sizes. **Zero lost matches and reviews** on every
  upright rendering. The ADR-047 amendment defaults are 1200 px, shadow 0.4, band 0.06/0.10,
  small face 48 px/0.15, near 0.2, no-face off, roll 45°.
- **End to end** (real engine, fake Drive, `full` vs `auto`), `synth`:
  - 0 lost matches or reviews, 0 other differences
  - `alt=media` 34/300 (11.3%, all matches or band cases)
  - 97 MB vs 1247 MB
  - 0 export downloads
- `parity` (43% owner): 0 lost; `alt=media` 115/240 against a floor of 103 for the exports. Unrotated
  thumbnails: 4 of 100 matches lost (undetected sideways faces) → Phase 7 checks; the fallbacks
  are in PARITY.md.
- Details in `docs/tiered/PARITY.md`.
- **Gates:** ruff ✔, pyright 0 ✔, **1622 passed / 3 skipped**, coverage 94%, local run
  byte-identical. The tier-mechanics tests pin the earlier rule values (`LEGACY_RULES`).

## Phase 6: Optimize (done)

- Orchestrator: `benchmarks/tiered_bench.py` (simulated Google: latency, bandwidth, per-host 429s,
  media and thumbnail hard blocks modelled on the live run, expiring links). There are 10
  experiments × 3 runs, and `benchmarks/TIERED_RESULTS.md` has the table.
- The old full-download behaviour was blocked in 3/3 runs (238 of 300 deferred). The defaults ran
  3/3 without a block, with 34 `alt=media` requests, 97 MB, 74 s and 0 deferred.
- A THUMB block defers the rest and never shifts load to media (verified).
- No pacing change was kept: media at 2/s is faster but is rejected as a block risk; thumbnails at
  16/s were blocked; jitter and AIMD are under 1% (stop rule). Thumbnails at 1600 px are worse
  than 1200 px.
- Docs: README "Google Drive" paragraph + `drive stats` row; `docs/tiered/USAGE.md` (docs-writer
  role, written by the orchestrator).

## Final reviews (before Phase 7)

- security-reviewer: **SHIP** (3 minor, 1 info). History audit: only fake keys and synthetic ids.
  Fixed: the ledger connection uses `nofollow` with umask 077, and `redact_urls` is
  case-insensitive and also catches scheme-less thumbnail links.
- code-reviewer: **SHIP WITH FIXES** (2 major conditional, 3 minor). All earlier fixes verified.
  Fixed:
  - orientation mismatches no longer count toward the THUMB failure breaker
  - a roll/face count race skips the rule instead of crashing
  - a probe that was never sent does not reset its breaker
  Run-level items for Phase 7:
  - confirm the thumbnail orientation on EXIF-rotated real files before the full run, and use
    `escalate_no_face = true` for the first real run unless that is confirmed
  - size `spool_mb` above the expected matches × 16 MB
- **Gates:** ruff ✔, pyright 0 ✔, **1623 passed / 3 skipped**, coverage 94%, doctor exit 0 (no
  network), local run byte-identical.
