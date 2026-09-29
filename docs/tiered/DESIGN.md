# Design: request-efficient Google Drive source

Status: **draft for review** (Phase 2b). Spec: `TIERED_PROMPT.md`. Recon: `docs/tiered/RECON.md`.
API facts: `docs/tiered/API_NOTES.md`. Decisions: ADR-039 .. ADR-050 in `docs/DECISIONS.md`.

## 0. Goals and non-goals

Goals, in priority order:
1. **No blocks**: never trigger Google's anti-automation block or `downloadQuotaExceeded` with
   default settings, and send nothing more to a host class once it has blocked us.
2. **Zero lost matches**: every image that full-resolution analysis calls `match` or `review`
   gets the same decision.
3. **Fewest requests**: `alt=media` for at most about 10% of images; every original downloaded at
   most once per run; zero requests for unchanged, finished files.
4. **Completeness**: every listed image ends with a final status or `deferred` (with a reason),
   and the summary says so.
5. **Local behavior byte-identical** (no local code path changes).

Non-goals: OAuth; writing to Drive; parallel HTTP/2 tricks; changing the matcher or thresholds.

## 1. Key observations that shape the design

1. **The detector always sees a 640 px image.** `FaceEngine.detect` runs SCRFD at
   `input_size=(640, 640)` (`engine.py:384`), and full-resolution analysis decodes to
   `max_side = 1920` first (`imageio.py:269-273`). A 1600 px thumbnail and a 1920 px decode are
   both reduced to the same 640 px detector input. Detection on a thumbnail of at least 640 px is
   therefore nearly identical to detection on the original. What changes is the pixels that go
   into the 112 px aligned crop for the embedding, plus Google's resampling and JPEG artifacts.
   So scores can shift a little, while face counts should almost never change.
2. **The block is triggered by media volume.** The real folder is 689 JPEGs, 11 GB (mean 16 MB).
   The block came after 86 files / 836 MB in 69 s (RECON §3). Thumbnails at 1600 px are about 30–50×
   smaller.
3. **Matches and reviews must be downloaded anyway** (the export copies originals). The
   lowest possible `alt=media` count is the number of matches plus reviews. Escalation beyond that is
   the price of parity.
4. **The cache already has what a tier needs.** A thumbnail analysis produces an `ImageFaces`
   with faces in original pixels. Its identity can be a variant of the version key, so the
   existing freshness join, `put_many` replacement and `load_face_matrix` work unchanged
   (ADR-040).

## 2. Architecture

```mermaid
flowchart LR
  L[listing<br/>files.list, fields incl. thumbnailLink + imageMediaMetadata] --> P{plan}
  P -->|fresh full row| F[final]
  P -->|fresh thumb row| E
  P -->|thumbnail usable| T1[Tier 1<br/>thumbnail fetch + analysis]
  P -->|no thumbnail / small original / unknown size| Q
  T1 --> E{escalation rules}
  E -->|final| F
  E -->|match, band, no face, small face, bad thumb| Q[Tier 2 queue<br/>match > band > fallbacks]
  Q --> T2[Tier 2<br/>alt=media to spool, analysis]
  T2 --> F
  F --> R[match + reports]
  R --> X[export<br/>from spool, else download]
  subgraph pacing[per host class]
    A[API: token bucket + AIMD + breaker]
    M[MEDIA: token bucket + AIMD + breaker]
    TH[THUMB: token bucket + AIMD + breaker]
  end
  L -.-> A
  T1 -.-> TH
  T2 -.-> M
  X -.-> M
```

Modules (new ones in bold):

| Module | Owner | Change |
|---|---|---|
| `sources/base.py` | architect | frozen additions (§10): `HostClass`, `AnalysisTier`, `ThumbHint`, new settings, new reasons, `DriveFileMeta`/`DriveItem` image fields, `FetchedBlob.thumb`, report columns |
| `sources/drive_url.py` | drive-engineer | T9 normalization |
| `http_client.py` | drive-engineer | **`HostController`** (bucket + jitter + AIMD + Retry-After + breaker + wait-on-block probe), **`RetryBudget`**, **`RequestBudget`** |
| **`sources/ledger.py`** | drive-engineer | T10 request ledger (in memory, then SQLite) |
| `sources/drive_client.py` | drive-engineer | per-class controllers and breakers, `fetch_thumbnail`, HTML-block detection on any response, ledger records, OR'ed-parents listing |
| `sources/drive.py` | drive-engineer | new fields mask, `DriveItem` image fields, `list_children_multi` use, thumbnail and spool-backed fetch hooks, spool-first `download_to` |
| **`sources/spool.py`** | pipeline-engineer | T4 download-once spool |
| **`sources/tiers.py`** | pipeline-engineer | pure planning and escalation rules |
| `imageio.py` | vision-engineer | **`decode_thumbnail`** (orientation, original-pixel scale) |
| `pipeline.py` | pipeline-engineer | `_safe_load` uses `decode_thumbnail` when the blob carries a `ThumbHint` (Drive only) |
| `index.py` | pipeline-engineer | revision 2: image metadata columns in `drive_items` |
| `export.py` | pipeline-engineer | Drive report rows: `analysis_tier`, `deferred_reason`, the `deferred` status, and the Drive summary key |
| `cli.py`, `config.py` | pipeline-engineer | orchestration, flags, summary, `drive stats` |

## 3. T1 Listing economy

- `LIST_FIELDS` adds `thumbnailLink,hasThumbnail,imageMediaMetadata(width,height,rotation)`.
  `GET_FIELDS` adds the same (used for file roots, shortcut targets and T8 refreshes).
  `parents` is added only to the OR'ed query (below). Expected saving: none in requests; it
  enables T3. The request count is unchanged: still 1 list call per folder per 1000 entries.
- `pageSize=1000` stays (already the maximum).
- Filtering of non-images, Google-native files, hidden names and duplicates stays metadata-only
  (zero extra requests; unchanged code).
- **OR'ed parents** (`list_children_multi`): up to `list_batch_folders` sibling folders from the
  BFS queue per query, `q = ('A' in parents or 'B' in parents ...) and trashed = false`,
  `fields` adds `files(parents)`. Each file is attributed to every batch folder in its `parents`.
  If any file lacks `parents`, or none of its parents is in the batch, the whole batch is listed
  again one folder at a time (correctness first). Per-folder `incompleteSearch` and page tokens
  work as today. **Default `list_batch_folders = 1` (off)** until Phase 7 verifies that
  `parents` is returned to an API-key caller (ADR-043). Expected saving on a tree of N leaf folders:
  N list calls → ⌈N / batch⌉. The real folder has 1 folder, so the saving there is 0.
- Listing metadata (including width, height, rotation) is persisted in `drive_items`
  (revision 2, additive), so offline `match` can evaluate escalation rules with no network. The
  `thumbnailLink` itself is **never persisted or logged**. It is a short-lived capability URL, and
  it is kept only in memory on the `DriveItem`.
- Measured by: the ledger's `api/list` count; `drive ls` shows thumbnail availability.

## 4. T2 Incremental skip

The cache identity of an analysis is `(abs_path = drive:<id>, fingerprint, version_key variant)`:

| Tier | `version_key` of the cached row |
|---|---|
| full (Tier 2, legacy rows, `--drive-tier full`) | `md5:<md5>` or `size:<n>|modified:<t>` (unchanged) |
| thumbnail (Tier 1) | the full key + `|tier:thumb` |

The planner uses `index.split_fresh` twice: first with full-variant records, then with
thumbnail-variant records for the rest (ADR-040). A new Tier 2 row replaces the Tier 1 row
(`UNIQUE(abs_path, fingerprint)`).

- A fresh full row is final: **0 requests**.
- A fresh thumbnail row is re-evaluated against the current gallery (§5.3). If no rule fires, it is final:
  **0 requests**. If a rule fires (the refs changed, say), it goes to the Tier 2 queue.
- A `match`/`review` result that is not exported yet needs **exactly 1** download. The export
  downloads it (spooled Tier 2 files are reused within the run).
- The thumbnail size is not part of the identity. Changing `--drive-thumb-size` does not re-fetch
  (documented; `cache clear` or `--drive-tier full` recomputes).

Measured by: re-run test with request counts (only listing requests on an unchanged folder).

## 5. T3 Tiered analysis

### 5.1 Planning (`tiers.plan`)

For each todo item (no fresh row of the required tier):

| Condition | Route |
|---|---|
| `--drive-tier full` | Tier 2 |
| no `thumbnailLink`, or `hasThumbnail == false`, or its host is not `*.googleusercontent.com` | Tier 2 (reason `no_thumbnail`) |
| original width/height unknown | Tier 2 (reason `unknown_size`) |
| original long side ≤ `thumb_size` (the thumbnail would not be smaller) | Tier 2 (reason `small_original`) |
| otherwise | Tier 1 |

In `thumbnail-only` mode, items that would go to Tier 2 end as `error` with reason `no_thumbnail`
(or `unknown_size`/`small_original`) and are not downloaded for analysis. The export still
downloads matches.

### 5.2 Tier 1 fetch and decode

- URL: `thumbnailLink` with its trailing size suffix (`=s<N>` or `=w<N>-h<N>...`) replaced by
  `=s<thumb_size>`. If there is no suffix, `=s<thumb_size>` is appended. See API_NOTES §3; the
  behavior is verified in Phase 7.
- Sent by `DriveClient.fetch_thumbnail` through the **THUMB** controller: no API key, no resource
  keys, no cookies, `Accept: image/*`, and `GET` hard-coded through the shared `_send`. The link
  is a `CapabilityUrl` (masked `repr`/`str`, not picklable). It is parsed with `httpx.URL` and
  must pass the same checks as a redirect hop: https, port 443 or none, no userinfo, no fragment,
  and a lower-cased host that fully matches `THUMB_HOST_RE` (`lh<N>.googleusercontent.com` only;
  the rest of `*.googleusercontent.com` is user content and is **not** trusted, ADR-049). The
  size suffix is rewritten only at the end of the path (anchored regex), and the URL is
  validated again after the rewrite and after a T8 refresh. Every hop must pass the same
  THUMB check. A `Location` to a `/sorry/` path or to a non-allowed Google host is a hard block
  (`automated_traffic`); any other refused hop is `bad_thumbnail`. Every httpx exception becomes a
  `DriveError` `from None` (httpx errors carry the URL), and no message ever contains a URL
  (`redact_urls`).
- The body is read through the capped reader (at most `max_thumb_bytes`, 8 MB, with gzip inflation
  capped too). It must be `2xx` with `Content-Type: image/jpeg|png|webp|gif` **and** a matching
  signature (`THUMB_IMAGE_MAGIC`, `RIFF….WEBP`); SVG, TIFF and HEIC are refused. HTML with a
  block marker is a hard block (§8). Other HTML, or a non-image body, gives `bad_thumbnail`
  (item → escalate). `403/404/410` gives `thumbnail_unavailable` (item → T8 refresh or escalate).
  `decode_thumbnail` refuses images above `(2 × thumb_size)²` pixels before `load()`.
- The blob carries `ThumbHint(orig_width, orig_height, rotation, requested_px)`.
  `pipeline._safe_load` then calls `imageio.decode_thumbnail` instead of `decode_bytes`:
  - Orientation (ADR-044): `thumb_orientation = "upright"` (default) trusts that the thumbnail is
    displayed upright. `"metadata"` rotates it by `imageMediaMetadata.rotation × 90°` clockwise
    first. Both paths are tested; Phase 7 picks the default from real files.
  - Scale: `scale = decoded_long / orig_long` (rotation-invariant). `orig_width/height` are
    the original's long and short sides, arranged like the decoded thumbnail's aspect. So `Face`
    boxes, `min_face_px` and report bboxes are in original pixels, the same as for full analysis.
    A thumbnail larger than `max_side` is reduced with `INTER_AREA` to `max_side` (the same
    decode path), so the detector sees the same scale as for full analysis.
  - Quality guard: if the decoded thumbnail's long side is below
    `0.8 × min(requested_px, orig_long)`, Google served a smaller image than asked for. The row is
    still cached, but the image escalates (`thumb_too_small`).

### 5.3 Escalation rules (`tiers.escalations`, pure)

Inputs: the Tier 1 rows as a `FaceMatrix`, the gallery, item metadata, and the thresholds.
Tier 1 runs with a **shadow detector** (`shadow_det_thresh`, default 0.3). Faces with a
detector score below `det_thresh` (0.5) are cached **only for these rules**. The decision matrix
drops them (`tiers.decision_matrix`), so a Tier 1 decision and its report row are exactly
what the normal detector would give (quality review finding 1). Here `px` is a face's min side
at thumbnail scale, `band(px) = escalate_band` for `px ≥ 112` and widens linearly to
`escalate_band_tiny` as `px → 0`. The window is `W(px) = [review − band(px), threshold +
band(px)]`. Scores are the 4-decimal rounded values, and the edges are inclusive (as
`assign_status`). The first rule that fires wins, and its reason is recorded:

| # | Rule | Reason | Priority |
|---|---|---|---|
| 1 | decision `match` | `match` | 0 (first) |
| 2 | any eligible decision face with score ≥ `review − band(px)` (the band, per face) | `band` | 1 |
| 3 | any shadow face with score ≥ `review − band(px)` | `shadow_face` | 1 |
| 4 | any face with original size within `±escalate_near_min_face` of `min_face_px` and unmasked score ≥ `review − band(px)` | `near_min_face` | 1 |
| 5 | Tier 1 `error` (thumbnail decode failed) or thumbnail too small (§5.2) | `thumb_error` / `thumb_too_small` | 2 |
| 6 | thumbnail aspect disagrees with the metadata width/height after `rotation` (non-square only) | `orientation_mismatch` | 2 |
| 6b | a decision face's up-vector (eyes → mouth) more than `escalate_face_roll_deg` (45°) off vertical: the thumbnail is probably not upright | `rotated_face` | 1 |
| 7 | modified within `recent_modified_s` (the thumbnail may be stale) | `recently_modified` | 2 |
| 8 | `no_face` (decision faces), `escalate_no_face` on, and no shadow face | `no_face` | 2 |
| 9 | some face with `px < escalate_small_face_px` and own score ≥ `small_face_score_floor`, and no decision face ≥ `threshold + band` | `small_face` | 2 |

Rule 1 means a Tier 1 `match` is always confirmed from the original. That download is needed for
the export anyway, and the final status then comes from full resolution. Rules 2–4 are the
"could hide a match" rules. Rules 5–9 are fallbacks.

Every default of rules 2–9 comes from the Phase 5/6 parity sweeps (ADR-047; results in `docs/tiered/PARITY.md`: 1200 px, shadow 0.4, band 0.06/0.10, small face 48 px/0.15, no-face off). The zero
lost-match target comes first, then the lowest **excess escalation** (escalated images that full
resolution calls `no_match`/`no_face`). The `alt=media` share is also reported, but its floor is
the owner's share of the folder. Observation 1 predicts that rule 8 almost never changes a
decision; it is turned off only with parity evidence **and** the shadow detector on.

### 5.4 Tier 2 queue and final status

- Order: priority, then "deferred last run" first, then listing order (ADR-046).
- Tier 2 runs through the existing `index_records` with a spool-backed fetch hook, **in chunks**
  whose expected bytes fit the spool budget (§6). After each chunk, the chunk is matched. Spool
  files of results other than `match`/`review` are deleted immediately.
- The final status comes from the highest tier reached. `analysis_tier` is `full` or `thumbnail`.
  A Tier 1 row whose required escalation could not run (a breaker, the budget, cancel) is
  reported as `deferred` with a reason, **never with its Tier 1 decision** (a Tier 1 `match`
  cannot be exported, and a Tier 1 `no_match` in the band might hide a match).
- `scan --drive` has no gallery. It runs Tier 1 and the gallery-free routes (§5.1, and rules 3–5).
  Score-based rules run at the next `run`. Offline `match --drive` evaluates the rules too. Rows
  that would need escalation are reported `deferred` (`needs_full_check`), with a hint to run
  `run --drive`.

Measured by: the parity harness (Phase 5): agreement matrix, lost matches, escalation rate
per rule.

## 6. T4 Download once (spool)

- `Spool(cache_dir/spool/<run_id>/)`: the directory is created `0700` (never following symlinks,
  and refused if it exists). It holds a `.lock` held with `flock` for the whole run.
- Tier 2 fetch: `client.download_to(file_id, <spool>/<fileId>.part)` (streamed, size and md5
  verified, fsync, `O_EXCL|O_NOFOLLOW`), then `os.replace` to `<fileId>`. Then the bytes are read
  into memory under the byte budget and returned as a `FetchedBlob`.
- Keep/discard: after each chunk, `match`/`review` files stay (they are "kept"); the rest are
  unlinked.
- Export: `DriveSource.download_to(item, dest)` first looks in the spool (same file id **and**
  version key). It **copies** the spooled file into `dest` (streamed, `O_EXCL|O_NOFOLLOW`, mode
  0o644 as today, fsync). It never hardlinks, so the export does not share the spool inode or
  mode. It re-checks the spool file's `fstat` (size, mtime) against the values recorded at
  verification, and returns the size. `export_drive` still checks size and md5 (unchanged). With
  no spool hit it downloads, as today.
- Paths: `is_valid_drive_id` is checked before any spool path is built. The run dir is opened
  once (`O_DIRECTORY|O_NOFOLLOW`), and every create, replace and unlink uses `dir_fd`. The
  parent `cache/spool` must be a real directory owned by our uid (mode 0700). Stale run dir names
  must match the run-id pattern, and their `flock` is held while they are deleted.
  `shutil.disk_usage` is checked before each chunk (a chunk that does not fit is deferred as
  `disk_full`).
- Budget: `spool_mb` (default 2048). Tier 2 chunks are sized so that `kept + chunk ≤ budget`
  (a single file larger than the budget is its own chunk). If kept files alone reach the budget,
  later match/review files are not kept (logged; they are downloaded again for export and
  counted in the ledger as `media/export`). Backpressure is the chunking, so the pipeline never
  blocks on the spool.
- Cleanup: `finally` in the Drive command (including Ctrl+C) removes the run directory. At start,
  sibling run directories whose `.lock` can be taken are stale and are removed. Deletes only
  `lstat`-regular files whose names match `^[A-Za-z0-9_-]{10,128}(\.part)?$` or `.lock`, directly
  in a run directory, then `rmdir`. Never recursive, never following symlinks.
- With `--drive-tier full`, this alone removes the double download (Phase 3 step 1 proof).

Measured by: ledger `media/export` count = 0 for spooled files; a byte-identical export
compared with the previous behavior.

## 7. T5 Pacing and adaptive concurrency

One `HostController` per `HostClass`: `API` (`www.googleapis.com` metadata and listing),
`MEDIA` (`alt=media` and its `googleusercontent` hops), and `THUMB` (thumbnail fetches).

- **Token bucket** with `rate`, `burst`, and **jitter**. When a request has to wait for a token, it
  waits an extra `U(0, jitter × 1/rate)`. A request that finds a token does not wait.
- **AIMD concurrency**: the limit starts at `start` and is capped by `max`. After `increase_after`
  consecutive healthy responses (2xx and hops), the limit goes up by 1. On `429` or a
  rate-limit reason, `limit = max(1, limit // 2)` and the counter resets.
- **Retry-After** (or the backoff delay) pauses the **whole class** until then, not just the
  one request.
- Defaults (deliberately conservative; tuned in Phase 6, ADR-045):

  | class | rate/s | burst | start | max | jitter |
  |---|---|---|---|---|---|
  | API | 5 | 5 | 2 | 4 | 0.2 |
  | THUMB | 8 | 4 | 4 | 8 | 0.2 |
  | MEDIA | 1 | 2 | 2 | 3 | 0.3 |

  A MEDIA **byte-rate cap** (`media_mbps`, default 0 = off) is available for slow or sensitive
  networks.
- The pipeline's pool threads (`DriveSettings.concurrency`) stay as they are. The controllers
  bound the HTTP concurrency per class, and pool threads wait on them (polling the cancel event).
- `--drive-max-requests N`: a hard `RequestBudget` over every HTTP request (all classes, hops
  included). When it is exhausted: `request_budget` (RUN scope). Queued work becomes `deferred`, and
  an unfinished listing is incomplete (so no cleanup).
- **Global retry budget** `retry_budget` (default 50 retries per command). Once it is spent, a
  retryable failure is raised at once, so retries cannot amplify load.

Measured by: the simulated-Google benchmark (Phase 6): alt=media count, 429 count, block
events, wall time.

## 8. T6 Circuit breakers per host class

- Hard blocks open the breaker **of that class** immediately (no retry):
  - `automated_traffic`: any response whose content type is HTML and whose capped body contains a
    block marker (`automated queries`, `unusual traffic`, `/sorry/`, `captcha`). This covers a
    403 (as today) and also a **200** where JSON or image bytes were expected. Today a 200 HTML body
    on `alt=media` fails md5 and is retried 4 times; after this change it is never retried.
  - `download_quota_exceeded`: becomes RUN scope for MEDIA (ADR-042).
  - `rate_limited` after retries: its class.
- Key, project and daily-limit errors (`invalid_key`, `api_not_enabled`, `key_restricted`,
  `daily_limit`) and `network` open the **global** breaker, which blocks every class. This is the
  same as today's `CircuitBreaker`, which stays the global one (`client.breaker`).
- An open class breaker: no new requests; in-flight requests finish; queued work fails fast
  (`DriveCircuitOpen`, no network) and becomes `deferred` with the reason.
- **A THUMB block never moves load onto MEDIA.** Tier 1 items whose thumbnail fetch failed because
  of an open THUMB breaker are `deferred`, not escalated.
- `--drive-wait-on-block MINUTES` (default 0 = off): when a class breaker opens, callers of that
  class wait (cancellable) until `opened_at + MINUTES`. Then exactly one caller sends a **probe**
  (the next queued request). If it succeeds, the class closes with `limit = 1` and half the rate. If
  it fails, the class stays open for the rest of the command (stop cleanly). One wait per class per
  command, at most 180 minutes. "Exactly one probe" is a lock-guarded compare-and-set. The probe
  counts against the request budget and the ledger (`purpose=probe`), and a THUMB probe never
  sends a MEDIA request.

Measured by: `respx` tests with exact request counts (zero requests to a class after its first
hard block; zero MEDIA requests after a THUMB block).

## 9. T7 Resume and completeness; T8 link expiry; T9 URLs; T10 ledger

**T7.** `deferred` covers files not attempted, or whose required tier was not completed,
because of: an open breaker (`<reason>`), the request budget (`request_budget`), cancel
(`cancelled`), a retryable error after retries (`rate_limited`, `timeout`, `server_error`,
`network`, `truncated`, `md5_mismatch`), or `needs_full_check`. Deferred files are never cached as
final and never make an export disappear: the export cleanup carries them over like `not
indexed` (existing rule 4). The next run takes them first (ADR-046; the ledger stores the
deferred set). The summary always prints:

```
Drive "<root>": complete: 689/689 analysed (641 thumbnail, 48 full), 0 deferred
  match 41 · review 3 · no_match 560 · no_face 85 · error 0 · deferred 0
  requests: api 2 (list 1, get 1) · thumbnail 689 · media 48 (analysis 48, export 0) · hops 0
  retries 0 · 429s 0 · breaker events 0 · escalation 7.0% · bytes 312 MB · 318 s · 2.17 img/s
```

`complete: X/Y analysed` counts images with a final status (anything except `deferred`) out of
the listed images. When the listing itself is incomplete, the line says so.

**T8.** Thumbnails are fetched right after the listing (the listing of the real folder takes
about 2 s; the links last hours). If a thumbnail answers `403/404/410` and the listing is older than
`thumb_refresh_after_s` (default 1800 s), one `files.get` refreshes that file's `thumbnailLink`
(API class, counted as `api/refresh`) and the fetch is retried once. Otherwise it escalates as
`thumbnail_unavailable` (priority 2). Pipelining the listing with fetching is a Phase 6
experiment, not the default.

**T9.** `parse_drive_url` first normalizes the input: it trims whitespace; strips matching
surrounding quotes (`"`, `'`, `` ` ``), smart quotes and angle brackets `<...>`; removes every
backslash (shell escapes such as `\?`, `\=`, `\&`; a backslash never appears in a Drive URL); and
trims again. Missing scheme and `http://` are already accepted. The exact failing input from the
spec (`https://drive.google.com/drive/folders/<id>\?usp\=sharing`) is a test.

**T10.** `RequestLedger`: every HTTP request (each redirect hop too) appends one record:
`(t, host_class, purpose, status, bytes, latency_ms, retry, outcome)`. `purpose` is one of `list`,
`get`, `refresh`, `probe`, `thumbnail`, `media_analysis`, `media_export`, `hop`, `doctor`.
**Never** a URL, query, header, file id or name. `outcome` is an enum value (a reason code),
never free text. The one exception is the `deferred` table, which stores `drive:<fileId>` plus
the reason code so the next run can resume those files first. The ledger file is created 0600. Records live in memory (thread-safe) and are
written once at the end of the command (also on Ctrl+C and errors) to
`<cache_dir>/drive_ledger.sqlite3` (tables `runs`, `requests`, `deferred`). It powers the summary,
`photos-search drive stats [--runs N]`, and the Phase 6 metrics.

## 10. Frozen interface additions (`sources/base.py`, ADR-039)

```python
class HostClass(StrEnum): API = "api"; MEDIA = "media"; THUMB = "thumb"
class AnalysisTier(StrEnum): FULL = "full"; THUMBNAIL = "thumbnail"
class DriveTier(StrEnum): AUTO = "auto"; THUMBNAIL_ONLY = "thumbnail-only"; FULL = "full"

THUMB_VERSION_SUFFIX = "|tier:thumb"
def thumb_version_key(version_key: str) -> str: ...
TIER_REPORT_COLUMNS = ("analysis_tier", "deferred_reason")  # appended after SOURCE_REPORT_COLUMNS
DEFERRED_STATUS = "deferred"                                  # Drive report rows only

DriveErrorReason += THUMBNAIL_UNAVAILABLE, BAD_THUMBNAIL, REQUEST_BUDGET
DEFAULT_SCOPES += REQUEST_BUDGET: RUN ; DOWNLOAD_QUOTA_EXCEEDED: RUN (MEDIA class breaker)

@dataclass(frozen=True, slots=True)
class ThumbHint:
    orig_width: int; orig_height: int; rotation: int = 0; requested_px: int = 0

FetchedBlob(data, release=None, *, thumb: ThumbHint | None = None)   # .thumb property

DriveFileMeta += thumbnail_link: str | None, has_thumbnail: bool | None,
                 width: int | None, height: int | None, rotation: int | None,
                 parents: tuple[str, ...] = ()
DriveItem     += width: int | None = None, height: int | None = None, rotation: int | None = None,
                 thumbnail_link: str | None = None   # memory only, never persisted, repr hides it
                 (+ properties orig_long, thumb_record())

DriveSettings += tier="auto", thumb_size=1600, escalate_band=0.05, escalate_no_face=True,
                 escalate_small_face_px=0, thumb_orientation="upright", max_thumb_mb=8,
                 thumb_refresh_after_s=1800, list_batch_folders=1,
                 api_rate/_burst/_start/_max, thumb_rate/_burst/_start/_max,
                 media_rate/_burst/_start/_max, jitter, aimd_increase_after=20, media_mbps=0,
                 retry_budget=50, max_requests=0, wait_on_block_min=0, spool_mb=2048

SourceRowInfo += analysis_tier: str = "", deferred_reason: str = "", status: str | None = None
DriveClientProtocol += fetch_thumbnail(url, *, hint) -> FetchedBlob ; breakers ; ledger
```

`rate_per_s`/`burst` (existing) stay as the legacy knobs. When set in the toml they override
`api_rate`/`api_burst`, and they no longer throttle media or thumbnails. `concurrency` stays the pool
size and the upper bound for every class `max`.

## 11. Reports (ADR-041)

- Local-only reports: unchanged bytes (no new columns, no new summary key, `MatchStatus` unchanged).
- Reports of a run with a Drive source: CSV header `REPORT_COLUMNS + SOURCE_REPORT_COLUMNS +
  TIER_REPORT_COLUMNS`. Drive rows get `analysis_tier` (`full`/`thumbnail`/`""`) and
  `deferred_reason`. A deferred row has `status = "deferred"`, `best_score = ""`, and
  `error_reason = deferred_reason`. Local rows get `""` for both new columns. The report.json
  `summary` of such a run gets a `"deferred"` count (after `"error"`). Its `sources[]` entries get
  `tiers` counts and `complete_analysis` (`{"analysed": X, "listed": Y}`).

## 12. Safety (unchanged rules plus)

- The API key is read only in `_api_get` for `https://www.googleapis.com`. `fetch_thumbnail`
  builds requests without it, validates the host before sending, and follows hops without it.
  Leak tests cover thumbnails and their redirects.
- `thumbnailLink` values are never logged, cached, reported or put into exceptions
  (`DriveItem.__repr__` hides them; error messages never include URLs).
- The spool deletes only its own files (§6). Export cleanup rules are unchanged, and deferred files
  are carried over.
- GET only, everywhere.

## 13. Test plan hooks (Phase 4)

`FakeDrive` gains `thumbnails` (per-node thumbnail bytes and behavior: pre-rotated or raw, missing,
expired 403, HTML block, 200 HTML, slow), `parents` in OR'ed queries, and per-host request counters.
Every rule and every breaker edge in §§5–8 gets an exact-count test.

## 14. Review resolutions (Phase 2b)

Reviews by code-reviewer, security-reviewer and quality-evaluator: all **APPROVE WITH
CHANGES**. Every finding is accepted unless noted.

| Finding | Resolution |
|---|---|
| CR-1 (blocker) deferred rows reach export as real statuses | Before reports **and** export, the CLI rewrites every deferred Drive row to `ImageResult(ERROR, None, 0, None, NOT_INDEXED_ERROR)`. Export then skips it (not match/review) and cleanup rule 4 carries its old export over. The report's `SourceRowInfo.status = "deferred"` sets the visible status, and the Drive summary moves the count from `error` to `deferred`. |
| CR-2 mass thumbnail failure escalates everything | THUMB **failure breaker**: ≥ 5 failures in a row, or > 20% of at least 20 attempts, returning `thumbnail_unavailable`/`bad_thumbnail` opens the THUMB breaker (reason `thumbnail_unavailable`). Escalation is decided after the whole Tier 1 pass. With the THUMB breaker open, every thumbnail failure is `deferred` rather than escalated, so no load moves to MEDIA. |
| CR-3 / SR-2 `/sorry/` redirect | Any `Location` whose path starts with `/sorry/` (any host), or that points to a Google host outside the allow-list of that class, is `automated_traffic` for the request's class. It is checked before hop validation, on every hop, for every class. |
| CR-4 / QE-4 masked faces near `min_face_px` | The rules use **unmasked** face scores (`matcher.face_scores`); rule 4 (`near_min_face`) is on by default (±20%). |
| CR-5 too-small thumbnail cached as final | Checked **before** caching. `fetch_thumbnail` probes the image header (`imageio.probe_image_size`, no pixel decode). A long side below `0.8 × min(requested, orig_long)` raises `bad_thumbnail` (detail `thumb_too_small`), so it is never cached and it escalates (priority 2). |
| CR-6 / QE-10 `escalate_no_face` cost | The default is decided by the Phase 5 parity sweep **with** the shadow detector on (ADR-047). It starts `true` in code until then. |
| CR-7 shared semaphore deadlock | The shared `BoundedSemaphore` is removed. Each `HostController` has its own AIMD limit, and a T8 refresh runs outside any THUMB slot. |
| CR-8 export report-only while spooled files exist | `DriveDownloader` gains an optional `has_local(item) -> bool`. The CLI passes the source as downloader whenever the spool is non-empty, or when MEDIA is closed. `export_drive` tries `download_to` for items with `has_local` even after `circuit_open`, and `DriveSource.download_to` serves the spool before any breaker check. |
| CR-9 existing tests | Planned test changes are listed in ADR-050: header asserts gain `TIER_REPORT_COLUMNS`, `download_quota_exceeded` becomes a MEDIA block (deferred), timeouts after retries are `deferred`, and exact sleep lists allow class pauses. The test helpers set fast per-class rates. Jitter waits go through the injectable `sleep`. |
| CR-10 waits vs the 30 s join deadline | Every class pause, `Retry-After` wait and wait-on-block is capped (`max_backoff_s`; wait-on-block ≤ 180 min) and waits in `POLL_S` slices on the cancel event. |
| CR-11 / SR-7 `deferred` table holds file ids | Kept, because the spec requires deferred files to be picked up first and a new file cannot be told apart from a deferred one otherwise. It is an explicit, documented exception in ADR-048; the ledger file is 0600 and `outcome` is an enum. |
| CR-12 variant-blind cached paths | One helper `resolve_drive_variants(index, items)` returns, per item, the fresh record variant (full, else thumbnail, else the full record as todo). It is used by `_fully_cached_index`, `fresh_ids`, `_RootView.records()`, the report/export records and offline `match`. |
| CR-13 spool race and sharing | The run dir is created as `.<run>.tmp`, locked, then renamed to `<run>`. One spool per command, shared by all roots (the fetch owner writes it, any root's export reads it). Copy, never hardlink (SR-6). |
| SR-1/2/3/4/5/8/9/10 | §5.2, §6, §8 and §9 text above, plus ADR-049. |
| QE-1 face missed only in the thumbnail | Shadow detector (rule 3), shadow faces never decide (§5.3). |
| QE-2 band by face size | `band(px)` from `escalate_band` (≥ 112 px) to `escalate_band_tiny` (→ 0 px), per face; calibrated in Phase 5 from the Δ-score distribution by size bucket. |
| QE-3 small-face rule too broad | Per-face score floor `small_face_score_floor`. |
| QE-5 orientation | Rule 6 `orientation_mismatch` (non-square only). If Phase 7 shows that metadata width/height are pre-rotation, the rule compares after applying `rotation`. |
| QE-6 thumbnails above `max_side` | Reduced with `INTER_AREA` to `max_side` by the shared decode path; 1920 is added to the sweep. |
| QE-7 rounding | The rules use 4-decimal rounded scores with inclusive edges. |
| QE-8 stale thumbnail | Rule 7 `recently_modified` (600 s). |
| QE-9 metrics | The parity report adds excess escalation, per-rule "fired / fired alone / saved", Δ-score by size bucket, and eligibility flips. The target is at least 300 match/review images across the synthetic sets. |
