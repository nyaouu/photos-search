# Recon: the Drive source today and where tiers, pacing and breakers plug in

Code at `6836c34` (`feat/drive-source`). All references are `file:line` in `src/photos_search/`.
Read-only; this document changes nothing.

## 1. End-to-end flow of `run --drive <url>`

| Step | Where | What happens |
|---|---|---|
| Parse the link | `cli.py:759` `_parse_links` → `sources/drive_url.py:127` `parse_drive_url` | `value.strip()`, then scheme detection, `urlsplit`, host check, path table (§8 of `docs/drive/DESIGN.md`). No backslash, quote or angle-bracket handling. |
| Key + client | `cli.py:1332-1338` | `load_api_key` (env, then `.env`), `DriveClient` (one per command), one `stop` Event shared by the client (cancel) and the pipeline. |
| Resolve roots | `cli.py:891` `_resolve_sources` → `sources/drive.py:74` `resolve_link` | 1 `files.get` per root (+1 if the root is a shortcut). |
| List | `cli.py:941` `_discover_all` → `sources/drive.py:351` `_discover_folders` → `drive.py:377` `_list_folder` → `sources/drive_client.py:509` `list_children` | Breadth-first, one folder at a time, every page of every folder. `q = '<id>' in parents and trashed = false`, `pageSize=1000` (`sources/base.py:107`), `fields = LIST_FIELDS` (`base.py:110-113`: id, name, mimeType, size, md5Checksum, modifiedTime, resourceKey, webViewLink, shortcutDetails, capabilities/canDownload). **No thumbnail or image metadata fields** (removed on purpose, ADR-034). Filtering of non-images, Google-native files, hidden names and duplicates is done from metadata with no extra request (`drive.py:426-560`); only file shortcuts cost one `files.get` each (`drive.py:511`). |
| Persist listing | `cli.py:974` `_persist_listings` → `index.py:621` `put_drive_items` | Items and the root row are cached; prune only after a complete listing (`cli.py:981`). |
| Freshness | `cli.py:1416` → `index.py:344` `split_fresh`, join at `index.py:152-156` | Fresh = same `(abs_path="drive:<id>", fingerprint, size, mtime_ns=0, version_key)`. `version_key = md5:<md5>` or `size:<n>|modified:<t>` (`base.py:617`). **No notion of analysis tier.** |
| Download for analysis | `cli.py:1050` `_index_drive` → `pipeline.py:287` `index_records(fetch=...)` → `drive.py:641` `DriveSource._fetch` → `drive_client.py:543` `download_bytes` | Every todo file is downloaded **in full** with `alt=media` into memory (`drive_client.py:563-565`, params at `drive_client.py:674`), md5 verified, then decoded by `imageio.decode_bytes` (`pipeline.py:274`). Pool threads = `DriveSettings.concurrency` = 8 (`cli.py:1059`, `base.py:702`). |
| Match, reports | `cli.py:1180` `_drive_match_report_export` | One gallery over local + Drive; `write_reports(..., sources=...)` (`export.py:634`). |
| Export | `export_drive.py:561` `export_drive_results` → `export_drive.py:483` `_RootExporter.download` → `drive.py:680` `DriveSource.download_to` → `drive_client.py:574` `download_to` | **Every matched/review file is downloaded again** (`export_drive.py:509`), one at a time, into `.<name>.tmp-<pid>` beside the dest, then size+md5 checked and renamed. |

### HTTP machinery (all in `sources/drive_client.py` and `http_client.py`)

- The only request senders: `_api_get` (`drive_client.py:811`, the only reader of the key, host
  checked to be `www.googleapis.com`) and `_redirect_get` (`drive_client.py:839`, never the key).
  Both go through `_send` (`drive_client.py:851`): **one token bucket** (`http_client.py:68`,
  default 10 req/s, burst 10, `base.py:715-717`) and then `httpx.Client.send`.
- Concurrency: **one `BoundedSemaphore(concurrency=8)`** for every request type
  (`drive_client.py:474`, `_slot` at `drive_client.py:689-697`). No adaptive behaviour.
- Redirects: followed manually, at most 5 hops, only to `*.googleusercontent.com`, https, default
  port, no userinfo (`http_client.py:276-296`, `drive_client.py:782-809`).
- Retry: `_call` (`drive_client.py:704-741`) retries `rate_limited`, `network`, `timeout`,
  `truncated`, `md5_mismatch` and 500/502/503/504 (`drive_client.py:120-122`, `291-295`) with
  `min(2**n + U(0,1), 32 s)` or `Retry-After` (`http_client.py:238-259`), 5 attempts. **No
  global retry budget.**
- Block detection: a 403 whose capped body contains `automated queries` →
  `AUTOMATED_TRAFFIC` (`drive_client.py:276-288`, ADR-038), not retried, RUN scope.
  `downloadQuotaExceeded` → `DOWNLOAD_QUOTA_EXCEEDED`, **ITEM scope** (`drive_client.py:261`,
  `base.py:260-269`): every file keeps trying. A **200** response with an HTML body where image
  bytes were expected is not recognized: it fails the md5 check and is **retried 4 more times**
  (`drive_client.py:963-964` raises `_Retry(MD5_MISMATCH)`).
- Breaker: **one** `CircuitBreaker` per client (`base.py:516-556`, `drive_client.py:477`),
  tripped by the first RUN-scope error after retries (`drive_client.py:699-702`), checked before
  every attempt and every hop (`drive_client.py:719`, `806`). It never closes and it does not
  distinguish the listing API from media downloads.

### Statuses and reports

- `MatchStatus` = match, review, no_match, no_face, error (`types.py:39-46`). A fetch failure is
  never cached (`pipeline.py:282-285`, `379-386`), so the file is reported as `error` with
  `error_reason = <drive reason>` (`cli.py:1129-1137`, `export.py:607-626`). **There is no
  `deferred` state**: a file that was never tried because the breaker was open looks the same as
  a failed one, except for its reason.
- Local-only reports use `export._summary`, which iterates `MatchStatus` (`export.py:576-581`).
  Adding a member to `MatchStatus` would add a key to every local `report.json` and break local
  byte-identity. Drive-only statuses must therefore live in the Drive report path.

### Cache keys and manifests

- `images` rows: `UNIQUE(abs_path, fingerprint)`; a new `put_many` for a path replaces the old
  row (`index.py:369-371`). Freshness includes `version_key` (`index.py:155`).
- `drive_items`/`drive_roots` (`index.py:104-142`): listing bookkeeping for offline `match`.
- Export manifests: `outputs/.drive/<rootId>.json`, identity `(size, mtime_ns, ino)`
  (`export_drive.py:295-302`). Cleanup only after a complete listing in this run, and entries
  whose result is unknown this run (not indexed) are carried over (`export_drive.py:940-947`).

## 2. Root cause of each item in TIERED_PROMPT §1

| # | Symptom | Root cause |
|---|---|---|
| 1 | Every image is downloaded in full via `alt=media`, the endpoint that gets blocked. | `DriveSource._fetch` always calls `download_bytes` (`drive.py:654-659`), which sends `alt=media` (`drive_client.py:563-565`, `674-675`). There is no cheaper tier: `LIST_FIELDS` has no `thumbnailLink` (`base.py:110-115`) and `decode_bytes` has no way to map faces found in a smaller image back to original pixels (ADR-034). |
| 2 | Matched files are downloaded twice (≈24% of run time). | Analysis bytes live only in memory and are dropped after decode (`pipeline.py:268-279`, `FetchedBlob.close`). Export then downloads the original again (`export_drive.py:509` → `drive.py:685` → `drive_client.py:574`). |
| 3 | After the first block the run kept going for hundreds of files. | The breaker **did** stop network traffic: `AUTOMATED_TRAFFIC` is RUN scope, so the breaker opened and every later `download_bytes` failed at `breaker.check()` (`drive_client.py:554`) before any request. But the pipeline still fed all 603 remaining records (`pipeline.py:565-584`); each came back as a fetch failure and was reported as `error`, and up to 7 requests already in flight (semaphore of 8) could still reach Google. So "kept going" means **603 records were marked failed instead of deferred**, plus a bounded number of blocked in-flight requests. There is no way to stop feeding, and no per-host distinction: a media block also closes listing and metadata, which were still working (ADR-038). |
| 4 | Fixed concurrency 8, no adaptive slowdown. | `BoundedSemaphore(settings.concurrency)` and a fixed 10 req/s bucket (`drive_client.py:473-474`); pool threads = concurrency (`cli.py:1059`). 429s are retried with backoff (`drive_client.py:723-737`), but neither the rate nor the concurrency changes afterwards. |
| 5 | A pasted URL with shell escapes (`...\?usp\=sharing`) was rejected. | `parse_drive_url` only strips whitespace (`drive_url.py:129`). With `\?`, `urlsplit` puts the `\` into the last path segment, so the id fails `is_valid_drive_id` ("not a valid Google Drive id", `drive_url.py:78-79`). Surrounding quotes and `<...>` also fail ("not a Google Drive link", `drive_url.py:151-163`). Reproduced in this session with a fake id. |
| 6 | Thumbnails gave identical decisions on 300 synthetic images with 18.7× fewer bytes, never validated on real photos. | ADR-034 kept the feature off: no eval-set comparison, and the fixed 10 req/s bucket hid the time gain. Bytes, not request rate, turned out to be what matters on the real network (see §3). |

## 3. Request ledger of the real 689-image run (estimated from logs; counts only)

Sources: `.cache/logs/run-20260926-145214-47601.log` (INFO level), the real cache (read-only
aggregate query), and `docs/drive/PROGRESS.md` Phase 7. Debug-level lines (retries, suppressed
failures) are not in the file log, so some counts are bounds.

Folder: 1 folder, 689 entries, **689 JPEGs, 10.99 GB** (6.4–29.2 MB each, mean 16.0 MB), all
with `md5Checksum`, listing complete.

| Request type | Count | Evidence |
|---|---|---|
| `files.get` (resolve root) | 1 | `resolve_link`; the root is a folder, not a shortcut |
| `files.list` | 1 | 689 entries < `pageSize` 1000, one folder |
| `alt=media` for analysis, successful | 86 (836 MB) | 86 images indexed (summary `n_processed = 86`; cache: 86 rows, 836,071,197 bytes) |
| `alt=media` for analysis, blocked (HTTP 403 HTML) | ≥ 1, ≤ 8 | one WARNING at 14:53:31; up to 7 more in flight (semaphore 8) are logged at DEBUG only |
| `alt=media` for analysis after the breaker opened | 0 requests, 603 − (blocked in-flight) records | fast-failed at `breaker.check()`; summary `error = 603` |
| `alt=media` for export | 0 (5 wanted) | breaker open → report-only (`report_only=5`) |
| Retries | unknown (DEBUG); 0 for the blocked responses | `AUTOMATED_TRAFFIC` is not retried |
| Redirect hops | unknown | not logged |

Timeline: engine ready 14:52:22, block at 14:53:31: **86 files / 836 MB in about 69 s**
(≈ 12 MB/s, 1.25 files/s) before Google blocked `alt=media` for the network. The same network
had downloaded 401 files / 713 MB about 14.5 hours earlier, and had been blocked 30 minutes after
that run (ADR-038). The run's fetch stage summed 595 busy-seconds over 8 threads.

Implication: the trigger correlates with **media volume** (bytes and file count in a short
window), not with request count against the API. A tier that avoids `alt=media` for most files
removes most of that volume: a 1600 px JPEG thumbnail of a 16 MB original is roughly 0.3–0.5 MB
(about 30–50× fewer bytes; to be measured).

## 4. Seams

| Plug-in | Seam | Notes |
|---|---|---|
| Tier decision and orchestration | `cli.py:1413-1431` in `_drive_run_body`, between `_persist_listings` and the match/report/export phase | Replace the single `_index_drive` call with: Tier 1 pass, escalation decision (needs the gallery and `match_images`), prioritized Tier 2 pass, then the existing match/report/export. The gallery is already built before indexing (`cli.py:1405-1410`). |
| Mapping thumbnail faces to original pixels | `pipeline.py:249-279` `_safe_load`, right after `decode_bytes` | The fetch hook can attach the original size to the blob; `_safe_load` rescales `DecodedImage.scale`/`orig_*` so `Face` boxes and `min_face_px` stay in original pixels. Local runs never pass a fetch hook, so their path is unchanged. |
| Tier identity in the cache | `ImageRecord.version_key` (`types.py:74-76`) and the freshness join (`index.py:152-156`) | A Tier 1 record can carry a variant of the version key, so no schema change or `IndexProtocol` change is needed; a later full-resolution row replaces it (same `abs_path`). |
| Pacing controller per host class | `DriveClient._slot` / `_send` (`drive_client.py:689-697`, `851-853`) | Every request and every redirect hop passes through `_send`; `_attempt` knows the response status and `Retry-After`. |
| Per-host breaker | `DriveClient._call` (`drive_client.py:719`), `_open` (`806`), `_finish` (`699-702`) | Today one breaker; the host class is known at each call site (`media=True` or the thumbnail fetch). |
| Download once | `DriveSource._fetch` (`drive.py:641-678`) and `DriveSource.download_to` (`drive.py:680-691`) | Both live on the same object: a spool shared by the two lets export reuse the analysis download. `export_drive` needs no change: it still calls `download_to(item, tmp)` and still verifies size and md5. |
| Request ledger | `DriveClient._send` (`drive_client.py:851`) plus the thumbnail fetcher | One choke point for every HTTP request. |
| Deferred status | `cli.py:1099-1150` `_report_sources`, `export.py:607-626` `_source_row` | Drive rows already carry `error_reason`; a Drive-only status override and summary keep local reports byte-identical. |
