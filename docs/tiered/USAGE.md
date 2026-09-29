# Google Drive: tiered analysis, pacing and resuming

This page covers how `photos-search run --drive <link>` keeps Google requests low. For setup
(the API key, `.env`, sharing), see the Google Drive section of [../USAGE.md](../USAGE.md).

## How it works

1. **Listing.** One `files.list` request per folder per 1000 files. The listing also returns
   each image's thumbnail link and size, so no extra request is needed for them.
2. **Tier 1 (thumbnail).** Every image is analysed from its Drive thumbnail at
   `--drive-thumb-size` (default 1200 px). No API key is sent (the thumbnail host is
   `lh<N>.googleusercontent.com`). Faces are mapped back to original pixels, so reports and
   `min_face_px` work as before.
3. **Escalation.** The original is downloaded (`alt=media`) only when:
   - the thumbnail says **match** (the original is needed for the export anyway), or
   - a face scores near the thresholds (the band, wider for small faces), or
   - a faint face (detector score 0.4–0.5) or a face near `min_face_px` could be you, or
   - a face looks sideways or upside down, or the thumbnail disagrees with the image's
     orientation, or
   - a small face (under 48 px on the thumbnail) scores 0.15 or more without a clear match, or
   - the thumbnail is missing, expired, too small, not an image, or the file changed in the last
     10 minutes.

   Photos with no thumbnail, or an original no larger than the thumbnail, go straight to
   step 4.
4. **Tier 2 (original).** Matches are downloaded first, then the uncertain photos, then the
   fallbacks. Each original is downloaded **once**, into a private spool (`.cache/spool/`), and
   the export copies it from there. The spool is removed at the end of the run, including after
   Ctrl+C.

In the parity tests this gave the same decision as full-resolution analysis for every match and
review ([PARITY.md](PARITY.md)). On the synthetic set, it downloaded 13× fewer bytes and
sent 11% of the photos to `alt=media`.

## Reading the summary

An example (made-up numbers):

```
Drive "Trip": 689 images (0 cached, 689 analysed, 0 failed, 0 deferred), 0 skipped, listing complete
  complete: 689/689 analysed (640 thumbnail, 49 full), 0 deferred
  match 41 · review 3 · no_match 560 · no_face 85 · error 0 · deferred 0
  requests: api 2 (list 1, get 1, refresh 0) · thumbnail 689 · media 49 (analysis 49, export 0) · hops 0
  retries 0 · 429s 0 · blocks 0 · breaker events 0 · escalated 49 · alt=media 7.1% of images · ...
```

- `complete: X/Y analysed`: X images have a final status. The rest are `deferred`.
- `thumbnail` / `full`: which tier the final status came from (the `analysis_tier` column in
  `report.csv`).
- `media (analysis, export)`: original downloads. `export` stays 0 when every export came from
  the spool.
- `blocks` / `breaker events`: Google's anti-automation page was seen, or a host was stopped.
- `alt=media x% of images`: the share of photos downloaded in full. It is at least the share of
  photos that match or need review, because those are exported.

`photos-search drive stats` shows the same counts for the last runs. They are read from
`.cache/drive_ledger.sqlite3`, which never stores URLs, keys or file names.

## `deferred` and resuming

A photo is `deferred` (the `deferred_reason` column says why) when its analysis could not finish
this run:
- Google blocked a host (`automated_traffic`, `download_quota_exceeded`, `rate_limited`)
- the request budget ran out (`request_budget`)
- a network or server error persisted after its retries (`timeout`, `network`, `server_error`,
  ...)
- Ctrl+C (`cancelled`)
- the full-resolution check has not run yet (`needs_full_check`, e.g. after `scan --drive` or
  offline `match --drive`)

Deferred photos are never exported and never removed from earlier exports. Just run the same
command again: deferred photos are taken first, and finished photos cost no requests. An
unchanged, finished folder needs only the listing requests.

## Tuning flags

| flag | default | effect |
|---|---|---|
| `--drive-tier auto\|thumbnail-only\|full` | `auto` | `full`: download every original, as before. `thumbnail-only`: never download originals for analysis (matches are still downloaded for export). |
| `--drive-thumb-size N` | 1200 | Thumbnail long side. Larger thumbnails give fewer escalations of small faces but more bytes. |
| `--drive-escalate-band X` | 0.06 | Half-width of the score band checked on the original. |
| `--drive-wait-on-block MIN` | 0 | After a block, wait MIN minutes, send one probe, and resume slowly if it succeeds. 0 = stop that host and defer. |
| `--drive-max-requests N` | 0 | Hard cap on Google requests this run (the rest is deferred). |
| `--drive-concurrency N` | 8 | Worker threads. Each host class has its own, lower, adaptive limit. |

Further knobs (per-host rates, AIMD, spool size, rule thresholds) live in the `[drive]` table of
`photos-search.toml`. Their names are the `DriveSettings` fields in `src/photos_search/sources/base.py`.

## If Google blocks your network

The block page ("…your computer or network may be sending automated queries…") is tied to
your network, not to the key.
1. Nothing is lost. Finished photos stay cached, and unfinished ones are `deferred`.
2. Wait. An hour is usually enough, but Google does not document it. Do not retry in a loop.
3. Run the same command again. Only the deferred photos cost requests.
4. On a sensitive network, use `--drive-max-requests` to spread the work over several runs, or
   `--drive-wait-on-block 60` to let one run wait and probe once.
