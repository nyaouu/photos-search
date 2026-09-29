# Drive API notes for the tiered (thumbnail-first) Drive source

Checked on **2026-09-28** against the current official docs. **No API calls were made**: no request
went to any Google API, Drive, or `googleusercontent.com` URL. Only documentation pages were read.

This file extends `docs/drive/API_NOTES.md` (checked 2026-09-25, cited below as "old §N"). Facts
already verified there are cited, not repeated. Anything re-checked today is marked "re-checked".

Status legend:

- **Verified**: the linked official doc says this (quote or close paraphrase).
- **Contradicted**: the official doc says something different; the correct fact follows.
- **Unverified (Phase 7)**: official docs are silent. The safest assumption follows, and our mocks
  must model both possibilities.
- **Community report**: Stack Overflow, issue trackers, forums, blogs. Never used as verification.

| Short name | URL (last-updated date shown on the page) |
|---|---|
| File resource | https://developers.google.com/workspace/drive/api/reference/rest/v3/files (2026-07-14) |
| files.list | https://developers.google.com/workspace/drive/api/reference/rest/v3/files/list |
| File metadata | https://developers.google.com/workspace/drive/api/guides/file-metadata |
| Files overview | https://developers.google.com/workspace/drive/api/guides/about-files |
| Fields | https://developers.google.com/workspace/drive/api/guides/fields-parameter (2026-09-03) |
| Search guide | https://developers.google.com/workspace/drive/api/guides/search-files (2026-09-09) |
| Query terms | https://developers.google.com/workspace/drive/api/guides/ref-search-terms (2026-09-03) |
| Performance (batch) | https://developers.google.com/workspace/drive/api/guides/performance (2026-09-03) |
| Downloads | https://developers.google.com/workspace/drive/api/guides/manage-downloads (2026-09-03) |
| Resolve errors | https://developers.google.com/workspace/drive/api/guides/handle-errors (2026-09-03) |
| Usage limits | https://developers.google.com/workspace/drive/api/guides/limits (2026-09-11) |
| AIP-194 | https://google.aip.dev/194 |
| Drive Help: file types | https://support.google.com/drive/answer/37603 (official help, not API docs) |
| Search Help: unusual traffic | https://support.google.com/websearch/answer/86640 (official help, about Search) |

Community sources (labelled wherever used):

| Short name | URL |
|---|---|
| C-thumb-size | https://community.latenode.com/t/how-to-get-better-quality-thumbnails-from-google-drive-api/34219 |
| C-thumb-404 | https://issuetracker.google.com/issues/188567656 and https://issuetracker.google.com/issues/229184403 (titles only; bodies need sign-in) |
| C-thumb-endpoint | https://support.awesome-table.com/hc/en-us/articles/115002196665-Displaying-images-from-Google-Drive |
| C-download-quota | https://issuetracker.google.com/issues/36760092 (from old §8) |

---

## 1. `files.list`: page size, `fields`, and which fields a public/API-key caller gets

| Claim | Status | Fact and source |
|---|---|---|
| `pageSize` max 1000 | **Verified** (re-checked) | "The maximum value is 1000; values above 1000 will be coerced to 1000." [files.list]. Old §1. |
| Nested sub-selectors like `files(id,imageMediaMetadata(width,height,rotation))` | **Verified** (re-checked) | "Use a sub-selector to request a set of specific sub-fields of arrays or objects by placing expressions in parentheses". Also `a/b` for nesting. Example: `files(id,name,createdTime,modifiedTime,size)`. A bad mask gives HTTP 400. [Fields]. Nesting a sub-selector inside a sub-selector is not shown in an example, but follows from the rule. Old §2. |
| `thumbnailLink` populated for our caller | **Unverified (Phase 7)** | The doc condition is: "Only populated when the requesting app can access the file's content." [File resource], [File metadata]. The docs never say whether an API-key caller on an "Anyone with the link" file counts. It very likely does (we already download the content with `alt=media`), but it is not stated. Community report: issue titles mention `thumbnailLink` 404s on public files [C-thumb-404]. |
| `hasThumbnail` | **Verified** | "Whether this file has a thumbnail. This doesn't indicate whether the requesting app has access to the thumbnail. To check access, look for the presence of the thumbnailLink field." [File resource] |
| `thumbnailVersion` exists | **Verified** | "The thumbnail version for use in thumbnail cache invalidation." [File resource] |
| `imageMediaMetadata(width,height,rotation)` returned | **Verified (field) / Unverified (for us)** | "Additional metadata about image media, if available." No access condition is stated. [File resource]. "If available" means it can be absent for any file (for example, before Drive has processed it). |
| `md5Checksum`, `size` returned | **Verified** | Old §2. The live run (RECON §3) saw `md5Checksum` on all 689 JPEGs with the API key. |
| `parents` returned to an API-key caller | **Unverified (Phase 7)** | The field is "The ID of the parent folder containing the file. A file can only have one parent folder". [File resource]. No statement on visibility to non-owners or API-key callers. The fields the doc does restrict ("Only populated ...") are `thumbnailLink`, `permissions`, `owners`, `lastModifyingUser`, and a few shared-drive cases; `parents` is not among them. Community reports mention `parents` missing in some responses. |

Design implications:

- Add `hasThumbnail,thumbnailLink,thumbnailVersion,imageMediaMetadata(width,height,rotation)` to
  `LIST_FIELDS` (and to `GET_FIELDS` for single-file roots). Add `parents` only if we use OR'ed
  parents queries (section 4). Keep one test that pins the exact mask string.
- Treat all of them as optional per item. A missing `thumbnailLink` means "Tier 1 unavailable for
  this file", not an error; go straight to the full download for that file.
- `hasThumbnail=true` with no `thumbnailLink` means an access problem; log a counter, do not guess.
- Do not rely on `imageMediaMetadata` to map thumbnail faces back to original pixels. Use it only
  as a hint, and take the true thumbnail size from the decoded thumbnail itself.

## 2. `imageMediaMetadata.rotation`, `width`, `height`

| Claim | Status | Fact and source |
|---|---|---|
| Rotation wording | **Verified** | v3: "The number of clockwise 90 degree rotations applied from the image's original orientation." [File resource]. (v2 used degrees.) The wording does not say who applied the rotation: EXIF orientation, or a rotation done in the Drive UI. |
| `width` / `height` | **Verified (wording only)** | "The width of the image in pixels." / "The height of the image in pixels." [File resource] |
| Width/height before or after rotation / EXIF | **Unverified (Phase 7)** | The docs are silent. The overview only says image metadata is "extracted from EXIF and other embedded metadata". [Files overview]. Safest assumption: `width`/`height` are the **stored** (sensor) pixel dimensions, before EXIF orientation and before `rotation`. |
| EXIF mirror orientations (2, 4, 5, 7) | **Unverified** | `rotation` counts only 90° turns and cannot express a mirror. |

Design implications:

- Never trust `(width, height)` orientation. To map thumbnail boxes to original pixels, compare the
  thumbnail's aspect ratio against both `(w, h)` and `(h, w)` and pick the one that matches.
- The original's EXIF is the source of truth for anything exported. Tier 1 only needs a scale factor
  and an orientation for "min face size" checks; keep `min_face_px` in original pixels.
- Mocks: model `rotation ∈ {0,1,2,3}` with `width/height` both pre- and post-rotation, and a file
  with `imageMediaMetadata` absent.

## 3. `thumbnailLink` semantics

| Claim | Status | Fact and source |
|---|---|---|
| Short-lived | **Verified** (re-checked) | "A short-lived link to the file's thumbnail, if available. Typically lasts on the order of hours." [File resource]. "Typically, the link lasts for several hours." [File metadata]. No exact number. |
| Works without credentials for public files | **Verified (by implication)** | "If the file isn't shared publicly, the URL returned in `thumbnailLink` must be fetched using a credentialed request." [File resource], [File metadata]. So for a public file an uncredentialed GET is expected to work. Old §10. |
| CORS | **Verified** | "Not intended for direct usage on web applications due to CORS policies." Irrelevant for a CLI. [File resource] |
| Size suffix (`=s220`, `=s1600`, `=w…-h…`) | **Unverified (not documented)** | No official page mentions a suffix. Community report: links look like `https://lh3.googleusercontent.com/<id>=s220`, and changing `s220` to a bigger `sNNN` or `wNNN-hNNN` returns a bigger image; one report says an upscaled `s1000` was still heavily compressed [C-thumb-size]. |
| Maximum useful size | **Unverified** | Only related official numbers are for *custom* thumbnails you upload: "Recommended width: 1600 pixels", minimum width 220 px, maximum 2 MB, formats PNG, GIF, JPG. [File metadata]. These do not describe generated thumbnails. Safest assumption: ask for 1600 px, and check whether the returned long side is really 1600 or smaller (the server may cap or not upscale). |
| Thumbnail pre-rotated (EXIF applied) | **Unverified (Phase 7)** | Docs are silent. Community reports only (general, not Drive-specific). |
| Host names | **Unverified (not documented)** | Docs never name the host. Community reports: `lh3.googleusercontent.com` (and other `lhN`), `drive.google.com/thumbnail`, `docs.google.com/feeds/vt?...`. |
| Stale link / 404 | **Community report** | Issue titles report `thumbnailLink` 404s on public files [C-thumb-404]. |
| `https://drive.google.com/thumbnail?id=<id>&sz=w1600` | **Community report only** | Widely used for embedding ("sz=w<px>-h<px>", "redirects to the actual thumbnail") [C-thumb-endpoint]. Not documented by Google. Not part of the API; it is a web endpoint that may have its own anti-bot rules. |
| Thumbnail format | **Unverified** | Generated-thumbnail format (JPEG/PNG/WebP) is not documented. |

Design implications:

- Fetch `thumbnailLink` with **no API key, no cookies, no `Authorization`**. The key goes only to
  `www.googleapis.com` (unchanged rule, old checklist item 1). Do not use `drive.google.com/thumbnail`.
- Allow thumbnail fetches only to `https` hosts ending in `.googleusercontent.com`, plus
  `docs.google.com`/`drive.google.com` **only if** Phase 7 shows the API returns such links. Reuse
  the existing redirect policy (max 5 hops, `*.googleusercontent.com`).
- Size suffix: if the link ends in `=s<digits>` (or `=w<d>-h<d>`, with optional extra `-…` flags),
  replace it with `=s1600`; otherwise use the link as-is. Treat the decoded size as the truth.
  If the decoded long side is below a minimum (for example 640 px), do not trust Tier 1 for
  "no face" decisions.
- Links expire in hours: list and fetch thumbnails in the same run; never cache a `thumbnailLink`.
  On 403/404 from a thumbnail host, re-list once (or `files.get` the one file) before escalating.
- Sniff the thumbnail format from magic bytes (JPEG, PNG, WebP, GIF); do not trust `Content-Type`.
- An HTML body on a thumbnail host means blocked (see section 6), not a bad image.

## 4. Several folders in one `files.list` (OR'ed parents)

| Claim | Status | Fact and source |
|---|---|---|
| `or` operator | **Verified** | `or`: "Return items that match either query." Also `and`, `not`. [Query terms] |
| Parentheses for grouping | **Verified (by example)** | The search guide shows `modifiedTime > '2012-06-04T12:00:00' and (mimeType contains 'image/' or mimeType contains 'video/')`. No precedence rules are written down. [Search guide] |
| `in parents` | **Verified** | `parents`, operator `in`: "Whether the parents collection contains the specified ID." Example `'1234567' in parents and trashed = false`. [Query terms], [Search guide] |
| `('A' in parents or 'B' in parents) and trashed = false` works | **Unverified (Phase 7)** | Every part is documented, but no official example ORs two parents. Always wrap the OR group in parentheses. |
| Query length limit | **Unverified** | files.list states no limit for `q`. [files.list]. The only official URL number is for batch: "There's an 8,000 character limit on the length of the URL for each inner request." [Performance]. |
| GET URL length limit | **Unverified** | Not documented for plain GETs. Use the 8,000-char batch number as a conservative bound. |
| Attributing each file to its folder | **Unverified (Phase 7)** | Only via `parents`, whose visibility to an API-key caller is not documented (section 1). |
| Results across many folders are complete | **Unverified** | `incompleteSearch` exists for multi-corpora searches (old §1); no statement about large OR queries. |

Design implications:

- A folder id is ≤ 44 chars in practice; one term `'<id>' in parents or ` is about 60 chars, about
  110 after URL encoding. With the other params, **at most 30 folders per query** keeps the URL
  well under 8,000 chars. Compute the encoded length and split if it exceeds 6,000.
- Require `parents` in the mask. If any returned item lacks `parents`, or its parent is not one of
  the queried ids, discard that multi-folder result and fall back to **one folder per query** for
  those folders (and remember the fallback for the run).
- Treat `incompleteSearch=true` on an OR query the same way: fall back to per-folder queries.
- Payoff check: this saves list calls only for trees with many small folders. A single-folder
  root (the real 689-image case, RECON §3) gains nothing. Keep per-folder listing as the default
  path and make OR batching an optimization behind a constant.

## 5. Batch requests and media

| Claim | Status | Fact and source |
|---|---|---|
| Batch path `/batch/drive/v3` | **Verified** | The Drive v3 batch path is `/batch/drive/v3`, sent as `multipart/mixed`. [Performance] |
| Media cannot be batched | **Verified** | "Google Drive doesn't support batch operations for media, either for upload or download, or for exporting files." [Performance] |
| Per-batch limit | **Verified** | "You're limited to 100 calls in a single batch request. If you must make more calls than that, use multiple batch requests." [Performance] |
| Quota for batched calls | **Verified** | "A set of n requests batched together counts toward your usage limit as n requests, not as one request." [Performance] |
| Inner URL length | **Verified** | "There's an 8,000 character limit on the length of the URL for each inner request." [Performance] |
| Partial download | **Verified** | "You can specify the portion of the file you want to download by using a byte range with the `Range` header. For example: Range: bytes=500-999". [Downloads] |
| Thumbnails via batch | **Not applicable** | Thumbnail links are not Drive API calls, so they cannot be batched either. |

Design implications:

- A full download is exactly 1 `alt=media` request per file, plus redirect hops. The request
  ledger should count hops separately.
- Do not add batch support: it saves no quota and cannot carry media or thumbnails. Metadata is
  already bulk-fetched by `files.list`.
- A `Range` download of the first ~64 KB (EXIF header) is a documented option for a future tier,
  but it is still an `alt=media` request and may count against the same block; out of scope now.

## 6. Error formats: rate limits and blocks

| Claim | Status | Fact and source |
|---|---|---|
| 403 `userRateLimitExceeded`, 403 `rateLimitExceeded`, 429 `rateLimitExceeded`, 403 `dailyLimitExceeded` | **Verified** (re-checked) | All listed on [Resolve errors]; fix: "Use exponential backoff to retry the request." Old §8 has the verbatim JSON bodies. |
| `downloadQuotaExceeded` | **Unverified** (re-checked) | Still not on the Drive errors page. Community report only [C-download-quota]. |
| `Retry-After` | **Unverified** (re-checked) | Not mentioned on [Resolve errors] or [Usage limits]. AIP-194 does not mention it either. |
| Documented backoff | **Verified** (re-checked) | `min(((2^n)+random_number_milliseconds), maximum_backoff)`, maximum typically 32 or 64 s. [Usage limits]. Old §8.3. |
| `RESOURCE_EXHAUSTED` retry | **Verified (context)** | AIP-194: quota exhaustion means "retries therefore may not be expected to work for several hours". [AIP-194] |
| HTML "Sorry" / CAPTCHA page on Drive/API hosts | **Unverified (not in any Drive doc)** | Nothing in the Drive API docs. The official *Search* help says "Our systems have detected unusual traffic from your computer network", mentions robots and automated services, shared networks and VPNs, and a reCAPTCHA that clears it. [Search Help: unusual traffic]. It is about Search, not the Drive API; it gives no duration. |
| Block on `alt=media` with 403 HTML "automated queries" | **Community report / our own live evidence** | Seen live (ADR-038; RECON §3): HTTP 403, HTML body containing "automated queries", while metadata GETs still returned 200. Typical page path `/sorry/index` is a community report. |

What the code recognizes today (RECON §1, `drive_client.py`): `rateLimitExceeded` and
`userRateLimitExceeded` → retry with `min(2^n + U(0,1), 32 s)` or `Retry-After`;
`downloadQuotaExceeded` → ITEM scope; a 403 with `automated queries` in the capped body →
`AUTOMATED_TRAFFIC`, RUN scope, not retried (ADR-038). Not recognized: an HTML page served with
status **200** or **429**, or a redirect to a `/sorry/` path.

Design implications:

- Classify a block by content, not status: any response on any host (API, media, thumbnail) whose
  body is HTML where JSON or image bytes were expected, or whose final URL path starts with
  `/sorry/`, or whose capped body contains `automated queries` or `unusual traffic`, is a block.
  Never retry it; open that host class's breaker.
- Keep honoring `Retry-After` when present (undocumented, harmless), capped at 32 s.
- Treat 429 or 403 rate reasons as a signal to slow down (lower concurrency and rate), not only to
  retry.
- Mocks must cover: 403 JSON rate limit, 429 JSON, 403 HTML "automated queries", 200 HTML in
  place of image bytes, a 302 to `/sorry/index`, and `downloadQuotaExceeded`.

## 7. Usage limits (quota units)

| Claim | Status | Fact and source |
|---|---|---|
| Per minute per project | **Verified** (re-checked, unchanged) | "1,000,000 quota units". [Usage limits] |
| Per minute per user per project | **Verified** (re-checked, unchanged) | "325,000 quota units". [Usage limits] |
| Costs | **Verified** (re-checked, unchanged) | Read (files.get) 5, List (files.list) 100, Download 200, Edit (files.update) 50, Other 5. [Usage limits] |
| Daily | **Verified (new since old §9)** | "400,000,000 quota units" per project per day before charges apply (starting 2026), and 1 TB egress per day per project. [Usage limits] |
| Cost of `files.get?alt=media` | **Unverified** | Still unclear whether it is "Read" (5) or "Download" (200); the table's "Download" may mean `files.download`. Budget 200. |
| Thumbnail fetches | **Unverified** | Not Drive API calls; no documented quota. |

Design implications:

- Quota units are not the constraint: 689 files × 200 = 137,800 units, under the per-user minute
  limit. The binding limit is the undocumented media/anti-automation block (section 6).
- Thumbnail tier cost in API quota is 0 beyond the list call. Its risk is a block on the thumbnail
  host, so give it its own pacing and breaker.

## 8. Thumbnails for HEIC/AVIF originals

| Claim | Status | Fact and source |
|---|---|---|
| Drive generates thumbnails for common types | **Verified (general)** | "Drive automatically generates thumbnails for many common file types. For shortcuts and other file types that Drive can't render, you can provide a thumbnail image." [Files overview] |
| HEIC/AVIF get a thumbnail | **Unverified (Phase 7)** | No API doc lists which image types get one. The official Drive help lists previewable images as ".JPEG, .PNG, .GIF, .BMP, .TIFF, .SVG" and does not mention HEIC, HEIF, AVIF, or WebP. [Drive Help: file types]. Community reports are mixed about HEIC previews in Drive. |
| Thumbnail format for HEIC/AVIF | **Unverified** | Not documented (see section 3). |

Design implications:

- Use `hasThumbnail`/`thumbnailLink` per file; never assume by MIME type.
- For HEIC/AVIF without a thumbnail, go straight to Tier 2 (full download). If a thumbnail exists,
  decode it by magic bytes like any other thumbnail.

---

## To verify in Phase 7 (minimal live checks)

Every check uses the real public folder, the API key only on `www.googleapis.com`, and low volume
(a handful of requests, well below the ~86-file window that triggered the block). Each lists the
two possibilities our mocks must model.

1. **Thumbnail fields present for an API-key caller.** 1 `files.list` on the real folder with the
   new mask (`...,hasThumbnail,thumbnailLink,thumbnailVersion,imageMediaMetadata(width,height,rotation),parents`).
   Mocks: (a) all fields present; (b) `thumbnailLink` absent while `hasThumbnail=true`.
2. **`parents` visible.** Same call as 1. Mocks: (a) `parents=[<folderId>]`; (b) `parents` absent.
3. **OR'ed parents query.** 1 `files.list` with `('<root>' in parents or '<subfolder>' in parents)
   and trashed = false` (needs a folder with a subfolder; else use `'<root>' in parents or
   '<root>' in parents`). Mocks: (a) union returned with `parents`; (b) HTTP 400 or
   `incompleteSearch=true` → per-folder fallback.
4. **Uncredentialed thumbnail fetch and host.** Fetch 3 `thumbnailLink` URLs as-is, with no key and
   no cookies. Record the host, redirect hops, `Content-Type`, magic bytes, and pixel size.
   Mocks: (a) 200 image from `*.googleusercontent.com`; (b) 403/404 or a redirect to another host.
5. **Size suffix.** For the same 3 files, fetch with `=s1600`. Mocks: (a) long side 1600 (or the
   original if smaller); (b) suffix ignored or a smaller cap (for example 220 or 1000).
6. **Orientation.** For those 3 files (pick at least one portrait phone photo), compare the
   thumbnail's dimensions and upright orientation with `imageMediaMetadata(width,height,rotation)`
   and with the original's EXIF (from 1 `alt=media` download per file; the cache keeps no bytes,
   RECON §1). Mocks: (a) thumbnail pre-rotated, `width/height` pre-rotation;
   (b) thumbnail not rotated and/or `width/height` post-rotation.
7. **Link lifetime (optional).** Re-fetch one link after ~1 h. Mocks: (a) still 200;
   (b) 403/404 → re-list and retry once.
8. **HEIC/AVIF.** Only if a test folder with such files exists: 1 `files.list`. Mocks: (a)
   thumbnail present (record its format); (b) `hasThumbnail=false`, no link.
9. **Block shape on the thumbnail host.** Not provoked on purpose. If a block happens during
   Phase 7, save the status, final URL and the first 2 KB of the body as a fixture. Mocks: (a)
   403 HTML "automated queries"; (b) 200 or 429 HTML, or a 302 to `/sorry/index`.
