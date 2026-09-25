# Google Drive API v3: verified notes for the read-only Drive source

Checked on 2026-09-25 against the current official docs. Each item is marked:

- **Verified**: the linked doc says this (quoted or closely paraphrased).
- **Contradicted**: the doc says something different from the claim; the correct fact follows.
- **Unverified**: the docs say nothing; the safest assumption follows.

No real Drive API call was made. Everything here comes from documentation only.
The `developers.google.com/drive/...` URLs now redirect to `developers.google.com/workspace/drive/...`,
and `cloud.google.com/docs/...` redirects to `docs.cloud.google.com/docs/...`.

Key references:

| Short name | URL |
|---|---|
| files.list | https://developers.google.com/workspace/drive/api/reference/rest/v3/files/list |
| files.get | https://developers.google.com/workspace/drive/api/reference/rest/v3/files/get |
| File resource | https://developers.google.com/workspace/drive/api/reference/rest/v3/files |
| Search guide | https://developers.google.com/workspace/drive/api/guides/search-files |
| Query terms | https://developers.google.com/workspace/drive/api/guides/ref-search-terms |
| Fields | https://developers.google.com/workspace/drive/api/guides/fields-parameter |
| Downloads | https://developers.google.com/workspace/drive/api/guides/manage-downloads |
| Resource keys | https://developers.google.com/workspace/drive/api/guides/resource-keys |
| Shortcuts | https://developers.google.com/workspace/drive/api/guides/shortcuts |
| MIME types | https://developers.google.com/workspace/drive/api/guides/mime-types |
| Folders | https://developers.google.com/workspace/drive/api/guides/folder |
| Files overview | https://developers.google.com/workspace/drive/api/guides/about-files |
| File metadata | https://developers.google.com/workspace/drive/api/guides/file-metadata |
| Shared drives | https://developers.google.com/workspace/drive/api/guides/enable-shareddrives |
| Resolve errors | https://developers.google.com/workspace/drive/api/guides/handle-errors |
| Usage limits | https://developers.google.com/workspace/drive/api/guides/limits |
| Workspace credentials | https://developers.google.com/workspace/guides/create-credentials |
| API keys (Cloud) | https://docs.cloud.google.com/docs/authentication/api-keys |
| Use API keys (Cloud) | https://docs.cloud.google.com/docs/authentication/api-keys-use |
| System parameters | https://docs.cloud.google.com/apis/docs/system-parameters |
| ErrorReason (googleapis.com domain) | https://raw.githubusercontent.com/googleapis/googleapis/master/google/api/error_reason.proto and https://docs.cloud.google.com/php/docs/reference/common-protos/latest/Api.ErrorReason |
| AIP-193 errors | https://google.aip.dev/193 |
| AIP-194 retries | https://google.aip.dev/194 |
| Global domain errors (legacy reasons) | https://developers.google.com/youtube/v3/docs/core_errors |

---

## 1. Listing (`files.list`)

| Claim | Status | Fact and source |
|---|---|---|
| `GET https://www.googleapis.com/drive/v3/files` | **Verified** | The HTTP request is `GET https://www.googleapis.com/drive/v3/files`. [files.list] |
| `q="'<folderId>' in parents and trashed = false"` lists a folder | **Verified** | The search guide lists `'FOLDER_ID' in parents and trashed = false` as the query for a folder's contents. [Search guide] |
| `pageSize` maximum | **Verified** | "The maximum value is 1000; values above 1000 will be coerced to 1000." Values above 1000 are coerced, not rejected. [files.list] |
| `pageSize` default | **Contradicted** | There is no single default. "If unspecified, at most 100 files will be returned for shared drives, and the entire list of files for non-shared drives." Always send `pageSize=1000` explicitly. [files.list] |
| `pageToken` | **Verified** | "The token for continuing a previous list request on the next page. This should be set to the value of `nextPageToken` from the previous response." [files.list] |
| End of list | **Verified** | `nextPageToken`: "This will be absent if the end of the files list has been reached." The search guide says: "When `nextPageToken` returns `null`, there are no more results." [files.list], [Search guide] |
| A page can hold fewer than `pageSize` items while `nextPageToken` is present | **Verified** | pageSize: "The service may return fewer than this value." A short (or empty) page is not the end of the list. Only the absence of `nextPageToken` ends it. [files.list] |
| `incompleteSearch` | **Verified** | "Whether the search process was incomplete. If true, then some search results might be missing, since all documents were not searched." [files.list]. The search guide says multi-corpora queries can cause this. |
| `supportsAllDrives=true` | **Verified** | "Whether the requesting application supports both My Drives and shared drives." If it is false or absent, "shared drive items are not included in the response". [files.list], [Shared drives] |
| `includeItemsFromAllDrives=true` | **Verified** | "Whether both My Drive and shared drive items should be included in results." Search guide: "If the folder is located within a shared drive, you must also set `supportsAllDrives=true` and `includeItemsFromAllDrives=true` on the request." [files.list], [Search guide] |
| `corpora` | **Verified** | Values are `user`, `domain`, `drive`, `allDrives`. "By default, corpora is set to `user`. However, this can change depending on the filter set through the `q` parameter." "Prefer `user` or `drive` to `allDrives` for efficiency." `drive` requires `driveId`. [files.list], [Shared drives] |
| Is `corpora`/`driveId` needed for a public folder in a shared drive? | **Unverified** | The docs do not cover this case. Their only rule for a folder in a shared drive is to set `supportsAllDrives=true` and `includeItemsFromAllDrives=true`. They do not say to set `corpora=drive`/`driveId`, and an API-key caller is not a member of the drive. Safest assumption: send `supportsAllDrives=true&includeItemsFromAllDrives=true`, omit `corpora` and `driveId`, and rely on the `in parents` filter. If a shared-drive folder comes back empty while it has a `driveId`, report the listing as possibly incomplete and do not silently return "0 photos". |
| Listing a public folder with only an API key works | **Unverified (partly supported)** | Workspace credentials doc: API keys are used to "anonymously access publicly available data, such as Google Workspace files shared using the 'Anyone on the Internet with this link' sharing setting." But the files.list and files.get pages list only OAuth scopes and never mention API keys. Safest assumption: it works for "Anyone with the link" folders. Handle 403/404 by telling the user "the folder must be shared as Anyone with the link", and add resource keys when you have them (section 4). [Workspace credentials], [files.list] |
| `orderBy` | **Verified (info)** | Comma-separated keys such as `createdTime`, `modifiedTime`, `name`, `name_natural`, with a ` desc` suffix. The search guide advises `modifiedTime` over `createdTime` on large collections because of timeouts. Not needed by us, so omit it. |

## 2. `fields` partial responses

| Claim | Status | Fact and source |
|---|---|---|
| Syntax | **Verified** | Comma-separated (`'name, mimeType'`), `a/b` for nested fields (`'capabilities/canDownload'`), sub-selectors in parentheses `a(b,c)`, `*` wildcard. Guide example: `fields=nextPageToken,files(id,name,createdTime,modifiedTime,size)`. [Fields] |
| Default when `fields` is omitted | **Verified** | files.list "only returns the `kind`, `id`, `name`, and `mimeType` fields" per file. So `fields` is required to get `size`, `md5Checksum`, and the other fields we need. [Fields] |
| Invalid field name | **Verified** | "If the fields parameter has an error or is otherwise invalid, the server returns an `HTTP 400 Bad Request`". A typo in `fields` breaks every call, so keep the string as one constant and cover it with a test. [Fields] |
| `fields` via header | **Verified** | System parameter `fields` / `$fields`, header `X-Goog-FieldMask`. [System parameters] |

The proposed field list is valid. Each field exists on the File resource ([File resource]):

| Field | Type | Notes (quoted/paraphrased from [File resource]) |
|---|---|---|
| `id` | string | "The ID of the file." |
| `name` | string | "This isn't necessarily unique within a folder." Paths can collide, so dedupe by `id`. |
| `mimeType` | string | Drive auto-detects it from the content. |
| `size` | **string (int64 format)** | "Size in bytes of blobs and Google Workspace editor files. Won't be populated for files that have no size, like shortcuts and folders." Parse with `int()`. It is absent for folders and shortcuts. It *may be present* for Docs editor files, so never use `size` presence to tell blobs from Docs. |
| `md5Checksum` | string | "This is only applicable to files with binary content in Google Drive." Absent for folders, shortcuts, and Google-native files. |
| `sha1Checksum`, `sha256Checksum` | string | Both exist. "Only populated for files with content stored in Google Drive; it's not populated for Docs Editors or shortcut files." Note "if available": treat them as optional even on blobs. |
| `modifiedTime` | string (RFC 3339) | |
| `resourceKey` | string | "Output only. A key needed to access the item via a shared link." Often absent. |
| `webViewLink` | string | Browser link. It includes the `resourcekey` parameter when one applies ([Resource keys]). |
| `webContentLink` | string | Browser download link, "only available for files with binary content". Do not use it; use `alt=media`. |
| `thumbnailLink` | string | See section 10. |
| `hasThumbnail` | boolean | "Doesn't indicate whether the requesting app has access to the thumbnail." |
| `shortcutDetails` | object | "Only populated for shortcut files". Sub-fields: `targetId`, `targetMimeType`, `targetResourceKey`. |
| `capabilities/canDownload` | boolean | "Whether the current user can download this file." |
| `copyRequiresWriterPermission` | boolean | "Whether the options to copy, print, or download this file should be disabled for readers and commenters." |
| `imageMediaMetadata(width,height,rotation,time)` | object of integers (+ `time` string) | "Additional metadata about image media, if available." `rotation` is "the number of clockwise 90 degree rotations applied from the image's original orientation". `time` is the EXIF DateTime. Treat all of these as optional. |
| `parents` | string[] | "A file can only have one parent folder." It is still a list type. |
| `trashed` | boolean | "Whether the file has been trashed, either explicitly or from a trashed parent folder." |
| `driveId` | string | "Only populated for items in shared drives." Useful for diagnostics. |
| `fileExtension`, `fullFileExtension`, `originalFilename` | string | "Only available for files with binary content in Google Drive." |

Recommended list `fields` (all of it verified to exist):

```
nextPageToken,incompleteSearch,files(id,name,mimeType,size,md5Checksum,modifiedTime,resourceKey,webViewLink,thumbnailLink,shortcutDetails,capabilities/canDownload,imageMediaMetadata(width,height,rotation))
```

## 3. Download (`files.get` with `alt=media`)

| Claim | Status | Fact and source |
|---|---|---|
| `GET https://www.googleapis.com/drive/v3/files/{fileId}?alt=media` downloads blob content | **Verified** | "The `alt=media` parameter tells the server that a download of content is being requested." This works only for Drive-stored (blob) files. [Downloads], [files.get] |
| `supportsAllDrives` on files.get | **Verified** | It is a query parameter of files.get. `supportsTeamDrives` is deprecated. [files.get] |
| `acknowledgeAbuse` | **Verified** | "Files identified as abusive (such as harmful software) are only downloadable by the file owner. Additionally, the `acknowledgeAbuse` query parameter must be set to `true`..." An anonymous API-key caller is never the owner, so this parameter cannot help us. Do not send it. Treat abuse-flagged files as undownloadable. [Downloads] |
| `Range` header (partial downloads) | **Verified** | "You can specify the portion of the file you want to download by using a byte range with the `Range` header. For example: `Range: bytes=500-999`". [Downloads] |
| "Prevent download" (`copyRequiresWriterPermission`) and `capabilities.canDownload` | **Verified (field meaning)** / **Unverified (exact error)** | "Before you download or export file content, verify that users can download the file using the `capabilities.canDownload` field". `copyRequiresWriterPermission` disables download for readers and commenters, and an anonymous link viewer is a reader. The docs do not name the error that `alt=media` returns in this case. Safest assumption: skip the file when `canDownload == false` and report it as "download disabled by owner". If you download anyway, expect a 403, probably with reason `cannotDownloadFile` (not documented). |
| `files.get` metadata on a folder id returns its name | **Verified** | "A folder is a file with the MIME type `application/vnd.google-apps.folder` and it has no extension." The folder guide shows files.get retrieving folder metadata through `fields`. Use `files/{folderId}?fields=id,name,mimeType,resourceKey,driveId&supportsAllDrives=true`. [Folders] |
| Other download methods | **Verified (info)** | `revisions.get` with `alt=media`, `webContentLink`, and `files.download` (a long-running operation, "required for Google Vids"). Not used. [Downloads] |

## 4. Resource keys

| Claim | Status | Fact and source |
|---|---|---|
| Header `X-Goog-Drive-Resource-Keys: fileId1/resourceKey1,fileId2/resourceKey2` | **Verified** | "Resource keys for any files referenced by requests to the Drive API are set on the `X-Goog-Drive-Resource-Keys` HTTP header." "A file ID and resource key pair are set on the header using a forward slash (`/`) separator." Pairs are comma-separated. [Resource keys] |
| `resourcekey` URL parameter in shared links | **Verified (indirect)** | "Fields returning URLs—such as `exportLinks`, `webContentLink`, and `webViewLink`—also include the `resourceKey`". The exact query name in user-facing links (`?resourcekey=...`) is not spelled out. Parse it case-insensitively (`resourcekey` and `resourceKey`). [Resource keys] |
| When a key is needed | **Verified** | "Users who haven't viewed the file before must provide the resource key... Those who have recently viewed the file, or have direct access, don't need the resource key". "Requests from users that only have access ... using a `type=domain` or `type=anyone` permission might require a resource key." An API-key caller is always in the "anyone" case. [Resource keys] |
| Children of a key-protected folder need their own keys | **Unverified** | The docs do not say. Each File has its own `resourceKey` field ([File resource]). Safest assumption: every item can have its own key. Send the parent folder's key when listing it, and send the child's own `resourceKey` (from the listing) when getting or downloading it. For a shortcut, send `targetId/targetResourceKey`. It is harmless to send several pairs in one header. |

## 5. Shortcuts

| Claim | Status | Fact and source |
|---|---|---|
| mimeType `application/vnd.google-apps.shortcut` | **Verified** | [Shortcuts], [MIME types] |
| `shortcutDetails.targetId`, `targetMimeType`, `targetResourceKey` | **Verified** | All three are on the File resource: `targetId` is "The ID of the file that this shortcut points to"; `targetMimeType` is "The MIME type of the file that this shortcut points to"; `targetResourceKey` is "The `resourceKey` for the target file". The shortcuts guide itself mentions only the first two. [File resource] |
| Shortcut has no size or content | **Verified** | `size` "Won't be populated for ... shortcuts". `sha*Checksum` is not populated for shortcuts. The overview calls a shortcut "a metadata-only file that points to another file". [File resource], [Files overview] |
| A shortcut can target a folder | **Verified** | "set the `targetId` to the file or folder the shortcut should link to." Traversal must handle folder shortcuts and detect cycles (use a visited set of folder ids). [Shortcuts] |
| Access to the target | **Unverified** | "The ACL for a shortcut inherits the ACL of the parent." Nothing says the target is accessible. Safest assumption: the target may be private (403/404) even when the shortcut is visible. Record it as skipped with a reason; it is not a fatal error. |

## 6. Google-native types and folders

| Claim | Status | Fact and source |
|---|---|---|
| `application/vnd.google-apps.*` cannot be downloaded with `alt=media` (they need `files.export`) | **Verified (for Docs Editors)** | files.get: `alt=media` works only for Drive-stored files; "use `files.export` for Google Docs, Sheets, and Slides." [files.get], [Downloads]. Export is limited to 10 MB. We never export. Skip every `application/vnd.google-apps.*` type except folder (recurse) and shortcut (resolve). |
| Folder mimeType | **Verified** | `application/vnd.google-apps.folder`. [MIME types], [Folders] |
| Full list of `vnd.google-apps` types | **Verified (info)** | audio, document, drawing, drive-sdk (third-party shortcut), file, folder, form, fusiontable, jam, mail-layout, map, photo, pic, presentation, script, shortcut, site, spreadsheet, unknown, vid, video. [MIME types]. Treat all of them as non-downloadable by prefix. Do not use an allow-list of these types. |
| Folder limits | **Verified (info)** | "Each folder in a user's My Drive has a limit of 500,000 items". "A user's My Drive can't contain more than 100 levels of nested folders". [Folders]. A depth cap above 100 is safe. |

## 7. Search query syntax

| Claim | Status | Fact and source |
|---|---|---|
| String values in single quotes | **Verified** | "Surround with single quotes (`'`)." [Query terms] |
| Escape `'` as `\'` | **Verified** | "Escape single quotes in queries with `\'`, such as `'Valentine\'s Day'`." [Query terms] |
| Escape `\` as `\\` | **Unverified** | The docs say nothing about backslashes. Safest assumption: escape `\` as `\\` first, then `'` as `\'`. Better still, never interpolate free text. We only interpolate folder IDs, so validate them against `^[A-Za-z0-9_-]+$` before building `q`, and reject anything else. |
| `in parents` | **Verified** | `parents` supports `in`: "Whether the parents collection contains the specified ID." [Query terms] |
| `mimeType` operators | **Verified** | `=`, `!=`, `contains`. [Query terms] |
| `trashed` | **Verified** | `=`, `!=` with `true`/`false`. [Query terms] |
| Combining terms | **Verified** | `and`, `or`, `not`. [Query terms] |
| `shortcutDetails.targetId` | **Verified (info)** | Supports `=`, `!=`. [Query terms] |

Recommendation: keep `q` minimal (`'<id>' in parents and trashed = false`) and filter by mimeType on
the client. That way folders, shortcuts, and images all arrive in one listing.

## 8. Errors

### 8.1 Body shape

| Claim | Status | Fact and source |
|---|---|---|
| Legacy shape `error.code`, `error.message`, `error.errors[].{domain,reason,message}` | **Verified** | Every example on the Drive "Resolve errors" page uses exactly this shape. [Resolve errors] |
| Newer `error.status` and `error.details[]` with `@type: type.googleapis.com/google.rpc.ErrorInfo` (`reason`, `domain`, `metadata`) | **Verified for Google APIs in general / Unverified for Drive** | AIP-193 shows `{"error":{"code","message","status","details":[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason","domain","metadata"}]}}`. The Drive docs never show `status` or `details`. Safest assumption: a Drive response may contain the legacy fields, the new fields, or both. Parse all of them defensively (every key optional, `details` items of any `@type`). [AIP-193], [Resolve errors] |
| `ErrorInfo` reasons for API keys in domain `googleapis.com` | **Verified** | `API_KEY_INVALID`: "the provided API key is invalid. It may be in a bad format, cannot be found, or has been expired". `API_KEY_SERVICE_BLOCKED`: "violates API key API restrictions". `SERVICE_DISABLED`: "calling a disabled service for a consumer" (metadata `consumer`, `service`). Also `API_KEY_HTTP_REFERRER_BLOCKED`, `API_KEY_IP_ADDRESS_BLOCKED`, `RATE_LIMIT_EXCEEDED`, `BILLING_DISABLED`, `CONSUMER_INVALID`. [ErrorReason] |

### 8.2 Reasons

| Reason | HTTP | Status | Retry? | Source / note |
|---|---|---|---|---|
| `badRequest` | 400 | **Verified** | No | [Resolve errors] |
| `authError` | 401 | **Verified** | OAuth only (refresh the token). For us it is fatal. | [Resolve errors] |
| `dailyLimitExceeded` | 403, domain `usageLimits` | **Verified** | No ("remove any usage caps for the 'Queries per day' quota") | [Resolve errors] |
| `userRateLimitExceeded` | 403, domain `usageLimits` | **Verified** | Yes, with exponential backoff | [Resolve errors], [Usage limits] |
| `rateLimitExceeded` | 403 **or** 429, domain `usageLimits` | **Verified** | Yes, with exponential backoff | Both codes are shown. [Resolve errors] |
| `sharingRateLimitExceeded` | 403 | **Verified** | (write-only case; not applicable) | [Resolve errors] |
| `storageQuotaExceeded`, `appNotAuthorizedToFile`, `domainPolicy` | 403 | **Verified** | No | [Resolve errors] |
| `insufficientFilePermissions` | 403, domain `global` | **Verified** | No ("contact the file's owner") | [Resolve errors] |
| `notFound` | 404, domain `global` | **Verified** | No. Also returned when the caller lacks access, since the action is "Verify file exists and user has read access". | [Resolve errors] |
| `teamDriveFileLimitExceeded`, `numChildrenInNonRootLimitExceeded`, `activeItemCreationLimitExceeded` | 403 | **Verified** | (write-only; not applicable) | [Resolve errors] |
| 500 / 502 / 503 / 504 (`backendError`) | 5xx | **Verified** | Yes: "use exponential backoff to retry the request" | [Resolve errors] |
| `downloadQuotaExceeded` | 403 (expected) | **Unverified** | Not on the Drive errors page; seen only in community reports ("The download quota for this file has been exceeded"). Safest assumption: the limit is per file and lasts a long time (hours). Do **not** retry in-run. Mark the file failed with a clear message and continue. | https://issuetracker.google.com/issues/36760092 (community) |
| `cannotDownloadFile` | 403 (expected) | **Unverified** | Not documented. Treat like `canDownload == false`. No retry. | none |
| `forbidden` | 403 | **Unverified for Drive** | Listed only in the global error list ("The requested operation is forbidden"). No retry. | [Global domain errors] |
| `keyInvalid` / `API_KEY_INVALID` / "API key not valid" | 400 | **Unverified for Drive** | Global list: `keyInvalid` under BAD_REQUEST (400). ErrorInfo `API_KEY_INVALID` exists. The Drive docs are silent. Detect by *any* of: ErrorInfo reason `API_KEY_INVALID`, `errors[].reason == "keyInvalid"`, or message containing "API key not valid". Fatal; no retry. | [Global domain errors], [ErrorReason] |
| `accessNotConfigured` / `SERVICE_DISABLED` (Drive API not enabled) | 403 | **Unverified for Drive** | Global list: `accessNotConfigured` under FORBIDDEN (403). ErrorInfo `SERVICE_DISABLED`. Fatal: tell the user to enable the Drive API in their Cloud project. | [Global domain errors], [ErrorReason] |
| `API_KEY_SERVICE_BLOCKED` | 403 (expected) | **Unverified for Drive** | The reason exists ([ErrorReason]). Fatal: tell the user the key's API restrictions exclude the Drive API. | [ErrorReason] |
| `dailyLimitExceededUnreg` | 403 | **Unverified for Drive** | Global list: "daily limit for unauthenticated API use". Means no or unusable key. Fatal. | [Global domain errors] |

### 8.3 Backoff

| Claim | Status | Fact and source |
|---|---|---|
| Exponential backoff with jitter | **Verified** | "wait 1 + `random_number_milliseconds` and retry ... wait 2 + ... wait 4 + ... up to a `maximum_backoff` time". The formula is `min(((2^n)+random_number_milliseconds), maximum_backoff)`, where n is in seconds and the random part is "less than or equal to 1,000" ms. `maximum_backoff` is "typically 32 or 64 seconds". Then continue "up to some maximum number of retries". [Usage limits] |
| `Retry-After` header | **Unverified** | The Drive limits and errors pages never mention it. Safest assumption: honor it if present (capped at `maximum_backoff`); otherwise use the formula above. |
| General AIP retry guidance | **Verified (context)** | AIP-194 says to retry `UNAVAILABLE`, and says `RESOURCE_EXHAUSTED`/`INTERNAL` "generally should not" be retried. **The Drive-specific guidance overrides this**: Drive explicitly says to retry 429 and 5xx with backoff. [AIP-194], [Resolve errors] |

## 9. API keys and quotas

| Claim | Status | Fact and source |
|---|---|---|
| `X-Goog-Api-Key` header is an alternative to `?key=` | **Verified** | System parameters: API key via URL `key`/`$key` or HTTP header `X-Goog-Api-Key`. The "Use API keys" page shows the header method and warns that the query parameter method "includes your API key in the URL, exposing your key to theft through URL scans." [System parameters], [Use API keys] |
| API keys access only public ("Anyone with the link") data | **Verified (Workspace-wide) / Unverified (Drive page)** | "anonymously access publicly available data, such as Google Workspace files shared using the 'Anyone on the Internet with this link' sharing setting." Standard keys "don't authenticate a principal". Exception: *authorization keys bound to a service account* act as that account. Our design assumes standard keys. [Workspace credentials], [API keys] |
| Key restrictions | **Verified** | API restrictions (which APIs) and application restrictions (websites, IPs, Android, iOS). An API restriction that excludes Drive produces `API_KEY_SERVICE_BLOCKED`. [API keys], [ErrorReason] |
| Drive quota defaults as "queries per minute per project/user" | **Contradicted** | The limits are now in **quota units**, not queries: "Per minute per project: 1,000,000 quota units"; "Per minute per user per project: 325,000 quota units"; "Per day per project: 1 TB" (egress). Costs per method: files.get (read) 5 units, files.list 100 units, files.download 200 units, files.update 50 units. The docs do not say whether `files.get?alt=media` costs 5 (read) or more, so budget conservatively. Exceeding the limit gives "`403: User rate limit exceeded`" or "`429: Rate limit exceeded`". [Usage limits] |

Implication: at 100 units per list call, one user/project can make at most about 3,250 list calls per minute,
far above what we need. The real limits for anonymous downloads are egress and per-file download
quotas, not per-minute units. A client-side limit of a few requests per second is enough.

## 10. `thumbnailLink`

| Claim | Status | Fact and source |
|---|---|---|
| Short-lived | **Verified** | "A short-lived link to the file's thumbnail, if available. Typically lasts on the order of hours." [File resource]. "Typically, the link lasts for several hours." [File metadata] |
| Accessible with just an API key or without credentials | **Verified (public files only)** | "If the file isn't shared publicly, the URL returned in `thumbnailLink` must be fetched using a credentialed request." So for public files, an uncredentialed GET of the link is documented to work. "The field is only populated when the requesting app can access the file's content." [File metadata] |
| CORS | **Verified** | "Not intended for direct usage on web applications due to CORS policies." Irrelevant for a CLI. [File resource] |
| `=s<N>` size suffix | **Unverified** | The docs do not mention it. Do not depend on it. If used at all, treat it as a best-effort optimization and fall back to the full download. |
| Needs cookies | **Unverified** | Nothing about cookies. Safest assumption: no cookies and no API key header on thumbnail fetches (the host is not `googleapis.com`, and the key must never go there). |

## 11. Shared drives

| Claim | Status | Fact and source |
|---|---|---|
| `supportsAllDrives` required to access shared-drive items | **Verified** | "informs Google Drive that your app is designed to handle files on shared drives". Without it, "shared drive items are not included in the response". It is also a parameter of files.get. [Shared drives], [files.get] |
| `includeItemsFromAllDrives` in list | **Verified** | Required with `supportsAllDrives` for folders in shared drives. [Search guide] |
| `pageSize` default in shared drives | **Verified** | At most 100 if unspecified (see section 1). |

---

## Implementation checklist

1. Send only `GET` requests to `https://www.googleapis.com/drive/v3/...`. Put the API key only in the `X-Goog-Api-Key` header, never in `?key=` and never in logs or errors.
2. Always send `supportsAllDrives=true` on `files.list` and `files.get` (metadata and `alt=media`), and `includeItemsFromAllDrives=true` on `files.list`. Omit `corpora` and `driveId`.
3. List a folder with `q='<folderId>' in parents and trashed = false`. Validate `folderId` against `^[A-Za-z0-9_-]+$` before interpolating it. If escaping is ever needed, escape `\` as `\\` first, then `'` as `\'`.
4. Always send `pageSize=1000`. The default differs between shared drives (100) and My Drive ("entire list").
5. Treat the absence of `nextPageToken`, not the item count, as the end of a folder. Keep paging through short or empty pages.
6. If `incompleteSearch` is true, mark the listing incomplete. A listing is complete only when every page of every folder succeeded and no page had `incompleteSearch=true`.
7. Always send an explicit `fields` value. Without it, list returns only `kind,id,name,mimeType`. Keep the fields string in one constant and test it, because a bad field gives 400 on every call.
8. Parse `size` as `int(str)`. Treat `size`, `md5Checksum`, `sha256Checksum`, `resourceKey`, `thumbnailLink`, `imageMediaMetadata`, `capabilities`, and `shortcutDetails` as optional on every item.
9. Classify by `mimeType`: `application/vnd.google-apps.folder` means recurse; `application/vnd.google-apps.shortcut` means resolve through `shortcutDetails.targetId` and `targetMimeType`; any other `application/vnd.google-apps.*` means skip (not downloadable); everything else is a blob candidate, filtered by image MIME type or extension.
10. Shortcuts can point to folders, and folders can be reached twice. Keep a visited set of folder ids and dedupe files by `id`, not by `name` (names are not unique).
11. Skip files with `capabilities.canDownload == false` and report "download disabled by owner" without calling `alt=media`.
12. Never send `acknowledgeAbuse` (it helps only the owner). Report abuse-flagged or 403 files as undownloadable.
13. Send `X-Goog-Drive-Resource-Keys` as comma-separated `id/key` pairs: the root folder's key from the link when listing it, and each item's own `resourceKey` (or a shortcut's `targetId/targetResourceKey`) when fetching it. Parse `resourcekey` from links case-insensitively.
14. Download with streaming `alt=media` into a temporary file and check the byte count against `size` (and `md5Checksum` when present). `Range: bytes=a-b` is supported for resuming.
15. Parse errors defensively: read `error.code`, `error.message`, `error.errors[].reason/domain`, `error.status`, and `error.details[]` entries whose `@type` ends in `google.rpc.ErrorInfo` (`reason`). Every key is optional, and a non-JSON body is possible on 5xx.
16. Retry only these: 429; 403 with reason `rateLimitExceeded` or `userRateLimitExceeded`; 500/502/503/504; and transport errors or timeouts. Use `min(2^n s + U(0, 1000 ms), 32–64 s)` and cap the number of retries. Honor `Retry-After` if present, capped the same way.
17. Never retry: 400, 401, 404, 403 `dailyLimitExceeded`, `downloadQuotaExceeded`, `cannotDownloadFile`, `insufficientFilePermissions`, `forbidden`, `accessNotConfigured`/`SERVICE_DISABLED`, `API_KEY_INVALID`/`keyInvalid`, `API_KEY_SERVICE_BLOCKED`, or `dailyLimitExceededUnreg`.
18. Treat key and project errors (`API_KEY_INVALID`/`keyInvalid`/"API key not valid", `API_KEY_SERVICE_BLOCKED`, `SERVICE_DISABLED`/`accessNotConfigured`, `dailyLimitExceeded(Unreg)`) as fatal for the whole run, each with its own message. Treat per-file errors (404 or 403 on one item, `downloadQuotaExceeded`, `cannotDownloadFile`) as a skip or failure of that item only. A 404 or 403 on the root folder is fatal with the message "check that the link is correct and shared as Anyone with the link".
19. Do not depend on `thumbnailLink` or its `=sN` suffix. If it is ever used, fetch it without the API key or cookies, and refetch metadata if it has expired.
20. Keep a client-side rate limit of a few requests per second. The documented quota is in units (list = 100, get = 5 per call), and the real limits for anonymous access are egress and per-file download quotas.

## Prompt disagreements (candidate ADRs)

1. **`pageSize` default**: there is no single default. It is at most 100 for shared drives and the "entire list" for non-shared drives, with a maximum of 1000 (larger values coerced). ADR: always send `pageSize=1000`.
2. **Quota model**: Drive limits are now in *quota units per minute* (1,000,000 per project; 325,000 per user per project) plus 1 TB/day egress, with per-method costs (list 100, get 5, download 200). They are not "queries per minute". ADR: set the rate-limit defaults from this.
3. **`Retry-After`**: not in the Drive docs. The documented backoff is `min(2^n + rand(≤1000 ms), 32–64 s)`. ADR: honor `Retry-After` if present, but the formula above is the primary rule.
4. **Error shape**: the Drive docs show only the legacy `errors[]` shape. `status` and `details[].ErrorInfo` come from Google-wide error rules (AIP-193 and error_reason.proto) and are not documented for Drive. ADR: the parser accepts both, and every field is optional.
5. **Undocumented reasons**: `downloadQuotaExceeded`, `cannotDownloadFile`, `keyInvalid`/`API_KEY_INVALID`, `accessNotConfigured`/`SERVICE_DISABLED`, `API_KEY_SERVICE_BLOCKED`, and `forbidden` are **not** on the Drive "Resolve errors" page. ADR: match them by name as best-effort, and fall back to status-code classification.
6. **`size` on Google-native files**: `size` covers "blobs and Google Workspace editor files", so it can be present on Docs. Only `md5Checksum` and `sha*Checksum` are blob-only. Never infer "is a blob" from `size`; use `mimeType`.
7. **Backslash escaping in `q`**: undocumented (only `\'` is documented). ADR: validate IDs instead of escaping.
8. **`acknowledgeAbuse`**: useless for API-key callers, because abusive files "are only downloadable by the file owner".
9. **Public folders with only an API key**, **shared-drive public folders without `corpora`/`driveId`**, **child resource keys**, **`thumbnailLink` `=sN` and cookies**: the docs say nothing about these. The safe assumptions above apply, and a live check with a real key is needed before release.

## Sample JSON (for `respx` mocks)

Shapes follow the doc examples. Items marked *(assumed)* have no official example and are based
on the Google-wide error format plus community reports.

### `files.list` page (more pages follow)

```json
{
  "nextPageToken": "~!!~AI9FV7Q2exampleTokenPage2",
  "incompleteSearch": false,
  "files": [
    {
      "id": "1AbCdEfGhIjKlMnOpQrStUvWxYz012345",
      "name": "IMG_0001.JPG",
      "mimeType": "image/jpeg",
      "size": "3481223",
      "md5Checksum": "9e107d9d372bb6826bd81d3542a419d6",
      "modifiedTime": "2025-07-14T09:21:33.000Z",
      "webViewLink": "https://drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrStUvWxYz012345/view?usp=drivesdk",
      "thumbnailLink": "https://lh3.googleusercontent.com/drive-storage/AJQWtBexample=s220",
      "capabilities": {"canDownload": true},
      "imageMediaMetadata": {"width": 4032, "height": 3024, "rotation": 0}
    },
    {
      "id": "1ZyXwVuTsRqPoNmLkJiHgFeDcBa987654",
      "name": "Day 2",
      "mimeType": "application/vnd.google-apps.folder",
      "modifiedTime": "2025-07-15T18:02:10.000Z",
      "resourceKey": "0-AbCdEfGhIjKlMnOpQrSt",
      "webViewLink": "https://drive.google.com/drive/folders/1ZyXwVuTsRqPoNmLkJiHgFeDcBa987654?resourcekey=0-AbCdEfGhIjKlMnOpQrSt",
      "capabilities": {"canDownload": true}
    },
    {
      "id": "1NoDownloadExampleId000000000000",
      "name": "protected.png",
      "mimeType": "image/png",
      "size": "912004",
      "md5Checksum": "e4d909c290d0fb1ca068ffaddf22cbd0",
      "modifiedTime": "2025-07-15T18:05:00.000Z",
      "webViewLink": "https://drive.google.com/file/d/1NoDownloadExampleId000000000000/view?usp=drivesdk",
      "capabilities": {"canDownload": false}
    }
  ]
}
```

### Last page (short page, no `nextPageToken`)

```json
{
  "incompleteSearch": false,
  "files": []
}
```

### Shortcut item (no `size` or checksum)

```json
{
  "id": "1ShortcutIdExample00000000000000",
  "name": "IMG_0420.HEIC",
  "mimeType": "application/vnd.google-apps.shortcut",
  "modifiedTime": "2025-08-01T10:00:00.000Z",
  "webViewLink": "https://drive.google.com/file/d/1ShortcutIdExample00000000000000/view?usp=drivesdk",
  "shortcutDetails": {
    "targetId": "1TargetFileIdExample000000000000",
    "targetMimeType": "image/heic",
    "targetResourceKey": "0-TargetKeyExample12345"
  },
  "capabilities": {"canDownload": true}
}
```

### Google Doc item (no `md5Checksum`; `size` may be present)

```json
{
  "id": "1GoogleDocIdExample0000000000000",
  "name": "Trip notes",
  "mimeType": "application/vnd.google-apps.document",
  "size": "1024",
  "modifiedTime": "2025-06-30T12:00:00.000Z",
  "webViewLink": "https://docs.google.com/document/d/1GoogleDocIdExample0000000000000/edit?usp=drivesdk",
  "thumbnailLink": "https://docs.google.com/feeds/vt?gd=true&id=1GoogleDocIdExample0000000000000&v=1&s=AMedNnoAAAAA&sz=s220",
  "capabilities": {"canDownload": true}
}
```

### 403 `rateLimitExceeded` (verbatim shape from [Resolve errors]; retryable)

```json
{
  "error": {
    "errors": [
      {
        "domain": "usageLimits",
        "reason": "rateLimitExceeded",
        "message": "Rate Limit Exceeded"
      }
    ],
    "code": 403,
    "message": "Rate Limit Exceeded"
  }
}
```

### 429 `rateLimitExceeded` (verbatim shape from [Resolve errors]; retryable)

```json
{
  "error": {
    "errors": [
      {
        "domain": "usageLimits",
        "reason": "rateLimitExceeded",
        "message": "Rate Limit Exceeded"
      }
    ],
    "code": 429,
    "message": "Rate Limit Exceeded"
  }
}
```

### 403 `downloadQuotaExceeded` *(assumed; not in official docs; not retryable)*

```json
{
  "error": {
    "errors": [
      {
        "domain": "usageLimits",
        "reason": "downloadQuotaExceeded",
        "message": "The download quota for this file has been exceeded."
      }
    ],
    "code": 403,
    "message": "The download quota for this file has been exceeded."
  }
}
```

### 400 API key invalid *(assumed composite: legacy + AIP-193 ErrorInfo `API_KEY_INVALID`; fatal)*

```json
{
  "error": {
    "code": 400,
    "message": "API key not valid. Please pass a valid API key.",
    "errors": [
      {
        "message": "API key not valid. Please pass a valid API key.",
        "domain": "global",
        "reason": "badRequest"
      }
    ],
    "status": "INVALID_ARGUMENT",
    "details": [
      {
        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
        "reason": "API_KEY_INVALID",
        "domain": "googleapis.com",
        "metadata": {"service": "drive.googleapis.com"}
      }
    ]
  }
}
```

### 403 Drive API not enabled *(assumed composite: legacy `accessNotConfigured` + ErrorInfo `SERVICE_DISABLED`; fatal)*

```json
{
  "error": {
    "code": 403,
    "message": "Google Drive API has not been used in project 123456789 before or it is disabled.",
    "errors": [
      {
        "message": "Google Drive API has not been used in project 123456789 before or it is disabled.",
        "domain": "usageLimits",
        "reason": "accessNotConfigured",
        "extendedHelp": "https://console.developers.google.com"
      }
    ],
    "status": "PERMISSION_DENIED",
    "details": [
      {
        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
        "reason": "SERVICE_DISABLED",
        "domain": "googleapis.com",
        "metadata": {"consumer": "projects/123456789", "service": "drive.googleapis.com"}
      }
    ]
  }
}
```

### 404 `notFound` (shape from [Resolve errors], plus the optional `locationType`/`location` keys seen in practice *(assumed)*; not retryable)

Note that the doc's example itself is inconsistent: `errors[].message` reads `File not found {fileId}` and
`message` reads `File not found: {fileId}`. Do not match on message text.

```json
{
  "error": {
    "errors": [
      {
        "domain": "global",
        "reason": "notFound",
        "message": "File not found: 1AbCdEfGhIjKlMnOpQrStUvWxYz012345.",
        "locationType": "parameter",
        "location": "fileId"
      }
    ],
    "code": 404,
    "message": "File not found: 1AbCdEfGhIjKlMnOpQrStUvWxYz012345."
  }
}
```
