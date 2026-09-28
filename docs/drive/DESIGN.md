# Google Drive source: design

Status: **frozen for Phase 3** after design review iteration 1 (interfaces in
`src/photos_search/sources/base.py` and the additive `types.py` changes). Spec: `DRIVE_PROMPT.md`
§1, §2, §5b. Verified API facts: `docs/drive/API_NOTES.md` (where it contradicts the prompt,
API_NOTES wins). Current code: `docs/drive/RECON.md`. Decisions: ADR-024 to ADR-037 in
`docs/DECISIONS.md`. The review changelog is §18.

The single most important rule: **a local-only run executes today's code, byte for byte.** Every
Drive behaviour is behind "a `--drive` argument was given" (or `drive ls`, or `doctor`'s Drive
section). When no Drive source is present, no new code path runs except the cache migration
(§6), which adds columns and tables and changes no result.

---

## 1. Overview

```mermaid
flowchart LR
    subgraph sources["Sources"]
        LS["LocalSource<br/>(imageio.scan_images)"]
        DS["DriveSource<br/>(BFS traversal, sanitizer)"]
        DC["DriveClient<br/>(httpx, GET only, retry,<br/>rate limit, byte budget,<br/>circuit breaker)"]
        DS --> DC
    end
    LS -- "ImageRecord(abs path)" --> P1["index_records<br/>fetch=None (unchanged)"]
    DS -- "ImageRecord(drive:id,<br/>version_key)" --> P2["index_records<br/>fetch=DriveSource.fetch<br/>workers=drive concurrency<br/>decode_limit=settings.workers"]
    DC -- "FetchedBlob (bytes)" --> P2
    P1 --> IDX[("FaceIndex SQLite<br/>images/faces/refs<br/>+ drive_roots/drive_items")]
    P2 --> IDX
    DS -- "put_drive_items<br/>prune_drive_root" --> IDX
    IDX --> M["load_face_matrix + match_images<br/>(one gallery, all records)"]
    M --> R["write_reports<br/>(sources=None or ReportSources)"]
    M -- "local results" --> E1["export.export_results<br/>(unchanged)"]
    M -- "Drive results, per root" --> E2["export_drive.export_drive_results<br/>outputs/.drive/&lt;rootId&gt;.json"]
    E2 --> DC
```

A Drive file becomes an ordinary `ImageRecord` whose `path` is `Path("drive:<fileId>")`,
`mtime_ns = 0`, and a new trailing field `version_key` (`md5:<md5>` or
`size:<n>|modified:<t>`). Everything downstream of discovery (cache freshness, face matrix,
matcher, status rules) works on records and needs no Drive knowledge. Only three places learn about
bytes or Drive: the pipeline's optional `fetch` hook, the report writer's optional `sources`
argument, and the new `export_drive.py`.

## 2. Goals and non-goals

**Goals**
- `run --drive URL` (repeatable, combined with local inputs) lists a public folder or file with an
  API key only, streams images through the existing decode, detect, embed, cache and match
  pipeline, exports originals of `match`/`review` results under `outputs/{matched,_review}/drive/`,
  and reports them with `source_kind, source_id, web_link, error_reason`.
- Incremental: an unchanged Drive file is never downloaded again (same `drive:<id>`, same
  `version_key`, same fingerprint). A re-run of an unchanged folder costs only listing calls.
- `match` works offline from the cache (listing metadata is cached).
- Deleting or pruning exports happens only after a complete listing in this run.
- The API key never appears in a URL, a log, a report, the cache, an exception, or a repr.

**Non-goals**
- OAuth, service accounts, private folders, Google Photos, writing to Drive (read-only, GET only).
- Drive refs: `refs/` stays local (enrollment is unchanged).
- Exporting Google-native files (Docs, Sheets, ...) or using `files.export`.
- Windows path rules (the project targets macOS; POSIX rules plus APFS case-insensitivity).
- Resumable (Range) downloads in Phase 3 (a Phase 6 experiment).
- **Thumbnails in Phase 3.** The thumbnail fast path is a Phase 6 design only (§16.1, ADR-034);
  no thumbnail field, flag or method is part of the frozen interfaces.
- Proxies: the client ignores proxy and certificate environment variables (`trust_env=False`,
  §7.1).

## 3. Module and file plan

| File | Owner | New/changed | Responsibility |
|---|---|---|---|
| `src/photos_search/types.py` | architect | changed (additive) | `ImageRecord.version_key: str = ""`, `PipelineStats.n_fetch_failed: int = 0` (ADR-024, ADR-026) |
| `src/photos_search/sources/__init__.py` | architect | new | empty package docstring (imports nothing, so httpx is never loaded for local runs) |
| `src/photos_search/sources/base.py` | architect | new | all cross-module contracts (§4) |
| `src/photos_search/sources/local.py` | pipeline-engineer | new | `LocalSource` |
| `src/photos_search/sources/drive_url.py` | drive-engineer | new | `parse_drive_url` (§8) |
| `src/photos_search/sources/drive_names.py` | drive-engineer | new | `sanitize_component`, `collision_key`, `assign_names`, `assign_root_dirs` (§10) |
| `src/photos_search/sources/drive_client.py` | drive-engineer | new | `DriveClient`, `load_api_key`, error parsing and mapping (§7) |
| `src/photos_search/sources/drive.py` | drive-engineer | new | `resolve_link`, `DriveSource` (traversal §9, fetch adapter, `download_to`) |
| `src/photos_search/http_client.py` | drive-engineer | new | `TokenBucket`, `ByteBudget`, `RetryPolicy`, backoff, redirect hop helper, `build_httpx_client` (§7) |
| `src/photos_search/imageio.py` | vision-engineer | changed (additive) | `decode_bytes` (§4.6) |
| `src/photos_search/index.py` | pipeline-engineer | changed | migration (§6), `version_key` in freshness, `DriveIndexProtocol` methods, `clear()` also clears Drive tables |
| `src/photos_search/pipeline.py` | pipeline-engineer | changed | `fetch` and `decode_limit` keywords (§4.7) |
| `src/photos_search/export.py` | pipeline-engineer | changed (additive) | `write_reports(..., sources=None)` (§12) |
| `src/photos_search/export_drive.py` | pipeline-engineer | new | `export_drive_results`, per-root manifest (§11) |
| `src/photos_search/config.py` | pipeline-engineer | changed | `[drive]` table → `DriveSettings` (§13.3); `Settings` unchanged |
| `src/photos_search/cli.py` | pipeline-engineer | changed | `--drive*` options, `drive ls`, doctor section, `RedactingFilter`, `_fatal_types` (§13, §14) |
| `pyproject.toml`, `uv.lock` | env-engineer | changed | `uv add httpx python-dotenv`, `uv add --dev respx` |
| `tests/**` | test-engineer | new | §15 |
| `benchmarks/**` | perf-engineer | new | §16 |
| `README.md`, `docs/USAGE.md`, `.env.example` | docs-writer | changed/new | Phase 7 |

Import rules: `sources/base.py` imports only the stdlib and `photos_search.types`. `pipeline.py`,
`index.py`, `export.py`, `export_drive.py` import `sources.base` only. `cli.py` imports
`sources.drive*` **lazily inside the Drive branch**, so a local-only run never imports httpx or
dotenv (and a missing httpx cannot break local use).

## 4. Interfaces

All contracts live in [`src/photos_search/sources/base.py`](../../src/photos_search/sources/base.py).
Function signatures are frozen as callable Protocols there (`ParseDriveUrlFn`, `DecodeBytesFn`,
`ExportDriveResultsFn`, `AssignNamesFn`, `AssignRootDirsFn`, `ResolveLinkFn`, ...); each
implementation is checked against its Protocol with a one-line typed assignment in a test
(`_: ParseDriveUrlFn = parse_drive_url`), so pyright catches drift.

### 4.1 Records and items
- `ImageRecord(path, rel_path, size, mtime_ns, version_key="")` (types.py). Local records are
  exactly `imageio.scan_images` output. Drive: `DriveItem.to_record()` gives
  `ImageRecord(Path("drive:<id>"), "drive/<root dir>/<path>", size, 0, version_key)`.
- `SourceItem(kind, record, drive=None)` with properties `source_id`, `display_path`,
  `version_key` (always `record.version_key`: `""` for local, like the cache), `size`,
  `web_link`, `mime_type`, `extension`.
- `DriveItem` (with `skip_reason` for reported skips and `expected_size = size or None`),
  `DriveRoot`, `DriveLink`, `DriveFileMeta`, `DrivePage`, `SkippedItem`, `ListingError`,
  `ListingResult`, `CachedDriveRoot`, `KeyCheck`.
- Helpers: `drive_source_id`, `is_drive_source_id`, `is_drive_record`, `file_id_of`,
  `short_id`, `drive_version_key`, `is_valid_drive_id`, `is_valid_resource_key`.

### 4.2 Sources
```python
class Source(Protocol):
    kind: SourceKind            # property
    label: str                  # property, log-safe
    def discover(self) -> Iterator[SourceItem]: ...
    listing: ListingResult      # property; RuntimeError before discover() is exhausted/closed
    fetch: FetchFn | None       # property; None = path-based decode (today's code)

# sources/local.py (pipeline-engineer)
class LocalSource:
    def __init__(self, root: Path) -> None: ...
    def records(self) -> list[ImageRecord]: ...   # == imageio.scan_images(root), same exceptions
    # discover() yields SourceItem(SourceKind.LOCAL, rec) for rec in records();
    # listing == ListingResult(complete=True, listing_id="local", n_images=len(records))
    # fetch is None; label == str(root)

# sources/drive.py (drive-engineer)
def resolve_link(client: DriveClientProtocol, link: DriveLink, /) -> DriveFileMeta: ...

class DriveSource:   # satisfies DriveSourceProtocol
    def __init__(self, link: DriveLink, client: DriveClientProtocol, settings: DriveSettings,
                 *, root_meta: DriveFileMeta, dir_name: str,
                 cancel: threading.Event | None = None) -> None: ...
    root: DriveRoot                                  # property, built at construction
    def discover(self) -> Iterator[SourceItem]: ... # §9 (no root files.get: root_meta given)
    listing: ListingResult                           # property
    items: Mapping[str, DriveItem]                   # property, indexable items by source_id
    reported_skips: Mapping[str, DriveItem]          # property, too_large / cannot_download
    fetch: FetchFn                                   # property -> self._fetch (§4.7, §7.7)
    fetch_failures: Mapping[str, FetchError]         # property, by source_id
    def download_to(self, item: DriveItem, dest: Path) -> int: ...  # DriveDownloader
```
The CLI resolves **all** roots first (`resolve_link`), dedupes them by resolved id, computes
`assign_root_dirs([(id, name) ...])`, and only then constructs the sources, so no path depends on
the order of `--drive` flags (ADR-037).

### 4.3 Drive client (drive-engineer, `sources/drive_client.py`)
```python
def load_api_key(*, environ: Mapping[str, str] | None = None,
                 dotenv_path: Path | None = None) -> ApiKeyLookup: ...

class DriveClient:   # satisfies DriveClientProtocol
    def __init__(self, api_key: SecretStr, settings: DriveSettings, *, version: str,
                 cancel: threading.Event | None = None,
                 transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 rng: random.Random | None = None) -> None: ...
    breaker: CircuitBreaker                                              # property (§7.7)
    def get_metadata(self, file_id: str, *,
                     resource_keys: Mapping[str, str] | None = None) -> DriveFileMeta: ...
    def list_children(self, folder_id: str, *,
                      resource_keys: Mapping[str, str] | None = None) -> Iterator[DrivePage]: ...
    def download_to(self, file_id: str, dest: Path, *, expected_size: int | None,
                    md5: str | None, resource_keys: Mapping[str, str] | None = None) -> int: ...
    def download_bytes(self, file_id: str, *, expected_size: int | None, md5: str | None,
                       resource_keys: Mapping[str, str] | None = None) -> FetchedBlob: ...
    def validate_key(self) -> KeyCheck: ...
    def close(self) -> None: ...          # also __enter__/__exit__; __repr__ never shows the key
```
Callers always pass `expected_size=item.expected_size` (`size or None`; Drive `size = 0` means
unknown).

### 4.4 URL and names (drive-engineer)
```python
def parse_drive_url(value: str, /) -> DriveLink: ...                          # §8
def sanitize_component(name: str, /) -> str: ...                              # §10.2 steps 1-7
def collision_key(name: str, /) -> str: ...        # NFC(casefold(NFC(name)))
def assign_names(entries: Sequence[tuple[str, str]], /) -> dict[str, str]: ... # §10.2 step 8
def assign_root_dirs(roots: Sequence[tuple[str, str]], /) -> dict[str, str]: ...  # §10.1
```

### 4.5 Index (pipeline-engineer, `index.FaceIndex` implements `DriveIndexProtocol`)
```python
def put_drive_items(self, root: DriveRoot, items: Sequence[DriveItem],
                    listing: ListingResult) -> None: ...
def load_drive_root(self, root_id: str) -> CachedDriveRoot | None: ...
def load_drive_items(self, root_id: str) -> list[DriveItem]: ...
def prune_drive_root(self, root_id: str, present_ids: Collection[str]) -> int: ...
```
`split_fresh` semantics for Drive: a record is fresh iff an `images` row exists with
`abs_path = 'drive:<id>'`, the bound fingerprint, `size = record.size`, `mtime_ns = 0` and
`version_key = record.version_key`. For local records `version_key` is `''` on both sides, so
local freshness is exactly (abs_path, fingerprint, size, mtime_ns) as today.
`load_face_matrix` must accept duplicate `abs_path`s in one call (the same Drive file listed
under two roots, ADR-035); the `want` table is keyed by position, so it already does (add a test).
`types.IndexProtocol` is **not** extended (existing fakes keep satisfying it).

### 4.6 Bytes decoding (vision-engineer, `imageio.py`)
```python
def decode_bytes(record: ImageRecord, data: bytes, max_side: int, *,
                 suffix: str | None = None) -> DecodeResult: ...
```
- Refactor `_decode(path, max_side)` into a shared core `_decode_opened(open_fn, n_bytes, suffix,
  max_side)` so both entry points run the same statements. `decode_image`/`load_bgr` keep their
  exact behaviour and messages.
- `len(data) == 0` → `DecodeFailure(record, "ValueError: empty file")` (same text as the stat
  check). `Image.open(io.BytesIO(data))`.
- The MPO draft rule uses `suffix` (default `PurePosixPath(record.rel_path).suffix`), lower-cased,
  exactly like `path.suffix.lower()` today. The sanitizer (§10.2) guarantees the suffix of a
  sanitized name equals the raw one whenever the raw suffix is in `IMAGE_EXTENSIONS`.
- Acceptance: for every fixture format (JPEG, MPO as `.jpg` and `.mpo`, PNG, WebP, BMP, HEIC,
  AVIF, TIFF incl. LAB and float, GIF with transparency, EXIF orientations 1–8, empty file,
  corrupt file, over-limit pixels) `decode_bytes(rec, path.read_bytes(), m)` equals
  `decode_image(rec, m)`: same type, same `error` text, `np.array_equal` pixels, same
  `scale`/`orig_*`.

### 4.7 Pipeline hook (pipeline-engineer, `pipeline.py`)
```python
def index_records(records, engine, index, *, max_side, workers, batch_size,
                  progress=None, stop_event=None,
                  fetch: FetchFn | None = None,
                  decode_limit: int | None = None) -> PipelineStats: ...
```
- `fetch is None`: exactly today's code (`decode_limit` is ignored; the same functions are
  called; queue sizes and `stage_s` keys unchanged).
- `fetch` set, `decode_limit` defaults to `workers` (the CLI passes `max(1, settings.workers)`).
  Every place that calls `_safe_decode(record, max_side)` calls `_safe_load(record, max_side,
  fetch, decode_sem)` instead, where `decode_sem = threading.BoundedSemaphore(decode_limit)` is
  created per call:
  ```python
  try:
      blob = fetch(record)                      # network; may block on token/budget
  except FetchError as exc:
      return _FetchFailed(record, exc)          # pipeline-internal type
  with blob:                                    # releases the byte reservation after decode
      if not _acquire_polling(decode_sem, stop):   # acquire(timeout=POLL_S) until stop
          return _FetchFailed(record, FetchError("cancelled", "cancelled", suppressed=True))
      try:
          return decode_bytes(record, blob.data, max_side)
      except Exception as exc:                  # defensive; decode_bytes never raises
          return DecodeFailure(record, _err(exc))
      finally:
          decode_sem.release()
  ```
- **Threaded path.** `_FetchFailed` travels through `decoded_q` like a decode result. The
  inference thread logs `WARNING "<rel_path>: <message>"` (DEBUG when `exc.suppressed`),
  increments `n_fetch_failed`, advances progress by one, and **does not** pass it to the batcher
  or the writer: fetch failures are never cached, so the file is retried next run (ADR-026).
- **Sequential path (`workers == 0`).** The main-thread loop calls `_safe_load` with a
  `BoundedSemaphore(1)` and handles `_FetchFailed` inline with the same log, counter and progress
  rules; it is never given to `_process_decoded`.
- Fetch mode queue bounds: `decoded_q(maxsize = 2 * decode_limit)` and `inflight =
  Semaphore(workers + 2 * decode_limit)` (downloads in flight plus decoded images waiting), so
  decoded memory no longer scales with download concurrency. `stage_s` gains `"fetch"` only in
  fetch mode.
- Any exception from `fetch` other than `FetchError` goes through the existing `_fail` path
  (`PipelineError`); `KeyboardInterrupt` in a worker is a stop, as today.
- Tests may monkeypatch `photos_search.pipeline.decode_bytes` like `decode_image`.

**Overlap and memory.** The Drive call runs with `workers = drive.concurrency` pool threads (or
0 when `settings.workers == 0`). Up to `concurrency` downloads are in flight while at most
`decode_limit` of the downloaded files decode at once (the same decode parallelism, and thus the
same peak decode memory, as a local run) and the inference thread embeds earlier images. Raw
bytes are bounded by the client's `ByteBudget` (default 512 MB): `download_bytes` reserves the
file size before the first byte, and the reservation is released only by `blob.close()` after
decode, so files waiting for the decode semaphore stay inside the budget. Worst-case Drive RSS ≈
512 MB of bytes + the local-run decode peak (`decode_limit` concurrent full-resolution decodes,
large ones still serialized by `_LARGE_DECODE_SEM`) + `2 * decode_limit` decoded images (≈ 11 MB
each at `max_side` 1920, ≈ 180 MB at 8) + model memory. Local and Drive are indexed in two
sequential calls (local first), so the local call is untouched; overlapping the two calls is a
Phase 6 experiment.

### 4.8 Reports and export
```python
# export.py (additive keyword)
def write_reports(results, outputs, *, model_fingerprint, settings_summary,
                  sources: ReportSources | None = None) -> tuple[Path, Path]: ...
# export_drive.py (new), matches ExportDriveResultsFn
def export_drive_results(results: Sequence[ImageResult], items: Mapping[str, DriveItem],
                         root: DriveRoot, outputs: Path, *,
                         downloader: DriveDownloader | None, listing_complete: bool,
                         mode: str, prune: bool = False) -> DriveExportStats: ...
def read_drive_manifest(outputs: Path, root: DriveRoot) -> dict[str, Any] | None: ...
```

### 4.9 Errors and secrets
`DriveError(reason, message=None, *, status=None, scope=None)` and subclasses
`DriveConfigError`, `DriveAccessError`, `DriveDownloadError`, `DriveRateLimitError`,
`DriveNetworkError`, `DriveCancelled`, `DriveCircuitOpen(first)`; `CircuitBreaker`;
`DriveUrlError(ValueError)`; `FetchError(reason, message, *, suppressed=False)`. `SecretStr`,
`register_secret`, `redact`, `RedactingFilter`, `ApiKeyLookup`. Every message is passed through
`redact` in the constructor.

## 5. Data flow per command

Common to all Drive branches:
1. `--drive` values are parsed first (`DriveUrlError` → exit 1).
2. `drive_settings = config.load_drive_settings(overrides, config_path=...)`.
3. `lookup = load_api_key()`. A missing key raises `DriveConfigError(MISSING_KEY)` → exit 1
   before anything is written.
4. `RedactingFilter` is installed on every root-logger handler (§14).
5. One `threading.Event` (`stop`) is shared by the client (`cancel`), the sources and
   `index_records(stop_event=stop)`.
6. One `DriveClient` (hence one `CircuitBreaker`) serves every root of the command.

### 5.1 `run`
Without `--drive`: **unchanged** (RECON §2.1).

With `--drive`:
1. Settings (unchanged `Settings`, logged as today) plus `DriveSettings`, logged at INFO as
   `drive settings: {...}` (no key).
2. **Resolve roots.** For each link: `resolve_link(client, link)`; any error → exit 1 with
   `photos-search: <canonical url>: <message>`, nothing written. Dedupe by resolved id (WARNING
   `--drive <url> is the same folder as <url>; ignored`). `dirs = assign_root_dirs(...)`.
   Construct one `DriveSource` per root, in ascending `root_id` order (every later step iterates
   in that order).
3. Local scan: `LocalSource(settings.inputs).records()`. If `inputs` was **not** set explicitly
   (CLI or toml) and the directory does not exist: INFO `no local inputs folder (<path>);
   scanning Google Drive only`, local records = []. If it was explicit and missing: fatal as
   today (ADR-032). If any local `rel_path` starts with `drive/` (casefold): one WARNING (§11.5).
4. **Discovery**, per root: `list(source.discover())`, then `index.put_drive_items(root,
   [*items, *reported_skips], listing)`. If `listing.complete` and it has items:
   `index.prune_drive_root(root_id, ids)` (ids of items and reported skips); otherwise INFO
   `Drive cache prune skipped for <label>: listing incomplete (<reasons>)`. A RUN-scope error
   during discovery (key, quota, offline) aborts with exit 1 before anything is written.
5. Empty rule: if local + Drive records are both empty → WARNING, keep previous outputs, exit 0
   (ADR-023 rule 1 generalized).
6. Engine-free check (ADR-020) over refs + local + Drive records (Drive records deduplicated by
   `source_id`).
7. Gallery (unchanged). `prune_missing(settings.inputs, local)` only when local records exist
   (unchanged call).
8. `index_records(local, ...)` exactly as today, then `index_records(drive_unique, ...,
   workers=drive_workers, fetch=multi_root_fetch, decode_limit=max(1, settings.workers))`.
   `drive_unique` is the Drive records deduplicated by `source_id` (the first root in `root_id`
   order owns the fetch); `multi_root_fetch` dispatches to the owning `DriveSource.fetch`.
   Ctrl+C → exit 130 before reports, as today.
9. **Breaker check.** If `client.breaker.is_open`: one ERROR line `Google Drive: <message>; N
   files were not downloaded (see report.csv)`. The run still writes reports and local exports
   (steps 10–12) and then exits 1 (ADR-036).
10. Match: `load_face_matrix(local + drive_all)` → `match_images` (one gallery). `drive_all`
    keeps one record per (root, item); cross-root duplicates share cache rows.
11. Reports: `write_reports(results + skipped_rows, ..., sources=ReportSources(...))` (§12).
    `fetch_failures` from all sources are merged into one map by `source_id` (disjoint by
    construction, since each file is fetched by exactly one source). Every Drive row of that
    file, in any root, takes its `error_reason` and message from that map.
12. Exports:
    - `export_results(local_results, ...)` unchanged. In a Drive run where the local scan
      produced **0** records the call is skipped entirely, so no misleading "keeping N previous
      exports" warning appears. Local-only runs are unaffected.
    - Then per root, `export_drive_results(root_results, source.items, root, outputs,
      downloader=source, listing_complete=listing.complete, mode=settings.export_mode,
      prune=settings.prune_exports)`.
    - If `export_mode != "copy"`: one WARNING per run before the first root (ADR-028).
13. Summary: existing lines, plus one line per root (§13.5). Exit codes: 0 (incomplete listings
    and per-file failures only warn), 1 fatal or breaker open, 130 Ctrl+C.

### 5.2 `scan`
Without `--drive`: unchanged. With `--drive`: steps 1–4, 7 (local prune) and 8–9 of `run` (the
local part only when local records exist; the empty-scan rule applies to the union). No match, no
export, no report. Exit 1 if the breaker opened.

### 5.3 `match`
Without `--drive`: unchanged (Drive rows in the cache are never loaded).
With `--drive URL...` (explicit, ADR-032):
1. Parse URLs (no network). For each root (ascending id): `index.load_drive_root(id)`; missing →
   exit 1 `no cached listing for <url>; run 'photos-search scan --drive <url>' first`. Links whose
   id was a shortcut are looked up by the cached resolved id when the link id is unknown
   (`drive_roots.link_ids`, §6).
2. Records = `load_drive_items(id)`, the merged view of the last listing and the last complete
   listing (§6). Items with `skip_reason` become report-only error rows. Local inputs are scanned
   as today (same "not explicit and missing → Drive only" rule).
3. `load_face_matrix` → `match_images`; Drive items not fresh become `error`/`not_indexed` as
   local ones do (ADR-012). Never decodes, never lists, never prunes.
4. Reports with `from_cache=True` summaries.
5. Local export unchanged (skipped when local records are 0, as in `run`). Drive export: if a key
   is configured, a `DriveClient` is created and passed as downloader (only files that need a new
   export are downloaded); otherwise `downloader=None`. `listing_complete=False` always (no
   listing in this run), so there is **no Drive cleanup** in `match`. Moves of our own files are
   still allowed (§11.2). Wanted exports that cannot be downloaded (no key, or breaker open) are
   counted as `report_only`, with one WARNING per root: `N Drive results were not exported
   (offline or no API key); run 'photos-search run --drive <url>' to export them`. `match` exits
   0 in that case: exporting is best-effort there.

### 5.4 `drive ls URL`
Read-only: no cache, no outputs, no engine. Parses the URL, loads the key, resolves the root,
exhausts `discover()`, and prints: root name, kind, canonical URL, folders, entries, images,
total image bytes, skipped items per reason (and up to 20 examples with `--verbose`), listing
errors, and completeness with reasons. `--json` prints the same as JSON. Options:
`--drive-max-files`, `--drive-max-depth`, `--drive-timeout`, `--drive-concurrency`. Exit 0 when
complete, 2 when incomplete, 1 on a fatal error.

### 5.5 `doctor`
Unchanged sections, then a `Drive` section (§13.4). The Drive section never changes the exit code.

## 6. Cache migration

**Revision, not version (ADR-025).** `SCHEMA_VERSION` stays `1` (it is locked by tests and means
"readers older than this cannot use the file"). A new `meta` key `schema_revision` tracks
additive, backward-compatible migrations. Old binaries keep working on a migrated file: they
never read the new columns or tables, and their `INSERT`s name their columns, so `version_key`
defaults to `''`.

`index.SCHEMA_REVISION = 1`. On **every** open (including `create=False`, the `match` path, and
`:memory:`): pragmas, then `_DDL` when `create` is true, then the existing `schema_version` check
(a stored version > 1 still raises `CacheError` **before** any migration statement runs), then
the migration, inside one `BEGIN IMMEDIATE` transaction:

```sql
-- read: SELECT value FROM meta WHERE key = 'schema_revision'   (absent = 0)
-- revision 0 -> 1 (run only when the stored revision < 1)
-- guard: only if PRAGMA table_info(images) has no 'version_key' column
ALTER TABLE images ADD COLUMN version_key TEXT NOT NULL DEFAULT '';

CREATE TABLE IF NOT EXISTS drive_roots (
    root_id                  TEXT PRIMARY KEY,
    kind                     TEXT NOT NULL CHECK (kind IN ('folder', 'file')),
    name                     TEXT NOT NULL,
    dir_name                 TEXT NOT NULL,
    resource_key             TEXT,
    url                      TEXT NOT NULL,
    link_ids                 TEXT NOT NULL DEFAULT '',  -- space-separated link ids resolved here
    drive_id                 TEXT,
    last_listing_id          TEXT,
    last_listed_at           REAL,
    last_complete_listing_id TEXT,
    last_complete_listing_at REAL
);
CREATE TABLE IF NOT EXISTS drive_items (
    root_id             TEXT    NOT NULL REFERENCES drive_roots (root_id) ON DELETE CASCADE,
    file_id             TEXT    NOT NULL,
    source_id           TEXT    NOT NULL,   -- 'drive:' || file_id  (= images.abs_path)
    name                TEXT    NOT NULL,   -- raw Drive name
    drive_path          TEXT    NOT NULL,   -- raw display path (ambiguous by design)
    rel_path            TEXT    NOT NULL,   -- sanitized report/export key
    mime_type           TEXT    NOT NULL,
    size                INTEGER NOT NULL,
    md5                 TEXT,
    modified_time       TEXT    NOT NULL,
    version_key         TEXT    NOT NULL,
    resource_key        TEXT,
    web_link            TEXT    NOT NULL DEFAULT '',
    skip_reason         TEXT,               -- NULL, 'too_large' or 'cannot_download'
    listing_id          TEXT    NOT NULL,   -- last listing that saw this item
    complete_listing_id TEXT,               -- last COMPLETE listing that saw it
    seen_at             REAL    NOT NULL,
    PRIMARY KEY (root_id, file_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS drive_items_source ON drive_items (source_id);
CREATE INDEX IF NOT EXISTS drive_items_listing ON drive_items (root_id, listing_id);
CREATE INDEX IF NOT EXISTS drive_items_complete ON drive_items (root_id, complete_listing_id);

INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_revision', '1');
```

- Use individual `execute` calls (not `executescript`, which commits implicitly). Any error rolls
  back the whole migration → `CacheError("cannot migrate cache ...")`. Re-running is a no-op
  (revision check + column guard + `IF NOT EXISTS`), and two processes serialize on
  `BEGIN IMMEDIATE`.
- A new database runs the unchanged v1 `_DDL` and then the same migration, so there is one code
  path. A stored revision greater than `SCHEMA_REVISION` is accepted (revisions are additive by
  definition).
- Per-connection temp table: `want (pos INTEGER PRIMARY KEY, abs_path TEXT NOT NULL, size INTEGER
  NOT NULL, mtime_ns INTEGER NOT NULL, version_key TEXT NOT NULL DEFAULT '')`.
- `_JOIN_IMAGES` adds `AND images.version_key = want.version_key`; `_JOIN_REFS` is unchanged.
  `put_many` writes `version_key`. No query uses `SELECT *` (verified), so the new column cannot
  shift any result tuple.
- `prune_missing(root, present)` is unchanged: its prefix is `str(root.absolute()) + os.sep`,
  which starts with `/`; `drive:` ids never start with `/`, so Drive rows can never match
  (add a test with a root of `/`).
- **`put_drive_items`.** Upserts the root: `last_listing_id` and `last_listed_at` always;
  `last_complete_listing_id` and `last_complete_listing_at` only when the listing is complete;
  `link_ids` gains the link id. Upserts every item with `listing_id = L`, and
  `complete_listing_id = L` only when complete (otherwise it keeps its previous value). Never
  deletes.
- **`load_drive_items` (offline `match`) returns the merged view, decided in review.** It takes
  the rows with `listing_id = last_listing_id`, plus the rows with `complete_listing_id =
  last_complete_listing_id`, one row per `file_id`. Rows always carry the newest metadata,
  because upserts overwrite. When two different files have casefold-equal `rel_path`s, the
  last-listing row wins and the older one is omitted. Result: an incomplete listing never hides
  files that the last complete listing saw.
- **`run` always uses the current listing** (it lists, so it never needs the merge).
- `prune_drive_root(root_id, present_ids)`: empty `present_ids` → WARNING, 0. Otherwise delete
  `drive_items` rows of the root whose id is not present, then delete `images` rows (all
  fingerprints; faces cascade) for those `drive:<id>` that no `drive_items` row of any root still
  references. One transaction. Callers invoke it only after a complete listing.
- `clear()` additionally deletes `drive_items` and `drive_roots` (other people's file names are
  personal data; ADR-025). `stats()` is unchanged.

Drive freshness = same `drive:<id>` + same `version_key` + same fingerprint (`size` is implied
by `version_key`, `mtime_ns` is always 0). A rename or a move inside Drive changes `rel_path` but
not the version key, so it re-uses the cached embeddings without a download.

## 7. Drive client

### 7.1 Transport
- One `httpx.Client` per command: `timeout=httpx.Timeout(settings.timeout_s,
  connect=settings.connect_timeout_s)`, `limits=httpx.Limits(max_connections=concurrency,
  max_keepalive_connections=concurrency)`, `follow_redirects=False`, **`verify=True`** (httpx's
  certifi bundle), **`trust_env=False`** (proxy variables, `.netrc` and `SSL_CERT_*` from the
  environment are ignored, so nothing outside the code decides where the key goes; users who
  need a proxy are out of scope for Phase 3), `http2=False` (Phase 6 experiment). Default headers
  are `User-Agent: photos-search/<__version__>` and `Accept: application/json` only.
- **The API key is set per request, never as a client default header.** One internal
  `_api_get(path, params, resource_keys, stream)` builds the URL from `DRIVE_API_BASE`, asserts
  `url.scheme == "https"` and `url.host == DRIVE_API_HOST` using `httpx.URL`, and only then adds
  `X-Goog-Api-Key` (from `SecretStr.get_secret_value()`) and `X-Goog-Drive-Resource-Keys`.
  `_api_get` is the only place that reads the secret. No other HTTP verb is reachable; a test
  records every request method.
- **Redirects** (e.g. `alt=media` answering 301/302/303/307/308) go through a separate
  `_redirect_get(url)` path that never adds the key or resource-key headers (not even for a hop
  back to googleapis.com). It allows at most 5 hops. `Location` is resolved against the response
  URL (`response.url.join(location)`, so relative locations work) and parsed with `httpx.URL`.
  The next hop must use scheme `https`, the default port, no userinfo, and a host equal to or
  ending in `.googleusercontent.com`. Any violation raises `bad_response` (item scope) with
  nothing fetched. Each hop takes a rate-limit token.
- `logging.getLogger("httpx")` and `"httpcore"` are set to WARNING when the client is created
  (httpx logs request lines at INFO).
- Request parameters: always `supportsAllDrives=true`; list also `includeItemsFromAllDrives=true`,
  `pageSize=1000`, `fields=LIST_FIELDS`, `q="'<id>' in parents and trashed = false"` with the id
  validated by `is_valid_drive_id` (never interpolate anything else). Never `corpora`, `driveId`,
  `acknowledgeAbuse`, or `key=`.
- Resource keys: header `X-Goog-Drive-Resource-Keys: id1/key1,id2/key2` (pairs sorted by id). The
  root's key from the link when listing or getting the root; a folder's own `resourceKey` when
  listing it; an item's own key when downloading it; `targetId/targetResourceKey` for shortcut
  targets.
- Every request, including list and get, is streamed (`client.stream`), so the cancel event and a
  per-request wall deadline (`2 × timeout_s` for list/get bodies) are checked between chunks.

### 7.2 Retry policy (ADR-031)
- Retried (up to `max_attempts` total tries): HTTP 429; 403 with reason `rateLimitExceeded` or
  `userRateLimitExceeded` (or ErrorInfo `RATE_LIMIT_EXCEEDED`); 500, 502, 503, 504; transport
  errors (`httpx.TransportError`: connect, read, write, pool, remote protocol) and timeouts; and,
  for downloads, `truncated` and `md5_mismatch` (the whole file is fetched again).
- Delay before retry `n` (n = 0, 1, ...): Google's documented formula
  `min(2**n + U(0, 1.0), max_backoff_s)` seconds. If the response has `Retry-After`
  (delta-seconds or HTTP date), the delay is `min(max(retry_after, 0), max_backoff_s)`.
- Waiting uses `cancel.wait(delay)` (not `time.sleep`), so Ctrl+C interrupts it
  (`DriveCancelled`).
- Everything else is not retried (API_NOTES checklist 17).
- After the retries, a RUN-scope error trips the circuit breaker (§7.7).

### 7.3 Error mapping

Classification reads `error.code`, `error.message`, `error.errors[].reason`, `error.status`,
and every `error.details[]` item whose `@type` ends with `google.rpc.ErrorInfo` (all optional; a
non-JSON body is allowed). First match wins, top to bottom:

| Condition | Reason | Client retries? | Scope | User message (`USER_MESSAGES`) |
|---|---|---|---|---|
| no key found | `missing_key` | no | run | no Google Drive API key configured; set PHOTOS_SEARCH_DRIVE_API_KEY ... |
| ErrorInfo `API_KEY_INVALID`, reason `keyInvalid`, or message contains "API key not valid" | `invalid_key` | no | run | the Google Drive API key is not valid ... |
| ErrorInfo `SERVICE_DISABLED`, reason `accessNotConfigured` | `api_not_enabled` | no | run | the Google Drive API is not enabled for the key's Cloud project ... |
| ErrorInfo `API_KEY_SERVICE_BLOCKED`, `API_KEY_HTTP_REFERRER_BLOCKED`, `API_KEY_IP_ADDRESS_BLOCKED` | `key_restricted` | no | run | the API key is restricted and does not allow the Google Drive API ... |
| reason `dailyLimitExceeded`, `dailyLimitExceededUnreg` | `daily_limit` | no | run | the daily Google API quota ... is used up |
| 429, or 403 with `rateLimitExceeded`/`userRateLimitExceeded`/`RATE_LIMIT_EXCEEDED` | `rate_limited` | **yes** | **run** (after retries) | Google Drive kept rate-limiting requests after several retries ... |
| reason `downloadQuotaExceeded` | `download_quota_exceeded` | no | item | Google's download quota for this file is exceeded; try again in a few hours |
| reason `cannotDownloadFile`, or listing `canDownload == false` | `download_disabled` | no | item | the owner has disabled downloads for this file |
| 404 (any reason) | `not_found` | no | item (root: **root**) | not found: check that the link is correct and shared as 'Anyone with the link' |
| 401, other 403 (`insufficientFilePermissions`, `forbidden`, `appNotAuthorizedToFile`, `domainPolicy`) | `forbidden` | no | item (root: **root**) | access denied: the item is not shared as 'Anyone with the link' |
| 500/502/503/504 | `server_error` | **yes** | item | Google Drive returned server errors after several retries |
| other 400 | `bad_request` | no | root for list/get of a root, else item | Google Drive rejected the request (HTTP 400) |
| `httpx.TimeoutException` | `timeout` | **yes** | item | Google Drive did not respond in time (raise --drive-timeout) |
| other `httpx.TransportError` | `network` | **yes** | **run** (after retries) | cannot reach Google Drive (offline or DNS/connection failure) |
| body larger than `max_file_bytes` or `size` over the cap | `too_large` | no | item | the file is larger than the per-file download limit |
| fewer bytes than `size` | `truncated` | **yes** | item | the download ended early ... |
| md5 differs from `md5Checksum` | `md5_mismatch` | **yes** | item | the downloaded bytes do not match Drive's md5Checksum |
| unparseable JSON on a 2xx list/get, or a disallowed redirect | `bad_response` | no | item | Google Drive sent a response that could not be understood |
| cancel event set | `cancelled` | no | item | cancelled |
| breaker open | reason of the first error | no network call | run | message of the first error (`DriveCircuitOpen`) |

Class per reason: `DriveConfigError` (missing/invalid key, api_not_enabled, key_restricted,
daily_limit), `DriveAccessError` (not_found, forbidden), `DriveDownloadError` (download_disabled,
download_quota_exceeded, too_large, truncated, md5_mismatch), `DriveRateLimitError`
(rate_limited, server_error), `DriveNetworkError` (network, timeout), `DriveCancelled`,
`DriveCircuitOpen`. `bad_request`/`bad_response` use the base `DriveError`. The CLI prints
`photos-search: <label>: <message>` for scope run/root and exits 1. Console and log messages add
the HTTP status in parentheses when known, never the URL query string.

### 7.4 Rate limit, concurrency, byte budget (`http_client.py`)
- `TokenBucket(rate_per_s=10, burst=10)`: one per client, shared by all threads, lock-protected,
  `acquire(cancel)` waits in slices of ≤ 0.1 s. Every HTTP request (including retries and
  redirect hops) takes one token. Quota math (API_NOTES §9): 10 req/s × 100 units = 60,000
  units/min, well under 325,000 per user per project.
- `threading.BoundedSemaphore(concurrency)`: at most `concurrency` requests in flight.
- `ByteBudget(inflight_bytes=512 MB)`: `reserve(n, cancel) -> Callable[[], None]` (a release
  function), a `Condition`-based counter; waits (polling cancel) while `used + n > total`.
  `download_bytes` reserves `expected_size` if known, else `max_file_bytes`, then shrinks the
  reservation to the actual length after the download. `n > total` cannot happen because
  `max_file_mb ≤ inflight_mb` (validated).
- `download_to` (export) streams to disk and reserves nothing (only a 1 MiB chunk buffer).

### 7.5 Downloads
`GET /files/<id>?alt=media&supportsAllDrives=true` streamed with `iter_bytes(1 MiB)`:
- If `expected_size` > `max_file_bytes` → `too_large` before the request. During the stream, more
  than `max_file_bytes` bytes, or more than `expected_size` bytes → abort (`too_large` /
  `truncated` respectively; the latter means Drive's size is wrong, not retried more than once).
- md5 is computed incrementally (`hashlib.md5(usedforsecurity=False)`); size and md5 are checked
  at the end.
- `download_to` opens `dest` with `os.open(dest, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW,
  0o644)`, so an existing file or symlink is never written through. It then `flush`es,
  `os.fsync`s, and returns the byte count; the caller renames.
- The cancel event is checked between chunks.

### 7.6 Cancellation, shutdown and timeouts (ADR-016)
Every blocking step (token, semaphore, byte budget, decode semaphore, backoff wait, chunk loop)
polls the shared `stop` event. One blocking socket operation is bounded by `connect ≤ 5 s`
(`connect_timeout_s = min(5, timeout_s)`, TLS included) or `read ≤ timeout_s ≤ 20 s`, so the
longest uninterruptible network step is `MAX_BLOCKING_S = 25 s`, below `pipeline.JOIN_TIMEOUT_S =
30`. A cancelled download raises `DriveCancelled`, which the fetch adapter turns into a suppressed
`FetchError("cancelled", ...)`; the pipeline is already stopping and discards it.

**DNS note.** Name resolution (`getaddrinfo`) is blocking and not covered by httpx timeouts. On
macOS a failing resolver usually gives up within 5–30 s. If a DNS stall outlasts the join
deadline, ADR-016's existing behaviour applies: the main thread stops waiting after 30 s, logs,
and the daemon pool threads end with the process. No partial file is left in `outputs/`, because
analysis downloads are in memory and export temp files are removed by the next run's sweep
(§11.2).

### 7.7 Circuit breaker (ADR-036)
- One `CircuitBreaker` per `DriveClient`, shared by every root, the index phase and the export
  phase. The client calls `breaker.check()` before every request (open → `DriveCircuitOpen`, no
  network) and `breaker.trip(err)` right before raising any RUN-scope `DriveError`: invalid or
  missing key, API disabled, key restricted, daily limit, `rate_limited` after retries, `network`
  after retries.
- **Discovery**: RUN-scope errors propagate; the command exits 1 before anything is written.
- **Indexing**: the fetch adapter maps `DriveCircuitOpen` to `FetchError(reason, "not
  downloaded: <first message>", suppressed=True)` (logged at DEBUG, no network, fast) and every
  other `DriveError` to `FetchError(reason, message)`. The error that opened the breaker is
  logged once, as a WARNING by the pipeline and an ERROR summary by the CLI (§5.1 step 9). Nothing
  is cached. Matching, reports and local export still run, then the command exits 1.
- **Export**: `download_to` raises `DriveCircuitOpen`; `export_drive_results` counts the remaining
  wanted exports as `report_only` and logs one WARNING per root.
- The breaker never closes within a command. A new command starts closed.

## 8. URL formats

`parse_drive_url(value)` strips whitespace, accepts `http`/`https` or a scheme-less
`drive.google.com/...`, lowercases the host, and reads `resourcekey` from the query
case-insensitively (validated by `is_valid_resource_key`). All ids are validated by
`is_valid_drive_id` (`[A-Za-z0-9_-]{10,128}`).

| Input | Result |
|---|---|
| `https://drive.google.com/drive/folders/<id>` | FOLDER |
| `https://drive.google.com/drive/folders/<id>?usp=sharing` | FOLDER (`usp` ignored) |
| `https://drive.google.com/drive/folders/<id>?resourcekey=0-abc` | FOLDER + resource key |
| `https://drive.google.com/drive/u/<n>/folders/<id>` | FOLDER |
| `https://drive.google.com/drive/mobile/folders/<id>` | FOLDER |
| `https://drive.google.com/folderview?id=<id>` | FOLDER |
| `https://drive.google.com/file/d/<id>/view?usp=sharing` (also `/edit`, `/preview`, no suffix) | FILE |
| `https://drive.google.com/file/u/<n>/d/<id>/view` | FILE |
| `https://drive.google.com/open?id=<id>` | UNKNOWN (resolved by `files.get`) |
| `https://drive.google.com/uc?id=<id>&export=download` | FILE |
| `drive.google.com/drive/folders/<id>` (no scheme) | FOLDER |
| `<id>` (bare, matches the id regex) | UNKNOWN |
| `https://photos.google.com/...`, `https://photos.app.goo.gl/...` | **rejected**: "Google Photos links are not supported; share the photos from Google Drive instead" |
| `https://docs.google.com/document/...` (also spreadsheets, presentation, forms) | **rejected**: "Google Docs/Sheets/Slides files are not images" |
| `https://drive.google.com/drive/my-drive`, `/drive/shared-with-me`, `/drive/recent`, `/drive/search?...`, `/drive/folders/` (no id) | **rejected**: "this link does not point to a specific folder or file; use the folder's Share link" |
| `https://goo.gl/...`, any other host, `file:`, `javascript:`, `ftp:` | **rejected**: "not a Google Drive link" |
| URLs with userinfo (`https://user@drive.google.com/...`) or a port | **rejected**: "not a Google Drive link" |
| ids with other characters, too short, or empty input | **rejected**: "not a valid Google Drive id" |

`canonical_url`: `https://drive.google.com/drive/folders/<id>` (FOLDER),
`https://drive.google.com/file/d/<id>/view` (FILE), `https://drive.google.com/open?id=<id>`
(UNKNOWN), plus `?resourcekey=<k>` (or `&resourcekey=` for `open`) when present. Error messages
echo the input only after `redact()` and truncated to 200 characters.

## 9. Traversal (ADR-033)

`resolve_link(client, link)` (before any source exists): `files.get(link.file_id, GET_FIELDS)`
with the link's resource key. 404/403 → `DriveAccessError(scope=ROOT)`; config errors propagate.
A shortcut root is resolved once to its target (the target becomes the root; the link id is
recorded in `drive_roots.link_ids`). A Google-native root → ROOT-scope `DriveError` "this link
points to a Google Docs file, not an image or folder". Folder → `kind=FOLDER`, blob → `kind=FILE`.

`DriveSource.discover()`:
1. FILE root: the single file is classified like any child (step 5) and yielded as
   `drive/<dir_name>/<sanitized name>`. The listing is complete when classification needed no
   failing request.
2. FOLDER root: breadth-first. Queue entries are `(folder_id, resource_key, raw_parts,
   sanitized_parts, depth, ancestors)`; the root has depth 0; its children are at depth 1.
   `visited_folders` holds folder ids (root included); `seen_files` holds file ids.
3. For each folder: fetch **all** pages (`list_children`). A page error → `ListingError`,
   `SkippedItem(FOLDER_ERROR)` for the folder; the children already received are still
   processed. `incompleteSearch=true` on any page → incomplete.
4. Children are sorted by `(collision_key(name), id)`.
5. **Classify** every child first, first match wins. File-shortcut targets are fetched here, in
   sorted order.
   - name starts with `.` → `HIDDEN` (parity with local discovery).
   - folder → if `depth + 1 > max_depth`: `DEPTH_LIMIT` (incomplete); if already visited:
     `DUPLICATE`; else **enqueue-candidate**.
   - shortcut → `targetMimeType` folder: target in `ancestors` → `SHORTCUT_CYCLE`; target
     visited → `DUPLICATE`; else enqueue-candidate for the target under the **shortcut's** name
     with `targetResourceKey`. Target is a file: `files.get(targetId)` with
     `targetId/targetResourceKey`; failure → `SHORTCUT_UNAVAILABLE` + `ListingError`
     (incomplete); success → classify the target metadata as a file under the shortcut's name
     (`shortcut_id` set).
   - Google-native (`vnd.google-apps.*`) → `GOOGLE_NATIVE`.
   - not an image candidate (`imageio.is_image_file(name)` is false AND `mimeType` not in
     `SUPPORTED_IMAGE_MIME_TYPES`) → `NOT_IMAGE`.
   - id already in `seen_files` → `DUPLICATE`.
   - `canDownload == false` → **reported skip** `CANNOT_DOWNLOAD`.
   - `size > max_file_bytes` → **reported skip** `TOO_LARGE`.
   - otherwise → **image candidate**.
6. **Name** only the enqueue-candidates, image candidates and reported skips with
   `assign_names`. Other skipped children take no name, so a Google Doc named like a photo never
   forces a suffix on it.
7. Emit in sorted order: enqueue folders (visited set updated) and yield `SourceItem(DRIVE,
   item.to_record(), item)` for image candidates. Record reported skips as `DriveItem`s with
   `skip_reason` (in `reported_skips`, plus a `SkippedItem`). `max_files > 0` and `n_images ==
   max_files` → one `SkippedItem(MAX_FILES)` and the traversal stops (incomplete).
8. `complete` is true only when there is no ListingError, no incompleteSearch, no skipped reason
   in `INCOMPLETE_SKIP_REASONS`, and no interruption. The generator's `finally` builds the
   `ListingResult`. `GeneratorExit`, `KeyboardInterrupt`, `DriveCancelled` and any exception mark
   it `interrupted` (incomplete) before propagating. RUN-scope errors propagate and abort the
   command.
9. Listing is sequential (one folder request at a time) in Phase 3; parallel folder listing and
   overlapping listing with downloads are Phase 6 experiments.

`DriveItem` fields come from the child metadata: `size = int(size or 0)`, `modified_time =
modifiedTime or ""`, `web_link = webViewLink or ""`, `drive_path = "/".join(raw_parts + [name])`,
`rel_path = "drive/" + "/".join([dir_name, *sanitized_parts, final_name])`.

## 10. Export layout and name sanitizer (ADR-029)

### 10.1 Layout and root dirs
```
outputs/
  matched/<local rel_path>                                  (local, unchanged)
  matched/drive/<root dir>/<sanitized folders>/<file>        (Drive, match)
  _review/drive/<root dir>/<sanitized folders>/<file>        (Drive, review)
  .manifest.json                                            (local manifest, unchanged)
  .drive/<rootId>.json                                      (one Drive manifest per root)
  report.csv, report.json
```
`assign_root_dirs([(root_id, raw_name), ...])` (every root of the command, ADR-037):
- `base = sanitize_component(raw_name)`; `dir = trunc(base) + "__" + root_id[:8]`, with the stem
  truncated at a code point (trailing dots and spaces stripped again) so the whole name is ≤ 200
  bytes. The suffix is **appended**, with no extension handling, also for a single-file root such
  as `IMG_1.jpg__1AbCdEfG`.
- Every member of a group whose dirs collide under `collision_key` uses `"__" + full root_id`
  instead. Collisions are then re-checked like step 8 of §10.2 until the set is unique.
- The result depends only on the set of roots, never on flag order. It differs from the default
  only on a collision, which needs two roots whose names collide casefolded and whose ids share
  their first 8 characters.
- The report `path` is the same `rel_path` string (`drive/<root dir>/...`).

### 10.2 `sanitize_component(name)` (exact)
1. `unicodedata.normalize("NFC", name)`.
2. Replace with `_`: `/`, `\`, NUL, every character of Unicode category `Cc` (C0/C1 controls,
   including tab and newline), `Cs` (lone surrogates, which cannot be encoded), `Cf` (format
   characters: bidi controls U+202A–U+202E and U+2066–U+2069, U+200B, U+FEFF, soft hyphen, emoji
   tag characters, ...) **except** U+200C ZWNJ and U+200D ZWJ (needed by emoji sequences and some
   scripts), and U+2028/U+2029. Everything else is kept (Thai, emoji, spaces, `:`).
3. Strip trailing dots and spaces (`rstrip(". ")`).
4. If the result starts with `.`, replace that first character with `_` (never hidden, never
   `.`/`..`, never matching `DRIVE_TEMP_NAME_RE`).
5. If the result is empty → `_`.
6. Byte cap: if `len(result.encode("utf-8")) > MAX_NAME_BYTES` (200), split
   `stem, ext = os.path.splitext(result)` (`ext` kept only if ≤ `MAX_EXTENSION_BYTES`, else
   `ext = ""`), and truncate `stem` at a code-point boundary so that `stem + ext` fits; strip
   trailing dots/spaces from the truncated stem again (and use `_` if it became empty).
7. The function is idempotent: `sanitize_component(sanitize_component(x)) ==
   sanitize_component(x)` (tested).

`collision_key(x) = NFC(casefold(NFC(x)))` (casefold can produce non-NFC output, e.g. for
`ǰ`; the outer NFC makes the key canonical).

**Step 8, `assign_names(entries)` for one folder** (deterministic: it depends only on the
*set* of `(id, raw_name)`, never on input order):
1. `base[id] = sanitize_component(raw)`; `name[id] = base[id]`.
2. Round 0: group by `collision_key(base)`. In every group of two or more, **every** member
   becomes `with_suffix(base, id[:8])` = `stem + "__" + id[:8] + ext` (`ext` split as in step 6;
   stem truncated so the name is ≤ 200 bytes).
3. Re-check: group the whole folder by `collision_key(name)`. A new collision can come from a
   real file literally named `IMG_1__1AbCdEfG.jpg`, or from equal 8-character prefixes. In every
   colliding group, each **suffixed** member escalates one tier: round 1 uses the full id,
   round k ≥ 2 uses `__<full id>_<k-1>`. Unsuffixed members never change. Two unsuffixed names
   cannot collide, since they were singletons in round 0.
4. Repeat step 3 until no group has two members. This terminates because each round gives every
   still-colliding suffixed name a new, strictly longer suffix tier, and full ids are unique.

The suffix of a sanitized name equals the raw suffix whenever the raw suffix is in
`IMAGE_EXTENSIONS` (steps 2–6 never touch an ASCII extension; the duplicate suffix goes before
it), which keeps the decoder's MPO rule identical (§4.6).

### 10.3 Worked examples

| Raw name(s) in one folder (id prefix) | Result |
|---|---|
| `a/b.jpg` | `a_b.jpg` |
| `..` (folder) | `_` |
| `.` | `_` |
| `.hidden.jpg` | `_hidden.jpg` |
| `trip. ` (folder) | `trip` |
| `a\tb.jpg` (tab) | `a_b.jpg` |
| `ทะเล 2024.jpg` | `ทะเล 2024.jpg` (unchanged, NFC) |
| `🎉 party.JPG` | `🎉 party.JPG` (unchanged, suffix `.JPG` kept) |
| `👨‍👩‍👧 family.jpg` (ZWJ sequence) | unchanged (ZWJ kept) |
| `café.jpg` in NFD (`e` + U+0301) | `café.jpg` in NFC |
| `invoice‮gpj.jpg` | `invoice_gpj.jpg` |
| `IMG_1.jpg` (1AbCdEfG…), `IMG_1.jpg` (1ZyXwVuT…) | `IMG_1__1AbCdEfG.jpg`, `IMG_1__1ZyXwVuT.jpg` |
| `IMG_1.jpg` (1AbCdEfG…), `IMG_1.jpg` (1ZyXwVuT…), and a real `IMG_1__1AbCdEfG.jpg` (1QQQQQQQ…) | `IMG_1__<full id 1AbCdEfG…>.jpg`, `IMG_1__1ZyXwVuT.jpg`, `IMG_1__1AbCdEfG.jpg` (the real file keeps its name) |
| `Beach.jpg` (1AAAAAAA…), `beach.jpg` (1BBBBBBB…) | `Beach__1AAAAAAA.jpg`, `beach__1BBBBBBB.jpg` |
| folder `Trip` (1CCCCCCC…), folder `trip` (1DDDDDDD…) | `Trip__1CCCCCCC`, `trip__1DDDDDDD` |
| `a.jpg` (image) and Google Doc `a.jpg` | `a.jpg` (the Doc is skipped and takes no name) |
| a 300-byte Thai name + `.jpg` | stem cut at a code point so the name is ≤ 200 bytes, `.jpg` kept |
| root folder `Wedding / Day 1`, id `1XyZabcdEF…` | root dir `Wedding _ Day 1__1XyZabcd` |

### 10.4 Containment proof
Every component produced by §10.1/§10.2 is non-empty, is not `.` or `..`, does not start with `.`,
and contains no `/` or NUL. So `outputs.joinpath(bucket, "drive", root_dir, *parts)` can only name
a path strictly inside `outputs/<bucket>/drive/<root dir>/` lexically. Symlinks are the remaining
escape. Before **every** filesystem mutation (temp create, rename, unlink, rmdir), `export_drive`
runs `_guard(path)`:
- (a) An `lstat` walk from `outputs` down to `path.parent`: no component may be a symlink (the
  same rule as local export).
- (b) `os.path.realpath(path.parent)` (for rmdir, `realpath(path)`) must be inside
  `os.path.realpath(outputs / bucket / "drive" / root_dir)`, or equal it for the root dir's own
  rmdir.
- (c) The key must pass `export._safe_rel`.

Any failure → `failed += 1`, WARNING `unsafe export path skipped: <key>`; nothing is touched. The
manifest file name is the validated `rootId` (`[A-Za-z0-9_-]` only). Temp files are created with
`O_EXCL | O_NOFOLLOW` (§7.5). A residual TOCTOU window between the check and the syscall is
accepted: `outputs/` belongs to the single local user.

## 11. Drive export and cleanup rules (ADR-028)

### 11.1 Manifest `outputs/.drive/<rootId>.json`
```json
{
  "version": 1,
  "root_id": "1XyZabcdEF...",
  "root_dir": "Wedding _ Day 1__1XyZabcd",
  "entries": {
    "matched/drive/Wedding _ Day 1__1XyZabcd/IMG_1.jpg": {
      "file_id": "1AbC...", "version_key": "md5:9e10...", "size": 3481223,
      "mtime_ns": 1758790000000000000, "ino": 1234567, "mode": "copy"
    }
  }
}
```
Keys sorted, `indent=2`, `ensure_ascii=False`, written atomically (temp + `os.replace`, same helper
as local). `mode` is `"copy"`, or `"copy-fallback"` when `export_mode` is hardlink/symlink.
`size`/`mtime_ns`/`ino` are the dest's `lstat` right after the rename. `root_dir` is written for
humans only and is **never read back as a trusted value**.

**Loading and validation** (`read_drive_manifest(outputs, root)`):
- Unreadable JSON, a wrong `version`, or `root_id != root.root_id` → treated as corrupt: no
  cleanup this run, WARNING, and a fresh manifest is written. This is the same as local rule 10.
- Each entry is accepted only if all of these hold:
  - the key passes `export._safe_rel`;
  - the key starts with `matched/drive/<root.dir_name>/` or `_review/drive/<root.dir_name>/`,
    with `dir_name` taken from the resolved root and never from the manifest;
  - `file_id` passes `is_valid_drive_id`;
  - the field types are right (`size`, `mtime_ns`, `ino` are ints, `version_key` is a str).
- Rejected entries are dropped, counted in `ignored_entries`, logged once per root as a WARNING,
  and **never acted on**: nothing is deleted, moved or overwritten because of them.
- A root whose `dir_name` changed (renamed on Drive, or a new cross-root collision) therefore
  leaves its previous tree in place (kept, never deleted, one WARNING `previous exports of
  <label> are kept under <old dir>`) and exports anew under the new dir.

### 11.2 Placing a desired export
**0. Temp sweep.** Before anything else, walk `<bucket>/drive/<root.dir_name>/` for both buckets
(`os.walk(followlinks=False)`, symlinked dirs skipped). Remove every regular file (`lstat`)
matching `DRIVE_TEMP_NAME_RE` (`^\..+\.tmp-\d+$`), through `_guard`, and count `temp_removed`.
This is safe because sanitized names never start with `.`. These files are left behind by
SIGKILL or power loss. Concurrent runs on the same `outputs/` are unsupported, as today.

For each `match`/`review` result of the root, `key = "<matched|_review>/<rel_path>"`:
1. **Existing ours.** The dest exists, the key is in the manifest, and `lstat` matches the recorded
   identity (regular file, same size, mtime_ns, ino). With the same `version_key` → `skipped`;
   otherwise download and replace → `replaced`.
2. **Move instead of download.** The dest is missing, and some other accepted entry E satisfies
   all of these:
   - E has the same `file_id` and `version_key`;
   - E's key is not desired by any result of this run;
   - E's dest exists and matches its identity.

   Then `os.rename(E.dest, dest)` (same filesystem, both through `_guard`, parents created with
   `mkdir(exist_ok=True)` through `_guard`). The entry moves to the new key → `moved`. This covers
   renames and moves on Drive, a new duplicate suffix, and bucket changes (match ↔ review). It
   needs no complete listing, because no data is lost. The emptied old parents are removed up to
   the root dir.
3. **Missing.** The dest is missing and no move is possible → download → `created`.
4. **Not ours.** The dest exists and is not ours (no manifest entry, identity mismatch, a
   directory, or a symlink) → never touched: WARNING, `failed += 1`, and a mismatched entry is
   dropped (local rule 2).
5. **No downloader.** `downloader is None`, or the breaker is open → `report_only += 1`, nothing
   written.

Download: `tmp = dest.parent / f".{dest.name}.tmp-{os.getpid()}"`, `downloader.download_to(item,
tmp)` (`O_EXCL|O_NOFOLLOW` create; size and md5 verified inside), `os.replace(tmp, dest)`, record
the entry. `tmp` is unlinked in a `finally` on any failure.
- A `DriveError` counts as `failed`, with a redacted WARNING.
- `DriveCircuitOpen` turns the rest of the root into `report_only`.
- Any per-file `OSError` counts as `failed` and never aborts: `ENAMETOOLONG`, `EEXIST`, `EACCES`,
  `ENOSPC` on a single file. An unwritable `outputs/` is still fatal, as local.

### 11.3 Cleanup (only after a complete listing in THIS run)
Cleanup runs only when `listing_complete` is True **and** the old manifest was read successfully
(missing or corrupt → no cleanup, fresh manifest, local rule 10). Otherwise `cleanup_not_run =
True` and INFO `Drive export cleanup skipped for <label>: <listing incomplete: reasons | listing
from cache | no previous manifest>`.

For each accepted old entry whose key is not desired (after moves):
1. dest gone → drop the entry.
2. dest not matching the recorded identity → user-owned: keep the file, drop the entry, WARNING.
3. `file_id` not among this listing's items or reported skips → **keep** (`kept_missing`; deleted
   on Drive or unreachable; ADR-023 rule 2).
4. The file's result this run is `error` with `not_indexed` or a fetch failure, or it is a
   reported skip → keep (carried over).
5. dest is `samefile` with a desired dest (case alias) → drop the entry, keep the file.
6. Otherwise it is a removal candidate (no longer a match, or a cached decode error).

Mass-removal guard (ADR-023 rule 3), per root manifest: more than `MASS_REMOVAL_MIN_FILES` (20)
candidates **and** more than `MASS_REMOVAL_FRACTION` (50 %) of that manifest → remove none,
`cleanup_skipped = n`, WARNING. `prune=True` (`--prune-exports` / `prune_exports`) overrides it.

Every unlink re-checks the identity and passes `_guard` immediately before the syscall. Empty
parent directories are removed with `rmdir` (never recursive) through `_guard`, up to and
including `<bucket>/drive/<root dir>/`, never above.

Interrupt safety, as local rule 12: on any `BaseException` the manifest is saved with every owned
file still on disk, temp files are removed, and the exception is re-raised.

### 11.4 Isolation
- `export.export_results` receives only local results (`not is_drive_source_id(str(abs_path))`)
  and is unchanged; its manifest never contains a Drive key and its cleanup never considers one.
- `export_drive_results` for root A reads and writes only `.drive/A.json`, accepts only keys under
  A's dir, and only removes or moves files listed there, so it can never touch local exports or
  root B's.
- Two roots cannot share a dest: `assign_root_dirs` makes dirs unique under `collision_key`.

### 11.5 A local input folder literally named `drive/`
A local file at `inputs/drive/X/y.jpg` has `rel_path` `drive/X/y.jpg` and wants
`matched/drive/X/y.jpg`, which is inside the Drive namespace.
- Both writers refuse to overwrite a file that is not in their own manifest. Whichever wrote first
  keeps the file, and the other counts `failed` with a WARNING. Nothing is overwritten or deleted.
- A collision needs the local folder to be named exactly like a root dir (`<name>__<8 id
  chars>`), so it is practically impossible.
- The Drive temp sweep only removes `.<x>.tmp-<pid>` files. Local discovery never exports dot
  names, so the sweep can only hit an orphaned local temp file there.
- When a run includes a Drive source and any local `rel_path` starts with `drive/` (casefold), the
  CLI logs one WARNING: `local inputs contain a top-level 'drive' folder; its exports share
  outputs/matched/drive/ with Google Drive exports`. Local-only runs do not log it, so their logs
  stay identical.
- In a mixed report the two rows stay distinct through `source_kind`/`source_id`.

## 12. Reports (ADR-027)

- `sources=None` (every local-only run): `write_reports` executes today's code: columns
  `REPORT_COLUMNS`, rows sorted by `rel_path`, the same JSON document. Byte-identical.
- With `sources`:
  - CSV header `REPORT_COLUMNS + SOURCE_REPORT_COLUMNS`:
    `path,status,best_score,n_faces,best_bbox,error,source_kind,source_id,web_link,error_reason`.
  - Row values:
    - `source_kind`;
    - `source_id` (`/abs/path` or `drive:<id>`);
    - `web_link` (`webViewLink` or "");
    - `error_reason`: "", `decode_failed`, `not_indexed`, a `DriveErrorReason` value (including
      the breaker's reason for files not downloaded), `too_large` or `cannot_download`.

    If `SourceRowInfo.error` is set, it replaces the `error` text (a fetch failure's plain
    message, or the skip message).
  - Rows for reported skips (`too_large`, `cannot_download`) are synthesized by the CLI as
    `ImageResult(rel_path, Path(source_id), ERROR, None, 0, None, message)`, both in `run` (from
    `reported_skips`) and in `match` (from cached `skip_reason`).
  - Order: `sorted(results, key=lambda r: (r.rel_path, kind_rank, str(r.abs_path)))` with
    `kind_rank` 0 for local, 1 for Drive. For local-only data this equals today's order (local
    `rel_path`s are unique).
  - `report.json`: same keys in the same order, with `"sources"` inserted between `"summary"` and
    `"results"`, and each result row carrying the four extra keys after `error`:
    ```json
    "sources": [
      {"kind": "local", "label": "/abs/inputs", "complete": true, "n_images": 12},
      {"kind": "drive", "label": "Wedding / Day 1", "root_id": "1XyZ...",
       "url": "https://drive.google.com/drive/folders/1XyZ...", "complete": false,
       "from_cache": false, "n_images": 240,
       "skipped": {"google_native": 3, "not_image": 7}, "errors": ["..."]}
    ]
    ```
    `"version"` stays 1 (the change is additive and only present with Drive). No timestamps or
    listing ids, so re-running an unchanged folder reproduces the same bytes. The local entry
    appears only when local inputs were scanned. `summary` counts every row.

## 13. CLI and config

### 13.1 New options (existing options, defaults and help texts are untouched)

| Option | Commands | Maps to | Default |
|---|---|---|---|
| `--drive URL` (repeatable) | run, scan, match | roots | none |
| `--drive-concurrency N` (1–32) | run, scan, match, drive ls | `DriveSettings.concurrency` | 8 |
| `--drive-max-files N` (≥ 0, 0 = unlimited) | run, scan, drive ls | `max_files` | 0 |
| `--drive-max-depth N` (0–1000) | run, scan, drive ls | `max_depth` | 100 |
| `--drive-timeout SECONDS` (0.5–20) | run, scan, match, drive ls | `timeout_s` | 20 |
| `--json` | drive ls | output format | off |

`--drive-thumbnails` is **not** added in Phase 3 (ADR-034); it is introduced only if Phase 6
adopts the thumbnail path. `--drive-*` flags without `--drive` are accepted and ignored with no
message (so they can live in shell aliases). New command group: `photos-search drive ls URL`.

### 13.2 Semantics (ADR-032)
- `run --drive URL` with no explicit `--inputs`: local inputs **are** scanned as today (default
  behaviour does not change silently); if the default `inputs/` does not exist, the run is
  Drive-only with an INFO line. An explicit `--inputs` (CLI or toml) that does not exist stays
  fatal.
- `match` includes Drive roots only when `--drive` is given; without it, it is exactly today's
  local `match` (Drive cache rows are ignored).
- Exit codes:
  - 0: success, including incomplete listings, per-file failures, and `match` report-only exports
    (all with warnings);
  - 1: fatal (config, key, root not found, invalid URL, cache), or the circuit breaker opened
    during `run`/`scan` (after reports are written);
  - 130: Ctrl+C;
  - 2: `drive ls` only, when the listing is incomplete.

### 13.3 Config (`photos-search.toml`)
```toml
[drive]
concurrency = 8
max_files = 0
max_depth = 100
timeout_s = 20.0
max_attempts = 5
max_backoff_s = 32.0
rate_per_s = 10.0
burst = 10
max_file_mb = 200
inflight_mb = 512
```
- `config._read_toml` pops the `drive` table **before** coercing top-level keys, so `Settings`
  and its INFO log are unchanged.
- `config.load_drive_settings(overrides, *, config_path) -> DriveSettings` applies defaults <
  toml < CLI with the same type rules and wraps `ValueError` in `ConfigError`.
- Unknown `[drive]` keys → `ConfigError`. An unknown key whose name contains `key` (for example
  `api_key`) in `[drive]` gets a specific message: `the Drive API key must not be stored in
  photos-search.toml; use PHOTOS_SEARCH_DRIVE_API_KEY or .env`, and the value is never echoed.
  Top-level keys keep today's `unknown setting` error unchanged.
- The key is never a setting.

### 13.4 Doctor
```
Drive
  httpx:             0.28.x (or "not installed")
  API key:           configured (env)  |  configured (.env)  |  not configured
  key check:         ok  |  invalid_key: ...  |  api_not_enabled: ...  |  offline (skipped)
```
- The key check is one `files.get` on `DOCTOR_PROBE_FILE_ID` with `max_attempts=1` and
  `timeout_s=5`.
- Outcomes:
  - HTTP 404 `notFound` → `ok` (the key is accepted and the API is enabled);
  - key or project errors → their reason and message;
  - transport errors → `offline (skipped)`;
  - anything else → `unknown`.
- Not configured → no network call.
- The Drive section never changes doctor's exit code and never prints any part of the key.

### 13.5 Summary lines (Drive runs only)
```
Drive "Wedding / Day 1": 240 images (231 cached, 9 downloaded, 1 failed), 10 skipped, listing complete
Drive exports "Wedding / Day 1": 3 created, 2 moved, 1 replaced, 0 removed, 0 failed
```

## 14. Security

- **Key storage and loading:**
  - Read env `PHOTOS_SEARCH_DRIVE_API_KEY` first. An empty or whitespace-only value counts as
    missing and falls through.
  - Otherwise read `.env` in the cwd via `dotenv.dotenv_values`. This never modifies
    `os.environ`, so child processes never inherit the key. An empty value counts as not
    configured.
  - The value is wrapped in `SecretStr` and registered with `register_secret` immediately. Values
    shorter than `MIN_SECRET_LEN` are not registered.
  - `SecretStr` refuses pickling; `copy`/`deepcopy` return the same object.
  - `.env` is git-ignored (already in `.gitignore`). docs-writer adds `.env.example` with an empty
    value.
- **Transport:** `X-Goog-Api-Key` is added per request only, in `_api_get`, only after the host
  (`www.googleapis.com`) and scheme are checked. It is never a default header and never `key=`.
  Redirect hops use a separate path without the key and with an https + host allow-list.
  `verify=True`, `trust_env=False`.
- **No leaks, and redaction:**
  - The key is never in `Settings`, the cache, reports, manifests or `repr`s. `DriveClient.
    __repr__` shows no headers. httpx/httpcore loggers are at WARNING. Every `DriveError`/
    `FetchError` message is redacted at construction.
  - pipeline-engineer adds `DriveError` and `DriveUrlError` to `cli._fatal_types`, so they print
    as one plain fatal line (exit 1) instead of a traceback.
  - pipeline-engineer installs `RedactingFilter` on every handler of the root logger in Drive
    commands (`--drive`, `drive ls`, `doctor` with a key configured). It redacts the final
    message, `exc_text` (tracebacks, including `--verbose`) and `stack_info`.
  - Any traceback printed outside logging (for example Typer/rich in `--verbose`) must go through
    `redact()` first. Local-only runs do not install the filter, so their logs are unchanged.
- **Read-only:** `_api_get` and `_redirect_get` are the only network calls, both `GET`; a test
  records every request method.
- **Path traversal:** §10.2, §10.4. Manifest keys are validated against the resolved root (§11.1).
  Manifest file names use validated ids only.
- **Unsafe deletes:**
  - Drive cleanup is gated on a complete listing, with the ADR-023 rules per root.
  - It never acts outside `<bucket>/drive/<root dir>/`, and never on a file not in that root's
    validated manifest (the temp sweep excepted).
  - `_guard` runs before every unlink and rmdir, and rmdir is never recursive.
- **Temp files:** `O_CREAT|O_EXCL|O_NOFOLLOW`, swept at the start of each root's export.
- **Query injection:** only validated ids are interpolated into `q`.
- **Privacy:** other people's embeddings and file names live in `.cache/`; `cache clear` removes
  Drive tables too; README documents it.

## 15. Testing strategy (test-engineer)

- **Fixtures:** `tests/drive_fake.py` provides a `FakeDrive` tree builder (folders, files with
  bytes, shortcuts, Google-native files, resource keys).
  - It installs `respx` routes for `files.list`, `files.get` metadata, and `alt=media`.
  - `files.list` paginates at a configurable page length regardless of `pageSize`, and can set
    `incompleteSearch`.
  - `alt=media` serves bytes, with optional truncation, a wrong md5, a redirect to a
    `googleusercontent.com` host, and disallowed redirects (http, other host, userinfo, relative
    `Location`).
  - Error injection per route: status, legacy and ErrorInfo bodies (the samples in API_NOTES),
    `Retry-After`, "fail N times then succeed", latency, and transport exceptions.
  - Clocks: the client's `sleep` and `rng` are injected, so backoff tests take no real time.
- **Contract tests:**
  - Each implementation is assigned to its callable Protocol.
  - `DriveSource`, `LocalSource`, `DriveClient` and `FaceIndex` are checked with `isinstance`
    against the runtime-checkable Protocols.
  - `LIST_FIELDS`/`GET_FIELDS` are parsed by a tiny field-mask parser.
- **Local equivalence (hard constraint A):**
  - All existing tests pass unchanged, plus the orchestrator's `.scratch/baseline_ref` byte
    comparison.
  - `write_reports(sources=None)` equals the old output for a fixed result set.
  - `LocalSource(root).records() == scan_images(root)`.
  - `index_records(fetch=None)` calls `decode_image`, with unchanged queue sizes (monkeypatch
    spy).
  - The settings INFO log line is unchanged, and no `RedactingFilter` is installed in local runs.
- **Migration:**
  - Build a v1 database from a frozen copy of the v1 DDL, with local rows.
  - Opened with `create=True` and `create=False`, the rows stay fresh, `schema_version` is still
    "1", `schema_revision` is "1", and the new columns and tables are present.
  - Re-opening is a no-op, and a failure injected mid-migration rolls back.
  - `schema_version = 99` raises before any migration statement.
  - An "old reader" (v1 SQL) still reads and writes the migrated file.
  - `prune_missing(Path("/"), ...)` never deletes `drive:` rows.
  - `load_drive_items` merges correctly after complete → incomplete listings (including a
    `rel_path` collision).
- **Decode:** the `decode_bytes` equivalence matrix (§4.6).
- **Names:**
  - The §10.3 table.
  - Idempotence of `sanitize_component`.
  - `assign_names` order independence (all permutations of small sets), a real file named like a
    generated suffix, colliding 8-character prefixes, and ZWJ emoji.
  - `assign_root_dirs` order independence and collisions.
  - Every output ≤ 200 bytes, with no `/`, NUL or `Cf` (except ZWJ/ZWNJ), and not starting with
    `.`.
- **Pipeline:**
  - The fetch path in both threaded and sequential (`workers=0`) modes.
  - `FetchError` is not cached, and suppressed errors are logged at DEBUG.
  - `decode_limit` is respected (a spy counts concurrent decodes).
  - A non-`FetchError` from fetch → `PipelineError`.
- **Breaker:** an invalid key or daily limit mid-index gives exactly one WARNING, zero further
  requests (respx call count), all remaining files `not downloaded` in the report, reports
  written, exit 1. Offline mid-index behaves the same; offline during `match` export →
  `report_only`, exit 0.
- **Drive scenarios (Phase 4 list):**
  - Folder shapes: empty folder, 0 images, > 1 page, nested folders.
  - Shortcuts: to a file, to a folder, a cycle.
  - Names: duplicates, `/` in names, Thai, emoji, spaces.
  - Content: Google-native files mixed in, no md5, `canDownload=false`, an oversized file.
  - HTTP errors: 403 `downloadQuotaExceeded`; 403 `rateLimitExceeded` then success; 429 with
    `Retry-After`; 5xx then success; 404 not public; invalid key; API disabled; key restricted;
    timeouts.
  - Downloads: truncated download, md5 mismatch.
  - Interruptions: Ctrl+C mid-download (no temp files left in `outputs/`, cache consistent, the
    next run resumes); a listing interrupted (cleanup skipped); the network fully offline during
    `match` (report-only).
- **Equivalence (Drive vs local):** the same images (InsightFace samples plus the synthetic set)
  run once as a local folder and once through `FakeDrive`. The per-image `(status, best_score,
  n_faces, best_bbox)` must be identical (FakeEngine in unit tests; the real engine under
  `-m integration`).
- **Secrets:**
  - A fake key (`AIza` + 35 characters) is set in the environment. A full mocked `run`, `scan`,
    `match`, `drive ls` and `doctor` (success and every error path, including `--verbose`
    tracebacks) must not contain it anywhere: caplog, stdout/stderr, `report.*`, manifests, the
    SQLite file bytes, exception strings, or the `repr` of the client, source and settings.
  - respx asserts that no request URL contains `key=`, and that no redirect hop carries
    `X-Goog-Api-Key`.
  - `copy.deepcopy(SecretStr)` returns the same object; `pickle` raises.
- **Export safety:**
  - Every local export safety test has a Drive counterpart: user file in the way, user-modified
    export, symlinked dir (at write **and** delete time), mass guard, `--prune-exports`, missing
    manifest, incomplete listing, interrupt.
  - Drive-only cases:
    - forged manifest keys (`../`, another root's dir, the local namespace, a wrong `root_id`)
      are ignored and nothing is deleted;
    - orphan temp files are swept;
    - `O_EXCL` refuses a pre-planted symlink temp name;
    - `ENAMETOOLONG` counts as `failed`;
    - moves after a Drive rename or a new duplicate happen without a download.
  - Cross-namespace: a Drive cleanup never removes a local export or another root's, local
    cleanup never removes a Drive export, `inputs/drive/`, and a Drive-only run does not log the
    local "keeping N previous exports" warning.
- **Live:** `@pytest.mark.drive_live` (excluded by default; needs `PHOTOS_SEARCH_DRIVE_API_KEY` and
  `PHOTOS_SEARCH_DRIVE_TEST_URL`; writes only to `tmp_path`).
- Coverage ≥ 85 % for every new module.

## 16. Performance plan (perf-engineer, Phase 6)

Benchmark against `FakeDrive` with simulated latency (for example 80 ms to the first byte) and
bandwidth (for example 20 MB/s per stream, 100 MB/s total), plus the live folder when configured.
Baseline metrics:
- images/s and time to first result;
- per-stage seconds (list, fetch, decode, detect, embed, write, export);
- bytes downloaded and peak RSS;
- an unchanged-folder re-run (target: 0 downloads, time ≈ the listing calls).

Experiments, one at a time, kept only when ≥ 3 % faster with identical decisions:
1. `concurrency` 4 / 8 / 16 / 32 (with `decode_limit` fixed).
2. `decode_limit` equal to `workers` vs `workers + 2`.
3. `AsyncClient` download stage feeding the pool vs threads.
4. HTTP/2 (`httpx[http2]`).
5. Overlap listing with downloading: start indexing a folder's items as soon as its names are
   final, instead of after the whole listing.
6. Parallel folder listing (bounded by `concurrency`).
7. Order downloads by size (small first for time-to-first-result; large first for the tail).
8. `inflight_mb` 256 / 512 / 1024.
9. Overlap the local and Drive `index_records` calls (a single call with per-record fetch).
10. Reuse analysis downloads for export: spool matched candidates to `.cache/drive_spool/` and move
    them instead of re-downloading (weigh the privacy and disk cost).
11. Thumbnail fast path (§16.1).

Stop after two consecutive experiments below 5 % or ten experiments; record everything in
`benchmarks/DRIVE_RESULTS.md`.

### 16.1 Thumbnail fast path (design only, ADR-034)
Not part of the frozen interfaces. If Phase 6 tries it, it adds, with an ADR amending the
interfaces:
- `thumbnailLink` and `imageMediaMetadata(width,height,rotation)` in `LIST_FIELDS`;
- a `fetch_thumbnail(url, size)` client method. It never sends the key, uses a
  `*.googleusercontent.com` allow-list, and is capped by `max_file_bytes`;
- `decode_bytes(..., orig_size=)` to keep boxes and `min_face_px` in original pixels;
- a distinct version key suffix (`|thumb:s<N>`), so thumbnail rows never pass for full-size ones;
- a fallback to the full download when metadata or the thumbnail is missing.

Exports always use the original. It is adopted as default only if the decisions on the eval set
are identical and the speed-up is large; the precision/recall difference is documented.

## 17. Open questions that need a live check

1. Does `files.list` on an "Anyone with the link" folder work with an API key alone? Does a
   public folder in a shared drive list without `corpora`/`driveId`?
2. Do children of a resource-key-protected folder need their own keys, and is sending the
   parent's key enough for listing?
3. Exact error bodies for: invalid key, API disabled, key API-restricted,
   `cannotDownloadFile`, `downloadQuotaExceeded`, abuse-flagged files; whether `Retry-After` is
   ever sent.
4. Does `alt=media` answer 200 directly or redirect (and to which host)? The redirect allow-list
   (`*.googleusercontent.com`) must match.
5. The doctor probe: does `files.get("0")` return 404 `notFound` for a valid key (and 400/403
   for bad ones)?
6. Does a rename change `modifiedTime` (matters only for md5-less version keys)? Is
   `md5Checksum` present for HEIC/AVIF/MPO uploads?
7. How Drive labels HEIC/AVIF/MPO `mimeType`s (octet-stream?), which the extension-or-MIME rule
   is designed to absorb.
8. Strict completeness: a folder with a permanently dangling shortcut is never "complete", so its
   Drive cleanup never runs. Acceptable for Phase 3 (safe); revisit if live folders show it.
9. `trust_env=False` excludes users behind a mandatory proxy; revisit if needed.

## 18. Review iteration 1 changelog

| # | Finding (reviewer) | Resolution |
|---|---|---|
| 1 | Key or quota errors mid-index are undefined (code, major) | `CircuitBreaker` + `DriveCircuitOpen` in base.py. RUN scope now also covers `rate_limited` and `network` after retries. The first RUN-scope error opens it, later calls fail fast with no network, and it is reported once. Reports are still written and `run`/`scan` exit 1. See §7.7, §5.1 step 9, ADR-036. |
| 2 | A duplicate suffix can collide with a real file (code, major) | `assign_names` re-checks the whole folder and escalates suffixed members to the full id, then to `__<id>_<n>`, until unique. Deterministic: it depends on the set only. §10.2 step 8, ADR-029. |
| 3 | Root-dir collisions have no API (code, major) | `resolve_link` + `assign_root_dirs` run over all roots first. `DriveSource(..., root_meta=, dir_name=)`, and the sources run in ascending id order. §4.2, §10.1, ADR-037. |
| 4 | Decode concurrency equals download concurrency (code, major) | `index_records(decode_limit=)` with a per-call decode semaphore (default `settings.workers`). Fetch-mode queues are sized by `decode_limit`, and the memory estimate is updated. §4.7. |
| m1 | Migration order vs the version refusal | The `schema_version > 1` check runs before any migration statement. §6. |
| m2 | `size = 0` means unknown | `DriveItem.expected_size = size or None`, used by every caller. §4.3. |
| m3 | `fetch_failures` across roots | Each file is fetched by one source. The CLI merges the maps by `source_id`, and every root's row of that file uses the merged entry. §5.1 step 11. |
| m4 | Misleading local warning in Drive-only runs | `export_results` is skipped when local records are 0 and Drive is present. Local-only runs are unchanged. §5.1 step 12. |
| m5 | An incomplete listing replaces the offline view | `complete_listing_id` / `last_complete_listing_id` columns; `load_drive_items` returns the merged view. §6. |
| m6 | A new duplicate forces a re-download | A same-version move (`os.rename`) of our own file, counted in `moved`. §11.2 step 2. |
| m7 | `assign_names` over skipped children | Only folders to enqueue, image candidates and reported skips are named. §9 steps 5–6. |
| m8 | Sequential-path fetch failures | Handled inline, with the same rules. §4.7. |
| m9 | Stop latency | connect ≤ 5 s, read ≤ 20 s (`MAX_BLOCKING_S` = 25 < 30), streamed list/get with a wall deadline, and a DNS note. §7.6. |
| o1 | Thumbnail over-engineering | Removed from base.py (fields, methods, `orig_size`, settings, `LIST_FIELDS`, flag). Design kept in §16.1, ADR-034 amended. |
| o2 | `SourceItem.version_key` disagreed with the cache | It now returns `record.version_key` (`""` for local). |
| S5 | Manifest keys must be validated (security, major) | Keys are accepted only under `<bucket>/drive/<root.dir_name>/` (resolved root) and must pass `_safe_rel`, with valid types and a matching `root_id`. Others are ignored and never acted on. §11.1. |
| S6 | Symlinked parent at delete time (security, major) | `_guard` (no-symlink walk + realpath inside) runs before every temp create, rename, unlink and rmdir. §10.4, §11.3. |
| S7 | Orphan temp files (security, major) | A start-of-export sweep with `DRIVE_TEMP_NAME_RE`, and temp files created with `O_CREAT|O_EXCL|O_NOFOLLOW`. §11.2, §7.5. |
| s1 | Key header scope, redirects | The key is set per request in `_api_get` after host and scheme checks. A separate `_redirect_get` hop path: https, googleusercontent allow-list, `response.url.join` for relative locations, no key ever. §7.1. |
| s2 | Traceback redaction | `DriveError`/`DriveUrlError` added to `cli._fatal_types`; `RedactingFilter` (base.py) on every handler in Drive commands covers messages, `exc_text` and `stack_info`. §14. |
| s3 | SecretStr and key loading details | `__copy__`/`__deepcopy__` return self; `MIN_SECRET_LEN = 8`; an empty env or `.env` value counts as missing. §14. |
| s4 | Sanitizer character classes | `Cf` (except ZWJ/ZWNJ) and `Cs` are replaced; `collision_key = NFC(casefold(NFC(x)))`. §10.2. |
| s5 | ENAMETOOLONG | Every per-file `OSError` counts as `failed` and never aborts. §11.2. |
| s6 | TLS and environment | `verify=True` and `trust_env=False`, documented. §7.1, §17 q9. |

## 19. Orchestrator addendum (design freeze)

Both reviewers approved iteration 1. Three clarifications, all binding for implementation:

1. **The FetchFn adapter converts every error.** `DriveSource.fetch` turns *every* `DriveError`
   into `FetchError`. That includes the error that trips the breaker (it gets
   `suppressed=False` and is logged once), and every later `DriveCircuitOpen` (these get
   `suppressed=True`). No `DriveError` ever reaches `index_records`, so a Drive failure can never
   become a `PipelineError`. The first RUN-scope error is kept on the source (`source.fatal`)
   for the CLI summary and exit code.
2. **A RUN-scope error during listing ends the listing without aborting the command.** This
   covers `rate_limited` or `network` after retries, and `invalid_key`. Listing stops (the
   breaker is open) and the listing becomes **incomplete** (`ListingError` recorded, so no
   pruning or cleanup). The items listed so far still go through index, match and report. Their
   fetches fail fast, so they appear as `error` rows with `error_reason`, or as cached results
   when fresh. The reports are written, local work finishes normally, and the command exits 1
   with the plain-language message. The only exception is a failure to resolve the root itself,
   where there is nothing to process. That one error is reported, other sources continue, and the
   exit code is 1. §9 step 4 and ADR-033 should be read with this rule.
3. **`validate_key` never raises for connectivity.** It catches network and timeout errors and
   returns `KeyCheck(status="offline")`. Doctor prints "offline (skipped)" and still exits 0
   whether or not a key is configured.
