# Recon: current code before adding a Google Drive source

Branch `feat/drive-source` at `b02908d` (the `main` merge of `feat/more-formats`). This recon is
based on the code; `file:line` refers to `src/photos_search/` unless another path is given. Where the
docs disagree with the code, the code wins, and the disagreement is listed in §0.

## 0. Doc vs code discrepancies found

| Doc claim | Code reality |
|---|---|
| Task brief: `ImageRecord.abs_path` | No such field. `ImageRecord.path: Path` (types.py:58). `abs_path` exists on `ImageResult` (types.py:166) and as a cache column (index.py:39, 64). |
| Task brief: `Path.rglob` discovery | Not used in `src/`. Discovery is an explicit `os.scandir` stack walk (imageio.py:97-132). `rglob` appears only in tests. |
| DESIGN §3.4: "`scan` still prunes" on an empty scan | `scan` skips pruning and the engine on an empty scan (cli.py:756-762), locked by `test_export_safety.py::test_scan_on_empty_inputs_keeps_cache`. `prune_missing` itself also no-ops on an empty `present` (index.py:439-442). |
| DESIGN §2.2/§2.3/§2.6: `MAX_PENDING_IMAGES = 64`, four flush rules | The constant is `FLUSH_MAX_IMAGES = WRITE_BATCH_IMAGES` (pipeline.py:41). The threaded mode has a fifth rule, `FLUSH_MAX_AGE_S = 1.0` (pipeline.py:45, 494). |
| DESIGN §2.2: main loop `for t in threads: t.join(POLL_S)` | `alive[0].join(POLL_S)` once per iteration (pipeline.py:581-583). |
| DESIGN §6.3 step 1: `scanned` = absolute source path strings | `(st_dev, st_ino)` identity sets, with NFC strings only as a fallback (export.py:369-384). The "identity rules" paragraph in the same section is correct. |
| DESIGN §6.5: a removed ref "logs an INFO message" | There is no such log. `_collect_refs` only loads the scanned records (cli.py:310-316), so a removed ref simply drops out. `match` never prunes refs (`allow_enroll=False`, cli.py:311). |
| DESIGN §6.5 / ADR-008: `match` is read-only on the cache | `FaceIndex.__init__` always writes `meta.last_fingerprint`, even with `create=False` (index.py:184-187). |
| ADR-023: "public `pipeline.match_and_export`" | It lives in `cli.py:426` (`cli.match_and_export`). |
| ADR-019 title: "workers = 8" | `default_workers() = max(1, min(8, cpu - 2))` (config.py:32-34), which gives 8 only on machines with 10 or more cores. |
| CLAUDE.md ownership map | Not yet updated for `drive-engineer`, `security-reviewer`, or the extended architect, pipeline-engineer and docs-writer ownership that `.claude/agents/*.md` already has (env-engineer owns CLAUDE.md). |

## 1. Module map

| Module | Responsibility | Public API (abbreviated) |
|---|---|---|
| `types.py` | Frozen contracts. Imports only stdlib and numpy. | `ImageRecord`, `DecodedImage`, `DecodeFailure`, `DecodeResult`, `Detection.to_face`, `Face.min_side`, `ImageFaces`, `REPORT_COLUMNS`, `ImageResult.to_row`, `FaceMatrix`, `RefFace.usable`, `Gallery.n_usable`, `PipelineStats`, `CacheStats`, `MatchStatus`, `EngineProtocol`, `IndexProtocol`, `EMBEDDING_DIM`, `ALIGNED_SIZE` |
| `config.py` | `Settings`, TOML and CLI precedence, path resolution, nesting check | `Settings` (41-100; `cache_path`, `log_dir`, `matched_dir`, `review_dir`), `load_settings(overrides, *, config_path)` (173), `check_paths(s)` (156), `settings_to_dict(s)` (228), `default_workers()` (32), `ConfigError` |
| `imageio.py` | Discovery and decoding (path-based) | `IMAGE_EXTENSIONS` (41), `is_image_file(name)` (90), `iter_images(root)` (97), `scan_images(root) -> list[ImageRecord]` (135), `decode_image(record, max_side) -> DecodeResult` (269), `load_bgr(path, max_side)` (281) |
| `engine.py` | ORT sessions, detection, alignment, embedding, fingerprint | `FaceEngine` (268; `from_settings`, `detect`, `align`, `embed`, `warmup`, `model_fingerprint`, `provider_tag`), `PIPELINE_VERSION=1` (57), `compute_model_fingerprint` (194), `fingerprint_from_settings(s, *, provider_tag, download)` (211), `select_providers`, `expected_provider_tag`, `model_paths`, `ensure_models`, `file_sha256`, `EngineError` |
| `enroll.py` | Ref enrollment (largest face) and gallery | `enroll_ref(engine, decoded)` (56), `enroll_refs(engine, records, *, max_side)` (108), `build_gallery(refs, *, flip_augment)` (123), `EnrollmentError` |
| `index.py` | SQLite WAL cache | `FaceIndex(path, fp, *, create=True)` (135): `split_fresh`, `put_many`, `load_face_matrix`, `put_refs`, `load_refs`, `prune_missing`, `stats`, `clear`, `get_meta`, `set_meta`, `close`; `read_meta(path, key)` (114); `CacheError`; `SCHEMA_VERSION=1` (30) |
| `pipeline.py` | Decode, detect, align, batched embed, write | `index_records(records, engine, index, *, max_side, workers, batch_size, progress, stop_event) -> PipelineStats` (226), `EmbedBatcher` (75), `detect_and_align` (196), `process_image` (204), `PipelineError`, `STAGES` |
| `matcher.py` | Vectorized scoring and status | `match_images(fm, gallery, *, threshold, review_threshold, min_face_px) -> list[ImageResult]` (45), `face_scores`, `assign_status`, `summarize`, `sweep_thresholds`, `recommend_thresholds`, `NOT_INDEXED_ERROR` (15) |
| `export.py` | Export files, manifest, stale cleanup, reports | `export_results(results, outputs, *, mode, prune) -> ExportStats` (342), `write_reports(results, outputs, *, model_fingerprint, settings_summary)` (577), `dest_for` (65), `atomic_write_text` (87), `read_manifest_count` (294), `ExportStats` (35) |
| `cli.py` | Typer app with the commands `run`, `enroll`, `scan`, `match`, `evaluate`, `bench`, `doctor`, `cache clear` | `app`, `get_gallery` (356), `match_and_export` (426), `resolve_fingerprint` (288), `setup_logging` (153), `RefsChangedError` |
| `__init__.py` | Version and entry point | `__version__`, `main()` |

## 2. Data flow

### 2.1 `run` (cli.py:607-667)
1. `_settings(...)` → `load_settings` (config.py:173) resolves `refs`, `inputs`, `outputs` and `cache_dir` to absolute paths and runs `check_paths` (config.py:156-170, which rejects outputs or cache inside inputs or refs, and the reverse).
2. **Discovery.** `_scan_inputs` (cli.py:598-601) → `imageio.scan_images(settings.inputs)` (imageio.py:135-144). Missing root: `FileNotFoundError`, which is an `OSError` and so fatal with exit 1 (cli.py:203). `iter_images` walks with `os.scandir` (108) and skips dot names (117), symlinked dirs (121) and non-image extensions (124). It calls `entry.stat(follow_symlinks=True)` (126) and yields `ImageRecord(path=base/rel, rel_path=rel, size, mtime_ns)` (130-131). `base = root.absolute()`, not resolved (103). The list is sorted by `rel_path` using Python `str` order (144).
3. **Empty scan** → `_keep_previous_outputs` (cli.py:633-635, 496-506). Nothing is written, no engine is loaded, no pruning happens, and the exit code is 0.
4. **Engine-free check** `_fully_cached_index` (cli.py:562-595). Requirements: the cache file exists; `resolve_fingerprint` (288-298, provider tag from `meta`) succeeds; refs are scanned (583) and all are cached (`load_refs`); and `split_fresh(records)` has no todo. Otherwise `_make_engine` (262-279) and `_open_index` (282-285, which writes `meta['provider_tag:<pref>']`).
5. **Gallery.** On the cached path: `prune_missing(refs, ref_records)` then `_gallery_from_refs` (641-643). Otherwise `get_gallery(allow_enroll=True)` → `_collect_refs` (301-329): `scan_images(refs)`, `prune_missing(refs)`, `load_refs`, then `enroll_refs(todo)` (enroll.py:108-112 → `decode_image(rec)`, **path-based**), then `put_refs`.
6. `prune_missing(settings.inputs, records)` (cli.py:646).
7. **Index** `_index_with_progress` → `index_records` (pipeline.py:226). `split_fresh` (249); each todo record → `_safe_decode(record)` (219-223) → `decode_image(record)` (imageio.py:269) → `_decode(record.path)` (211). **Decoding happens here, from a path:** `path.stat()` (215), `Image.open(path)` (217), `path.suffix` for the MPO draft rule (230).
8. If interrupted, `_interrupted` raises exit 130 before any report or export is written (cli.py:659-660).
9. `_match_and_export` (cli.py:396-423): `load_face_matrix(records)` → `match_images` → `write_reports` → `export_results`. Empty results → nothing is written (409-412).

### 2.2 `scan` (cli.py:738-769)
Scan inputs. On an empty scan it logs a WARNING "cache prune skipped", loads no engine and returns 0 (756-762). Otherwise it runs `_make_engine`, `prune_missing(inputs)` and `index_records`. It does not match, enroll or export.

### 2.3 `match` (cli.py:772-819)
If the cache file is missing it fails with exit 1 (795-798). `resolve_fingerprint` (no sessions, no downloads) → `FaceIndex(create=False)` → `get_gallery(allow_enroll=False)`: any ref that is not fresh raises `RefsChangedError` (exit 1, cli.py:317-318) and **refs are not pruned**. Then it scans inputs (stat only, 803), applies the empty-scan rule (804-806), and runs `_match_and_export`. Inputs that are not indexed become `status=error` with `NOT_INDEXED_ERROR` (matcher.py:77-83), plus a console warning (808-813). `match` never decodes images, never creates sessions and never prunes. It does write `meta.last_fingerprint`.

### 2.4 Export path decision
`export._key_for` (export.py:57-62) builds `"matched/<rel>"` or `"_review/<rel>"` from `ImageResult.status` and `rel_path`. `_safe_rel` (50-54) rejects absolute paths and `""`, `.` and `..` parts. The dest is `outputs.joinpath(*key.split("/"))` (401). The src is `Path(os.path.abspath(r.abs_path))` (374, 390). `desired` is a dict keyed by dest key, so a duplicate `rel_path` would **silently overwrite** an earlier entry (390).

### 2.5 Cache keys and fingerprints
- Cache key: `_rec_key(r) = str(r.path)` (index.py:131-132) plus `size` and `mtime_ns`, under the bound fingerprint.
- Model fingerprint (engine.py:194-208): `sha256("v{PIPELINE_VERSION}|{sha(det)}|{sha(rec)}|{det_size}|{max_side}|{det_thresh:.4f}|{NMS_THRESH:.4f}|{provider_tag}")[:16]`. `provider_tag` is `det=<ep>;rec=<ep>` from the **effective** session providers (engine.py:338-340). `file_sha256` is memoized by (path, size, mtime_ns) (172-191). Settings such as `workers`, `batch_size`, thresholds, `min_face_px` and `export_mode` are not part of it.

## 3. Cache

### 3.1 DDL (index.py:32-81, verbatim in substance)
```sql
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS images (
  id INTEGER PRIMARY KEY, abs_path TEXT NOT NULL, rel_path TEXT NOT NULL,
  size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, fingerprint TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('ok','error')),
  width INTEGER NOT NULL DEFAULT 0, height INTEGER NOT NULL DEFAULT 0,
  n_faces INTEGER NOT NULL DEFAULT 0, error TEXT, scanned_at REAL NOT NULL,
  UNIQUE (abs_path, fingerprint));
CREATE INDEX IF NOT EXISTS images_fp ON images (fingerprint);
CREATE TABLE IF NOT EXISTS faces (
  image_id INTEGER NOT NULL REFERENCES images (id) ON DELETE CASCADE,
  face_idx INTEGER NOT NULL, x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL,
  y2 REAL NOT NULL, det_score REAL NOT NULL, kps BLOB NOT NULL, embedding BLOB NOT NULL,
  PRIMARY KEY (image_id, face_idx)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS refs (
  id INTEGER PRIMARY KEY, abs_path TEXT NOT NULL, rel_path TEXT NOT NULL,
  size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, fingerprint TEXT NOT NULL,
  n_faces INTEGER NOT NULL, x1 REAL, y1 REAL, x2 REAL, y2 REAL,
  det_score REAL NOT NULL, face_px REAL NOT NULL, embedding BLOB, flip_embedding BLOB,
  quality_ok INTEGER NOT NULL, warnings TEXT NOT NULL, error TEXT, enrolled_at REAL NOT NULL,
  UNIQUE (abs_path, fingerprint));
-- per connection: CREATE TEMP TABLE want (pos INTEGER PRIMARY KEY, abs_path TEXT NOT NULL,
--   size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL)          (index.py:83-87)
```
Blobs are little-endian float32 (index.py:104-111). Pragmas: WAL (except `:memory:`), `synchronous=NORMAL`, `foreign_keys=ON`, `busy_timeout=5000` (160-163). One connection per `FaceIndex`, used with `check_same_thread=False` and a `threading.Lock`, with explicit `BEGIN IMMEDIATE`/`DEFERRED` and rollback on any `BaseException` (211-220). `close()` runs a TRUNCATE checkpoint (511-520).

### 3.2 Validity, staleness, pruning
- **Fresh** means a JOIN of `want` to `images` or `refs` on `abs_path = want.abs_path AND fingerprint = ? AND size = want.size AND mtime_ns = want.mtime_ns` (index.py:90-97). Cached `error` rows count as fresh (they are retried only when the file changes).
- **Stale by content** (same key, different size or mtime) → todo. `put_many` does `DELETE` then `INSERT` per record, and faces go with it through the cascade (266-287). `put_refs` works the same way (394-405).
- **Other fingerprints**: invisible to every query. They are counted in `CacheStats.n_stale_rows` (478-485) and removed only by `cache clear` (503-509, which deletes images, faces and refs, keeps `meta` and runs VACUUM).
- **`prune_missing(root, present)`** (438-458): with an empty `present` it logs a WARNING and returns 0. Otherwise it deletes `images` **and** `refs` rows under **all** fingerprints whose `abs_path` starts with `str(root.absolute()).rstrip(os.sep) + os.sep` (a `substr` prefix, safe for `%` and `_`) and is not in `present`. Callers: `run` (cli.py:642, 646), `_collect_refs` when `allow_enroll` (312), `scan` (765) and `evaluate` (866).
- Lookups touch only the requested rows (the temp `want` table), never the whole cache.

### 3.3 `meta` and versioning
Keys: `schema_version` and `created_at` (written only when absent, 168-178), `last_fingerprint` (on **every** open, 184-187; read by `cache clear`, cli.py:1102) and `provider_tag:<pref>` (cli.py:284; read by `resolve_fingerprint` via the read-only `read_meta`, index.py:114-128). **Versioning**: `SCHEMA_VERSION = 1`. A stored version greater than 1 raises `CacheError` (179-183). A lower or equal version is accepted as is. **There is no migration mechanism.** Because the DDL is `IF NOT EXISTS`, new columns or tables would never reach an existing DB. With `create=False`, the DDL is not run at all (164-165).

## 4. Export and cleanup (export.py)

- **Modes** (`_Exporter.create`, 159-196). `copy`: `shutil.copy2(src, .<name>.tmp-<pid>)` then `os.replace` (143-151). `hardlink`: `os.link` to a temp name then replace; on `OSError` it copies instead, with manifest mode `copy-fallback` and one WARNING (166-183). `symlink`: `os.symlink(str(src))` to a temp name then replace (184-195). `_place` refuses a directory dest (137-140).
- **Idempotency** `_is_done` (101-116). copy: a regular non-link file that is not `samefile` with src and has equal size and equal `mtime_ns // 1e9`. hardlink: `samefile` and not a symlink. symlink: `readlink == str(src)`. A `copy-fallback` entry counts as done for hardlink mode if it passes the copy check (409-413).
- **Manifest** `outputs/.manifest.json`: `{"version": 1, "entries": {"<matched|_review>/<rel>": {"src": "<abs path>", "mode": "copy|hardlink|symlink|copy-fallback", "size": int, "mtime_ns": int, "ino": int (hardlink only), "target": str (symlink only)}}}`. Keys are sorted, `indent=2`, `ensure_ascii=False`, and it is written atomically (558-563). The fingerprint comes from `lstat(dest)` (216-230). Older entries without it are trusted (233-259, 206-213).
- **Safety rules and the tests that lock them in** (tests are `tests/test_export.py` unless another file is named):
  1. **Pre-existing dest not in the manifest is never overwritten** (416-422): `test_user_file_in_the_way_is_untouched`, `test_stale_cleanup_only_removes_tool_files`.
  2. **User-replaced dest** (does not match its recorded identity) is never overwritten or removed, and its entry is dropped (423-429, 508-514): `test_export_identity.py::test_user_replaced_export_is_never_overwritten_or_removed`, `test_symlink_repointed_elsewhere_is_user_owned`, `test_relative_symlink_to_src_is_user_owned`.
  3. **No writes or deletes through symlinked parent dirs** (119-130, 402-405, 503-507): `test_symlinked_dir_inside_matched_is_never_written_through`, `test_symlinked_dir_never_deleted_through`, `test_symlinked_dir_never_removed_through_on_cleanup`.
  4. **Mode switch replaces the dest; a copy is never a hardlink** (109-110): `test_mode_change_replaces`, `test_hardlink_then_copy_becomes_real_copy`, `test_copy_then_hardlink_becomes_hardlink`, `test_tool_symlink_matching_its_target_is_replaced_on_mode_switch`.
  5. **Empty-scan rule (ADR-023 rule 1).** The CLI stops before export (cli.py:633-635, 804-806), and `export_results([])` is itself a no-op (358-363): `test_export_safety.py::test_emptied_inputs_keep_all_exports_and_reports[run|match]`, `test_empty_results_is_a_noop`, `test_empty_results_without_manifest_writes_nothing`, `test_export_identity.py::test_match_and_export_with_no_results_writes_nothing` and `..._keeps_previous_outputs`, `test_hardening.py::test_empty_inputs_run`. Cache side: `test_export_safety.py::test_scan_on_empty_inputs_keeps_cache`, `test_index.py::test_prune_missing_empty_present_is_noop`.
  6. **Only provably stale exports are removed (ADR-023 rule 2).** A removal candidate must have a src identity that stats (else `kept_missing`, 469-474), was scanned (else `kept_unscanned`) and is not `NOT_INDEXED` (else carried over) (475-483): `test_export_of_missing_source_is_kept`, `test_export_safety.py::test_deleted_sources_keep_their_exports`, `test_not_indexed_keeps_previous_export`, `test_other_error_still_cleans_up`, `test_event_folders.py::test_event_folder_renamed_keeps_old_export`. Identity, not path string: `test_export_identity.py::test_symlinked_inputs_alias_counts_as_scanned`, `test_case_spelled_inputs_alias_counts_as_scanned`, `test_export_results_alias_abs_path_counts_as_scanned`, `test_nfc_manifest_key_for_nfd_folder_leaves_no_stale_duplicate`.
  7. **Case and normalisation aliases are never deleted** (`_aliases_desired`, 306-324, 466-467): `test_case_alias_keys_never_delete_the_desired_export`, `test_case_alias_desired_key_survives_status_move`.
  8. **Mass-removal guard (ADR-023 rule 3).** More than 20 candidates **and** more than 50 % of the old manifest → skip all of them, count them in `cleanup_skipped` and log a WARNING (327-329, 491-500): `test_mass_removal_guard`, `test_mass_removal_guard_boundaries`, `test_kept_exports_do_not_count_toward_mass_guard`, `test_export_safety.py::test_mass_removal_guard_skips_cleanup`.
  9. **`--prune-exports`** (cli.py:128-134, config `prune_exports`) bypasses **only** rule 8: `test_export_safety.py::test_prune_exports_flag_forces_cleanup`, `test_prune_exports_flag_on_run`, `test_prune_exports_toml_and_cli_precedence`.
  10. **Missing or corrupt manifest → no cleanup**, then a fresh manifest is written (280-291, `old is None` at 447): `test_missing_manifest_skips_cleanup`, `test_corrupt_manifest_skips_cleanup`.
  11. **Dest gone → entry dropped** (464-465): `test_export_identity.py::test_manually_deleted_export_with_missing_source_drops_entry`, `..._with_present_source_is_recreated`.
  12. **Interrupt safety.** On any `BaseException` the manifest records every owned file still on disk, then the exception is re-raised (524-541): `test_hardening.py::test_cli_ctrl_c_during_export`. No temp files are left behind: `test_no_temp_files_left`.
  13. Sources are only read: `test_sources_untouched_and_nothing_written_outside`. Empty dirs are pruned up to `matched/` and `_review/` (332-339, 520).

## 5. Reports (export.py:577-618)
- `REPORT_COLUMNS = ("path","status","best_score","n_faces","best_bbox","error")` (types.py:157). Rows come from `ImageResult.to_row()` (types.py:176-196). `path` is `rel_path` (POSIX, relative to inputs), **not** the absolute path. `best_score` is `round(float, 4)` or None, `n_faces` is an int, `best_bbox` is `"x1,y1,x2,y2"` with rounded ints (quoted by csv) or `""`, and `error` is the message or `""`.
- Rows are sorted by `rel_path` (Python `str` order) inside `write_reports` (585), independent of input order (`test_reports_deterministic_and_order_independent`).
- `report.csv`: `csv.writer`, `\n` line terminator, header row, None rendered as `""` (588-593).
- `report.json`: `{"version": 1, "model_fingerprint": fp, "settings": {threshold, review_threshold, min_face_px, flip_augment} (cli.py:379-385), "summary": {match, review, no_match, no_face, error, total}, "results": [rows]}`, `indent=2`, `ensure_ascii=False`, trailing `\n` (595-603). There are no timestamps.
- Both files are written as temp files, fsynced, then swapped in back to back (605-617) at `outputs/report.csv` and `outputs/report.json`. The locking tests are `test_write_reports_csv`, `test_write_reports_json`, `test_types.py::test_to_row_*` and `test_hardening.py::test_run_then_match_byte_identical_fake`.

## 6. Concurrency (pipeline.py)
- **Sequential** when `workers == 0` or when there is nothing to do (270-337): decode, detect and align, then batch, all in the main thread.
- **Threaded** `_ThreadedRun` (361-601) uses three daemon threads: `feeder` (owns `ThreadPoolExecutor(workers, "decode")`, 440-459), `inference` (the only engine caller, 469-514) and `cache-writer` (the only `put_many` caller, 529-558). The main thread polls with `alive[0].join(POLL_S)` and reports progress (581-584).
- **Bounds**: `inflight = Semaphore(2*workers)` (391), `decoded_q: Queue[DecodeResult](2*workers)` (392), `write_q: Queue[ImageFaces](4*batch_size)` (393). The imageio `_LARGE_DECODE_SEM(2)` serializes decodes above 40 MP (imageio.py:64-67, 238-255).
- **Constants** (37-47): `POLL_S=0.1`, `IDLE_FLUSH_S=0.05`, `WRITE_BATCH_IMAGES=64`, `WRITE_MAX_DELAY_S=1.0`, `FLUSH_MAX_IMAGES=64`, `FLUSH_MAX_AGE_S=1.0`, `JOIN_TIMEOUT_S=30`. `test_pipeline.py::test_flush_constants` locks them.
- **Flush rules** (inference, 491-496): `n_crops >= batch_size`, or `n_images >= FLUSH_MAX_IMAGES`, or the oldest pending image is at least `FLUSH_MAX_AGE_S` old, or idle for `IDLE_FLUSH_S` (477-480), or end of input (481-484). Writer commits (550-556): 64 images, or 1.0 s since the first queued item, or upstream done.
- **Stop and Ctrl+C.** Every blocking call polls `stop` (ADR-016). On stop, inference discards the partial batch (those images stay todo) and drains `decoded_q` (500-509), while the writer drains `write_q` and commits the complete images (542-549). The main thread catches `KeyboardInterrupt`, sets `stop` and joins against a 30 s deadline; a second Ctrl+C propagates (585-597). A `KeyboardInterrupt` inside a worker counts as a stop, not an error (405-409). Other errors → `PipelineError` (598-601). `cli._guard` maps Ctrl+C to exit 130 (cli.py:224-226). Enrollment is sequential in the main thread (enroll.py:112), not in the pipeline.
- **Paths vs bytes.** Only `ImageRecord` (a path) flows from the feeder to the pool. The pool thread opens the **file itself** (`Image.open(path)`) and emits decoded **pixels** (`DecodedImage`). No stage ever holds raw file bytes, so the natural place for a Drive download is inside `_decode_job`/`_safe_decode`, where `inflight` already bounds it to `2*workers`.

## 7. Types (types.py) and consumers
| Type | Fields (abbreviated) | Consumers |
|---|---|---|
| `ImageRecord` (54-65) | `path: Path`, `rel_path: str`, `size: int`, `mtime_ns: int` (frozen, slots) | imageio (creates), pipeline, index, enroll, matcher, cli, conftest `record_for` (tests/conftest.py:256-264) |
| `DecodedImage` / `DecodeFailure` / `DecodeResult` (68-92) | `record`, `image`, `scale`, `orig_width`, `orig_height` / `record`, `error` | imageio, pipeline, enroll |
| `Detection` → `Face` (100-136) | bbox, kps, det_score (+ embedding) | engine, pipeline, enroll, index |
| `ImageFaces` (139-150) | `record`, `faces`, `width`, `height`, `error` | pipeline, index |
| `ImageResult` (161-196) | `rel_path`, `abs_path: Path`, `status`, `best_score`, `n_faces`, `best_bbox`, `error`; `to_row()` | matcher (positional construction, matcher.py:79, 87, 106), export, cli |
| `FaceMatrix` (199-224) | records, indexed, n_faces, errors, embeddings, face_image, bboxes, min_side, det_scores | index, matcher |
| `RefFace`, `Gallery` (232-282) | enrollment outcome and gallery matrix | enroll, index, cli, matcher |
| `PipelineStats`, `CacheStats` (290-328) | counters | pipeline, index, cli |
| `EngineProtocol`, `IndexProtocol` (336-427) | see §1 | pipeline, enroll, cli, tests (`FakeEngine`) |

## 8. Agents and docs
- Agents (`.claude/agents/`). **architect**: PLAN, DESIGN, DECISIONS, `types.py`, `sources/__init__.py`, `sources/base.py`, `docs/drive/{RECON,DESIGN}.md`. **env-engineer**: pyproject, uv.lock, .gitignore, .python-version, CLAUDE.md. **vision-engineer**: engine, imageio, enroll. **pipeline-engineer**: config, index, pipeline, matcher, export, cli, `__init__`, `sources/local.py`, `export_drive.py`. **drive-engineer** (new): `sources/drive*.py`, `sources/drive_url.py`, `http*.py`, `docs/drive/API_NOTES.md`. **test-engineer**: tests. **perf-engineer**: benchmarks (src only with the Phase 6 lock). **quality-evaluator**: `scripts/eval_*.py`, EVAL.md. **docs-writer**: README, USAGE, `.env.example`. **code-reviewer** and **security-reviewer** (new): read-only. The orchestrator owns `docs/PROGRESS.md` and `docs/drive/PROGRESS.md`.
- Docs: `BUILD_PROMPT.md`, `DRIVE_PROMPT.md` (untracked), `CLAUDE.md`, `README.md`, `docs/{PLAN,DESIGN,DECISIONS,PROGRESS,USAGE,EVAL}.md`, `docs/drive/PROGRESS.md`. ADR-001 through ADR-023 exist; the ones that bear on this work are 004 (cache key), 006 and 023 (manifest and safety), 008 (`match` from cache), 014 (fingerprint), 015 (`to_row` types), 016 (shutdown) and 020 (engine-free run).
- pyproject: Python 3.12 or later; dependencies are insightface, numpy, onnxruntime, opencv-headless, pillow, pillow-heif, rich and typer (**no HTTP client yet**). Dev dependencies: pyright, pytest, pytest-cov, ruff (**no respx**). Pytest markers `integration` and `personal`.

## 9. Seams

### 9.1 Minimal plug-in points for a source (items = source id + version key, content = bytes)
1. **Discovery**: `cli._scan_inputs` (cli.py:598-601) is the single inputs entry point for `run`, `scan`, `match`, `evaluate` and `bench`. Refs call `scan_images` directly (cli.py:308-310, 572, 583). A `Source.list()` would return records here, and it needs a tri-state result (complete / empty / incomplete) so the empty-scan rule can tell "empty" from "listing failed".
2. **Record identity**: `ImageRecord` (types.py:55-65) plus `index._rec_key` (index.py:131-132). The cheapest mapping that needs no schema change is a synthetic `path` (for example `drive:<fileId>`, or a path under a virtual root) in `abs_path`, byte size in `size` and a version key in `mtime_ns`. Any new field must be added at the end with a default, which needs an ADR.
3. **Content fetch and decode**: `pipeline._safe_decode` (pipeline.py:219-223) and `enroll.enroll_refs` (enroll.py:112) both call `imageio.decode_image` → `_decode(path)` (imageio.py:211-217). A bytes variant (`Image.open(BytesIO)`) must reproduce the empty-file check (215) and the **suffix-dependent MPO draft rule** (230) from the item name to stay pixel-identical.
4. **Export of matched items**: `export_results` / `_Exporter.create` (export.py:159-196) and `_is_done` (101-116) assume `src` is a local file. Drive exports need a separate writer (`export_drive.py`) with its own safe-name mapping and manifest identity.
5. **Cleanup and prune gating**: `index.prune_missing` (index.py:438-458, a filesystem-root prefix) and the export stale classification (export.py:447-523, `_ident(src)` via `os.stat`) must be scoped per source and gated on a complete listing.
6. **Reports**: `REPORT_COLUMNS` and `to_row` (types.py:157, 176-196) and `write_reports` (export.py:577-618). Extra columns only when a Drive source is present (docs/drive/PROGRESS.md).
7. **Settings and CLI**: `config._PATH_FIELDS` and `check_paths` (config.py:21, 156-170), `InputsOpt` (cli.py:100). The API key must never reach `Settings`, because `settings_to_dict` is logged at INFO (cli.py:193).

### 9.2 Every place that assumes "an image is a local file path"
| file:line | Note |
|---|---|
| types.py:56-65 | `ImageRecord` identity is (path, size, mtime_ns); `path: Path`; size and mtime documented as `os.stat` |
| types.py:166 | `ImageResult.abs_path: Path` |
| types.py:388, 415-418 | `IndexProtocol.split_fresh` docstring keys on abs_path; `prune_missing(root: Path, ...)` is prefix-under-root |
| imageio.py:90-94 | `is_image_file(name)`: extension filter on a file name |
| imageio.py:97-132 | `os.scandir`, `entry.is_dir`/`is_file`/`stat`, `ImageRecord(path=base/rel)` |
| imageio.py:135-144 | `scan_images` requires `root.exists()`/`is_dir()`, raises `FileNotFoundError` |
| imageio.py:211-217 | `_decode(path)`: `path.stat().st_size`, `Image.open(path)` |
| imageio.py:230 | `path.suffix` selects the JPEG/MPO draft policy (affects pixels) |
| imageio.py:269-272, 281-283 | `decode_image` uses `record.path`; `load_bgr(path)` |
| enroll.py:112 | refs decoded via `decode_image(rec)` (path) |
| pipeline.py:219-223, 295, 429 | `_safe_decode(record)` → path decode, in the main thread or pool threads |
| pipeline.py:177, 346, 353 | logs `rel_path` (fine for Drive only if names are sanitized) |
| index.py:1, 39, 64, 85 | `abs_path` columns and the `want.abs_path` temp column |
| index.py:90-97 | fresh JOIN on abs_path + size + mtime_ns |
| index.py:131-132 | `_rec_key = str(r.path)` |
| index.py:266-269, 377, 396-397 | upsert keyed on abs_path |
| index.py:438-458 | `prune_missing`: `root.absolute()` + `os.sep` prefix |
| matcher.py:79, 87, 106 | `ImageResult(rec.rel_path, rec.path, ...)` |
| export.py:65-68, 57-62 | dest mirrors `rel_path` under `outputs/` |
| export.py:101-116 | `_is_done`: `samefile(dest, src)`, `src.stat()` |
| export.py:143-151, 170, 188 | `shutil.copy2(src)`, `os.link(src)`, `os.symlink(str(src))` |
| export.py:216-218 | manifest `src` = local path string |
| export.py:262-268, 374-384 | `_ident(os.path.abspath(r.abs_path))` → `(st_dev, st_ino)` scanned set |
| export.py:468-484 | stale classification: `_ident(entry["src"])`; a non-path src → `kept_missing` forever |
| cli.py:99-100 | `--refs` and `--inputs` are `Path` options |
| cli.py:308-313, 326 | refs scan, prune under `settings.refs`, `by_path` keyed on `record.path` |
| cli.py:500, 758 | log "no images found under <inputs path>" |
| cli.py:572-590 | `_fully_cached_index` rescans refs from disk and uses `split_fresh(records)` |
| cli.py:598-601, 632, 646, 755, 765, 803, 865-866, 944 | inputs scan and `prune_missing(settings.inputs)` |
| cli.py:193 | logs full settings (paths) at INFO |
| config.py:21, 41-43, 156-170, 194-197 | `inputs` is a resolved path; nesting check assumes it |
| tests/conftest.py:256-264 | `record_for(path, root)` builds records from `stat` |

## 10. Risks (ranked, highest first)
1. **Cache invalidation or loss for local users.** Any change to `_rec_key` (index.py:131), to what `ImageRecord.path` holds for local files, to `size` or `mtime_ns` semantics, or to the fingerprint inputs (engine.py:204-207) makes every local row stale and forces a full re-scan. A `prune_missing` with a changed prefix could **delete** valid rows (it spans all fingerprints). There is no migration path (index.py:179 accepts old versions as is, and `IF NOT EXISTS` DDL never alters tables). Bumping `SCHEMA_VERSION` makes old binaries refuse the DB. Refactoring `_decode` to take bytes must keep pixels identical, including the `path.suffix` MPO rule, or `PIPELINE_VERSION` must be bumped (a full re-scan).
2. **Byte-identical local reports.** `REPORT_COLUMNS`, `to_row` types and rounding, the `rel_path` sort, JSON key order, `REPORT_VERSION`, and the `settings` summary keys (cli.py:379-385) are all locked by tests and by `.scratch/baseline_ref/`. Adding a column, a settings key or a source prefix to `path` for local runs breaks them. Mixed runs have a second problem: equal `rel_path` values from two sources collide in the report sort and in `desired` (export.py:390, silent overwrite).
3. **Export safety regressions.** Drive items have no `os.stat`-able src, so if they go through `export_results` they become `kept_missing` forever and inflate or deflate the mass-guard denominator (`len(old)`, export.py:491). A shared manifest lets one source's run classify the other source's entries. A Drive listing that fails partway, if treated as "0 images" or "missing", would violate ADR-023. `prune_missing`, stale cleanup and the empty-scan rule all need an explicit "listing complete" signal.
4. **ADR-016 shutdown guarantees.** Network downloads inside pool threads must honour `stop` and use finite timeouts, or Ctrl+C will hit the 30 s `JOIN_TIMEOUT_S` (pipeline.py:591-597). Download bytes held beyond `2*workers` items would break the memory bound.
5. **`match` and engine-free `run` semantics.** Both assume discovery is a cheap local stat. With a Drive source, `match` would need network access (or a cached listing) to know its records, and `_fully_cached_index` rescans refs locally. Any design must keep `match` model-free and decode-free.
6. **CLI and config behaviour.** `--inputs` is mandatory in practice (`scan_images` raises when missing) and nesting-checked. New source options must leave local defaults, exit codes (1 fatal, 130 interrupt) and help text of existing flags unchanged. Logging `settings_to_dict` at INFO would leak an API key if the key were ever a setting.
7. **Test coupling.** About 500 tests construct `ImageRecord(path=..., rel_path=..., size=..., mtime_ns=...)` and `ImageResult` positionally (matcher.py:79). Reordering or renaming fields breaks them, while appending defaulted fields is safe. The `FakeEngine` and `cli_project` fixtures patch `cli._make_engine` and `cli.resolve_fingerprint`, so these names are de facto test seams.
