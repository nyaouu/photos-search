# Google Drive source: benchmark results (Phase 6)

Scope: `photos-search run --drive URL` against a fake Drive served from a local HTTP server.
No real Google traffic. Every number comes from `benchmarks/drive_bench.py` (raw JSON lines in
`benchmarks/drive_results.jsonl`) or `benchmarks/thumb_offline.py`. **Final state: no `src/`
change was kept.** E2 met the keep rule but was reverted with the src lock (see the log), so
"final" equals the baseline.

## Setup

| | |
|---|---|
| Machine | Apple M5, 10 cores, 16 GB; CoreML for detect and embed (`det=coreml;rec=coreml`) |
| Code | branch `feat/drive-source` at `fb40b18` (plus uncommitted doc/ADR-038 edits by others; no bench-relevant src change) |
| Settings | defaults: `workers=8`, `batch_size=32`, `max_side=1920`, threshold 0.45 / review 0.35, `min_face_px=40`; Drive defaults `concurrency=8`, `rate_per_s=10`, `burst=10`, `inflight_mb=512` |
| Server | `http.server.ThreadingHTTPServer` on 127.0.0.1 in a **separate process**, HTTP/1.1 keep-alive. It implements `files.list` (`q='<id>' in parents`, pageToken pagination, max page 1000), `files.get` metadata, and `alt=media` |
| Network model | **80 ms** before every response; +2 RTT (160 ms) on the first request of each TCP connection (TCP + TLS 1.3); **50 Mbit/s per connection**; **400 Mbit/s total link cap** (64 KiB paced chunks) |
| Client wiring | the real `DriveClient`, through its existing `transport=` constructor parameter. `LoopbackTransport(httpx.HTTPTransport)` rewrites `https://www.googleapis.com` to the loopback port after the client's own URL checks: real sockets and httpcore pooling, no src change, and no override that production code honors |
| Dataset | `benchmarks/data/synth` (from `make_dataset.py`): 300 images, 1.19 GiB (224 JPEG, 39 PNG, 37 HEIC; 1–48 MP), public InsightFace samples only. Drive tree: `root/year_{2024,2025}/album_{0..6}/` (10 list calls). `--copies 3` serves it 3× under `set_{0,1,2}/` = 900 images, 3.5 GiB, 31 list calls |
| Gallery | the upscaled public `t1` sample (as `run_bench.py`): 25 match, 115 no_match, 160 no_face |
| Method | in-process CLI (`typer` main) with the engine built once, plus a warm-up run; then per run: cold run (fresh cache and outputs), incremental re-run (same cache and outputs), then `drive ls`. 20 s idle before each cold run; median of 3 runs. Decisions: `report.csv` rows (no timing fields) are compared with the saved baseline reference. |

Metric definitions: **wall** is the whole CLI command. **img/s** = images / wall. **TTFR** = command
start → first embedded batch leaves the inference thread. **list** = root `files.get` + the whole
listing. **export** = `export_drive_results` (matched originals are downloaded again).
**infer busy while dl** = share of the time with ≥ 1 download pending (including token-bucket,
semaphore and budget waits) during which detect/align/embed was running. **dl idle** = gaps with
no download pending between the first and last download. **Peak RSS** = current-RSS sampler
(`ps`, 0.2 s), max over runs. The engine is created once per process (5.7–7.3 s, not counted).

## Baseline (median of 3)

| images | wall s | img/s | TTFR s | list s | index s | export s | analysis MB | export MB | infer busy while dl | dl idle | peak RSS MB | re-run s | re-run list s | re-run MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 300 | **46.28** | **6.48** | 1.73 | 1.14 | 33.79 | 11.11 | 1189 | 52 | 35% | 0% | 974 | 1.18 | 1.13 | **0** |

Per-run wall: 46.28 / 46.30 / 46.25 s (±0.1%). Pipeline busy seconds: fetch 230 (summed over
threads), decode 26.5, detect 6.5, embed 5.0, write 0.02. Server: 1 get + 10 list + 325 media
(300 analysis + 25 export), 9 TCP connections.

Where the time goes:
1. **Indexing is capped by the client token bucket** (10 req/s, every request takes a token):
   300 downloads need ≥ 30 s, and indexing took 33.8 s. Bandwidth alone would allow 24.9 s
   (1189 MB / 50 MB/s), and decode needs only 26.5 busy-s over 8 threads.
2. **Export re-downloads every matched original, one at a time: 11.1 s = 24% of wall**
   (25 files, 52 MB, 4% more bytes, 8% more requests). Each file pays 80 ms plus a
   single-connection transfer (50 Mbit/s).
3. Inference is idle 65% of the time: the run is network-bound, not compute-bound. Downloads
   are never idle (0%). **Overlap target:** downloads never wait on inference, and inference
   waits only because the network cannot feed it faster.

## Targets

| target | result |
|---|---|
| downloads and inference overlap | yes: downloads are pending 100% of the index window; inference runs during 35% of it (the rest is waiting for bytes). The tail after the last download is 0.26 s. |
| unchanged-folder re-run: 0 downloads, about the listing time | **met**: 0 media requests and 0 bytes at 300 and at 900 images. 300: 1.18 s vs 1.13 s listing (`drive ls` 1.13 s). 900: 3.06 s vs 2.99 s listing (`drive ls` 3.00 s). Reports are byte-identical to the cold run. |
| memory bounded regardless of folder size | **met**: peak RSS 974 MB at 300 images vs **1049 MB at 900** (3× images and bytes, +8%, within run-to-run noise: single 300-image runs ranged 828–1126 MB). The byte budget peaked at 105 MB of 512 MB at 900 images (142 MB with a 16-thread pool). Engine + CoreML ≈ 0.7–1.0 GB of that. |

900 images (`--copies 3`, c8, 1 run): wall 135.0 s, 6.67 img/s, TTFR 3.60 s (listing 2.99 s must
finish first), index 98.4 s (floor 97.5 s from the token bucket), export 33.3 s (75 files), 0 fetch failures.

## Experiment log

Keep rule: ≥ 3% faster wall with identical decisions. Stop rule: two consecutive experiments
below 5%, or 10 experiments. All runs had identical report rows (0 diffs vs the reference).

| # | hypothesis | change | wall s (median) | Δ vs base | decisions | outcome |
|---|---|---|---|---|---|---|
| E1a | fewer connections save nothing | `--drive-concurrency 4` | 76.41 | **−65%** | identical | rejected: bandwidth-bound (4 × 50 Mbit/s) |
| E1b | more connections hide the per-connection cap | `--drive-concurrency 16` | 43.62 | **+5.7%** | identical | meets the rule, but **not kept**: needs a default change (DESIGN §13.1 / ADR-031 say 8; `tests/test_config_drive.py` pins 8), and see the recommendation |
| E1c | same | `--drive-concurrency 32` | 43.27 | +6.5% | identical | same as E1b. Index 30.8 s = token-bucket floor, so no further headroom |
| E2 | at c8 the gain comes from pool threads that decode (and so do not download), not from connections | `cli._index_drive`: pool = `concurrency + decode_limit` (16 threads), HTTP still capped at 8 | 44.62 | +3.6% | identical | met the keep rule (runs 44.81 / 44.62 / 43.78). **Reverted** when the orchestrator withdrew the src lock. Gets ~60% of E1b's gain with no extra connections to Google |
| E3 | parallel export downloads remove most of the 11.1 s export stage | a CLI-level prefetching `DriveDownloader` (manifest-predicted new exports into a private spool, then copied under the O_EXCL contract) | not measured | n/a | n/a | **reverted unmeasured** (the edit stalled; the orchestrator restored cli.py; the diff is in `.scratch/perf_prefetcher_experiment.diff`). Expected ceiling: export 11.1 s → ~1.5 s (52 MB / 50 MB/s + RTT), about −20% wall |

After E2 (< 5%), the src lock was withdrawn, so no further src experiments were run. The rest of
the Phase 6 list is covered by measurement or analysis:

| item | evidence | estimate / verdict |
|---|---|---|
| AsyncClient vs thread pool | `drive_bench.py clientmicro`, 300 files, 8-way. Shaped link: threads 29.77 s / 3.4 CPU-s, asyncio 29.84 s / 5.4 CPU-s. Unshaped loopback: threads 0.57 s, asyncio 0.73 s | **no gain** (equal when network-bound; slower and more CPU otherwise). No rewrite. |
| HTTP/2 (`httpx[http2]`) | not measurable locally (the stdlib server speaks only HTTP/1.1; an h2c server would be a new dependency for the benchmark alone) | the handshake saving is ~8 conns × 160 ms, once per command (< 0.5% of 46 s). One multiplexed TCP connection is also exposed to head-of-line loss and a per-connection throughput cap. **Not recommended.** |
| overlap listing with downloading | listing = 1.14 s of 46.3 s (2.5%); 2.99 s of 135 s at 900 | wall ceiling < 2.5%: listing requests take tokens from the same bucket, which is what bounds indexing. **TTFR** would improve (1.73 → ~0.9 s; 3.60 → ~1 s at 900). Below the keep rule for wall time. |
| order downloads by size | the index tail after the last download is 0.26 s | wall ceiling ≈ 0.6%; it could only move TTFR. Below the keep rule. |
| `inflight_mb` 256 / 1024 | budget peak 105–142 MB of 512 MB | never binding at these sizes: 0% by construction. 256 MB would still not bind here; keep 512 MB for 50–200 MB originals. |
| overlap local and Drive `index_records` | local synth indexes in 7.4 s (thumb_offline "full") while Drive indexing is network-bound (inference 35% busy) | ceiling = the local run's wall, hidden behind Drive downloads (a single call with per-record fetch). Worth it only for large mixed runs; needs a pipeline change and an ADR. Not run. |

## Thumbnail fast path (DESIGN §16.1): offline analysis

`benchmarks/thumb_offline.py`: each synth image made upright and saved as a JPEG (q85, long side
≤ 1600) = the `thumbnailLink=s1600` stand-in. Both sets are indexed with the real engine and
default settings, and matched with the same gallery. Thumbnail boxes are scaled back to original
pixels before matching (the `orig_size=` design). Ground truth = full size.

| | full size | s1600 | Δ |
|---|---|---|---|
| bytes | 1189 MB | 64 MB | **18.7× fewer** |
| decode busy (8 threads) | 34.8 s | 1.6 s | −95% |
| local index wall (median of 3) | 7.36 s | 4.49 s | −39% |
| per-file status agreement | | | **300 / 300** |
| match precision / recall (full = truth) | | | 1.00 / 1.00 (25 matches) |
| faces detected | | | identical on every image |
| best-score delta | | | mean −0.0007, median abs 0.0025, **max abs 0.022** |

With raw thumbnail boxes (no rescale), the decisions were also identical (no face is near
`min_face_px` here). Full-size statuses also equal the Drive runs' (25 / 115 / 160), a
cross-check of the harness.

**Verdict: not adopted** (stays unimplemented, default OFF).
1. Equal decisions are shown only on synthetic data with large, clean faces. §16.1 requires the
   **eval set**, which this agent may not read. A 0.022 score shift can flip borderline
   match/review decisions on real photos.
2. On Drive the gain is small at the default settings. Each thumbnail is still one request
   (plus a `googleusercontent` redirect hop), so the 10 req/s bucket keeps indexing at ≥ 30 s
   per 300 files. The bandwidth saving (24.9 s → 1.3 s at 400 Mbit/s) is hidden under that
   floor.
3. The gain is large only on slow links: at 50 Mbit/s total, 1189 MB takes ~200 s vs ~11 s.
   Exports still need the originals.

Revisit as an opt-in `--drive-thumbnails` for slow links, only after an eval-set comparison by
the quality-evaluator.

## Recommendations

1. **Do not raise the default `concurrency` (keep 8).** c16/c32 are about 6% faster here, but
   only because 8 pool threads also decode, and the local server never throttles. The live run
   hit Google's "automated queries" block (ADR-038) at c8, so more parallel connections to
   Google is the wrong direction. The same speed-up without more connections is **E2 (pool =
   concurrency + decode_limit, +3.6%, identical decisions)**: re-apply it with an ADR amending
   DESIGN §4.7 ("workers = drive.concurrency").
2. **Keep `rate_per_s = 10`.** It is the binding limit (index 33.8 s vs a 30 s floor) and the
   obvious lever, but the live block argues for fewer requests, not more.
3. **The biggest remaining cost is the export double-download: 24% of wall, +8% requests,
   +4% bytes, and every matched original is fetched twice.** Re-downloading is exactly the
   repeated-traffic pattern that preceded the live anti-automation block. Prefer reusing the
   analysis bytes (DESIGN §16 item 10: spool match/review candidates' bytes during indexing,
   or keep them for files that match) over the parallel prefetcher (E3). The prefetcher saves
   time but not requests and adds parallel bursts. Reuse removes both, at a disk and privacy
   cost to weigh in an ADR.
4. Listing/index streaming, size ordering and the byte budget are below the keep rule for wall
   time. Streaming would help only TTFR on large trees (3.6 s at 900 images).

## Reproduce

```bash
uv run python benchmarks/make_dataset.py                       # if benchmarks/data/synth is missing
caffeinate -i uv run python benchmarks/drive_bench.py run --runs 3 --label baseline --save-reference
caffeinate -i uv run python benchmarks/drive_bench.py run --runs 3 --concurrency 16 --label c16
caffeinate -i uv run python benchmarks/drive_bench.py run --copies 3 --runs 1 --label x3-c8
caffeinate -i uv run python benchmarks/drive_bench.py clientmicro --runs 3
cd benchmarks && caffeinate -i uv run python thumb_offline.py --runs 3
```
Work dirs: `benchmarks/data/drive_work/`, `benchmarks/data/synth_thumb1600/`,
`benchmarks/data/drive_reference/` (all git-ignored).
