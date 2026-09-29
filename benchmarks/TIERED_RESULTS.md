# Tiered Drive source: simulated-Google benchmark (Phase 6)

`benchmarks/tiered_bench.py` runs the real CLI (`photos-search run --drive`) with the real
engine (CoreML, Apple M5) against a respx fake Google. There is no real network. Pacing is **not**
sped up: each run uses the real `DriveSettings` defaults plus the experiment's overrides. Raw
JSON lines: `benchmarks/tiered_results.jsonl`.

## Simulated Google

| model | value |
|---|---|
| latency before the first byte | 80 ms per request |
| bandwidth | 50 Mbit/s per request |
| rate limits (1 s window → 429, `Retry-After: 2`) | API 10/s · thumbnails 20/s · media 5/s |
| media hard block (HTML "sorry", rest of the run) | > 60 files or > 600 MB within 60 s (modelled on the live block after 86 files / 836 MB in about 69 s) |
| thumbnail hard block | > 150 thumbnails within 10 s |

Dataset: `synth` (300 images, 1.25 GB, 25 owner matches, parity harness renderings `typical` at
1200 or 1600 px). Each experiment runs 3 times; wall time is the median.

## Results

| experiment | alt=media | block events | 429s | requests | MB | wall s (3 runs) | deferred | exit |
|---|---|---|---|---|---|---|---|---|
| **old behaviour** (`tier full`, media 10/s, 8 parallel) | 62 | **3/3 runs blocked** | 19 | 69 | 218 | 42.4 (37.8, 42.4, 42.8) | 238 | 1 |
| `tier full` with the new pacing | 61 | **3/3 runs blocked** | 0 | 64 | 214 | 73.1 | 239 | 1 |
| **defaults** (`auto`, 1200 px) | **34** | **0** | **0** | 324 | **97** | 74.2 (74.3, 74.1, 74.2) | **0** | 0 |
| thumbnails 16/s | 20 | **3/3 thumbnail host blocked** | 0 | 175 | 57 | 34.3 | 136 | 1 |
| thumbnails 4/s, 2→4 parallel | 34 | 0 | 0 | 324 | 97 | 109.4 (+47%) | 0 | 0 |
| media 2/s | 34 | 0 | 0 | 324 | 97 | 57.8 (−22%) | 0 | 0 |
| media 0.5/s | 34 | 0 | 0 | 324 | 97 | 108.2 (+46%) | 0 | 0 |
| no jitter | 34 | 0 | 0 | 324 | 97 | 74.1 (−0.1%) | 0 | 0 |
| AIMD +1 after 5 healthy (not 20) | 34 | 0 | 0 | 324 | 97 | 74.3 (+0.1%) | 0 | 0 |
| thumbnail 1600 px | 50 | 0 | 0 | 322 | 134 | 87.7 (+18%) | 0 | 0 |

The decisions of the `auto` runs are compared with full resolution in `docs/tiered/PARITY.md`
(end-to-end: 0 lost matches or reviews). Here the full-mode runs were blocked, so they are not a
decision reference.

## Findings

1. **Tiering removes the block.** With every file downloaded in full, the simulated Google blocks
   media within a minute, as the real one did, with either the old or the new pacing. `auto`
   sends 34 `alt=media` requests instead of 300 and finishes all 300 images with 0 blocks and 0
   429s. It uses 97 MB instead of 1.25 GB.
2. **A THUMB block stays a THUMB block.** In `thumb_16` the thumbnail host was blocked. The run
   stopped thumbnail requests, deferred the remaining 136 images, and sent no extra `alt=media`
   because of it (20 media downloads, all from escalations before the block). The next run takes
   the deferred images first.
3. **Pacing experiments** (kept only if they cut requests or time without more blocks):
   - media 2/s is 22% faster in the simulation. It is **not adopted**: the simulated thresholds are
     invented, and on the real folder (16 MB files, about 50–70 escalations) 2/s approaches the
     pace that actually triggered the live block. The spec says the defaults must be
     deliberately conservative. `--drive` users can raise `media_rate` in `[drive]`.
   - thumbnails 16/s is faster but got blocked; 4/s is 47% slower: **8/s stays**.
   - jitter and a faster AIMD increase change wall time by under 1% (two consecutive experiments
     under 5%: **stop**, per the spec). Jitter stays as protection against synchronized bursts.
   - 1600 px thumbnails: +16 `alt=media`, +37 MB and +18% time at the parity-tuned rule values:
     **1200 stays** (consistent with the parity sweep).
   - Not run, because they do not apply to the single real folder or the parity results decided
     them: OR'ed-parents listing (one folder), pipelined listing (listing takes about 1 s), Tier 2
     ordering (matches already go first), a spool on the same filesystem (the spool copies, by
     design), and pool sizing (the pool waits on the class controllers, not on threads).

**Defaults unchanged** (ADR-045 amendment): API 5/s, burst 5, 2→4 parallel; THUMB 8/s, burst 4,
4→8 parallel; MEDIA 1/s, burst 2, 2→3 parallel; jitter 0.25; AIMD +1 after 20.

Time to first original download is about 42 s with the defaults (after the Tier 1 pass),
against 6 s in full mode. The full-resolution check comes after all thumbnails by design,
because matches are then downloaded first.

## Reproduce

```bash
caffeinate -i uv run python scripts/eval_parity.py all --count 240 \
  --extra-sizes 800 1200 1600 1920 2048 --gate-exclude unrotated --scratch .scratch/parity  # data
caffeinate -i uv run python benchmarks/tiered_bench.py --runs 3
```
