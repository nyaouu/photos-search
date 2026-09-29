"""Simulated-Google benchmark for the tiered Drive source (TIERED_PROMPT Phase 6).

The real CLI (``photos-search run --drive``) and the real engine run in-process against a respx
fake Google that models, per host class:

- latency before the first byte (``--latency-ms``) and a per-request bandwidth cap
  (``--mbps``; the side effect sleeps for ``bytes / bandwidth``);
- a rate limit: more than ``--api-rps`` / ``--thumb-rps`` / ``--media-rps`` requests in any
  one-second window answers ``429`` with ``Retry-After: 2``;
- burst detection that turns into a hard block for the rest of the run, modelled on the live
  run (86 files / 836 MB in about 69 s were followed by a block): more than
  ``--media-block-files`` media responses or ``--media-block-mb`` MB within 60 s, or more than
  ``--thumb-block`` thumbnails within 10 s, and that host serves Google's HTML "sorry" page (403);
- expiring thumbnail links (``--thumb-ttl-s`` after the listing).

Pacing is NOT sped up: each run uses the real ``DriveSettings`` defaults plus the experiment's
overrides (a ``[drive]`` table). Metrics per run: ``alt=media`` requests (primary), block events,
429s, total requests, bytes, wall time, time to first result, decisions (vs the full-resolution
reference), completeness. Data: the parity harness's datasets (``scripts/eval_parity_data.py``).

    caffeinate -i uv run python benchmarks/tiered_bench.py --runs 3
    # results: benchmarks/tiered_results.jsonl, table printed; see benchmarks/TIERED_RESULTS.md

No real network (respx ``assert_all_mocked``); a fake key; scratch projects under
``.scratch/tiered_bench/``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import statistics
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import httpx
import respx

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import eval_parity as P  # noqa: E402
import eval_parity_data as D  # noqa: E402
import eval_parity_e2e as E  # noqa: E402

OUT = REPO / "benchmarks" / "tiered_results.jsonl"
BLOCK_HTML = (
    "<html><head><title>Sorry...</title></head><body>We're sorry... but your computer or "
    "network may be sending automated queries. To protect our users, we can't process your "
    "request right now.</body></html>"
)

EXPERIMENTS: dict[str, dict[str, Any]] = {
    # the old behavior: every file downloaded in full, 8 parallel, 10 req/s
    "old_full_c8": {
        "tier": "full",
        "media_rate": 10.0,
        "media_burst": 10,
        "media_start": 8,
        "media_max": 8,
        "jitter": 0.0,
    },
    "defaults": {},
    "thumb_16": {"thumb_rate": 16.0, "thumb_max": 8, "thumb_start": 8},
    "thumb_4": {"thumb_rate": 4.0, "thumb_max": 4, "thumb_start": 2},
    "media_2rps": {"media_rate": 2.0, "media_burst": 2},
    "media_0.5rps": {"media_rate": 0.5, "media_burst": 1},
    "no_jitter": {"jitter": 0.0},
    "aimd_fast": {"aimd_increase_after": 5},
    "thumb_1600": {"thumb_size": 1600},
    "full_new_pacing": {"tier": "full"},
}


class SimGoogle(E.FakeDrive):
    def __init__(self, ds: P.Dataset, rendering: str, args: argparse.Namespace) -> None:
        super().__init__(ds, rendering)
        self.args = args
        self.lock = threading.Lock()
        self.win: dict[str, deque[float]] = {"api": deque(), "thumb": deque(), "media": deque()}
        self.media_hist: deque[tuple[float, int]] = deque()
        self.thumb_hist: deque[float] = deque()
        self.blocked: dict[str, bool] = {"media": False, "thumb": False}
        self.events: Counter[str] = Counter()
        self.listed_at = 0.0
        self.first_media: float | None = None
        self.t0 = time.monotonic()

    # -- models ---------------------------------------------------------------------------------

    def _limit(self, host: str) -> httpx.Response | None:
        """429 when the host saw more than its limit in the last second."""
        rps = {"api": self.args.api_rps, "thumb": self.args.thumb_rps, "media": self.args.media_rps}
        now = time.monotonic()
        with self.lock:
            w = self.win[host]
            while w and now - w[0] > 1.0:
                w.popleft()
            w.append(now)
            if len(w) > rps[host]:
                self.events[f"{host}_429"] += 1
                return httpx.Response(
                    429,
                    json={"error": {"code": 429, "message": "Rate Limit Exceeded"}},
                    headers={"retry-after": "2"},
                )
        return None

    def _block_page(self, host: str) -> httpx.Response:
        self.events[f"{host}_blocked_response"] += 1
        return httpx.Response(403, text=BLOCK_HTML, headers={"content-type": "text/html"})

    def _transfer(self, n: int) -> None:
        time.sleep(self.args.latency_ms / 1000 + n / (self.args.mbps * 125_000))

    # -- handlers ---------------------------------------------------------------------------------

    def _list(self, request: httpx.Request) -> httpx.Response:
        time.sleep(self.args.latency_ms / 1000)
        limited = self._limit("api")
        if limited is not None:
            return limited
        self.listed_at = time.monotonic()
        return super()._list(request)

    def _get(self, request: httpx.Request) -> httpx.Response:
        media = request.url.params.get("alt") == "media"
        host = "media" if media else "api"
        if media and self.blocked["media"]:
            return self._block_page("media")
        limited = self._limit(host)
        if limited is not None:
            time.sleep(self.args.latency_ms / 1000)
            return limited
        resp = super()._get(request)
        n = len(resp.content) if media else 0
        self._transfer(n)
        if media and resp.status_code == 200:
            now = time.monotonic()
            with self.lock:
                if self.first_media is None:
                    self.first_media = now - self.t0
                self.media_hist.append((now, n))
                while self.media_hist and now - self.media_hist[0][0] > 60:
                    self.media_hist.popleft()
                files = len(self.media_hist)
                mb = sum(b for _, b in self.media_hist) / 1e6
                if files > self.args.media_block_files or mb > self.args.media_block_mb:
                    if not self.blocked["media"]:
                        self.events["media_block_triggered"] += 1
                    self.blocked["media"] = True
        return resp

    def _thumb(self, request: httpx.Request) -> httpx.Response:
        if self.blocked["thumb"]:
            return self._block_page("thumb")
        limited = self._limit("thumb")
        if limited is not None:
            time.sleep(self.args.latency_ms / 1000)
            return limited
        if self.args.thumb_ttl_s and time.monotonic() - self.listed_at > self.args.thumb_ttl_s:
            self.events["thumb_expired"] += 1
            time.sleep(self.args.latency_ms / 1000)
            return httpx.Response(403, text="Forbidden", headers={"content-type": "text/plain"})
        resp = super()._thumb(request)
        self._transfer(len(resp.content))
        now = time.monotonic()
        with self.lock:
            self.thumb_hist.append(now)
            while self.thumb_hist and now - self.thumb_hist[0] > 10:
                self.thumb_hist.popleft()
            if len(self.thumb_hist) > self.args.thumb_block:
                if not self.blocked["thumb"]:
                    self.events["thumb_block_triggered"] += 1
                self.blocked["thumb"] = True
        return resp


def _toml(overrides: dict[str, Any], cfg: dict[str, Any]) -> str:
    lines = ["[drive]"]
    base = {"tier": "auto"}
    for k, v in {**base, **overrides}.items():
        if isinstance(v, bool):
            lines.append(f"{k} = {'true' if v else 'false'}")
        elif isinstance(v, str):
            lines.append(f'{k} = "{v}"')
        else:
            lines.append(f"{k} = {v}")
    del cfg
    return "\n".join(lines) + "\n"


def run_once(ds: P.Dataset, name: str, overrides: dict[str, Any], args: argparse.Namespace) -> dict:
    from typer.testing import CliRunner

    import photos_search.cli as cli_mod
    from photos_search.cli import app
    from photos_search.sources.drive_client import DriveClient

    project = REPO / ".scratch" / "tiered_bench" / ds.name / name
    shutil.rmtree(project, ignore_errors=True)
    (project / "refs").mkdir(parents=True)
    shutil.copy2(P.ref_dir() / "ref.png", project / "refs" / "ref.png")
    (project / "photos-search.toml").write_text(_toml(overrides, {}))
    size = int(overrides.get("thumb_size", 1200))
    rendering = "typical"
    if not D.thumb_path(ds.thumbs, rendering, size, ds.rows[0]["name"]).is_file():
        raise SystemExit(f"thumbnails {rendering}@{size} not rendered; run the parity harness")
    sim = SimGoogle(ds, rendering, args)
    url = f"https://drive.google.com/drive/folders/{sim.root}"
    runner = CliRunner(env={"COLUMNS": "200", "TERM": "dumb"})

    # Real pacing: only the fake key guard, no speed-up.
    def make_client(lookup: Any, settings: Any, stop: Any) -> DriveClient:
        if lookup.key is None or lookup.key.get_secret_value() != E.FAKE_KEY:
            raise SystemExit("refusing to run: not the harness fake key")
        return DriveClient(lookup.key, settings, version="bench", cancel=stop)

    t = time.perf_counter()
    with E._patched(project), respx.mock(assert_all_called=False, assert_all_mocked=True) as rt:  # pyright: ignore[reportPrivateUsage]
        cli_mod._make_drive_client = make_client  # pyright: ignore[reportPrivateUsage]
        sim.install(rt)
        res = runner.invoke(app, ["run", "--drive", url])
    wall = time.perf_counter() - t
    rows = []
    rp = project / "outputs" / "report.csv"
    if rp.is_file():
        rows = list(csv.DictReader(io.StringIO(rp.read_text("utf-8"))))
    drive = [r for r in rows if r.get("source_kind") == "drive"]
    led = E.ledger(project / ".cache" / "drive_ledger.sqlite3")
    return {
        "experiment": name,
        "dataset": ds.name,
        "exit": res.exit_code,
        "wall_s": round(wall, 2),
        "first_media_s": None if sim.first_media is None else round(sim.first_media, 2),
        "alt_media": sim.counts["media"],
        "thumbs": sim.counts["thumb"],
        "api": sim.counts["list"] + sim.counts["get"],
        "requests": sum(v["n"] for v in led.values()),
        "bytes": sum(v["bytes"] for v in led.values()),
        "events": dict(sim.events),
        "status": dict(Counter(r["status"] for r in drive)),
        "decisions": {r["source_id"]: r["status"] for r in drive},
        "tiers": dict(Counter(r.get("analysis_tier", "") for r in drive)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="synth")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS))
    ap.add_argument("--latency-ms", type=float, default=80.0)
    ap.add_argument("--mbps", type=float, default=50.0)
    ap.add_argument("--api-rps", type=float, default=10.0)
    ap.add_argument("--thumb-rps", type=float, default=20.0)
    ap.add_argument("--media-rps", type=float, default=5.0)
    ap.add_argument("--media-block-files", type=int, default=60)
    ap.add_argument("--media-block-mb", type=float, default=600.0)
    ap.add_argument("--thumb-block", type=int, default=150)
    ap.add_argument("--thumb-ttl-s", type=float, default=0.0)
    ap.add_argument("--scratch", type=Path, default=REPO / ".scratch" / "parity")
    args = ap.parse_args(argv)
    P.SCRATCH = args.scratch.resolve()
    ns = argparse.Namespace(
        datasets=[args.dataset], personal=False, count=240, seed=20260928, jobs=8,
        regen=False, sizes=[1200, 1600], extra_sizes=[], force_config="", e2e_renderings=[],
        scratch=P.SCRATCH, gate_exclude=[],
    )  # fmt: skip
    ds = P.prepare_datasets(ns)[0]
    reference: dict[str, str] | None = None
    summary: list[dict[str, Any]] = []
    with OUT.open("a", encoding="utf-8") as fh:
        for name in args.experiments:
            runs = []
            for i in range(args.runs):
                P.log(f"{name} run {i + 1}/{args.runs}")
                r = run_once(ds, name, EXPERIMENTS[name], args)
                runs.append(r)
                fh.write(json.dumps({k: v for k, v in r.items() if k != "decisions"}) + "\n")
                fh.flush()
            if name == "full_new_pacing" and not runs[0]["events"]:
                reference = runs[0]["decisions"]
            med = statistics.median(r["wall_s"] for r in runs)
            row = {
                "experiment": name,
                "alt_media": statistics.median(r["alt_media"] for r in runs),
                "blocks": sum(
                    r["events"].get("media_block_triggered", 0)
                    + r["events"].get("thumb_block_triggered", 0)
                    for r in runs
                ),
                "429s": sum(v for r in runs for k, v in r["events"].items() if k.endswith("_429")),
                "requests": statistics.median(r["requests"] for r in runs),
                "mb": round(statistics.median(r["bytes"] for r in runs) / 1e6),
                "wall_s": med,
                "wall_all": [r["wall_s"] for r in runs],
                "first_media_s": runs[0]["first_media_s"],
                "deferred": statistics.median(r["status"].get("deferred", 0) for r in runs),
                "exit": [r["exit"] for r in runs],
                "decisions": runs[0]["decisions"],
            }
            summary.append(row)
            P.log(f"{name}: {json.dumps({k: v for k, v in row.items() if k != 'decisions'})}")
    ref = next((s["decisions"] for s in summary if s["experiment"] == "full_new_pacing"), reference)
    print("| experiment | alt=media | blocks | 429s | requests | MB | wall s (median) | deferred | "
          "decisions = full |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|")
    for s in summary:
        same = "n/a" if ref is None else str(s["decisions"] == ref)
        print(
            f"| {s['experiment']} | {s['alt_media']:.0f} | {s['blocks']} | {s['429s']} | "
            f"{s['requests']:.0f} | {s['mb']} | {s['wall_s']:.1f} ({s['wall_all']}) | "
            f"{s['deferred']:.0f} | {same} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
