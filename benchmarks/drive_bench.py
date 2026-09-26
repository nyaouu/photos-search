"""Google Drive source benchmark (docs/drive/DESIGN.md §16, DRIVE_PROMPT Phase 6).

A fake Drive v3 API is served from a LOCAL HTTP server (a separate process, so its threads never
compete with the benchmarked process for the GIL) on 127.0.0.1. It implements ``files.list``
(``q='<id>' in parents``, pagination), ``files.get`` metadata and ``files.get?alt=media`` with:

- a per-request latency (``--latency-ms``, default 80 ms before the first response byte),
- a connection set-up cost of 2 extra RTTs on the first request of every TCP connection
  (TCP + TLS 1.3 handshakes that loopback does not have),
- a per-connection bandwidth throttle (``--conn-mbps``, default 50 Mbit/s) and an optional
  total link cap (``--total-mbps``, default 400 Mbit/s; 0 = none).

The real ``photos-search run --drive URL`` command runs in-process against it with the real
engine (CoreML). The ``DriveClient`` is pointed at the server through its existing ``transport=``
constructor parameter: a ``LoopbackTransport`` (a real ``httpx.HTTPTransport``, so real sockets
and httpcore pooling) rewrites ``https://www.googleapis.com`` to the loopback address AFTER the
client's own URL checks. No ``src/`` change and no override that production code honours.

Measured per run: command wall time, images/s, time to first result, per-stage wall windows
(resolve, list, index, match+report, export) and pipeline busy seconds (fetch, decode, detect,
align, embed, write), bytes downloaded (analysis and export), request counts, current-RSS peak,
and download/inference overlap. Then an incremental re-run of the unchanged folder (must
download 0 bytes) and a listing-only ``drive ls`` for reference.

Only synthetic images (``benchmarks/data/synth``) are served; nothing under ``refs/``,
``inputs/``, ``eval/`` or ``outputs/`` is read or written. Work dirs live under
``benchmarks/data/drive_work/`` (git-ignored).

Usage::

    uv run python benchmarks/drive_bench.py run --runs 3 --label base
    uv run python benchmarks/drive_bench.py run --runs 3 --concurrency 16 --label c16
    uv run python benchmarks/drive_bench.py run --copies 3 --runs 1 --label x3   # 900 images
    uv run python benchmarks/drive_bench.py thumbs --runs 3                       # §16.1
    uv run python benchmarks/drive_bench.py clientmicro                           # async vs pool
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import hashlib
import io
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import parse_qs, urlsplit

PROJECT = Path(__file__).resolve().parent.parent
DATA = PROJECT / "benchmarks" / "data"
SYNTH = DATA / "synth"
THUMBS = DATA / "synth_thumb1600"
WORK = DATA / "drive_work"
REFERENCE_DIR = DATA / "drive_reference"
FAKE_KEY = "AIza" + "BenchOnlyFakeKey_0123456789abcdefgh"
FOLDER_MIME = "application/vnd.google-apps.folder"
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".heic": "image/heic"}
API_PREFIX = "/drive/v3/files"
CHUNK = 64 * 1024
DEFAULT_COOLDOWN_S = 20.0


# ============================================================================================
# Fake Drive tree
# ============================================================================================


def _drive_id(prefix: str, key: str) -> str:
    return (prefix + hashlib.sha1(key.encode()).hexdigest())[:28]


def _md5_of(path: Path, cache: dict[str, Any]) -> str:
    st = path.stat()
    key = str(path.relative_to(DATA))
    hit = cache.get(key)
    if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
        return hit[2]
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    cache[key] = [st.st_size, st.st_mtime_ns, h.hexdigest()]
    return h.hexdigest()


def build_spec(dataset: Path, copies: int, content_root: Path | None = None) -> dict[str, Any]:
    """A nested Drive tree over ``dataset``: root/[set_<c>/]year_<y>/album_<k>/<file>.

    ``content_root`` (thumbnail experiment) serves the file with the same relative path from
    another directory (same names, same ids, different bytes, size and md5)."""
    md5_cache_path = DATA / "drive_md5_cache.json"
    md5_cache: dict[str, Any] = (
        json.loads(md5_cache_path.read_text()) if md5_cache_path.is_file() else {}
    )
    files = sorted(p for p in dataset.rglob("*") if p.is_file() and p.suffix.lower() in MIME)
    root_id = _drive_id("root", "bench-root")
    nodes: dict[str, dict[str, Any]] = {
        root_id: {"name": "Bench Photos", "mime": FOLDER_MIME, "parent": None}
    }

    def folder(key: str, name: str, parent: str) -> str:
        fid = _drive_id("fold", key)
        nodes.setdefault(fid, {"name": name, "mime": FOLDER_MIME, "parent": parent})
        return fid

    for c in range(copies):
        base = root_id if copies == 1 else folder(f"set{c}", f"set_{c}", root_id)
        for p in files:
            rel = p.relative_to(dataset)
            album = rel.parts[0] if len(rel.parts) > 1 else "loose"
            k = int(album.rsplit("_", 1)[-1]) if album[-1:].isdigit() else 0
            year = f"year_{2024 + (k >= 4)}"
            y_id = folder(f"{c}/{year}", year, base)
            a_id = folder(f"{c}/{year}/{album}", album, y_id)
            src = (content_root / rel) if content_root is not None else p
            nodes[_drive_id("file", f"{c}/{rel}")] = {
                "name": p.name,
                "mime": MIME[p.suffix.lower()],
                "parent": a_id,
                "path": str(src),
                "size": src.stat().st_size,
                "md5": _md5_of(src, md5_cache),
            }
    md5_cache_path.write_text(json.dumps(md5_cache))
    return {"root": root_id, "nodes": nodes}


# ============================================================================================
# Fake Drive server (runs in its own process: ``drive_bench.py serve``)
# ============================================================================================


class _Link:
    """Shared total-bandwidth scheduler (bytes/s; 0 = unlimited)."""

    def __init__(self, rate: float) -> None:
        self.rate = rate
        self.next_t = 0.0
        self.lock = threading.Lock()

    def slot(self, n: int) -> float:
        if self.rate <= 0:
            return time.monotonic()
        with self.lock:
            start = max(time.monotonic(), self.next_t)
            self.next_t = start + n / self.rate
            return start


class _Stats:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.data: dict[str, int] = {}

    def add(self, **kw: int) -> None:
        with self.lock:
            for k, v in kw.items():
                self.data[k] = self.data.get(k, 0) + v

    def snapshot(self, reset: bool) -> dict[str, int]:
        with self.lock:
            out = dict(self.data)
            if reset:
                self.data.clear()
            return out


class DriveHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    nodes: ClassVar[dict[str, dict[str, Any]]] = {}
    children: ClassVar[dict[str, list[str]]] = {}
    latency: ClassVar[float] = 0.08
    list_latency: ClassVar[float] = 0.08
    conn_rate: ClassVar[float] = 50e6 / 8
    link: ClassVar[_Link] = _Link(0)
    page_size: ClassVar[int] = 1000
    stats: ClassVar[_Stats] = _Stats()

    def setup(self) -> None:
        super().setup()
        self._first = True
        self._conn_next = 0.0
        self.stats.add(connections=1)

    def log_message(self, format: str, *args: Any) -> None:  # silence
        return

    def _delay(self, is_list: bool) -> None:
        extra = 2 * self.latency if self._first else 0.0  # TCP + TLS 1.3 set-up
        self._first = False
        lat = self.list_latency if is_list else self.latency
        if lat > 0 or extra > 0:
            time.sleep(lat + extra)

    def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _meta(self, fid: str) -> dict[str, Any]:
        n = self.nodes[fid]
        out: dict[str, Any] = {
            "id": fid,
            "name": n["name"],
            "mimeType": n["mime"],
            "modifiedTime": "2025-07-14T09:21:33.000Z",
            "webViewLink": f"https://drive.google.com/file/d/{fid}/view?usp=drivesdk",
            "capabilities": {"canDownload": True},
        }
        if "size" in n:
            out["size"] = str(n["size"])
            out["md5Checksum"] = n["md5"]
        return out

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        qs = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/__stats":
            self._send(200, json.dumps(self.stats.snapshot("reset" in qs)).encode())
            return
        self._delay(url.path == API_PREFIX)
        if url.path == API_PREFIX:
            self._list(qs)
        elif url.path.startswith(API_PREFIX + "/"):
            fid = url.path.rsplit("/", 1)[-1]
            if fid not in self.nodes:
                self.stats.add(get=1)
                self._send(404, b'{"error":{"code":404,"message":"File not found"}}')
            elif qs.get("alt") == "media":
                self._media(fid)
            else:
                self.stats.add(get=1)
                self._send(200, json.dumps(self._meta(fid)).encode())
        else:
            self._send(404, b"{}")

    def _list(self, qs: dict[str, str]) -> None:
        self.stats.add(list=1)
        q = qs.get("q", "")
        parent = q.split("'")[1] if q.count("'") >= 2 else ""
        kids = self.children.get(parent, [])
        size = min(int(qs.get("pageSize", "100")), self.page_size)
        offset = int(qs.get("pageToken", "0"))
        body: dict[str, Any] = {
            "incompleteSearch": False,
            "files": [self._meta(k) for k in kids[offset : offset + size]],
        }
        if offset + size < len(kids):
            body["nextPageToken"] = str(offset + size)
        self._send(200, json.dumps(body).encode())

    def _media(self, fid: str) -> None:
        n = self.nodes[fid]
        size = n["size"]
        self.send_response(200)
        self.send_header("Content-Type", n["mime"])
        self.send_header("Content-Length", str(size))
        self.end_headers()
        sent = 0
        with open(n["path"], "rb") as fh:
            while block := fh.read(CHUNK):
                now = time.monotonic()
                start = max(self.link.slot(len(block)), self._conn_next, now)
                if start > now:
                    time.sleep(start - now)
                self.wfile.write(block)
                self._conn_next = start + (len(block) / self.conn_rate if self.conn_rate else 0)
                sent += len(block)
        self.stats.add(media=1, media_bytes=sent)


def serve(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.spec).read_text())
    nodes = spec["nodes"]
    children: dict[str, list[str]] = {}
    for fid, n in sorted(nodes.items()):
        if n["parent"] is not None:
            children.setdefault(n["parent"], []).append(fid)
    DriveHandler.nodes = nodes
    DriveHandler.children = children
    DriveHandler.latency = args.latency_ms / 1000
    lst = args.list_latency_ms
    DriveHandler.list_latency = (args.latency_ms if lst is None else lst) / 1000
    DriveHandler.conn_rate = args.conn_mbps * 1e6 / 8
    DriveHandler.link = _Link(args.total_mbps * 1e6 / 8)
    DriveHandler.page_size = args.page_size
    srv = ThreadingHTTPServer(("127.0.0.1", 0), DriveHandler)
    srv.daemon_threads = True
    srv.request_queue_size = 128
    print(srv.server_address[1], flush=True)
    srv.serve_forever()
    return 0


@contextlib.contextmanager
def fake_drive(spec: dict[str, Any], args: argparse.Namespace) -> Iterator[int]:
    WORK.mkdir(parents=True, exist_ok=True)
    spec_path = WORK / f"spec-{os.getpid()}.json"
    spec_path.write_text(json.dumps(spec))
    cmd = [
        sys.executable, __file__, "serve", "--spec", str(spec_path),
        "--latency-ms", str(args.latency_ms), "--conn-mbps", str(args.conn_mbps),
        "--total-mbps", str(args.total_mbps), "--page-size", str(args.page_size),
    ]  # fmt: skip
    if args.list_latency_ms is not None:
        cmd += ["--list-latency-ms", str(args.list_latency_ms)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout is not None
        port = int(proc.stdout.readline())
        yield port
    finally:
        proc.terminate()
        proc.wait(5)
        spec_path.unlink(missing_ok=True)


def server_stats(port: int, reset: bool = True) -> dict[str, int]:
    import httpx

    url = f"http://127.0.0.1:{port}/__stats" + ("?reset=1" if reset else "")
    return httpx.get(url, timeout=5).json()


# ============================================================================================
# Instrumentation
# ============================================================================================


class Probe:
    """Wall-clock intervals and events recorded by the monkeypatched wrappers."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.t0 = 0.0
        self.windows: dict[str, list[float]] = {}
        self.downloads: list[tuple[float, float, int]] = []
        self.exports: list[tuple[float, float, int]] = []
        self.infer: list[tuple[float, float]] = []
        self.first_result: float | None = None
        self.in_index = False
        self.index_stats: Any = None
        self.client: Any = None
        self.budget_peak = 0

    def window(self, name: str, t0: float, t1: float) -> None:
        with self.lock:
            self.windows.setdefault(name, []).extend([t0, t1])

    def span(self, name: str) -> float:
        w = self.windows.get(name)
        return 0.0 if not w else sum(w[i + 1] - w[i] for i in range(0, len(w), 2))


PROBE = Probe()


def _union(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _measure(iv: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in iv)


def _intersect(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def install_probes(engine: Any, port: int) -> None:
    """Monkeypatch (benchmark process only) the CLI, client, pipeline and engine."""
    import httpx

    from photos_search import cli, export_drive, pipeline
    from photos_search.sources import drive_client

    class LoopbackTransport(httpx.HTTPTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.host == "www.googleapis.com":
                request.url = request.url.copy_with(scheme="http", host="127.0.0.1", port=port)
            return super().handle_request(request)

    real_client = drive_client.DriveClient

    def make_client(lookup: Any, settings: Any, stop: threading.Event) -> Any:
        from photos_search import __version__

        n = settings.concurrency
        transport = LoopbackTransport(
            limits=httpx.Limits(max_connections=n, max_keepalive_connections=n)
        )
        client = real_client(lookup.key, settings, version=__version__, cancel=stop,
                             transport=transport)  # fmt: skip
        PROBE.client = client
        return client

    cli._make_drive_client = make_client  # type: ignore[assignment]
    cli._make_engine = lambda settings: engine  # type: ignore[assignment]

    def timed(mod: Any, name: str, label: str, keep: bool = False) -> None:
        orig = getattr(mod, name)
        if getattr(orig, "_probe", False):
            return

        def wrapper(*a: Any, **kw: Any) -> Any:
            t = time.perf_counter()
            if label == "index":
                PROBE.in_index = True
            try:
                out = orig(*a, **kw)
            finally:
                PROBE.in_index = False
                PROBE.window(label, t, time.perf_counter())
            if keep:
                PROBE.index_stats = out
            return out

        wrapper._probe = True  # type: ignore[attr-defined]
        setattr(mod, name, wrapper)

    timed(cli, "_resolve_sources", "resolve")
    timed(cli, "_discover_all", "list")
    timed(cli, "_index_drive", "index", keep=True)
    timed(cli, "_drive_match_report_export", "match_report_export")
    timed(export_drive, "export_drive_results", "export")

    orig_dl = real_client.download_bytes
    orig_to = real_client.download_to
    if not getattr(orig_dl, "_probe", False):

        def download_bytes(self: Any, *a: Any, **kw: Any) -> Any:
            t = time.perf_counter()
            blob = orig_dl(self, *a, **kw)
            with PROBE.lock:
                PROBE.downloads.append((t, time.perf_counter(), len(blob.data)))
            return blob

        def download_to(self: Any, *a: Any, **kw: Any) -> int:
            t = time.perf_counter()
            n = orig_to(self, *a, **kw)
            with PROBE.lock:
                PROBE.exports.append((t, time.perf_counter(), n))
            return n

        download_bytes._probe = True  # type: ignore[attr-defined]
        real_client.download_bytes = download_bytes  # type: ignore[method-assign]
        real_client.download_to = download_to  # type: ignore[method-assign]

    orig_flush = pipeline.EmbedBatcher.flush
    if not getattr(orig_flush, "_probe", False):

        def flush(self: Any) -> Any:
            out = orig_flush(self)
            if out and PROBE.in_index and PROBE.first_result is None:
                PROBE.first_result = time.perf_counter()
            return out

        flush._probe = True  # type: ignore[attr-defined]
        pipeline.EmbedBatcher.flush = flush  # type: ignore[method-assign]

    for meth in ("detect", "align", "embed"):
        orig = getattr(engine, meth)

        def busy(*a: Any, _orig: Callable[..., Any] = orig, **kw: Any) -> Any:
            t = time.perf_counter()
            try:
                return _orig(*a, **kw)
            finally:
                if PROBE.in_index:
                    with PROBE.lock:
                        PROBE.infer.append((t, time.perf_counter()))

        setattr(engine, meth, busy)


class RssSampler:
    """Current RSS (``ps -o rss=``) every ``interval`` s (as in run_bench.py)."""

    def __init__(self, interval: float = 0.2) -> None:
        self.interval = interval
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def current_mb() -> float:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True
        ).stdout.strip()
        return int(out) / 1024 if out else 0.0

    def _run(self) -> None:
        tick = 0
        while not self._stop.is_set():
            if tick % 4 == 0:  # ps every 0.2 s; the byte budget every 0.05 s
                self.peak_mb = max(self.peak_mb, self.current_mb())
            tick += 1
            client = PROBE.client
            if client is not None:
                PROBE.budget_peak = max(PROBE.budget_peak, client.byte_budget.used)
            self._stop.wait(self.interval / 4)

    def __enter__(self) -> RssSampler:
        self._t.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._t.join()


# ============================================================================================
# Running the CLI
# ============================================================================================


def make_engine() -> Any:
    from photos_search.config import load_settings
    from photos_search.engine import FaceEngine

    settings = load_settings({})
    engine = FaceEngine.from_settings(settings)
    engine.warmup()
    return engine


def prepare_work(label: str, toml: dict[str, float]) -> Path:
    import cv2
    import numpy as np
    from insightface.data import get_image

    work = WORK / label
    work.mkdir(parents=True, exist_ok=True)
    refs = work / "refs"
    refs.mkdir(exist_ok=True)
    ref = refs / "ref.png"
    if not ref.is_file():
        img = np.ascontiguousarray(get_image("t1", to_rgb=False), dtype=np.uint8)
        cv2.imwrite(str(ref), cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2)))
    (work / "inputs_empty").mkdir(exist_ok=True)
    lines = ["[drive]", *(f"{k} = {v}" for k, v in sorted(toml.items()))]
    (work / "photos-search.toml").write_text("\n".join(lines) + "\n")
    return work


def cli_call(work: Path, argv: list[str]) -> tuple[int, float, str]:
    """Run the photos-search CLI in-process in ``work`` (quiet). Returns (code, wall, stderr)."""
    import typer.main

    from photos_search.cli import app

    cmd = typer.main.get_command(app)
    out, err = io.StringIO(), io.StringIO()
    cwd = Path.cwd()
    os.chdir(work)
    t = time.perf_counter()
    PROBE.t0 = t
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cmd.main(argv, prog_name="photos-search", standalone_mode=False)
            except SystemExit as exc:
                code = exc.code
    finally:
        wall = time.perf_counter() - t
        os.chdir(cwd)
    return int(code or 0), wall, err.getvalue()


def run_argv(url: str, work: Path, k: int, args: argparse.Namespace) -> list[str]:
    argv = [
        "run", "--drive", url, "--refs", str(work / "refs"), "--inputs",
        str(work / "inputs_empty"), "--outputs", str(work / f"outputs-{k}"),
        "--cache-dir", str(work / f"cache-{k}"),
    ]  # fmt: skip
    if args.concurrency is not None:
        argv += ["--drive-concurrency", str(args.concurrency)]
    return argv


def report_rows(outputs: Path) -> list[list[str]]:
    with (outputs / "report.csv").open(newline="", encoding="utf-8") as fh:
        return sorted(list(r) for r in csv.reader(fh))


def _reset_probe() -> None:
    global PROBE
    PROBE.__init__()  # type: ignore[misc]


def cold_metrics(wall: float, srv: dict[str, int], rss: RssSampler, rss0: float) -> dict[str, Any]:
    st = PROBE.index_stats
    n = int(st.n_total) if st is not None else 0
    iw = PROBE.windows.get("index", [0.0, 0.0])
    dl = _union([(a, b) for a, b, _ in PROBE.downloads])
    inf = _union([(a, b) for a, b in PROBE.infer if iw[0] <= a <= iw[1]])
    dl_s, inf_s, both = _measure(dl), _measure(inf), _intersect(dl, inf)
    index_s = PROBE.span("index")
    dl_first = min((a for a, _, _ in PROBE.downloads), default=iw[0])
    dl_last = max((b for _, b, _ in PROBE.downloads), default=iw[0])
    mre = PROBE.span("match_report_export")
    export_s = PROBE.span("export")
    return {
        "n_images": n,
        "n_processed": int(st.n_processed) if st else 0,
        "n_fetch_failed": int(st.n_fetch_failed) if st else 0,
        "n_faces": int(st.n_faces) if st else 0,
        "wall_s": wall,
        "images_per_s": n / wall if wall else 0.0,
        "index_images_per_s": n / index_s if index_s else 0.0,
        "ttfr_s": (PROBE.first_result - PROBE.t0) if PROBE.first_result else None,
        "resolve_s": PROBE.span("resolve"),
        "list_s": PROBE.span("list"),
        "index_s": index_s,
        "match_report_s": mre - export_s,
        "export_s": export_s,
        "stage_busy_s": dict(st.stage_s) if st else {},
        "analysis_bytes": sum(x for _, _, x in PROBE.downloads),
        "export_bytes": sum(x for _, _, x in PROBE.exports),
        "n_exported": len(PROBE.exports),
        "server": srv,
        "rss_before_mb": rss0,
        "rss_peak_mb": rss.peak_mb,
        "budget_peak_mb": PROBE.budget_peak / 2**20,
        "dl_active_s": dl_s,
        "infer_busy_s": inf_s,
        "infer_busy_while_dl_pct": 100 * both / dl_s if dl_s else 0.0,
        "infer_busy_of_index_pct": 100 * inf_s / index_s if index_s else 0.0,
        "dl_idle_before_last_pct": (
            100 * (1 - dl_s / (dl_last - dl_first)) if dl_last > dl_first else 0.0
        ),
        "mean_downloads_in_flight": (
            sum(b - a for a, b, _ in PROBE.downloads) / dl_s if dl_s else 0.0
        ),
        "tail_after_last_dl_s": iw[1] - dl_last if PROBE.downloads else 0.0,
    }


def bench(args: argparse.Namespace) -> int:
    _quiet()
    os.environ["PHOTOS_SEARCH_DRIVE_API_KEY"] = FAKE_KEY
    dataset = Path(args.dataset).resolve()
    content = Path(args.content_root).resolve() if args.content_root else None
    spec = build_spec(dataset, args.copies, content)
    url = f"https://drive.google.com/drive/folders/{spec['root']}"
    toml = dict(_kv(x) for x in args.toml)
    work = prepare_work(args.label, toml)
    t = time.perf_counter()
    engine = make_engine()
    t_engine = time.perf_counter() - t
    runs: list[dict[str, Any]] = []
    with fake_drive(spec, args) as port:
        install_probes(engine, port)
        # Warm-up of the process (imports, CoreML graph paths, OS file cache on the server).
        if not args.no_warmup:
            _reset_probe()
            code, _, err = cli_call(work, run_argv(url, work, 99, args))
            _check(code, err)
            _rm(work, 99)
        for k in range(args.runs):
            if args.cooldown > 0:
                time.sleep(args.cooldown)
            _rm(work, k)
            server_stats(port)
            _reset_probe()
            rss0 = RssSampler.current_mb()
            with RssSampler() as rss:
                code, wall, err = cli_call(work, run_argv(url, work, k, args))
            _check(code, err)
            m = cold_metrics(wall, server_stats(port), rss, rss0)
            m["rows"] = report_rows(work / f"outputs-{k}")
            # Incremental re-run of the unchanged folder (same cache and outputs).
            _reset_probe()
            code, rwall, err = cli_call(work, run_argv(url, work, k, args))
            _check(code, err)
            srv = server_stats(port)
            m["rerun"] = {
                "wall_s": rwall,
                "resolve_s": PROBE.span("resolve"),
                "list_s": PROBE.span("list"),
                "media_requests": srv.get("media", 0),
                "media_bytes": srv.get("media_bytes", 0),
                "list_requests": srv.get("list", 0),
                "get_requests": srv.get("get", 0),
                "rows_equal": report_rows(work / f"outputs-{k}") == m["rows"],
            }
            # Listing only (drive ls) for reference.
            _reset_probe()
            code, lwall, err = cli_call(work, ["drive", "ls", url])
            _check(code, err)
            server_stats(port)
            m["ls_wall_s"] = lwall
            runs.append(m)
            print(_line(k, m), file=sys.stderr)
            if not args.keep:
                _rm(work, k)
    ref_path = REFERENCE_DIR / f"{args.reference or 'default'}-x{args.copies}.json"
    rows = runs[0]["rows"]
    same_runs = all(r["rows"] == rows for r in runs)
    if args.save_reference:
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        ref_path.write_text(json.dumps(rows))
    ref = json.loads(ref_path.read_text()) if ref_path.is_file() else None
    diffs = None if ref is None else _row_diffs(rows, ref)
    for r in runs:
        r.pop("rows")
    med = _median(runs)
    doc = {
        "label": args.label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "net": {
            "latency_ms": args.latency_ms,
            "conn_mbps": args.conn_mbps,
            "total_mbps": args.total_mbps,
            "page_size": args.page_size,
        },
        "copies": args.copies,
        "concurrency": args.concurrency,
        "toml": toml,
        "content_root": args.content_root,
        "engine_create_warm_s": t_engine,
        "runs": args.runs,
        "median": med,
        "per_run_wall_s": [r["wall_s"] for r in runs],
        "runs_identical": same_runs,
        "reference_diffs": diffs,
        "status_counts": _status_counts(rows),
    }
    line = json.dumps(doc, default=float)
    print(line)
    with (PROJECT / "benchmarks" / "drive_results.jsonl").open("a") as fh:
        fh.write(line + "\n")
    print(MD_HEADER)
    print(markdown_row(args.label, med))
    print(f"runs identical: {same_runs}; diffs vs reference: {diffs}", file=sys.stderr)
    return 0


def _status_counts(rows: list[list[str]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        if r[0] == "path":
            continue
        out[r[1]] = out.get(r[1], 0) + 1
    return out


def _row_diffs(rows: list[list[str]], ref: list[list[str]]) -> int:
    a = {r[0]: r for r in rows}
    b = {r[0]: r for r in ref}
    return sum(1 for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def _median(runs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in runs[0].items():
        if isinstance(val, dict):
            out[key] = _median([r[key] for r in runs])
        elif isinstance(val, bool) or val is None:
            out[key] = all(r[key] for r in runs) if isinstance(val, bool) else val
        elif isinstance(val, int | float):
            vals = [r[key] for r in runs if r[key] is not None]
            out[key] = statistics.median(vals) if vals else None
        else:
            out[key] = val
    for key in ("rss_peak_mb",):
        if key in out:
            out[key] = max(r[key] for r in runs)
    return out


MD_HEADER = (
    "| label | images | wall s | img/s | TTFR s | list s | index s | match+report s | "
    "export s | fetch busy s | decode s | detect s | embed s | analysis MB | export MB | "
    "infer busy while dl % | dl idle % | peak RSS MB | re-run s | re-run list s | "
    "re-run MB |\n" + "|---" * 21 + "|"
)


def markdown_row(label: str, m: dict[str, Any]) -> str:
    s = m["stage_busy_s"]
    r = m["rerun"]
    mb = 1024 * 1024
    return (
        f"| {label} | {m['n_images']:.0f} | {m['wall_s']:.2f} | {m['images_per_s']:.2f} | "
        f"{m['ttfr_s']:.2f} | {m['resolve_s'] + m['list_s']:.2f} | {m['index_s']:.2f} | "
        f"{m['match_report_s']:.2f} | {m['export_s']:.2f} | {s.get('fetch', 0):.1f} | "
        f"{s.get('decode', 0):.1f} | {s.get('detect', 0):.1f} | {s.get('embed', 0):.1f} | "
        f"{m['analysis_bytes'] / mb:.0f} | {m['export_bytes'] / mb:.0f} | "
        f"{m['infer_busy_while_dl_pct']:.0f} | {m['dl_idle_before_last_pct']:.0f} | "
        f"{m['rss_peak_mb']:.0f} | {r['wall_s']:.2f} | {r['resolve_s'] + r['list_s']:.2f} | "
        f"{r['media_bytes'] / mb:.0f} |"
    )


def _line(k: int, m: dict[str, Any]) -> str:
    r = m["rerun"]
    return (
        f"run {k + 1}: wall {m['wall_s']:.2f} s ({m['images_per_s']:.2f} img/s), "
        f"ttfr {m['ttfr_s']:.2f} s, list {m['list_s']:.2f} s, index {m['index_s']:.2f} s, "
        f"export {m['export_s']:.2f} s, infer-busy-while-dl {m['infer_busy_while_dl_pct']:.0f}%,"
        f" RSS {m['rss_before_mb']:.0f}->{m['rss_peak_mb']:.0f} MB, failed "
        f"{m['n_fetch_failed']}; re-run {r['wall_s']:.2f} s, {r['media_requests']} media "
        f"requests, {r['media_bytes']} B, list {r['resolve_s'] + r['list_s']:.2f} s, "
        f"rows_equal={r['rows_equal']}; ls {m['ls_wall_s']:.2f} s"
    )


def _check(code: int, err: str) -> None:
    if code != 0:
        sys.stderr.write(err[-4000:])
        raise SystemExit(f"photos-search exited {code}")


def _rm(work: Path, k: int) -> None:
    import shutil

    for name in (f"outputs-{k}", f"cache-{k}"):
        shutil.rmtree(work / name, ignore_errors=True)


def _kv(text: str) -> tuple[str, float]:
    k, _, v = text.partition("=")
    return k.strip(), float(v)


def _quiet() -> None:
    import logging

    logging.getLogger("photos_search").setLevel(logging.INFO)


# ============================================================================================
# Thumbnail experiment (DESIGN §16.1)
# ============================================================================================


def make_thumbs(src: Path, dst: Path, long_side: int = 1600, quality: int = 85) -> dict[str, Any]:
    """``thumbnailLink=s1600`` stand-in: upright (EXIF applied) JPEG, long side <= 1600."""
    import pillow_heif
    from PIL import Image, ImageOps

    pillow_heif.register_heif_opener()
    scales: dict[str, Any] = {}
    for p in sorted(x for x in src.rglob("*") if x.is_file() and x.suffix.lower() in MIME):
        rel = p.relative_to(src)
        out = dst / rel
        with Image.open(p) as im:
            im2 = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im2.size
        f = min(1.0, long_side / max(w, h))
        if f < 1.0:
            im2 = im2.resize((round(w * f), round(h * f)), Image.Resampling.LANCZOS)
        if not out.is_file():
            out.parent.mkdir(parents=True, exist_ok=True)
            im2.save(out, "JPEG", quality=quality)
        scales[str(rel)] = {"orig": [w, h], "thumb": list(im2.size)}
    (dst / "_scales.json").write_text(json.dumps(scales))
    return scales


def thumbs(args: argparse.Namespace) -> int:
    """Index full-size and thumbnail content through the Drive path; compare decisions."""
    import numpy as np

    from photos_search.config import load_settings
    from photos_search.index import FaceIndex
    from photos_search.matcher import match_images
    from photos_search.types import ImageRecord

    scales_path = THUMBS / "_scales.json"
    scales = (
        json.loads(scales_path.read_text()) if scales_path.is_file() else make_thumbs(SYNTH, THUMBS)
    )
    settings = load_settings({})
    common = [f"--runs={args.runs}", f"--cooldown={args.cooldown}", "--keep"]
    for label, extra in (("thumb-full", []), ("thumb-s1600", [f"--content-root={THUMBS}"])):
        sub = [sys.executable, __file__, "run", f"--label={label}", *common, *extra]
        print("$", " ".join(sub[2:]), file=sys.stderr)
        subprocess.run(sub, check=True)

    def face_matrix(label: str, rescale: bool) -> tuple[Any, Any]:
        work = WORK / label
        with FaceIndex(work / "cache-0" / "index.sqlite3", _fingerprint(work)) as index:
            recs = _drive_records(index)
            fm = index.load_face_matrix(recs)
        if rescale:  # boxes back to ORIGINAL pixels (DESIGN §16.1 decode_bytes(orig_size=))
            f_img = np.ones(len(recs), dtype=np.float32)
            for i, r in enumerate(recs):
                s = scales[_synth_rel(r.rel_path)]
                f_img[i] = max(s["orig"]) / max(s["thumb"])
            per_face = f_img[fm.face_image] if fm.face_image.size else np.zeros(0, np.float32)
            import dataclasses

            fm = dataclasses.replace(
                fm, bboxes=fm.bboxes * per_face[:, None], min_side=fm.min_side * per_face
            )
        return recs, fm

    from photos_search.enroll import build_gallery

    def gallery_of(label: str) -> Any:
        work = WORK / label
        with FaceIndex(work / "cache-0" / "index.sqlite3", _fingerprint(work)) as index:
            ref = work / "refs" / "ref.png"
            st = ref.stat()
            refs = index.load_refs([ImageRecord(ref, "ref.png", st.st_size, st.st_mtime_ns)])
        return build_gallery([r for r in refs if r is not None], flip_augment=False)

    gallery = gallery_of("thumb-full")
    out: dict[str, Any] = {}
    _full_recs, full_fm = face_matrix("thumb-full", rescale=False)
    kw = {
        "threshold": settings.threshold,
        "review_threshold": settings.review_threshold,
        "min_face_px": settings.min_face_px,
    }
    full = {r.rel_path: r for r in match_images(full_fm, gallery, **kw)}
    for variant, rescale in (("thumb_raw_boxes", False), ("thumb_orig_boxes", True)):
        _, fm = face_matrix("thumb-s1600", rescale)
        th = {r.rel_path: r for r in match_images(fm, gallery, **kw)}
        out[variant] = _compare_decisions(full, th)
    jl = [json.loads(x) for x in (PROJECT / "benchmarks" / "drive_results.jsonl").open()]
    last = {d["label"]: d for d in jl if d["label"] in ("thumb-full", "thumb-s1600")}
    out["timing"] = {
        lab: {
            k: last[lab]["median"][k]
            for k in ("wall_s", "images_per_s", "ttfr_s", "index_s", "analysis_bytes", "export_s")
        }
        | {"decode_busy_s": last[lab]["median"]["stage_busy_s"]["decode"]}
        for lab in last
    }
    print(json.dumps(out, indent=1, default=float))
    return 0


def _synth_rel(drive_rel: str) -> str:
    # drive/<root dir>/year_<y>/album_<k>/<name>  ->  album_<k>/<name>
    parts = drive_rel.split("/")
    return "/".join(parts[-2:])


def _fingerprint(work: Path) -> str:
    import sqlite3

    con = sqlite3.connect(work / "cache-0" / "index.sqlite3")
    try:
        rows = con.execute("SELECT DISTINCT fingerprint FROM images").fetchall()
    finally:
        con.close()
    return rows[0][0]


def _drive_records(index: Any) -> list[Any]:
    from photos_search.types import ImageRecord

    con = index._conn  # benchmark-only: read the cached drive rows
    rows = con.execute(
        "SELECT abs_path, rel_path, size, mtime_ns FROM images WHERE abs_path LIKE 'drive:%' "
        "ORDER BY rel_path"
    ).fetchall()
    return [ImageRecord(Path(a), r, s, m) for a, r, s, m in rows]


def _compare_decisions(full: dict[str, Any], th: dict[str, Any]) -> dict[str, Any]:
    keys = sorted(full)
    agree = sum(1 for k in keys if full[k].status == th[k].status)
    pos = {"match"}
    tp = sum(1 for k in keys if str(full[k].status) in pos and str(th[k].status) in pos)
    fp = sum(1 for k in keys if str(full[k].status) not in pos and str(th[k].status) in pos)
    fn = sum(1 for k in keys if str(full[k].status) in pos and str(th[k].status) not in pos)
    deltas = [
        th[k].best_score - full[k].best_score
        for k in keys
        if th[k].best_score is not None and full[k].best_score is not None
    ]
    faces = [th[k].n_faces - full[k].n_faces for k in keys]
    changes: dict[str, int] = {}
    for k in keys:
        a, b = str(full[k].status), str(th[k].status)
        if a != b:
            changes[f"{a}->{b}"] = changes.get(f"{a}->{b}", 0) + 1
    return {
        "n": len(keys),
        "status_agree": agree,
        "status_changes": changes,
        "match_precision": tp / (tp + fp) if tp + fp else None,
        "match_recall": tp / (tp + fn) if tp + fn else None,
        "n_match_full": tp + fn,
        "score_delta_mean": statistics.fmean(deltas) if deltas else None,
        "score_delta_abs_max": max((abs(d) for d in deltas), default=None),
        "score_delta_abs_median": statistics.median([abs(d) for d in deltas]) if deltas else None,
        "n_faces_diff_images": sum(1 for d in faces if d),
        "n_faces_total_diff": sum(faces),
    }


# ============================================================================================
# Client micro-benchmark: thread pool + httpx.Client vs asyncio + httpx.AsyncClient
# ============================================================================================


def clientmicro(args: argparse.Namespace) -> int:
    import httpx

    spec = build_spec(SYNTH, 1)
    ids = [fid for fid, n in spec["nodes"].items() if "size" in n][: args.limit]
    total = sum(spec["nodes"][i]["size"] for i in ids)
    n = args.concurrency or 8
    res: dict[str, Any] = {"files": len(ids), "bytes": total, "concurrency": n}
    with fake_drive(spec, args) as port:
        base = f"http://127.0.0.1:{port}{API_PREFIX}/"

        def threads() -> None:
            lim = httpx.Limits(max_connections=n, max_keepalive_connections=n)
            with httpx.Client(limits=lim, timeout=60) as c:

                def one(fid: str) -> int:
                    with c.stream("GET", base + fid, params={"alt": "media"}) as r:
                        return sum(len(x) for x in r.iter_raw(1 << 20))

                with ThreadPoolExecutor(n) as pool:
                    assert sum(pool.map(one, ids)) == total

        async def aio() -> None:
            lim = httpx.Limits(max_connections=n, max_keepalive_connections=n)
            sem = asyncio.Semaphore(n)
            async with httpx.AsyncClient(limits=lim, timeout=60) as c:

                async def one(fid: str) -> int:
                    async with sem, c.stream("GET", base + fid, params={"alt": "media"}) as r:
                        got = 0
                        async for x in r.aiter_raw(1 << 20):
                            got += len(x)
                        return got

                assert sum(await asyncio.gather(*(one(i) for i in ids))) == total

        for name, fn in (("threads", threads), ("asyncio", lambda: asyncio.run(aio()))):
            walls, cpus = [], []
            for _ in range(args.runs):
                c0 = time.process_time()
                t = time.perf_counter()
                fn()
                walls.append(time.perf_counter() - t)
                cpus.append(time.process_time() - c0)
            res[name] = {
                "wall_s": statistics.median(walls),
                "cpu_s": statistics.median(cpus),
                "mb_per_s": total / 2**20 / statistics.median(walls),
            }
    print(json.dumps(res, indent=1))
    return 0


# ============================================================================================
# CLI
# ============================================================================================


_LABEL_RE = re.compile(r"[A-Za-z0-9._-]+")


def _label(value: str) -> str:
    """A run label is a single safe path component (work dirs are ``WORK / label``)."""
    if not _LABEL_RE.fullmatch(value) or value in (".", ".."):
        raise argparse.ArgumentTypeError(f"label must match [A-Za-z0-9._-]+, got {value!r}")
    return value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def net(p: argparse.ArgumentParser) -> None:
        p.add_argument("--latency-ms", type=float, default=80.0)
        p.add_argument("--conn-mbps", type=float, default=50.0)
        p.add_argument("--total-mbps", type=float, default=400.0, help="0 = no link cap")
        p.add_argument("--page-size", type=int, default=1000, help="server max page size")
        p.add_argument(
            "--list-latency-ms", type=float, default=None, help="files.list latency (ceiling)"
        )

    p = sub.add_parser("serve", help="internal: run the fake Drive server")
    p.add_argument("--spec", required=True)
    net(p)
    for name, help_ in (("run", "benchmark run --drive"), ("thumbs", "thumbnail experiment")):
        p = sub.add_parser(name, help=help_)
        net(p)
        p.add_argument("--runs", type=int, default=3)
        p.add_argument("--cooldown", type=float, default=DEFAULT_COOLDOWN_S)
        if name == "run":
            p.add_argument("--dataset", default=str(SYNTH))
            p.add_argument("--copies", type=int, default=1, help="serve the set N times")
            p.add_argument("--content-root", default=None, help="serve bytes from here")
            p.add_argument("--label", default="drive", type=_label)
            p.add_argument("--concurrency", type=int, default=None, help="--drive-concurrency")
            p.add_argument(
                "--toml", action="append", default=[], help="[drive] key=value (repeatable)"
            )
            p.add_argument("--reference", default=None, help="reference name (default)")
            p.add_argument("--save-reference", action="store_true")
            p.add_argument("--no-warmup", action="store_true")
            p.add_argument("--keep", action="store_true", help="keep outputs/cache of each run")
    p = sub.add_parser("clientmicro", help="thread pool vs AsyncClient download microbench")
    net(p)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--limit", type=int, default=300)
    p.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args(argv)
    if args.cmd == "serve":
        return serve(args)
    if args.cmd == "thumbs":
        return thumbs(args)
    if args.cmd == "clientmicro":
        return clientmicro(args)
    return bench(args)


if __name__ == "__main__":
    raise SystemExit(main())
