"""End-to-end CLI parity: ``photos-search run --drive`` against a respx fake Google Drive.

The real engine, the real CLI (typer app, in-process), a fake public folder:

- ``files.list`` returns every original with ``thumbnailLink`` on ``lh3.googleusercontent.com``,
  ``hasThumbnail`` and ``imageMediaMetadata`` (stored width/height, rotation from the EXIF tag);
- ``alt=media`` serves the original bytes (read from disk per request);
- the thumbnail host serves the pre-rendered Google-like thumbnail at the requested ``=sN``.

``--drive-tier full`` once per dataset, ``--drive-tier auto`` once per thumbnail rendering, each
with its own scratch project (cache, outputs, ledger). ``report.csv`` rows are compared by
``source_id``; request counts and bytes come from the ledger (``drive_ledger.sqlite3``).

Safety: respx ``assert_all_mocked=True`` (no real network), a fake API key in the environment,
the cwd is a scratch project without ``.env``, and the client factory refuses any other key.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import os
import re
import shutil
import sqlite3
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import eval_parity as P
import eval_parity_data as D
import httpx
import respx

API = "https://www.googleapis.com/drive/v3"
FAKE_KEY = "AIza" + "ParityHarnessFakeKey_0123456789abcd"
assert len(FAKE_KEY) == 39
THUMB_RE = re.compile(
    r"^https://lh3\.googleusercontent\.com/drive-storage/([A-Za-z0-9_-]+)=s(\d+)$"
)
Q_RE = re.compile(r"^'([A-Za-z0-9_-]+)' in parents and trashed = false$")
FOLDER_MIME = "application/vnd.google-apps.folder"
FAST_PACING: dict[str, Any] = {
    "api_rate": 100.0,
    "api_burst": 100,
    "api_start": 4,
    "api_max": 8,
    "thumb_rate": 100.0,
    "thumb_burst": 100,
    "thumb_start": 8,
    "thumb_max": 8,
    "media_rate": 100.0,
    "media_burst": 100,
    "media_start": 8,
    "media_max": 8,
    "jitter": 0.0,
}
STATUSES = ("match", "review", "no_match", "no_face", "error", "deferred")


class FakeDrive:
    def __init__(self, ds: P.Dataset, rendering: str) -> None:
        self.ds = ds
        self.rendering = rendering
        self.root = P.file_id(ds.name, 99999).replace("x", "r")
        self.items = P.drive_items(ds)
        self.by_id = {it.file_id: (it, row) for it, row in zip(self.items, ds.rows, strict=True)}
        self.counts: Counter[str] = Counter()

    def file_json(self, it: Any) -> dict[str, Any]:
        return {
            "id": it.file_id,
            "name": it.name,
            "mimeType": it.mime_type,
            "size": str(it.size),
            "md5Checksum": it.md5,
            "modifiedTime": it.modified_time,
            "webViewLink": f"https://drive.google.com/file/d/{it.file_id}/view",
            "capabilities": {"canDownload": True},
            "thumbnailLink": f"https://lh3.googleusercontent.com/drive-storage/{it.file_id}=s220",
            "hasThumbnail": True,
            "imageMediaMetadata": {"width": it.width, "height": it.height, "rotation": it.rotation},
        }

    def install(self, router: respx.MockRouter) -> None:
        router.get(url__regex=rf"^{re.escape(API)}/files(\?.*)?$").mock(side_effect=self._list)
        router.get(url__regex=rf"^{re.escape(API)}/files/[^/?]+(\?.*)?$").mock(
            side_effect=self._get
        )
        router.get(url__regex=r"^https://lh3\.googleusercontent\.com/").mock(
            side_effect=self._thumb
        )

    def _list(self, request: httpx.Request) -> httpx.Response:
        self.counts["list"] += 1
        m = Q_RE.match(request.url.params.get("q", ""))
        if m is None or m.group(1) != self.root:
            return httpx.Response(200, json={"files": [], "incompleteSearch": False})
        offset = int(request.url.params.get("pageToken", "p0")[1:])
        chunk = self.items[offset : offset + 1000]
        body: dict[str, Any] = {
            "incompleteSearch": False,
            "files": [self.file_json(it) for it in chunk],
        }
        if offset + 1000 < len(self.items):
            body["nextPageToken"] = f"p{offset + 1000}"
        return httpx.Response(200, json=body)

    def _get(self, request: httpx.Request) -> httpx.Response:
        fid = request.url.path.rsplit("/", 1)[-1]
        if fid == self.root:
            self.counts["get"] += 1
            return httpx.Response(
                200, json={"id": fid, "name": f"parity {self.ds.name}", "mimeType": FOLDER_MIME}
            )
        hit = self.by_id.get(fid)
        if hit is None:
            return httpx.Response(404, json={"error": {"code": 404, "message": "not found"}})
        it, row = hit
        if request.url.params.get("alt") != "media":
            self.counts["get"] += 1
            return httpx.Response(200, json=self.file_json(it))
        self.counts["media"] += 1
        data = self.ds.orig_path(row).read_bytes()
        return httpx.Response(
            200, content=data, headers={"content-type": "application/octet-stream"}
        )

    def _thumb(self, request: httpx.Request) -> httpx.Response:
        self.counts["thumb"] += 1
        m = THUMB_RE.match(str(request.url))
        if m is None or m.group(1) not in self.by_id:
            return httpx.Response(404, text="Not Found", headers={"content-type": "text/plain"})
        _it, row = self.by_id[m.group(1)]
        path = D.thumb_path(self.ds.thumbs, self.rendering, int(m.group(2)), row["name"])
        if not path.is_file():
            return httpx.Response(404, text="Not Found", headers={"content-type": "text/plain"})
        return httpx.Response(
            200, content=path.read_bytes(), headers={"content-type": "image/jpeg"}
        )


@contextmanager
def _patched(project: Path) -> Iterator[None]:
    """cwd = scratch project, fake key in the env, fast pacing, key guard."""
    import photos_search.cli as cli_mod
    from photos_search.sources.base import API_KEY_ENV
    from photos_search.sources.drive_client import DriveClient

    if (project / ".env").exists():
        raise SystemExit("refusing to run: a .env exists in the scratch project")
    old_cwd = Path.cwd()
    old_key = os.environ.get(API_KEY_ENV)
    old_factory = cli_mod._make_drive_client  # pyright: ignore[reportPrivateUsage]

    def make_client(lookup: Any, settings: Any, stop: Any) -> DriveClient:
        if lookup.key is None or lookup.key.get_secret_value() != FAKE_KEY:
            raise SystemExit("refusing to run: a key other than the harness fake key was loaded")
        fast = dataclasses.replace(settings, **FAST_PACING)
        return DriveClient(lookup.key, fast, version="parity", cancel=stop)

    os.environ[API_KEY_ENV] = FAKE_KEY
    os.chdir(project)
    cli_mod._make_drive_client = make_client  # pyright: ignore[reportPrivateUsage]
    try:
        yield
    finally:
        cli_mod._make_drive_client = old_factory  # pyright: ignore[reportPrivateUsage]
        os.chdir(old_cwd)
        if old_key is None:
            os.environ.pop(API_KEY_ENV, None)
        else:
            os.environ[API_KEY_ENV] = old_key


def _toml(cfg: dict[str, Any], tier: str) -> str:
    lines = ["[drive]", f'tier = "{tier}"', f"thumb_size = {int(cfg['size'])}"]
    keys = {
        "band": "escalate_band",
        "tiny": "escalate_band_tiny",
        "small_px": "escalate_small_face_px",
        "floor": "small_face_score_floor",
        "no_face": "escalate_no_face",
        "near": "escalate_near_min_face",
        "shadow": "shadow_det_thresh",
    }
    for k, name in keys.items():
        v = cfg[k]
        lines.append(f"{name} = {'true' if v is True else 'false' if v is False else v}")
    return "\n".join(lines) + "\n"


def run_cli(ds: P.Dataset, rendering: str, tier: str, cfg: dict[str, Any]) -> dict[str, Any]:
    from typer.testing import CliRunner

    from photos_search.cli import app

    label = f"{tier}" if tier == "full" else f"auto_{rendering}"
    project = P.SCRATCH / "e2e" / ds.name / label
    shutil.rmtree(project, ignore_errors=True)
    (project / "refs").mkdir(parents=True)
    shutil.copy2(P.ref_dir() / "ref.png", project / "refs" / "ref.png")
    (project / "photos-search.toml").write_text(_toml(cfg, tier))
    fake = FakeDrive(ds, rendering)
    url = f"https://drive.google.com/drive/folders/{fake.root}"
    runner = CliRunner(env={"COLUMNS": "200", "TERM": "dumb"})
    t = time.perf_counter()
    with (
        _patched(project),
        respx.mock(assert_all_called=False, assert_all_mocked=True) as router,
    ):
        fake.install(router)
        res = runner.invoke(app, ["run", "--drive", url])
    wall = time.perf_counter() - t
    if res.exit_code != 0:
        tail = "\n".join(res.output.splitlines()[-15:])
        raise SystemExit(f"CLI run failed ({label}, exit {res.exit_code}):\n{tail}")
    rows = list(
        csv.DictReader(io.StringIO((project / "outputs" / "report.csv").read_text("utf-8")))
    )
    status = {r["source_id"]: r["status"] for r in rows if r.get("source_kind") == "drive"}
    tiers = Counter(r.get("analysis_tier", "") for r in rows if r.get("source_kind") == "drive")
    deferred = Counter(r.get("deferred_reason", "") for r in rows if r["status"] == "deferred")
    summary = [ln for ln in res.output.splitlines() if "requests:" in ln or "escalation" in ln]
    return {
        "label": label,
        "wall_s": round(wall, 1),
        "status": status,
        "tiers": dict(tiers),
        "deferred_reasons": dict(deferred),
        "ledger": ledger(project / ".cache" / "drive_ledger.sqlite3"),
        "fake_counts": dict(fake.counts),
        "summary_lines": summary,
    }


def ledger(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    con = sqlite3.connect(str(path))
    try:
        rows = con.execute(
            "SELECT host_class, purpose, COUNT(*), SUM(bytes) FROM requests "
            "GROUP BY host_class, purpose ORDER BY host_class, purpose"
        ).fetchall()
    finally:
        con.close()
    return {f"{h}/{p}": {"n": int(n), "bytes": int(b or 0)} for h, p, n, b in rows}


def _key(sid: str) -> str:
    return sid if sid.startswith("drive:") else f"drive:{sid}"


def compare(full: dict[str, Any], auto: dict[str, Any]) -> dict[str, Any]:
    fs = {_key(k): v for k, v in full["status"].items()}
    au = {_key(k): v for k, v in auto["status"].items()}
    m = [[0] * len(STATUSES) for _ in STATUSES]
    for sid, a in fs.items():
        b = au.get(sid, "error")
        m[STATUSES.index(a)][STATUSES.index(b)] += 1
    lost_m = sum(1 for sid, a in fs.items() if a == "match" and au.get(sid) != "match")
    lost_r = sum(1 for sid, a in fs.items() if a == "review" and au.get(sid) != "review")
    other = sum(1 for sid, a in fs.items() if a not in ("match", "review") and au.get(sid) != a)
    return {"agreement": m, "lost_match": lost_m, "lost_review": lost_r, "other_diff": other}


def offline_check(ds: P.Dataset, run: dict[str, Any]) -> int:
    """Rows where the E2E full-mode status differs from the offline full index (should be 0)."""
    items = P.drive_items(ds)
    full = P.full_data(ds, items, P.gallery_cached())
    got = {_key(k): v for k, v in run["status"].items()}
    return sum(
        1
        for it, st in zip(items, full.status.tolist(), strict=True)
        if got.get(it.source_id) != P.STATUS_NAMES[st]
    )


def run_all(datasets: list[P.Dataset], cfg: dict[str, Any], args: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"config": cfg, "datasets": {}}
    for ds in datasets:
        P.log(f"e2e {ds.name}: full")
        full = run_cli(ds, "typical", "full", cfg)
        dsr: dict[str, Any] = {
            "full": {k: v for k, v in full.items() if k != "status"},
            "full_vs_offline_mismatch": offline_check(ds, full),
            "full_status": dict(Counter(full["status"].values())),
        }
        for rn in args.e2e_renderings:
            if not D.thumb_path(ds.thumbs, rn, int(cfg["size"]), ds.rows[0]["name"]).is_file():
                P.log(f"e2e {ds.name}: {rn}@{cfg['size']} not rendered; skipped")
                continue
            P.log(f"e2e {ds.name}: auto ({rn})")
            auto = run_cli(ds, rn, "auto", cfg)
            dsr[rn] = {
                **{k: v for k, v in auto.items() if k != "status"},
                **compare(full, auto),
            }
        out["datasets"][ds.name] = dsr
    return out


def md(e2e: dict[str, Any]) -> str:
    lines = [f"# E2E parity, config {json.dumps(e2e['config'])}\n"]
    for ds, dsr in e2e["datasets"].items():
        f = dsr["full"]
        lines.append(
            f"## {ds}: full statuses {dsr['full_status']}, full vs offline mismatch "
            f"{dsr['full_vs_offline_mismatch']}, wall {f['wall_s']} s\n"
        )
        lines.append(f"full ledger: {json.dumps(f['ledger'])}\n")
        for rn, r in dsr.items():
            if not isinstance(r, dict) or "agreement" not in r:
                continue
            lines.append(
                f"### auto/{rn}: lost_match {r['lost_match']}, lost_review {r['lost_review']}, "
                f"other_diff {r['other_diff']}, tiers {r['tiers']}, deferred "
                f"{r['deferred_reasons']}, wall {r['wall_s']} s\n"
            )
            lines.append(f"ledger: {json.dumps(r['ledger'])}\n")
            lines.append("| full \\ auto | " + " | ".join(STATUSES) + " |")
            lines.append("|---" * (len(STATUSES) + 1) + "|")
            for i, row in enumerate(r["agreement"]):
                if sum(row):
                    lines.append(f"| {STATUSES[i]} | " + " | ".join(map(str, row)) + " |")
            lines.append("")
    return "\n".join(lines)
