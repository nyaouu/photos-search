"""Tiered Google Drive analysis end to end through the CLI (docs/tiered/DESIGN.md §4-§12).

``photos-search run/scan/match --drive``, ``drive stats`` and ``drive ls`` with typer's CliRunner
against the respx ``FakeDrive`` (800x600 JPEG originals with Google-style thumbnails) and the
FakeEngine. No real network, no real key; everything lives under ``tmp_path``."""

from __future__ import annotations

import dataclasses
import json
import os
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from conftest import (
    OTHER_B,
    OTHER_C,
    OWNER,
    CliProject,
    FakeEngine,
    FakeIdentity,
    draw_faces,
    identity_for_seed,
    near,
    save_image,
    unit_vector,
)
from drive import BLOCK_HTML, FAKE_KEY, FAST_PACING, LEGACY_RULES, FakeDrive, fid, jpeg_bytes
from test_cli_drive import csv_rows, files_under, report_json, runner

import photos_search.cli as cli_mod
from photos_search.cli import app
from photos_search.sources.base import (
    API_KEY_ENV,
    API_KEY_HEADER,
    SOURCE_REPORT_COLUMNS,
    TIER_REPORT_COLUMNS,
    ApiKeyLookup,
    DriveSettings,
)
from photos_search.sources.drive_client import DriveClient
from photos_search.sources.ledger import LEDGER_FILENAME, load_deferred
from photos_search.types import REPORT_COLUMNS

KEY = "AIzaTIERTIERTIERTIERTIERTIERTIERTIER123"
assert len(KEY) == 39
ROOT = fid("1TierWed")
SUB = fid("1TierSub")
URL = f"https://drive.google.com/drive/folders/{ROOT}"
DIR = f"Wedding__{ROOT[:8]}"
THUMB = ("--drive-thumb-size", "400")
HTML = {"content-type": "text/html; charset=UTF-8"}
NAMES = {"empty": "empty.jpg", "maybe": "maybe.jpg", "other": "other.jpg", "owner": "owner.jpg"}


def rel(name: str) -> str:
    return f"drive/{DIR}/ceremony/owner2.jpg" if name == "owner2" else f"drive/{DIR}/{NAMES[name]}"


def picture(color: tuple[int, int, int] | None) -> Any:
    return draw_faces((800, 600), [] if color is None else [(color, (100, 80, 380, 360))])


@dataclasses.dataclass
class TEnv:
    project: CliProject
    fake: FakeDrive
    clients: list[DriveClient]

    @property
    def outputs(self) -> Path:
        return self.project.outputs

    @property
    def cache(self) -> Path:
        return self.project.root / ".cache"

    def invoke(self, *args: str) -> Any:
        with respx.mock(assert_all_called=False, assert_all_mocked=True) as router:
            self.fake.install(router)
            return runner.invoke(app, list(args))

    def run(self, *extra: str, cmd: str = "run") -> Any:
        return self.invoke(cmd, "--drive", URL, *THUMB, *extra)

    def rows(self) -> dict[str, dict[str, str]]:
        return {r["path"]: r for r in csv_rows(self.outputs)}

    def media(self) -> list[httpx.Request]:
        return [r for r in self.fake.requests if r.url.params.get("alt") == "media"]


def make_tier_env(
    cli_project: CliProject,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    thumbs: bool = True,
) -> TEnv:
    owner = identity_for_seed(1)
    borderline = FakeIdentity(near(owner.embedding, 0.40, 55), unit_vector(56))
    cli_project.engines = [FakeEngine.with_colors({OWNER: owner, OTHER_B: 3, OTHER_C: borderline})]
    save_image(
        draw_faces((320, 240), [(OWNER, (40, 40, 200, 200))]), cli_project.root / "refs" / "me.png"
    )
    if (cli_project.root / "inputs").is_dir():
        (cli_project.root / "inputs").rmdir()  # Drive only
    monkeypatch.setenv(API_KEY_ENV, KEY)
    clients: list[DriveClient] = []

    # The escalation-rule values these mechanics tests were written for (ADR-047 tunes the
    # defaults); written as the [drive] toml table so the CLI's own settings use them.
    rules = "\n".join(
        f"{k} = {str(v).lower() if isinstance(v, bool) else v}" for k, v in LEGACY_RULES.items()
    )
    (cli_project.root / "photos-search.toml").write_text(f"[drive]\n{rules}\n")

    def make_client(lookup: ApiKeyLookup, settings: DriveSettings, stop: threading.Event):
        assert lookup.key is not None
        fast = dataclasses.replace(settings, max_attempts=2, max_backoff_s=1.0, **FAST_PACING)
        client = DriveClient(lookup.key, fast, version="test", cancel=stop, sleep=lambda s: None)
        clients.append(client)
        return client

    monkeypatch.setattr(cli_mod, "_make_drive_client", make_client)
    fake = FakeDrive()
    fake.folder(ROOT, "Wedding")
    for name, color in (("owner", OWNER), ("maybe", OTHER_C), ("other", OTHER_B), ("empty", None)):
        fake.image(fid("1T" + name), NAMES[name], ROOT, picture(color), thumb=thumbs)
    fake.folder(SUB, "ceremony", ROOT)
    fake.image(fid("1Towner2"), "owner2.jpg", SUB, picture(OWNER), thumb=thumbs)
    del tmp_path
    return TEnv(cli_project, fake, clients)


@pytest.fixture
def env(cli_project: CliProject, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TEnv:
    return make_tier_env(cli_project, monkeypatch, tmp_path)


def flat(text: str) -> str:
    return " ".join(text.split())


def status_of(env: TEnv) -> dict[str, tuple[str, str, str]]:
    return {
        name: (
            env.rows()[rel(name)]["status"],
            env.rows()[rel(name)]["analysis_tier"],
            env.rows()[rel(name)]["deferred_reason"],
        )
        for name in ("owner", "owner2", "maybe", "other", "empty")
    }


# --------------------------------------------------------------------------------------------
# run --drive (auto)
# --------------------------------------------------------------------------------------------


def test_auto_run_reports_tiers_counts_and_exports_from_the_spool(env: TEnv) -> None:
    r = env.run()
    assert r.exit_code == 0, r.output
    assert env.fake.counts() == {"list": 2, "get": 1, "media": 4, "thumb": 5}
    assert status_of(env) == {
        "owner": ("match", "full", ""),
        "owner2": ("match", "full", ""),
        "maybe": ("review", "full", ""),
        "other": ("no_match", "thumbnail", ""),
        "empty": ("no_face", "full", ""),
    }
    header = (env.outputs / "report.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == ",".join((*REPORT_COLUMNS, *SOURCE_REPORT_COLUMNS, *TIER_REPORT_COLUMNS))
    doc = report_json(env.outputs)
    assert doc["summary"] == {
        "match": 2,
        "review": 1,
        "no_match": 1,
        "no_face": 1,
        "error": 0,
        "deferred": 0,
        "total": 5,
    }
    (src,) = doc["sources"]
    assert src["tiers"] == {"full": 4, "thumbnail": 1}
    assert src["complete_analysis"] == {"analysed": 5, "listed": 5}
    assert files_under(env.outputs / "matched") == {rel("owner"), rel("owner2")}
    assert files_under(env.outputs / "_review") == {rel("maybe")}
    exported = env.outputs / "matched" / rel("owner")
    assert exported.read_bytes() == env.fake.nodes[fid("1Towner")].content
    out = flat(r.output)
    assert "complete: 5/5 analysed (1 thumbnail, 4 full), 0 deferred" in out
    assert (
        "requests: api 3 (list 2, get 1, refresh 0) · thumbnail 5 · "
        "media 4 (analysis 4, export 0) · hops 0" in out
    )
    assert "match 2 · review 1 · no_match 1 · no_face 1 · error 0 · deferred 0" in out
    # Every request to a thumbnail host went without the key; the key went only to googleapis.
    for req in env.fake.all_requests:
        has_key = API_KEY_HEADER.lower() in {k.lower() for k in req.headers}
        assert has_key == (req.url.host == "www.googleapis.com"), req.url.host
        assert KEY not in str(req.url)
    assert not any((env.cache / "spool").iterdir())  # the run's spool is gone


def test_rerun_of_an_unchanged_folder_only_lists(env: TEnv) -> None:
    assert env.run().exit_code == 0
    first = (env.outputs / "report.csv").read_bytes()
    first_json = (env.outputs / "report.json").read_bytes()
    env.fake.clear()
    r = env.run()
    assert r.exit_code == 0, r.output
    assert env.fake.counts() == {"list": 2, "get": 1, "media": 0, "thumb": 0}
    assert (env.outputs / "report.csv").read_bytes() == first
    assert (env.outputs / "report.json").read_bytes() == first_json
    assert "0 created" in r.output


def test_full_mode_reproduces_the_pre_tier_decisions(
    cli_project: CliProject, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import shutil

    def snapshot(env: TEnv) -> dict[str, tuple[str, ...]]:
        cols = ("status", "best_score", "n_faces", "best_bbox", "analysis_tier", "error_reason")
        return {p: tuple(r.get(c, "") for c in cols) for p, r in env.rows().items()}

    plain = make_tier_env(cli_project, monkeypatch, tmp_path, thumbs=False)
    assert plain.run().exit_code == 0
    assert plain.fake.counts()["thumb"] == 0 and plain.fake.counts()["media"] == 5
    baseline = snapshot(plain)
    baseline_files = files_under(plain.outputs)
    for d in (plain.outputs, plain.cache):
        shutil.rmtree(d)

    env = make_tier_env(cli_project, monkeypatch, tmp_path)
    r = env.run("--drive-tier", "full")
    assert r.exit_code == 0, r.output
    assert env.fake.counts() == {"list": 2, "get": 1, "media": 5, "thumb": 0}
    assert snapshot(env) == baseline
    assert files_under(env.outputs) == baseline_files
    # Auto mode loses no match/review: every decision is the same.
    for d in (env.outputs, env.cache):
        shutil.rmtree(d)
    env.fake.clear()
    assert env.run().exit_code == 0
    auto = snapshot(env)
    assert {p: v[0] for p, v in auto.items()} == {p: v[0] for p, v in baseline.items()}


def test_thumbnail_only_never_downloads_for_analysis(env: TEnv) -> None:
    r = env.run("--drive-tier", "thumbnail-only")
    assert r.exit_code == 0, r.output
    assert env.fake.counts() == {"list": 2, "get": 1, "media": 3, "thumb": 5}
    bp = env.clients[-1].ledger.summary().by_purpose
    assert bp.get("media_analysis", 0) == 0 and bp["media_export"] == 3
    assert {v[1] for v in status_of(env).values()} == {"thumbnail"}
    assert status_of(env)["owner"][0] == "match"
    assert files_under(env.outputs / "matched") == {rel("owner"), rel("owner2")}


def test_invalid_tier_flag_is_a_usage_error(env: TEnv) -> None:
    r = env.run("--drive-tier", "sometimes")
    assert r.exit_code != 0
    assert env.fake.all_requests == []


# --------------------------------------------------------------------------------------------
# scan, offline match, resume
# --------------------------------------------------------------------------------------------


def test_scan_then_offline_match_defers_pending_tier1_rows(env: TEnv) -> None:
    r = env.run(cmd="scan")
    assert r.exit_code == 0, r.output
    assert env.fake.counts() == {"list": 2, "get": 1, "media": 1, "thumb": 5}  # empty: no_face
    assert env.invoke("enroll").exit_code == 0
    env.fake.clear()
    r2 = env.invoke("match", "--drive", URL)
    assert r2.exit_code == 0, r2.output
    assert env.fake.all_requests == []
    assert status_of(env) == {
        "owner": ("deferred", "thumbnail", "needs_full_check"),
        "owner2": ("deferred", "thumbnail", "needs_full_check"),
        "maybe": ("deferred", "thumbnail", "needs_full_check"),
        "other": ("no_match", "thumbnail", ""),
        "empty": ("no_face", "full", ""),
    }
    row = env.rows()[rel("owner")]
    assert row["best_score"] == "" and row["error_reason"] == "needs_full_check"
    assert files_under(env.outputs / "matched") == set()
    assert report_json(env.outputs)["summary"]["deferred"] == 3
    assert "still need a full-resolution check (deferred)" in flat(r2.output)
    assert "incomplete: 2/5 analysed" in flat(r2.output)


def test_matched_but_unexported_files_download_exactly_once(env: TEnv) -> None:
    assert env.run(cmd="scan").exit_code == 0
    env.fake.clear()
    r = env.run()
    assert r.exit_code == 0, r.output
    ids = [x.url.path.rsplit("/", 1)[-1] for x in env.media()]
    assert sorted(ids) == sorted([fid("1Towner"), fid("1Towner2"), fid("1Tmaybe")])
    assert env.fake.counts()["thumb"] == 0
    bp = env.clients[-1].ledger.summary().by_purpose
    assert bp["media_analysis"] == 3 and bp.get("media_export", 0) == 0
    assert files_under(env.outputs / "matched") == {rel("owner"), rel("owner2")}


def test_deleted_exports_are_downloaded_once_for_export(env: TEnv) -> None:
    import shutil

    assert env.run().exit_code == 0
    shutil.rmtree(env.outputs)
    env.fake.clear()
    r = env.run()
    assert r.exit_code == 0, r.output
    bp = env.clients[-1].ledger.summary().by_purpose
    assert bp.get("media_analysis", 0) == 0 and bp["media_export"] == 3
    assert env.fake.counts() == {"list": 2, "get": 1, "media": 3, "thumb": 0}


def test_request_budget_defers_then_the_next_run_finishes(env: TEnv) -> None:
    r = env.run("--drive-max-requests", "6")
    assert r.exit_code == 1, r.output
    assert len(env.fake.all_requests) == 6  # 1 get + 2 list + 3 thumbnails
    st = status_of(env)
    assert st["other"] == ("no_match", "thumbnail", "")
    deferred = {k for k, v in st.items() if v[0] == "deferred"}
    assert deferred == {"owner", "owner2", "maybe", "empty"}
    assert {st[k][2] for k in deferred} == {"request_budget"}
    assert "incomplete: 1/5 analysed (1 thumbnail, 0 full), 4 deferred" in flat(r.output)
    assert set(load_deferred(env.cache / LEDGER_FILENAME)) == {
        f"drive:{fid('1T' + n)}" for n in ("owner", "owner2", "maybe", "empty")
    }
    env.fake.clear()
    r2 = env.run()
    assert r2.exit_code == 0, r2.output
    assert env.fake.counts() == {"list": 2, "get": 1, "media": 4, "thumb": 2}
    assert "complete: 5/5 analysed" in flat(r2.output)
    assert load_deferred(env.cache / LEDGER_FILENAME) == {}


def test_thumb_block_defers_tier1_sends_no_media_and_keeps_exports(env: TEnv) -> None:
    assert env.run().exit_code == 0
    manifest = env.outputs / ".drive" / f"{ROOT}.json"
    before_manifest = json.loads(manifest.read_text())
    matched = env.outputs / "matched"
    before_files = {p: (matched / p).read_bytes() for p in files_under(matched)}
    # The owner photo changed on Drive (new version: the cached row is stale), Google now
    # blocks thumbnails, and the listing is incomplete.
    node = env.fake.nodes[fid("1Towner")]
    node.content = jpeg_bytes(picture(OWNER), quality=80)
    node.thumb_gen += 1
    env.fake.nodes[fid("1Towner")].thumb_behavior = "html_block_200"
    env.fake.incomplete_search.add(ROOT)
    env.fake.clear()
    r = env.run()
    assert r.exit_code == 1, r.output
    assert env.fake.counts() == {"list": 2, "get": 1, "media": 0, "thumb": 1}
    assert status_of(env)["owner"] == ("deferred", "", "automated_traffic")
    assert json.loads(manifest.read_text()) == before_manifest
    assert {p: (matched / p).read_bytes() for p in files_under(matched)} == before_files
    assert "0 removed" in r.output
    # Complete listing this time: the deferred file's export is still carried over.
    env.fake.incomplete_search.clear()
    env.fake.clear()
    r2 = env.run()
    assert r2.exit_code == 1, r2.output
    assert {p: (matched / p).read_bytes() for p in files_under(matched)} == before_files
    assert "0 removed" in r2.output


def test_media_block_during_tier2_defers_and_stops_media(env: TEnv) -> None:
    env.fake.fail("media", fid("1Towner"), httpx.Response(403, content=BLOCK_HTML, headers=HTML))
    r = env.run("--workers", "0")  # sequential: the count after the block is exact
    assert r.exit_code == 1, r.output
    assert env.fake.counts()["media"] == 1  # nothing after the first hard block
    st = status_of(env)
    assert st["other"] == ("no_match", "thumbnail", "")
    deferred = {k for k, v in st.items() if v[0] == "deferred"}
    assert deferred == {"owner", "owner2", "maybe", "empty"}
    assert {st[k][2] for k in deferred} == {"automated_traffic"}
    assert {st[k][1] for k in deferred} == {"thumbnail"}  # never their Tier 1 decision
    assert files_under(env.outputs / "matched") == set()
    assert "4 files were deferred because of it" in flat(r.output)


def test_media_block_with_parallel_downloads_only_lets_in_flight_ones_finish(env: TEnv) -> None:
    env.fake.fail("media", fid("1Towner"), httpx.Response(403, content=BLOCK_HTML, headers=HTML))
    r = env.run()
    assert r.exit_code == 1, r.output
    # At most the MEDIA class concurrency (4 in the test pacing) was already admitted.
    assert 1 <= env.fake.counts()["media"] <= 4
    assert status_of(env)["owner"][0] == "deferred"


def test_wait_on_block_probe_resumes_media(env: TEnv) -> None:
    env.fake.fail("media", fid("1Towner"), httpx.Response(403, content=BLOCK_HTML, headers=HTML))
    r = env.run("--drive-wait-on-block", "0.001")
    assert env.fake.counts()["media"] == 4  # the blocked one, the probe, then the rest
    st = status_of(env)
    assert st["owner"] == ("deferred", "thumbnail", "automated_traffic")
    assert st["owner2"] == ("match", "full", "")
    events = [e.kind for e in env.clients[-1].ledger.events()]
    assert events == ["open", "wait", "probe_ok"]
    assert r.exit_code in (0, 1), r.output


def test_ctrl_c_during_tier2_leaves_no_spool_files(env: TEnv, cli_project: CliProject) -> None:
    stale = env.cache / "spool" / ("ab" * 16)
    stale.mkdir(parents=True, mode=0o700)
    (stale / ".lock").write_bytes(b"")
    (stale / fid("1Old")).write_bytes(b"crashed run")
    os.chmod(env.cache / "spool", 0o700)
    calls = {"n": 0}
    base = cli_project.engines[0]

    def on_detect(n: int) -> None:
        calls["n"] = n
        if n == 7:  # 5 thumbnails, then the second original
            raise KeyboardInterrupt

    base.on_detect = on_detect
    r = env.run()
    assert r.exit_code == 130, r.output
    spool = env.cache / "spool"
    assert list(spool.iterdir()) == []  # the stale run dir and this run's dir are gone
    leftovers = [
        p for p in env.project.root.rglob("*") if p.name.endswith(".part") or ".tmp-" in p.name
    ]
    assert leftovers == []
    assert (env.cache / LEDGER_FILENAME).is_file()  # the ledger is written on Ctrl+C too


# --------------------------------------------------------------------------------------------
# drive stats, drive ls
# --------------------------------------------------------------------------------------------


def test_drive_stats_after_runs(env: TEnv) -> None:
    r0 = env.invoke("drive", "stats")
    assert r0.exit_code == 0 and "no Google Drive runs recorded yet" in r0.output
    assert env.run().exit_code == 0
    assert env.run(cmd="scan").exit_code == 0
    r = env.invoke("drive", "stats", "--json")
    assert r.exit_code == 0, r.output
    runs = json.loads(r.output)
    assert [x["command"] for x in runs] == ["scan", "run"]
    first = runs[1]["summary"]
    assert first["ledger"]["by_host"] == {"api": 3, "media": 4, "thumb": 5}
    assert first["images"] == 5 and first["deferred"] == 0 and first["escalated"] == 4
    assert first["tiers"] == {"full": 4, "thumbnail": 1}
    r2 = env.invoke("drive", "stats", "--runs", "1")
    assert r2.exit_code == 0
    assert "scan" in r2.output and "Google Drive requests" in r2.output
    assert env.fake.all_requests[-1].url.host == "www.googleapis.com"  # stats sent nothing
    text = json.dumps(runs)
    assert (
        fid("1Towner") not in text and "owner.jpg" not in text and "googleusercontent" not in text
    )


def test_drive_ls_thumbnail_counts(env: TEnv) -> None:
    env.fake.nodes[fid("1Tother")].rotation = 1
    env.fake.nodes[fid("1Tempty")].thumb_link = "https://evil.example/t=s220"
    r = env.invoke("drive", "ls", URL)
    assert r.exit_code == 0, r.output
    assert "thumbnails:  4/5 usable links, 5 with image size, 1 rotated" in r.output
    rj = env.invoke("drive", "ls", URL, "--json")
    doc = json.loads(rj.output)
    assert doc["thumbnails"] == {
        "images": 5,
        "with_link": 5,
        "usable_link": 4,
        "with_size": 5,
        "with_rotation": 1,
    }
    assert "evil.example" not in rj.output and "googleusercontent" not in rj.output
    assert env.fake.counts()["thumb"] == 0 and env.fake.counts()["media"] == 0


# --------------------------------------------------------------------------------------------
# The capability URL never leaks
# --------------------------------------------------------------------------------------------


def test_canary_thumbnail_link_never_appears_anywhere(env: TEnv) -> None:
    ok = "CANARYokQ7x2Lp9Vv"
    bad = "CANARYbadZ3k8Rt1"
    env.fake.canary_link(fid("1Tother"), ok)
    env.fake.canary_link(fid("1Tempty"), bad)
    env.fake.nodes[fid("1Tempty")].thumb_behavior = "missing"
    env.fake.nodes[fid("1Tmaybe")].thumb_behavior = "redirect_ok"
    outputs = [env.run("-v"), env.invoke("drive", "ls", URL, "--json", "-v"), env.run("-v")]
    outputs.append(env.invoke("drive", "stats", "--json"))
    outputs.append(env.invoke("match", "--drive", URL, "-v"))
    assert any(ok in str(r.url) for r in env.fake.thumb_requests)  # it was really used
    for res in outputs:
        text = res.output + (res.stderr if res.stderr_bytes else "")
        assert ok not in text and bad not in text
        assert FAKE_KEY not in text and KEY not in text
    for path in env.project.root.rglob("*"):
        if path.is_file() and "src" not in path.parts:
            data = path.read_bytes()
            assert ok.encode() not in data and bad.encode() not in data, path
            assert KEY.encode() not in data, path
    for req in env.fake.all_requests:
        if req.url.host != "www.googleapis.com":
            assert API_KEY_HEADER.lower() not in {k.lower() for k in req.headers}
