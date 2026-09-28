"""The Google Drive source end to end through the CLI (docs/drive/DESIGN.md §5, §11-14).

Every request goes to the respx ``FakeDrive`` (``tests/drive``); the engine is the FakeEngine.
No real network, no real key.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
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
from drive import FAST_PACING, FakeDrive, fid
from typer.testing import CliRunner

import photos_search.cli as cli_mod
from photos_search.cli import app
from photos_search.sources.base import (
    API_KEY_ENV,
    SOURCE_REPORT_COLUMNS,
    TIER_REPORT_COLUMNS,
    ApiKeyLookup,
    DriveSettings,
    SecretStr,
)
from photos_search.sources.drive_client import DriveClient
from photos_search.types import REPORT_COLUMNS

runner = CliRunner(env={"COLUMNS": "200", "TERM": "dumb"})
FACE = (40, 40, 200, 200)
KEY = "AIzaFAKEFAKEFAKEFAKEFAKEFAKEFAKEFAKE123"
PLAIN_KEY = "plain-secret-value-0123456789-XYZ"
assert len(KEY) == 39

ROOT = fid("1WedRoot")
SUB = fid("1CeremonyF")
F_TOP = fid("1TopOwner")
F_OWNER = fid("1Owner2")
F_REVIEW = fid("1Review")
F_OTHER = fid("1Other")
URL = f"https://drive.google.com/drive/folders/{ROOT}"
DIR = f"Wedding _ Day 1__{ROOT[:8]}"


# --------------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------------


def _jpeg(tmp: Path, name: str, rgb: tuple[int, int, int] | None, ext: str = ".jpg") -> bytes:
    faces = [] if rgb is None else [(rgb, FACE)]
    path = save_image(draw_faces((320, 240), faces), tmp / "src" / f"{name}{ext}")
    return path.read_bytes()


@dataclasses.dataclass
class Env:
    project: CliProject
    fake: FakeDrive
    images: dict[str, bytes]
    clients: list[DriveClient]
    sleeps: list[float] = dataclasses.field(default_factory=list)
    """Every backoff delay the clients asked for (no real sleeping)."""

    @property
    def outputs(self) -> Path:
        return self.project.outputs

    def media_requests(self) -> list[httpx.Request]:
        return [r for r in self.fake.requests if r.url.params.get("alt") == "media"]


@contextmanager
def serve(fake: FakeDrive) -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as router:
        fake.install(router)
        yield router


def make_env(
    cli_project: CliProject,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    max_attempts: int = 2,
    max_backoff_s: float = 1.0,
) -> Env:
    """The standard mocked Drive project (also used by ``test_cli_drive_scenarios``)."""
    owner = identity_for_seed(1)
    borderline = FakeIdentity(near(owner.embedding, 0.40, 55), unit_vector(56))
    cli_project.engines = [FakeEngine.with_colors({OWNER: owner, OTHER_B: 3, OTHER_C: borderline})]
    save_image(draw_faces((320, 240), [(OWNER, FACE)]), cli_project.root / "refs" / "me.png")
    monkeypatch.setenv(API_KEY_ENV, KEY)
    clients: list[DriveClient] = []
    sleeps: list[float] = []

    def make_client(lookup: ApiKeyLookup, settings: DriveSettings, stop: threading.Event):
        assert lookup.key is not None
        fast = dataclasses.replace(
            settings, max_attempts=max_attempts, max_backoff_s=max_backoff_s, **FAST_PACING
        )
        client = DriveClient(lookup.key, fast, version="test", cancel=stop, sleep=sleeps.append)
        clients.append(client)
        return client

    monkeypatch.setattr(cli_mod, "_make_drive_client", make_client)
    srcdir = tmp_path / "srcimgs"
    images = {
        "owner": _jpeg(srcdir, "owner", OWNER),
        "owner2": _jpeg(srcdir, "owner2", OWNER),
        "review": _jpeg(srcdir, "review", OTHER_C, ".png"),
        "other": _jpeg(srcdir, "other", OTHER_B),
    }
    fake = FakeDrive()
    fake.folder(ROOT, "Wedding / Day 1")
    fake.file(F_TOP, "IMG_top.jpg", ROOT, content=images["owner"])
    fake.folder(SUB, "ceremony", ROOT)
    fake.file(F_OWNER, "photo1.jpg", SUB, content=images["owner2"])
    fake.file(F_REVIEW, "maybe.png", SUB, content=images["review"], mime="image/png")
    fake.file(F_OTHER, "other.jpg", SUB, content=images["other"])
    fake.doc(fid("1Doc"), "notes", ROOT)
    fake.file(fid("1Txt"), "readme.txt", ROOT, content=b"text", mime="text/plain")
    return Env(cli_project, fake, images, clients, sleeps)


@pytest.fixture
def env(cli_project: CliProject, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Env:
    return make_env(cli_project, monkeypatch, tmp_path)


def invoke(env: Env, *args: str) -> Any:
    with serve(env.fake):
        return runner.invoke(app, list(args))


def csv_rows(outputs: Path) -> list[dict[str, str]]:
    text = (outputs / "report.csv").read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def report_json(outputs: Path) -> dict[str, Any]:
    return json.loads((outputs / "report.json").read_text(encoding="utf-8"))


def files_under(base: Path) -> set[str]:
    if not base.exists():
        return set()
    return {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()}


def temps(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if ".tmp-" in p.name]


# --------------------------------------------------------------------------------------------
# run --drive
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("workers", ["0", "2"])
def test_run_drive_nested_reports_exports_and_rerun(env: Env, workers: str) -> None:
    save_image(draw_faces((320, 240), [(OWNER, FACE)]), env.project.root / "inputs" / "local.jpg")
    r = invoke(env, "run", "--drive", URL, "--workers", workers)
    assert r.exit_code == 0, r.output
    matched = files_under(env.outputs / "matched")
    assert matched == {
        "local.jpg",
        f"drive/{DIR}/IMG_top.jpg",
        f"drive/{DIR}/ceremony/photo1.jpg",
    }
    assert files_under(env.outputs / "_review") == {f"drive/{DIR}/ceremony/maybe.png"}
    rows = csv_rows(env.outputs)
    header = (env.outputs / "report.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == ",".join((*REPORT_COLUMNS, *SOURCE_REPORT_COLUMNS, *TIER_REPORT_COLUMNS))
    by_path = {row["path"]: row for row in rows}
    top = by_path[f"drive/{DIR}/IMG_top.jpg"]
    assert (top["status"], top["source_kind"], top["source_id"]) == (
        "match",
        "drive",
        f"drive:{F_TOP}",
    )
    assert top["web_link"].startswith(f"https://drive.google.com/file/d/{F_TOP}/")
    assert by_path[f"drive/{DIR}/ceremony/other.jpg"]["status"] == "no_match"
    assert by_path["local.jpg"]["source_kind"] == "local"
    doc = report_json(env.outputs)
    assert list(doc) == [
        "version",
        "model_fingerprint",
        "settings",
        "summary",
        "sources",
        "results",
    ]
    drive_src = doc["sources"][1]
    assert drive_src["kind"] == "drive" and drive_src["complete"] is True
    assert drive_src["label"] == "Wedding / Day 1" and drive_src["n_images"] == 4
    assert drive_src["skipped"] == {"google_native": 1, "not_image": 1}
    assert doc["sources"][0]["kind"] == "local"
    assert (env.outputs / ".drive" / f"{ROOT}.json").is_file()
    assert 'Drive "Wedding / Day 1": 4 images' in " ".join(r.output.split())
    # Download once (T4): 4 analysed; the 3 exports are copied from the spool.
    assert len(env.media_requests()) == 4
    first_csv = (env.outputs / "report.csv").read_bytes()
    first_json = (env.outputs / "report.json").read_bytes()

    env.fake.requests.clear()
    r2 = invoke(env, "run", "--drive", URL, "--workers", workers)
    assert r2.exit_code == 0, r2.output
    assert env.media_requests() == []  # listing only
    kinds = {("list" if r.url.path.endswith("/files") else "get") for r in env.fake.requests}
    assert kinds == {"list", "get"}  # root resolution + folder pages
    assert (env.outputs / "report.csv").read_bytes() == first_csv
    assert (env.outputs / "report.json").read_bytes() == first_json
    assert "0 created" in r2.output
    assert temps(env.project.root) == []


def test_drive_only_run_without_local_inputs(env: Env) -> None:
    (env.project.root / "inputs").rmdir()
    r = invoke(env, "run", "--drive", URL)
    assert r.exit_code == 0, r.output
    assert not (env.outputs / ".manifest.json").exists()  # export_results([]) skipped
    doc = report_json(env.outputs)
    assert [s["kind"] for s in doc["sources"]] == ["drive"]
    assert "keeping" not in r.output


def test_explicit_missing_inputs_is_fatal(env: Env) -> None:
    r = invoke(env, "run", "--drive", URL, "--inputs", "nope")
    assert r.exit_code == 1, r.output
    assert not (env.outputs / "report.csv").exists()


def test_incomplete_listing_blocks_cleanup(env: Env) -> None:
    assert invoke(env, "run", "--drive", URL).exit_code == 0
    top_export = env.outputs / "matched" / "drive" / DIR / "IMG_top.jpg"
    assert top_export.is_file()
    # The top file is no longer a match (new version), and a subfolder page keeps failing.
    env.fake.nodes[F_TOP].content = env.images["other"]
    env.fake.fail("list", SUB, *[httpx.Response(500, json={"error": {"code": 500}})] * 2)
    r = invoke(env, "run", "--drive", URL)
    assert r.exit_code == 0, r.output  # incomplete listings only warn (DESIGN §13.2)
    assert top_export.is_file()  # no Drive cleanup after an incomplete listing
    doc = report_json(env.outputs)
    src = doc["sources"][-1]
    assert src["complete"] is False and src["errors"]
    status = {row["path"]: row["status"] for row in csv_rows(env.outputs)}
    assert status[f"drive/{DIR}/IMG_top.jpg"] == "no_match"
    # The subfolder's exports are untouched too.
    assert (env.outputs / "matched" / "drive" / DIR / "ceremony" / "photo1.jpg").is_file()
    assert "listing incomplete" in " ".join(r.output.split())
    # Complete again: the no-longer-matching export is removed.
    r3 = invoke(env, "run", "--drive", URL)
    assert r3.exit_code == 0, r3.output
    assert not top_export.exists()


def test_removed_drive_file_export_kept_and_cache_pruned(env: Env) -> None:
    import sqlite3

    assert invoke(env, "run", "--drive", URL).exit_code == 0
    del env.fake.nodes[F_OWNER]
    r = invoke(env, "run", "--drive", URL)
    assert r.exit_code == 0, r.output
    # ADR-023 rule 2: an export whose file is gone from Drive is kept.
    assert (env.outputs / "matched" / "drive" / DIR / "ceremony" / "photo1.jpg").is_file()
    conn = sqlite3.connect(env.project.cache_db)
    try:
        n = conn.execute(
            "SELECT count(*) FROM images WHERE abs_path = ?", (f"drive:{F_OWNER}",)
        ).fetchone()[0]
    finally:
        conn.close()
    assert n == 0  # the cache row is pruned after the complete listing


def test_mass_removal_guard_applies_per_root(env: Env) -> None:
    for i in range(22):
        env.fake.file(fid(f"1Bulk{i:02d}"), f"bulk_{i:02d}.jpg", ROOT, content=env.images["owner"])
    assert invoke(env, "run", "--drive", URL).exit_code == 0
    bulk = env.outputs / "matched" / "drive" / DIR
    assert len(list(bulk.glob("bulk_*.jpg"))) == 22
    for i in range(22):
        env.fake.nodes[fid(f"1Bulk{i:02d}")].content = env.images["other"]
    r = invoke(env, "run", "--drive", URL)
    assert r.exit_code == 0, r.output
    assert len(list(bulk.glob("bulk_*.jpg"))) == 22
    assert "--prune-exports" in r.output
    r2 = invoke(env, "run", "--drive", URL, "--prune-exports")
    assert r2.exit_code == 0, r2.output
    assert list(bulk.glob("bulk_*.jpg")) == []


def test_invalid_url_and_missing_key_write_nothing(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = invoke(env, "run", "--drive", "https://example.com/not-drive")
    assert r.exit_code == 1 and "Traceback" not in r.output
    monkeypatch.delenv(API_KEY_ENV)
    r2 = invoke(env, "run", "--drive", URL)
    assert r2.exit_code == 1, r2.output
    assert API_KEY_ENV in r2.output
    assert not env.outputs.exists()
    assert env.fake.requests == []


def test_unresolvable_root_reports_others_and_exits_1(env: Env) -> None:
    missing = fid("1Missing")
    r = invoke(
        env, "run", "--drive", URL, "--drive", f"https://drive.google.com/drive/folders/{missing}"
    )
    assert r.exit_code == 1, r.output
    assert (env.outputs / "report.csv").is_file()
    assert (env.outputs / "matched" / "drive" / DIR / "IMG_top.jpg").is_file()


def test_duplicate_links_are_deduped(env: Env) -> None:
    r = invoke(env, "run", "--drive", URL, "--drive", ROOT)
    assert r.exit_code == 0, r.output
    assert "same folder" in r.output
    assert len(report_json(env.outputs)["sources"]) == 2  # local + one root


def test_breaker_open_writes_reports_and_exits_1(env: Env) -> None:
    body = {
        "error": {
            "code": 403,
            "message": "Daily Limit Exceeded",
            "errors": [{"reason": "dailyLimitExceeded", "domain": "usageLimits"}],
        }
    }
    env.fake.fail("media", F_TOP, httpx.Response(403, json=body))
    r = invoke(env, "run", "--drive", URL, "--workers", "0")
    assert r.exit_code == 1, r.output
    rows = {row["path"]: row for row in csv_rows(env.outputs)}
    reasons = {row["error_reason"] for p, row in rows.items() if p.startswith("drive/")}
    assert "daily_limit" in reasons
    assert "deferred because of it" in " ".join(r.output.split())


def test_scan_drive_then_match_offline(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    r = invoke(env, "scan", "--drive", URL)
    assert r.exit_code == 0, r.output
    assert not env.outputs.exists()
    assert invoke(env, "enroll").exit_code == 0
    with respx.mock(assert_all_called=False) as offline:
        offline.route().mock(side_effect=httpx.ConnectError("offline"))
        r2 = runner.invoke(app, ["match", "--drive", URL])
    assert r2.exit_code == 0, r2.output
    doc = report_json(env.outputs)
    drive_src = doc["sources"][-1]
    assert drive_src["from_cache"] is True and drive_src["n_images"] == 4
    status = {row["path"]: row["status"] for row in csv_rows(env.outputs)}
    assert status[f"drive/{DIR}/IMG_top.jpg"] == "match"
    assert files_under(env.outputs / "matched") == set()  # offline: report-only
    assert "were not exported" in " ".join(r2.output.split())
    # With no key at all: also report-only, still exit 0, no network.
    monkeypatch.delenv(API_KEY_ENV)
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as none:
        r3 = runner.invoke(app, ["match", "--drive", URL])
        assert none.calls.call_count == 0
    assert r3.exit_code == 0, r3.output
    # Online again with the key: match exports without listing.
    monkeypatch.setenv(API_KEY_ENV, KEY)
    env.fake.requests.clear()
    r4 = invoke(env, "match", "--drive", URL)
    assert r4.exit_code == 0, r4.output
    assert all(q.url.params.get("alt") == "media" for q in env.fake.requests)
    assert len(env.fake.requests) == 3
    assert f"drive/{DIR}/IMG_top.jpg" in files_under(env.outputs / "matched")


def test_match_drive_without_cached_listing(env: Env) -> None:
    save_image(draw_faces((320, 240), [(OWNER, FACE)]), env.project.root / "inputs" / "a.jpg")
    assert invoke(env, "run").exit_code == 0  # local-only run creates the cache
    r = invoke(env, "match", "--drive", URL)
    assert r.exit_code == 1
    assert "no cached listing" in r.output


# --------------------------------------------------------------------------------------------
# drive ls
# --------------------------------------------------------------------------------------------


def test_drive_ls_text_and_json(env: Env) -> None:
    r = invoke(env, "drive", "ls", URL)
    assert r.exit_code == 0, r.output
    out = r.output
    assert "Wedding / Day 1" in out and "images:      4" in out and "folders:     2" in out
    assert "google_native 1" in out and "not_image 1" in out
    assert "listing:     complete" in out
    total = sum(len(v) for v in env.images.values())
    assert f"image bytes: {total}" in out
    assert env.media_requests() == []
    assert not env.outputs.exists() and not env.project.cache_db.exists()
    rj = invoke(env, "drive", "ls", URL, "--json", "--verbose")
    assert rj.exit_code == 0, rj.output
    start = rj.stdout.index("{")
    doc = json.loads(rj.stdout[start:])
    assert doc["images"] == 4 and doc["complete"] is True and len(doc["skipped_examples"]) == 2


def test_drive_ls_incomplete_exits_2(env: Env) -> None:
    r = invoke(env, "drive", "ls", URL, "--drive-max-files", "1")
    assert r.exit_code == 2, r.output
    assert "incomplete" in r.output


def test_drive_ls_root_not_found_exits_1(env: Env) -> None:
    r = invoke(env, "drive", "ls", fid("1Nope"))
    assert r.exit_code == 1


# --------------------------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------------------------


@pytest.fixture
def fake_doctor_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from photos_search import engine as eng

    models = tmp_path / "models"
    models.mkdir()
    for name in (eng.DET_MODEL_NAME, eng.REC_MODEL_NAME):
        (models / name).write_bytes(b"x")

    class Stub:
        det_providers = ("CPUExecutionProvider",)
        rec_providers = ("CPUExecutionProvider",)
        provider_tag = "det=cpu;rec=cpu"
        model_fingerprint = "0123456789abcdef"

    monkeypatch.setattr(eng, "DEFAULT_MODEL_DIR", models)
    monkeypatch.setattr(eng.FaceEngine, "from_settings", classmethod(lambda cls, s: Stub()))


def test_doctor_without_key(
    env: Env, monkeypatch: pytest.MonkeyPatch, fake_doctor_engine: None
) -> None:
    monkeypatch.delenv(API_KEY_ENV)
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as router:
        r = runner.invoke(app, ["doctor"])
        assert router.calls.call_count == 0
    assert r.exit_code == 0, r.output
    assert "not configured" in r.output and "httpx" in r.output


def test_doctor_with_fake_key(env: Env, fake_doctor_engine: None) -> None:
    r = invoke(env, "doctor")
    assert r.exit_code == 0, r.output
    flat = " ".join(r.output.split())
    assert "configured (env)" in flat and re.search(r"key check\W+ok", flat)
    assert KEY not in r.output


def test_doctor_offline_and_invalid_key(env: Env, fake_doctor_engine: None) -> None:
    with respx.mock(assert_all_called=False) as offline:
        offline.route().mock(side_effect=httpx.ConnectError("offline"))
        r = runner.invoke(app, ["doctor"])
    assert r.exit_code == 0, r.output
    assert "offline (skipped)" in r.output
    body = {
        "error": {
            "code": 400,
            "message": f"API key not valid. {KEY}",
            "errors": [{"reason": "keyInvalid", "message": KEY}],
            "status": "INVALID_ARGUMENT",
        }
    }
    with respx.mock(assert_all_called=False) as bad:
        bad.route().mock(return_value=httpx.Response(400, json=body))
        r2 = runner.invoke(app, ["doctor"])
    assert r2.exit_code == 0, r2.output
    assert "invalid_key" in r2.output and KEY not in r2.output


def test_doctor_rows_never_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli_mod, "_load_key", lambda: ApiKeyLookup(SecretStr(KEY), "env"))

    def boom(*a: object) -> None:
        raise RuntimeError(f"broken {KEY}")

    monkeypatch.setattr(cli_mod, "_make_drive_client", boom)
    rows = dict(cli_mod._drive_doctor_rows())
    assert rows["key check"].startswith("unknown") and KEY not in rows["key check"]

    def no_httpx() -> ApiKeyLookup:
        raise ImportError("No module named 'httpx'")

    monkeypatch.setattr(cli_mod, "_load_key", no_httpx)
    assert "unavailable" in dict(cli_mod._drive_doctor_rows())["API key"]


# --------------------------------------------------------------------------------------------
# Secrets never leak
# --------------------------------------------------------------------------------------------


SK_KEY = "sk_test_ABCDEFGH12345678"


def _echo(status: int, reason: str, key: str) -> httpx.Response:
    """A Google-shaped error body that echoes the key everywhere it can."""
    body = {
        "error": {
            "code": status,
            "message": f"{reason}: {key}",
            "errors": [{"reason": reason, "message": f"bad {key}", "domain": key}],
            "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": key}],
        }
    }
    return httpx.Response(status, json=body, headers={"X-Echo": key})


@pytest.mark.parametrize("key", [KEY, PLAIN_KEY, SK_KEY], ids=["aiza", "plain", "sk"])
def test_key_never_written_or_printed(
    env: Env,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fake_doctor_engine: None,
    key: str,
) -> None:
    """DRIVE_PROMPT §2 rule 3: run, match, drive ls and doctor, success and error paths, with
    --verbose tracebacks; the key must not appear in any output, log, report, manifest, cache
    byte, or exception text, and never in a URL."""
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv(API_KEY_ENV, key)
    texts: list[str] = []

    def call(*args: str, code: int, fake: bool = True) -> None:
        r = invoke(env, *args) if fake else runner.invoke(app, list(args))
        assert r.exit_code == code, r.output
        texts.extend([r.output, r.stderr, repr(r.exception), str(r.exception)])

    # Success paths, each with an error body echoing the key: a retried 500, an item-scope
    # 403, and a non-Drive exception inside the client (the "unexpected" fetch path).
    env.fake.fail("media", F_OTHER, _echo(500, "backendError", key))
    env.fake.fail("media", F_OWNER, _echo(403, "insufficientFilePermissions", key))
    env.fake.fail("media", F_REVIEW, RuntimeError(f"boom {key}"))
    call("run", "--drive", URL, "--verbose", code=0)
    rows = {row["path"]: row for row in csv_rows(env.outputs)}
    assert rows[f"drive/{DIR}/ceremony/maybe.png"]["error_reason"] == "unexpected"
    assert rows[f"drive/{DIR}/ceremony/photo1.jpg"]["error_reason"] == "forbidden"
    call("run", "--drive", URL, "--verbose", code=0)  # completes the failed ones
    call("match", "--drive", URL, "--verbose", code=0)
    call("drive", "ls", URL, "--verbose", code=0)
    call("drive", "ls", URL, "--json", "--verbose", code=0)
    call("doctor", "--verbose", code=0)
    # Doctor error paths: invalid key (echoed) and offline (exception text echoes the key).
    with respx.mock(assert_all_called=False) as bad:
        bad.route().mock(return_value=_echo(400, "keyInvalid", key))
        call("doctor", "--verbose", code=0, fake=False)
    with respx.mock(assert_all_called=False) as offline:
        offline.route().mock(side_effect=httpx.ConnectError(f"no route {key}"))
        call("doctor", "--verbose", code=0, fake=False)
    # Fatal paths with --verbose tracebacks: invalid key (400), a forbidden root (403), fully
    # offline, and drive ls with an invalid key.
    env.fake.fail("get", ROOT, _echo(400, "keyInvalid", key))
    call("run", "--drive", URL, "--verbose", code=1)
    env.fake.fail("get", ROOT, _echo(403, "insufficientFilePermissions", key))
    call("run", "--drive", URL, "--verbose", code=1)
    env.fake.fail("get", ROOT, *[httpx.ConnectError(f"offline {key}")] * 2)
    call("run", "--drive", URL, "--verbose", code=1)
    env.fake.fail("get", ROOT, _echo(400, "keyInvalid", key))
    call("drive", "ls", URL, "--verbose", code=1)
    # The key goes bad mid-index: breaker, reports written with error rows, exit 1.
    env.fake.nodes[F_TOP].content = env.images["owner2"] + b"x"  # new version: re-download
    env.fake.fail("media", F_TOP, _echo(400, "keyInvalid", key))
    call("run", "--drive", URL, "--verbose", "--workers", "0", code=1)
    # Offline match that needs a download (report-only).
    (env.outputs / "matched" / "drive" / DIR / "ceremony" / "photo1.jpg").unlink()
    with respx.mock(assert_all_called=False) as offline:
        offline.route().mock(side_effect=httpx.ConnectError(f"offline {key}"))
        call("match", "--drive", URL, "--verbose", code=0, fake=False)

    # The key was really used (the test is not vacuous), and only in the header.
    assert env.fake.requests
    for req in env.fake.requests:
        assert req.headers.get("x-goog-api-key") == key
        assert key not in str(req.url) and "key=" not in str(req.url)
    for text in texts:
        assert key not in text
    for rec in caplog.records:
        assert key not in rec.getMessage()
        assert key not in (rec.exc_text or "")
        assert key not in (rec.stack_info or "")
    assert key not in caplog.text
    written = [p for p in env.project.root.rglob("*") if p.is_file()]
    names = {p.name for p in written}
    assert any(p.suffix == ".log" for p in written)
    assert {"report.csv", "report.json", f"{ROOT}.json", "index.sqlite3"} <= names
    needle = key.encode()
    for p in written:
        data = p.read_bytes()
        assert needle not in data, p
        assert key.encode("utf-16-le") not in data, p


def test_secret_scan_would_catch_a_leak(env: Env) -> None:
    """The byte scan above is not blind: a key written to the cache is found in its files."""
    import sqlite3

    assert invoke(env, "run", "--drive", URL).exit_code == 0
    conn = sqlite3.connect(env.project.cache_db)
    try:
        conn.execute("CREATE TABLE leak (v TEXT)")
        conn.execute("INSERT INTO leak VALUES (?)", (KEY,))
        conn.commit()
        on_disk = b"".join(
            p.read_bytes() for p in env.project.cache_db.parent.iterdir() if p.is_file()
        )
    finally:
        conn.close()
    assert KEY.encode() in on_disk


# --------------------------------------------------------------------------------------------
# Local folder named drive/, local-only identity, lazy imports
# --------------------------------------------------------------------------------------------


def test_local_drive_folder_coexists(env: Env) -> None:
    inputs = env.project.root / "inputs"
    save_image(draw_faces((320, 240), [(OWNER, FACE)]), inputs / "drive" / "X" / "y.jpg")
    # A local folder named exactly like the root dir: the first writer (local) keeps the file.
    clash = save_image(
        draw_faces((320, 240), [(OWNER, FACE)]), inputs / "drive" / DIR / "IMG_top.jpg"
    )
    r = invoke(env, "run", "--drive", URL)
    assert r.exit_code == 0, r.output
    assert "top-level 'drive' folder" in r.output
    matched = env.outputs / "matched"
    assert (matched / "drive" / "X" / "y.jpg").is_file()
    assert (matched / "drive" / DIR / "IMG_top.jpg").read_bytes() == clash.read_bytes()
    assert (matched / "drive" / DIR / "ceremony" / "photo1.jpg").is_file()
    rows = [row for row in csv_rows(env.outputs) if row["path"] == f"drive/{DIR}/IMG_top.jpg"]
    assert sorted(row["source_kind"] for row in rows) == ["drive", "local"]
    r2 = invoke(env, "run", "--drive", URL)
    assert r2.exit_code == 0, r2.output
    assert (matched / "drive" / DIR / "IMG_top.jpg").read_bytes() == clash.read_bytes()


def test_local_only_run_unchanged(env: Env) -> None:
    save_image(draw_faces((320, 240), [(OWNER, FACE)]), env.project.root / "inputs" / "a.jpg")
    r = invoke(env, "run")
    assert r.exit_code == 0, r.output
    header = (env.outputs / "report.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == ",".join(REPORT_COLUMNS)
    assert "sources" not in report_json(env.outputs)
    assert not (env.outputs / ".drive").exists()
    assert env.fake.requests == []
    import logging

    from photos_search.sources.base import RedactingFilter

    for h in logging.getLogger().handlers:
        if not getattr(h, "_photos_search_handler", False):
            continue
        assert not any(isinstance(f, RedactingFilter) for f in h.filters)


_SUBPROCESS = r"""
import sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from conftest import FAKE_FINGERPRINT, OWNER, FakeEngine, draw_faces, save_image
import photos_search.cli as cli
from typer.testing import CliRunner
root = Path(sys.argv[2])
save_image(draw_faces((320, 240), [(OWNER, (40, 40, 200, 200))]), root / "refs" / "me.png")
save_image(draw_faces((320, 240), [(OWNER, (40, 40, 200, 200))]), root / "inputs" / "a.png")
engine = FakeEngine.with_colors()
cli._make_engine = lambda settings: engine
cli.resolve_fingerprint = lambda settings: FAKE_FINGERPRINT
r = CliRunner().invoke(cli.app, ["run"])
assert r.exit_code == 0, r.output
bad = sorted(m for m in ("httpx", "httpcore", "dotenv", "respx") if m in sys.modules)
print("LOADED:" + ",".join(bad))
"""


def test_local_run_never_imports_httpx(tmp_path: Path) -> None:
    tests_dir = Path(__file__).parent
    proc = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS, str(tests_dir), str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        env={k: v for k, v in os.environ.items() if k != API_KEY_ENV},
    )
    assert proc.returncode == 0, proc.stderr
    assert "LOADED:\n" in proc.stdout or proc.stdout.strip().endswith("LOADED:"), proc.stdout


# --------------------------------------------------------------------------------------------
# Cancellation: one Event for the pipeline and the client
# --------------------------------------------------------------------------------------------


def test_stop_mid_download_aborts_promptly(env: Env) -> None:
    # The client reads CHUNK_BYTES (1 MiB) at a time and checks cancel between chunks, so the
    # slow body is 40 MiB served in 1 MiB pieces, 0.25 s apart (10 s if never cancelled).
    from photos_search.sources.drive_client import CHUNK_BYTES

    chunk = CHUNK_BYTES
    data = env.images["owner2"] + b"\0" * (40 * chunk - len(env.images["owner2"]))
    env.fake.nodes[F_OWNER].content = data
    n_chunks = 40
    started = threading.Event()
    served = {"chunks": 0}

    def slow() -> Iterator[bytes]:
        for i in range(0, len(data), chunk):
            started.set()
            served["chunks"] += 1
            time.sleep(0.25)
            yield data[i : i + chunk]

    env.fake.media_override[F_OWNER] = lambda req: httpx.Response(200, content=slow())
    # The first Drive detect waits until the slow download is streaming, then raises
    # KeyboardInterrupt in the inference thread: the pipeline sets its stop event, which must
    # be the client's cancel event too, so the slow stream is abandoned promptly.
    engine = env.project.engines[0]
    # Detect call 1 is the ref enrollment (main thread); call 2 is the first Drive image.
    engine.on_detect = lambda n: n >= 2 and started.wait(10) and None
    engine.raise_on_detect_call = 2
    t0 = time.monotonic()
    r = invoke(env, "run", "--drive", URL, "--workers", "2", "--drive-concurrency", "2")
    elapsed = time.monotonic() - t0
    assert r.exit_code == 130, r.output
    assert started.is_set()
    assert served["chunks"] < n_chunks // 2, (served, n_chunks)
    assert elapsed < 8, elapsed
    assert env.clients and env.clients[0]._cancel.is_set()  # the shared event
    assert temps(env.project.root) == []
    assert not (env.outputs / "report.csv").exists()


def test_ctrl_c_during_export_download_leaves_no_temp(env: Env) -> None:
    calls = {"n": 0}
    data = env.images["owner"]

    def media(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, content=data)

        def interrupted() -> Iterator[bytes]:
            yield data[: len(data) // 2]
            raise KeyboardInterrupt

        return httpx.Response(200, content=interrupted())

    env.fake.media_override[F_TOP] = media
    # Analyse first (``scan``), so the ``run`` export downloads (T4 would copy from the spool).
    scan = invoke(env, "scan", "--drive", URL, "--workers", "0")
    assert scan.exit_code == 0, scan.output
    r = invoke(env, "run", "--drive", URL, "--workers", "0")
    assert r.exit_code == 130, r.output
    assert temps(env.project.root) == []
    assert not (env.outputs / "matched" / "drive" / DIR / "IMG_top.jpg").exists()
    manifest = json.loads((env.outputs / ".drive" / f"{ROOT}.json").read_text(encoding="utf-8"))
    for key in manifest["entries"]:
        assert (env.outputs / key).is_file()
    env.fake.media_override.clear()
    r2 = invoke(env, "run", "--drive", URL)
    assert r2.exit_code == 0, r2.output
    assert (env.outputs / "matched" / "drive" / DIR / "IMG_top.jpg").is_file()
