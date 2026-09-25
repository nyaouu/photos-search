"""CLI review iteration 2: malformed keys in doctor, redaction of unexpected errors, terminal
escape injection through Drive names, context-correct hints, and the breaker count.

Reuses the mocked Drive project of ``test_cli_drive`` (no real network, no real key).
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import httpx
import pytest
from conftest import CliProject
from drive import error_response, fid
from test_cli_drive import (
    F_REVIEW,
    F_TOP,
    KEY,
    PLAIN_KEY,
    ROOT,
    URL,
    Env,
    invoke,
    make_env,
    report_json,
    runner,
)

import photos_search.cli as cli_mod
from photos_search.cli import app
from photos_search.sources.base import API_KEY_ENV


@pytest.fixture
def env(cli_project: CliProject, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Env:
    return make_env(cli_project, monkeypatch, tmp_path)


@pytest.fixture
def fake_doctor_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """doctor without model files or sessions."""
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


DAILY = {
    "error": {
        "code": 403,
        "message": "Daily Limit Exceeded",
        "errors": [{"reason": "dailyLimitExceeded", "domain": "usageLimits"}],
    }
}


# --------------------------------------------------------------------------------------------
# MAJOR 2: a malformed key never makes doctor fail
# --------------------------------------------------------------------------------------------


def test_doctor_with_malformed_env_key(
    env: Env, monkeypatch: pytest.MonkeyPatch, fake_doctor_engine: None
) -> None:
    monkeypatch.setenv(API_KEY_ENV, "bad key!")
    r = runner.invoke(app, ["doctor"])
    assert r.exit_code == 0, r.output
    flat = " ".join(r.output.split())
    assert "invalid:" in flat and "bad key!" not in r.output
    assert env.fake.requests == []


def test_doctor_with_malformed_dotenv_key(
    env: Env, monkeypatch: pytest.MonkeyPatch, fake_doctor_engine: None
) -> None:
    monkeypatch.delenv(API_KEY_ENV)
    (env.project.root / ".env").write_text(f"{API_KEY_ENV}=KEY!!\n", encoding="utf-8")
    r = runner.invoke(app, ["doctor"])
    assert r.exit_code == 0, r.output
    assert "invalid:" in r.output and "KEY!!" not in r.output


def test_run_with_malformed_key_is_a_clean_fatal(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(API_KEY_ENV, "bad key!")
    r = invoke(env, "run", "--drive", URL)
    assert r.exit_code == 1, r.output
    assert "bad key!" not in r.output and "Traceback" not in r.output
    assert not env.outputs.exists()


# --------------------------------------------------------------------------------------------
# SECURITY 1: unexpected exceptions are redacted, with and without --verbose
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("verbose", [False, True], ids=["plain", "verbose"])
@pytest.mark.parametrize("key", [KEY, PLAIN_KEY], ids=["aiza", "plain"])
def test_unexpected_exception_is_redacted(
    env: Env, monkeypatch: pytest.MonkeyPatch, key: str, verbose: bool
) -> None:
    monkeypatch.setenv(API_KEY_ENV, key)
    env.fake.fail("get", ROOT, RuntimeError(f"boom {key}"))
    hooks = (sys.excepthook, threading.excepthook)
    args = ["run", "--drive", URL, *(["--verbose"] if verbose else [])]
    r = invoke(env, *args)
    assert r.exit_code == 1, r.output
    assert key not in r.output
    assert "boom" in r.output  # the error is shown, redacted
    assert "unexpected error: RuntimeError" in r.output or "boom [REDACTED]" in r.output
    assert (sys.excepthook, threading.excepthook) == hooks  # restored after the command
    for p in env.project.root.rglob("*.log"):
        assert key.encode() not in p.read_bytes()


def test_redacting_excepthooks(capsys: pytest.CaptureFixture[str]) -> None:
    hooks = (sys.excepthook, threading.excepthook)
    cli_mod._install_redaction()
    try:
        assert sys.excepthook is cli_mod._redacting_excepthook

        def fail() -> None:
            raise RuntimeError(f"thread {KEY}")

        t = threading.Thread(target=fail, name="t1")
        t.start()
        t.join()
        try:
            raise ValueError(f"main {KEY}")
        except ValueError as exc:
            sys.excepthook(type(exc), exc, exc.__traceback__)
    finally:
        cli_mod._restore_excepthooks()
        cli_mod._redaction["active"] = False
    err = capsys.readouterr().err
    assert "thread [REDACTED]" in err and "main [REDACTED]" in err and KEY not in err
    assert (sys.excepthook, threading.excepthook) == hooks


# --------------------------------------------------------------------------------------------
# SECURITY 4: Drive names cannot inject terminal escapes (reports keep the raw data)
# --------------------------------------------------------------------------------------------

EVIL_ROOT = "Wed\x1b]0;pwned\x07ding ‮evil"
EVIL_FILE = "notes\x1b[2J‮txt.doc"


def _evil(env: Env) -> None:
    env.fake.nodes[ROOT].name = EVIL_ROOT
    env.fake.file(fid("1Evil"), EVIL_FILE, ROOT, content=b"text", mime="text/plain")


def _clean(text: str) -> bool:
    return not any(c in text for c in ("\x1b", "\x07", "‮"))


def test_drive_ls_names_are_sanitized(env: Env) -> None:
    _evil(env)
    r = invoke(env, "drive", "ls", URL, "--verbose")
    assert r.exit_code == 0, r.output
    assert _clean(r.output)
    assert "Wed?]0;pwned?ding ?evil" in r.output
    rj = invoke(env, "drive", "ls", URL, "--json", "--verbose")
    assert rj.exit_code == 0, rj.output
    assert _clean(rj.stdout)
    doc = json.loads(rj.stdout[rj.stdout.index("{") :])
    assert doc["name"] == EVIL_ROOT  # the data itself is unchanged
    assert any(EVIL_FILE in e["path"] for e in doc["skipped_examples"])


def test_run_output_and_logs_are_sanitized_reports_raw(env: Env) -> None:
    _evil(env)
    r = invoke(env, "run", "--drive", URL, "--verbose")
    assert r.exit_code == 0, r.output
    assert _clean(r.output)
    logs = list(env.project.root.rglob("*.log"))
    assert logs
    for p in logs:
        assert _clean(p.read_text(encoding="utf-8"))
    src = report_json(env.outputs)["sources"][-1]
    assert src["label"] == EVIL_ROOT


# --------------------------------------------------------------------------------------------
# MINOR 4 and 5: hints and the breaker count
# --------------------------------------------------------------------------------------------


def test_breaker_count_and_run_hint(env: Env) -> None:
    env.fake.fail("media", F_TOP, error_response(404, "error_404_not_found.json"))
    env.fake.fail("media", F_REVIEW, httpx.Response(403, json=DAILY))
    r = invoke(env, "run", "--drive", URL, "--workers", "0")
    assert r.exit_code == 1, r.output
    flat = " ".join(r.output.split())
    # IMG_top failed on its own (not_found); maybe.png opened the breaker; 2 more were skipped.
    assert "3 files were not downloaded because of it" in flat
    assert "offline or no API key" not in flat


def test_run_hint_when_exports_are_report_only(env: Env) -> None:
    assert invoke(env, "run", "--drive", URL).exit_code == 0
    (env.outputs / "matched" / "drive").rename(env.project.root / "moved-away")
    import shutil

    shutil.rmtree(env.outputs / "_review")
    (env.outputs / ".drive" / f"{ROOT}.json").unlink()
    env.fake.nodes[F_TOP].content = env.images["owner2"]  # new version: must be analysed
    env.fake.fail("media", F_TOP, httpx.Response(403, json=DAILY))
    r = invoke(env, "run", "--drive", URL)
    assert r.exit_code == 1, r.output
    flat = " ".join(r.output.split())
    assert "were not exported: Google Drive:" in flat
    assert f"re-run 'photos-search run --drive {URL}' later" in flat


def test_match_hints_no_key_and_not_indexed(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.fake.fail("media", F_TOP, error_response(404, "error_404_not_found.json"))
    assert invoke(env, "scan", "--drive", URL).exit_code == 0
    assert invoke(env, "enroll").exit_code == 0
    monkeypatch.delenv(API_KEY_ENV)
    r = invoke(env, "match", "--drive", URL)
    assert r.exit_code == 0, r.output
    flat = " ".join(r.output.split())
    assert "no Google Drive API key configured" in flat
    assert f"run 'photos-search scan --drive {URL}'" in flat
    assert "inputs are not indexed" not in flat  # no local image is missing


def test_match_hint_offline(env: Env) -> None:
    assert invoke(env, "scan", "--drive", URL).exit_code == 0
    assert invoke(env, "enroll").exit_code == 0
    import respx

    with respx.mock(assert_all_called=False) as offline:
        offline.route().mock(side_effect=httpx.ConnectError("offline"))
        r = runner.invoke(app, ["match", "--drive", URL])
    assert r.exit_code == 0, r.output
    flat = " ".join(r.output.split())
    assert "(offline?)" in flat and f"'photos-search match --drive {URL}' when online" in flat


def test_export_lock_held_is_a_clean_fatal(env: Env) -> None:
    import fcntl
    import os

    lock = env.outputs / ".drive" / ".lock"
    lock.parent.mkdir(parents=True)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = invoke(env, "run", "--drive", URL)
    finally:
        os.close(fd)
    assert r.exit_code == 1, r.output
    assert "another photos-search process" in " ".join(r.output.split())
