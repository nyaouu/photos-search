"""cli.py via Typer's CliRunner: help for every command and clean fatal errors."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import FAKE_FINGERPRINT, OTHER_A, OWNER, FakeEngine
from typer.testing import CliRunner

from photos_search.cli import app

runner = CliRunner(env={"COLUMNS": "200", "TERM": "dumb"})  # no truncated rich help

COMMANDS = [
    ["run"],
    ["enroll"],
    ["scan"],
    ["match"],
    ["evaluate"],
    ["bench"],
    ["doctor"],
    ["cache"],
    ["cache", "clear"],
]


def _all_output(result) -> str:
    out = result.output or ""
    with contextlib.suppress(ValueError):
        out += result.stderr or ""
    return out


def test_root_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, _all_output(result)
    for name in ("run", "enroll", "scan", "match", "evaluate", "bench", "doctor", "cache"):
        assert name in result.output


@pytest.mark.parametrize("args", COMMANDS, ids=lambda a: " ".join(a))
def test_command_help(args: list[str]) -> None:
    result = runner.invoke(app, [*args, "--help"])
    assert result.exit_code == 0, _all_output(result)
    assert "Usage" in result.output


def test_match_help_lists_global_flags() -> None:
    out = runner.invoke(app, ["match", "--help"]).output
    for flag in ("--threshold", "--review-threshold", "--outputs", "--inputs", "--refs"):
        assert flag in out


@pytest.fixture
def project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, image_factory: Callable[..., Path]
) -> Path:
    """A cwd with refs/ and inputs/; the fingerprint never touches (or downloads) models."""
    import photos_search.cli as cli_mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli_mod, "resolve_fingerprint", lambda settings: FAKE_FINGERPRINT)
    image_factory("a.png", [(OWNER, (40, 40, 200, 200))], root=tmp_path / "refs")
    image_factory("x.png", [(OWNER, (40, 40, 200, 200))], root=tmp_path / "inputs")
    image_factory("y.png", [(OTHER_A, (40, 40, 200, 200))], root=tmp_path / "inputs")
    return tmp_path


def _assert_clean_exit_1(result) -> str:
    out = _all_output(result)
    assert result.exit_code == 1, out
    assert "Traceback" not in out
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(
        result.exception
    )
    return out


def test_match_without_cache_file(project: Path) -> None:
    result = runner.invoke(app, ["match"])
    out = _assert_clean_exit_1(result)
    assert "no cache" in out.lower()
    assert not (project / ".cache" / "index.sqlite3").exists()
    assert not (project / "outputs" / "report.csv").exists()


def test_match_with_unenrolled_refs(project: Path) -> None:
    from photos_search.index import FaceIndex

    FaceIndex(project / ".cache" / "index.sqlite3", FAKE_FINGERPRINT).close()
    result = runner.invoke(app, ["match"])
    out = _assert_clean_exit_1(result)
    assert "refs changed; run 'photos-search enroll' or 'photos-search run'" in " ".join(
        out.split()
    )
    assert not (project / "outputs" / "report.csv").exists()


def test_match_from_fake_cache_end_to_end(project: Path) -> None:
    """Populate the cache with FakeEngine, then `match` needs no models at all."""
    from photos_search.enroll import enroll_refs
    from photos_search.imageio import scan_images
    from photos_search.index import FaceIndex
    from photos_search.pipeline import index_records

    engine = FakeEngine.with_colors()
    refs = scan_images(project / "refs")
    inputs = scan_images(project / "inputs")
    with FaceIndex(project / ".cache" / "index.sqlite3", engine.model_fingerprint) as idx:
        idx.put_refs(enroll_refs(engine, refs, max_side=1920))
        index_records(inputs, engine, idx, max_side=1920, workers=0, batch_size=4)
    result = runner.invoke(app, ["match"])
    assert result.exit_code == 0, _all_output(result)
    rows = (project / "outputs" / "report.csv").read_text(encoding="utf-8").splitlines()
    assert rows[1].startswith("x.png,match,1.0,1,")
    assert rows[2].startswith("y.png,no_match,")
    assert (project / "outputs" / "matched" / "x.png").exists()
    first = (project / "outputs" / "report.json").read_bytes()
    assert runner.invoke(app, ["match"]).exit_code == 0
    assert (project / "outputs" / "report.json").read_bytes() == first


@pytest.mark.parametrize("where", ["elsewhere/sweep.json", "inputs/sweep.json", "refs/s.json"])
def test_evaluate_json_outside_outputs_or_cache(
    project: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    import photos_search.cli as cli_mod

    def no_engine(*a: object, **k: object) -> None:
        raise AssertionError("engine must not be created before validating --json")

    monkeypatch.setattr(cli_mod, "_make_engine", no_engine)
    (project / "eval" / "positive").mkdir(parents=True)
    (project / "eval" / "negative").mkdir(parents=True)
    target = project / where
    result = runner.invoke(
        app,
        [
            "evaluate",
            "--positives",
            str(project / "eval" / "positive"),
            "--negatives",
            str(project / "eval" / "negative"),
            "--json",
            str(target),
        ],
    )
    out = _assert_clean_exit_1(result)
    assert "--json" in out
    assert "engine must not be created" not in out
    assert not target.exists()


def test_bad_threshold_is_clean_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "refs").mkdir()
    (tmp_path / "inputs").mkdir()
    result = runner.invoke(app, ["match", "--threshold", "0.3", "--review-threshold", "0.4"])
    out = _all_output(result)
    assert result.exit_code == 1, out
    assert "Traceback" not in out
    assert "review_threshold" in out
