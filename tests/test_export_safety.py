"""Export safety after the "emptied inputs/" incident, end to end through the CLI (§6.3).

- No images found: ``run`` and ``match`` stop after the scan and keep every previous export,
  the manifest and both reports byte-identical.
- Exports whose source file is gone are kept (they may be the only copy left).
- A cleanup that would remove more than half the manifest and more than 20 files is skipped
  unless ``--prune-exports`` (or ``prune_exports = true``) is given.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from conftest import (
    OTHER_A,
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
from typer.testing import CliRunner

from photos_search.cli import app

runner = CliRunner(env={"COLUMNS": "200", "TERM": "dumb"})
FACE = (40, 40, 200, 200)
MATCHES = ["a/m1.jpg", "a/m2.jpg", "b/m3.png"]
REVIEWS = ["a/r1.jpg", "c/r2.png"]


def _flat(text: str | None) -> str:
    return " ".join((text or "").split())


def _setup(project: CliProject) -> None:
    owner = identity_for_seed(1)
    borderline = FakeIdentity(near(owner.embedding, 0.40, 55), unit_vector(56))  # review
    moderate = FakeIdentity(near(owner.embedding, 0.60, 57), unit_vector(58))  # match < 0.99
    project.engines = [
        FakeEngine.with_colors({OWNER: owner, OTHER_C: borderline, OTHER_A: moderate})
    ]
    save_image(draw_faces((320, 240), [(OWNER, FACE)]), project.root / "refs" / "me.png")


def _input(project: CliProject, rel: str, rgb: tuple[int, int, int]) -> Path:
    return save_image(draw_faces((320, 240), [(rgb, FACE)]), project.root / "inputs" / rel)


def _outputs_bytes(outputs: Path) -> dict[str, bytes]:
    return {
        p.relative_to(outputs).as_posix(): p.read_bytes() for p in outputs.rglob("*") if p.is_file()
    }


def _manifest(outputs: Path) -> dict[str, dict[str, str]]:
    return json.loads((outputs / ".manifest.json").read_text(encoding="utf-8"))["entries"]


def _row(output: str, label: str) -> int | None:
    m = re.search(rf"{re.escape(label)}\W+(\d+)\b", _flat(output))
    return None if m is None else int(m.group(1))


def _run(*extra: str):
    return runner.invoke(app, ["run", "--workers", "0", *extra])


def _five_exports(project: CliProject) -> list[Path]:
    _setup(project)
    srcs = [_input(project, rel, OWNER) for rel in MATCHES]
    srcs += [_input(project, rel, OTHER_C) for rel in REVIEWS]
    result = _run()
    assert result.exit_code == 0, result.output
    outs = project.outputs
    assert all((outs / "matched" / rel).is_file() for rel in MATCHES)
    assert all((outs / "_review" / rel).is_file() for rel in REVIEWS)
    assert len(_manifest(outs)) == 5
    return srcs


# --- the incident regression ------------------------------------------------------------------


@pytest.mark.parametrize("command", ["run", "match"])
def test_emptied_inputs_keep_all_exports_and_reports(cli_project: CliProject, command: str) -> None:
    srcs = _five_exports(cli_project)
    outs = cli_project.outputs
    before = _outputs_bytes(outs)
    for src in srcs:
        src.unlink()
    assert not any(p.is_file() for p in (cli_project.root / "inputs").rglob("*"))

    args = ["run", "--workers", "0"] if command == "run" else ["match"]
    result = runner.invoke(app, args)
    out = _flat(result.output)
    assert result.exit_code == 0, out
    assert "keeping 5 previous exports (stale cleanup skipped)" in out
    assert "nothing written: previous reports and exports kept" in out
    assert _outputs_bytes(outs) == before  # all 5 exports, manifest and reports untouched
    assert all((outs / "matched" / rel).is_file() for rel in MATCHES)
    assert all((outs / "_review" / rel).is_file() for rel in REVIEWS)


# --- sources deleted, inputs non-empty ----------------------------------------------------------


def test_deleted_sources_keep_their_exports(cli_project: CliProject) -> None:
    srcs = _five_exports(cli_project)
    outs = cli_project.outputs
    manifest_before = _manifest(outs)
    kept = {"matched/a/m1.jpg": srcs[0], "_review/c/r2.png": srcs[4]}
    kept_bytes = {k: (outs / k).read_bytes() for k in kept}
    for src in kept.values():
        src.unlink()

    result = _run()
    out = result.output
    assert result.exit_code == 0, out
    assert _row(out, "kept (source missing)") == 2
    assert _row(out, "cleanup skipped") is None
    assert {k: (outs / k).read_bytes() for k in kept} == kept_bytes
    assert _manifest(outs) == manifest_before  # the kept exports are still owned
    summary = json.loads((outs / "report.json").read_text(encoding="utf-8"))["summary"]
    assert summary["total"] == 3
    assert re.search(r"\b0 removed\b", _flat(out))


# --- mass-removal guard -----------------------------------------------------------------------


def _thirty_matches(project: CliProject) -> list[str]:
    _setup(project)
    rels = [f"trip/{i:02d}.jpg" for i in range(30)]
    for rel in rels:
        _input(project, rel, OTHER_A)  # score 0.60: match at 0.45, not at 0.99
    result = _run()
    assert result.exit_code == 0, result.output
    assert len(list((project.outputs / "matched" / "trip").glob("*.jpg"))) == 30
    return rels


def test_mass_removal_guard_skips_cleanup(cli_project: CliProject) -> None:
    rels = _thirty_matches(cli_project)
    outs = cli_project.outputs
    result = runner.invoke(app, ["match", "--threshold", "0.99"])
    out = result.output
    assert result.exit_code == 0, out
    assert _row(out, "cleanup skipped (use --prune-exports)") == 30
    assert "--prune-exports" in _flat(out)
    assert all((outs / "matched" / rel).is_file() for rel in rels)  # nothing removed
    assert all((outs / "_review" / rel).is_file() for rel in rels)  # now review: exported there
    entries = _manifest(outs)
    assert all(f"matched/{rel}" in entries for rel in rels)  # still owned, prunable later


def test_prune_exports_flag_forces_cleanup(cli_project: CliProject) -> None:
    rels = _thirty_matches(cli_project)
    outs = cli_project.outputs
    result = runner.invoke(app, ["match", "--threshold", "0.99", "--prune-exports"])
    out = result.output
    assert result.exit_code == 0, out
    assert _row(out, "cleanup skipped") is None
    assert re.search(r"\b30 removed\b", _flat(out))
    assert not (outs / "matched" / "trip").exists()
    assert all((outs / "_review" / rel).is_file() for rel in rels)
    assert set(_manifest(outs)) == {f"_review/{rel}" for rel in rels}
    # Sources are never removed.
    assert all((cli_project.root / "inputs" / rel).is_file() for rel in rels)


def test_prune_exports_flag_on_run(cli_project: CliProject) -> None:
    rels = _thirty_matches(cli_project)
    result = _run("--threshold", "0.99", "--review-threshold", "0.99", "--prune-exports")
    assert result.exit_code == 0, result.output
    assert re.search(r"\b30 removed\b", _flat(result.output))
    assert not (cli_project.outputs / "matched" / "trip").exists()
    assert all((cli_project.root / "inputs" / rel).is_file() for rel in rels)


@pytest.mark.parametrize(
    ("toml_value", "flag", "pruned"),
    [
        ("true", None, True),
        ("false", None, False),
        ("true", "--no-prune-exports", False),  # the CLI overrides the toml
        ("false", "--prune-exports", True),
    ],
)
def test_prune_exports_toml_and_cli_precedence(
    cli_project: CliProject, toml_value: str, flag: str | None, pruned: bool
) -> None:
    rels = _thirty_matches(cli_project)
    outs = cli_project.outputs
    (cli_project.root / "photos-search.toml").write_text(
        f"prune_exports = {toml_value}\n", encoding="utf-8"
    )
    args = ["match", "--threshold", "0.99", *([flag] if flag else [])]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    if pruned:
        assert not (outs / "matched" / "trip").exists()
        assert _row(result.output, "cleanup skipped") is None
    else:
        assert len(list((outs / "matched" / "trip").glob("*.jpg"))) == len(rels)
        assert _row(result.output, "cleanup skipped (use --prune-exports)") == 30


# --- scan on empty inputs never prunes the cache ------------------------------------------------


def test_scan_on_empty_inputs_keeps_cache(
    cli_project: CliProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    import photos_search.cli as cli_mod

    srcs = _five_exports(cli_project)
    db = cli_project.cache_db
    with closing(sqlite3.connect(db)) as conn:
        n_before = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    assert n_before == 5
    for src in srcs:
        src.unlink()

    def no_engine(settings: object) -> None:
        raise AssertionError("scan must not load models when inputs/ is empty")

    monkeypatch.setattr(cli_mod, "_make_engine", no_engine)
    result = runner.invoke(app, ["scan", "--workers", "0"])
    out = _flat(result.output)
    assert result.exit_code == 0, out
    assert "cache prune skipped" in out
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == n_before
