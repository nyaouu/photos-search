"""The "event folders" workflow, end to end through the CLI with a FakeEngine.

inputs/ holds one folder per event, often with the same file names in each (photo1.jpg) and
nested sub-folders. Exports mirror rel_path under outputs/matched/ and outputs/_review/, so equal
basenames never collide, and a second run is idempotent.
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import pytest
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
from typer.testing import CliRunner

from photos_search.cli import app

runner = CliRunner(env={"COLUMNS": "200", "TERM": "dumb"})
FACE = (40, 40, 200, 200)

MATCHED = ["event1/photo1.jpg", "event2/photo1.jpg", "event2/sub/photo1.heic"]
REVIEW = ["event3/photo1.png"]
NO_MATCH = ["event1/other.jpg"]


def _flat(text: str) -> str:
    return " ".join((text or "").split())


def _export_counts(output: str) -> dict[str, int]:
    out = _flat(output)
    counts: dict[str, int] = {}
    for key in ("new", "replaced", "unchanged", "removed", "failed"):
        m = re.search(rf"(\d+) {key}", out)
        assert m is not None, (key, out)
        counts[key] = int(m.group(1))
    return counts


def _csv_rows(outputs: Path) -> list[dict[str, str]]:
    text = (outputs / "report.csv").read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def _json(outputs: Path) -> dict:
    return json.loads((outputs / "report.json").read_text(encoding="utf-8"))


def _files_under(outputs: Path, sub: str) -> set[str]:
    base = outputs / sub
    if not base.exists():
        return set()
    return {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()}


def _setup_engine(project: CliProject) -> None:
    owner = identity_for_seed(1)
    borderline = FakeIdentity(near(owner.embedding, 0.40, 55), unit_vector(56))  # 0.35 <= s < 0.45
    project.engines = [FakeEngine.with_colors({OWNER: owner, OTHER_B: 3, OTHER_C: borderline})]
    save_image(draw_faces((320, 240), [(OWNER, FACE)]), project.root / "refs" / "me.png")


def _input(project: CliProject, rel: str, rgb: tuple[int, int, int]) -> Path:
    return save_image(draw_faces((320, 240), [(rgb, FACE)]), project.root / "inputs" / rel)


def _build_events(project: CliProject) -> dict[str, Path]:
    _setup_engine(project)
    srcs = {rel: _input(project, rel, OWNER) for rel in MATCHED}
    srcs |= {rel: _input(project, rel, OTHER_C) for rel in REVIEW}
    srcs |= {rel: _input(project, rel, OTHER_B) for rel in NO_MATCH}
    return srcs


@pytest.mark.parametrize("workers", ["0", "2"])
def test_event_folders_mirrored_export(cli_project: CliProject, workers: str) -> None:
    srcs = _build_events(cli_project)
    before = {rel: p.read_bytes() for rel, p in srcs.items()}
    outs = cli_project.outputs

    result = runner.invoke(app, ["run", "--workers", workers, "--batch-size", "2"])
    assert result.exit_code == 0, result.output
    assert _export_counts(result.output)["new"] == len(MATCHED) + len(REVIEW)

    # Mirrored layout, byte-identical copies, nothing for the non-match.
    assert _files_under(outs, "matched") == set(MATCHED)
    assert _files_under(outs, "_review") == set(REVIEW)
    for rel in MATCHED:
        assert (outs / "matched" / rel).read_bytes() == before[rel], rel
    for rel in REVIEW:
        assert (outs / "_review" / rel).read_bytes() == before[rel], rel
    for rel in NO_MATCH:
        assert not (outs / "matched" / rel).exists()
        assert not (outs / "_review" / rel).exists()

    # Reports: one row per input, keyed by rel_path (duplicate basenames told apart by folder).
    expected = {rel: "match" for rel in MATCHED}
    expected |= {rel: "review" for rel in REVIEW} | {rel: "no_match" for rel in NO_MATCH}
    rows = _csv_rows(outs)
    assert [r["path"] for r in rows] == sorted(expected)
    assert {r["path"]: r["status"] for r in rows} == expected
    data = _json(outs)
    assert [r["path"] for r in data["results"]] == sorted(expected)
    assert {r["path"]: r["status"] for r in data["results"]} == expected
    assert data["summary"]["match"] == len(MATCHED)
    assert data["summary"]["review"] == len(REVIEW)
    assert data["summary"]["total"] == len(expected)
    review_score = float(next(r["best_score"] for r in rows if r["path"] in REVIEW))
    assert 0.35 <= review_score < 0.45

    manifest = json.loads((outs / ".manifest.json").read_text(encoding="utf-8"))["entries"]
    assert set(manifest) == {f"matched/{r}" for r in MATCHED} | {f"_review/{r}" for r in REVIEW}

    # Idempotent second run: nothing new, nothing replaced or removed, same reports.
    csv1 = (outs / "report.csv").read_bytes()
    json1 = (outs / "report.json").read_bytes()
    exported = [outs / "matched" / r for r in MATCHED] + [outs / "_review" / r for r in REVIEW]
    mtimes = {p: p.stat().st_mtime_ns for p in exported}
    result = runner.invoke(app, ["run", "--workers", workers, "--batch-size", "2"])
    assert result.exit_code == 0, result.output
    counts = _export_counts(result.output)
    assert counts["new"] == 0
    assert counts["replaced"] == 0
    assert counts["removed"] == 0
    assert counts["failed"] == 0
    assert counts["unchanged"] == len(MATCHED) + len(REVIEW)
    assert (outs / "report.csv").read_bytes() == csv1
    assert (outs / "report.json").read_bytes() == json1
    for p, m in mtimes.items():
        assert p.stat().st_mtime_ns == m, p  # not rewritten
    assert _files_under(outs, "matched") == set(MATCHED)
    assert _files_under(outs, "_review") == set(REVIEW)

    # Inputs were only ever read.
    for rel, p in srcs.items():
        assert p.read_bytes() == before[rel]


def test_event_folder_names_with_spaces_and_unicode(cli_project: CliProject) -> None:
    _setup_engine(cli_project)
    matched = [
        "งานแต่ง 2025/photo1.jpg",
        "งานแต่ง 2025/เช้า ๆ/photo1.jpg",
        "Birthday Party (Mom)/photo1.jpg",
        "café & friends/photo1.heic",
    ]
    review = ["งานแต่ง 2025/photo2.png"]
    srcs = {rel: _input(cli_project, rel, OWNER) for rel in matched}
    srcs |= {rel: _input(cli_project, rel, OTHER_C) for rel in review}
    srcs["งานแต่ง 2025/other.jpg"] = _input(cli_project, "งานแต่ง 2025/other.jpg", OTHER_B)
    outs = cli_project.outputs

    result = runner.invoke(app, ["run", "--workers", "0", "--batch-size", "2"])
    assert result.exit_code == 0, result.output
    assert _files_under(outs, "matched") == set(matched)
    assert _files_under(outs, "_review") == set(review)
    for rel in matched:
        assert (outs / "matched" / rel).read_bytes() == srcs[rel].read_bytes(), rel
    for rel in review:
        assert (outs / "_review" / rel).read_bytes() == srcs[rel].read_bytes(), rel

    rows = {r["path"]: r["status"] for r in _csv_rows(outs)}
    assert rows == {
        **dict.fromkeys(matched, "match"),
        **dict.fromkeys(review, "review"),
        "งานแต่ง 2025/other.jpg": "no_match",
    }
    raw = (outs / "report.json").read_text(encoding="utf-8")
    assert "งานแต่ง 2025/photo1.jpg" in raw  # not \\u-escaped

    result = runner.invoke(app, ["run", "--workers", "0", "--batch-size", "2"])
    assert result.exit_code == 0, result.output
    assert _export_counts(result.output)["new"] == 0


def test_event_folder_renamed_keeps_old_export(cli_project: CliProject) -> None:
    # Renaming an event folder mirrors the new name; the old copy's source no longer exists, so
    # the old export may be the only copy left and is kept (and still tracked in the manifest).
    _setup_engine(cli_project)
    src = _input(cli_project, "event1/photo1.jpg", OWNER)
    outs = cli_project.outputs
    assert runner.invoke(app, ["run", "--workers", "0"]).exit_code == 0
    assert (outs / "matched" / "event1" / "photo1.jpg").exists()

    new_dir = cli_project.root / "inputs" / "event1 renamed"
    src.parent.rename(new_dir)
    result = runner.invoke(app, ["run", "--workers", "0"])
    assert result.exit_code == 0, result.output
    counts = _export_counts(result.output)
    assert counts["new"] == 1 and counts["removed"] == 0
    assert re.search(r"kept \(source missing\)\W+1\b", _flat(result.output))
    assert _files_under(outs, "matched") == {"event1 renamed/photo1.jpg", "event1/photo1.jpg"}
    entries = json.loads((outs / ".manifest.json").read_text(encoding="utf-8"))["entries"]
    assert set(entries) == {"matched/event1/photo1.jpg", "matched/event1 renamed/photo1.jpg"}
    assert entries["matched/event1/photo1.jpg"]["src"] == str(src)
