"""export.py: mirrored exports, modes, idempotency, manifest cleanup, atomic reports (§6)."""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path

import pytest

from photos_search import export
from photos_search.export import (
    MANIFEST_NAME,
    ExportStats,
    atomic_write_text,
    dest_for,
    export_results,
    write_reports,
)
from photos_search.types import REPORT_COLUMNS, ImageResult, MatchStatus

SETTINGS = {"threshold": 0.45, "review_threshold": 0.35, "min_face_px": 40, "flip_augment": False}


@pytest.fixture
def inputs(tmp_path: Path) -> Path:
    root = tmp_path / "inputs"
    for rel in ["2024/a.jpg", "2025/a.jpg", "b.jpg", "deep/x/y/c.png", "d.jpg", "ภาพ/e f.jpg"]:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"content of {rel}".encode())
    return root


@pytest.fixture
def outputs(tmp_path: Path) -> Path:
    return tmp_path / "outputs"


def res(
    inputs: Path,
    rel: str,
    status: MatchStatus,
    score: float | None = 0.5,
    n: int = 1,
    bbox=(1.0, 2.0, 3.0, 4.0),
    error: str | None = None,
) -> ImageResult:
    if status in (MatchStatus.NO_FACE, MatchStatus.ERROR):
        score, bbox = None, None
    return ImageResult(
        rel_path=rel,
        abs_path=(inputs / rel).absolute(),
        status=status,
        best_score=score,
        n_faces=n,
        best_bbox=bbox,
        error=error,
    )


def snapshot(root: Path, exclude: Path | None = None) -> dict[str, tuple[int, int, bool]]:
    out = {}
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            p = Path(dirpath) / name
            if exclude is not None and (p == exclude or exclude in p.parents):
                continue
            st = p.lstat()
            out[str(p)] = (st.st_size, st.st_mtime_ns, p.is_symlink())
    return out


def manifest(outputs: Path) -> dict:
    return json.loads((outputs / MANIFEST_NAME).read_text(encoding="utf-8"))


# --- dest_for ---------------------------------------------------------------------------------


def test_dest_for(inputs: Path, outputs: Path) -> None:
    assert dest_for(res(inputs, "2024/a.jpg", MatchStatus.MATCH), outputs) == (
        outputs / "matched" / "2024" / "a.jpg"
    )
    assert dest_for(res(inputs, "b.jpg", MatchStatus.REVIEW), outputs) == (
        outputs / "_review" / "b.jpg"
    )
    for st in (MatchStatus.NO_MATCH, MatchStatus.NO_FACE, MatchStatus.ERROR):
        assert dest_for(res(inputs, "b.jpg", st), outputs) is None


# --- export modes -----------------------------------------------------------------------------


def test_copy_mirrors_paths_and_duplicate_names(inputs: Path, outputs: Path) -> None:
    results = [
        res(inputs, "2024/a.jpg", MatchStatus.MATCH),
        res(inputs, "2025/a.jpg", MatchStatus.MATCH),
        res(inputs, "deep/x/y/c.png", MatchStatus.REVIEW, 0.4),
        res(inputs, "b.jpg", MatchStatus.NO_MATCH, 0.1),
        res(inputs, "d.jpg", MatchStatus.NO_FACE, n=0),
        res(inputs, "ภาพ/e f.jpg", MatchStatus.MATCH),
    ]
    stats = export_results(results, outputs, mode="copy")
    assert isinstance(stats, ExportStats)
    assert (stats.created, stats.failed, stats.removed) == (4, 0, 0)
    for rel, sub in [
        ("2024/a.jpg", "matched"),
        ("2025/a.jpg", "matched"),
        ("deep/x/y/c.png", "_review"),
        ("ภาพ/e f.jpg", "matched"),
    ]:
        dest = outputs / sub / rel
        assert dest.is_file() and not dest.is_symlink()
        assert dest.read_bytes() == (inputs / rel).read_bytes()
        assert not os.path.samefile(dest, inputs / rel)
    assert not (outputs / "matched" / "b.jpg").exists()
    assert not (outputs / "_review" / "b.jpg").exists()
    assert not (outputs / "matched" / "d.jpg").exists()


def test_hardlink_mode(inputs: Path, outputs: Path) -> None:
    export_results([res(inputs, "b.jpg", MatchStatus.MATCH)], outputs, mode="hardlink")
    dest = outputs / "matched" / "b.jpg"
    assert not dest.is_symlink()
    assert os.path.samefile(dest, inputs / "b.jpg")


def test_symlink_mode(inputs: Path, outputs: Path) -> None:
    export_results([res(inputs, "2024/a.jpg", MatchStatus.REVIEW)], outputs, mode="symlink")
    dest = outputs / "_review" / "2024" / "a.jpg"
    assert dest.is_symlink()
    assert os.readlink(dest) == str((inputs / "2024/a.jpg").absolute())
    assert dest.read_bytes() == (inputs / "2024/a.jpg").read_bytes()


@pytest.mark.parametrize("mode", ["copy", "hardlink", "symlink"])
def test_idempotent(inputs: Path, outputs: Path, mode: str) -> None:
    results = [
        res(inputs, "2024/a.jpg", MatchStatus.MATCH),
        res(inputs, "b.jpg", MatchStatus.REVIEW, 0.4),
    ]
    first = export_results(results, outputs, mode=mode)
    assert first.created == 2
    before = snapshot(outputs)
    inodes = {p: os.lstat(p).st_ino for p in before}
    second = export_results(results, outputs, mode=mode)
    assert (second.created, second.replaced, second.removed, second.failed) == (0, 0, 0, 0)
    assert second.skipped == 2
    after = snapshot(outputs)
    assert {k: v for k, v in after.items() if not k.endswith(MANIFEST_NAME)} == {
        k: v for k, v in before.items() if not k.endswith(MANIFEST_NAME)
    }
    for p, ino in inodes.items():
        if not p.endswith(MANIFEST_NAME):
            assert os.lstat(p).st_ino == ino


def test_mode_change_replaces(inputs: Path, outputs: Path) -> None:
    results = [res(inputs, "b.jpg", MatchStatus.MATCH)]
    export_results(results, outputs, mode="copy")
    stats = export_results(results, outputs, mode="symlink")
    assert stats.replaced == 1
    assert (outputs / "matched" / "b.jpg").is_symlink()
    assert manifest(outputs)["entries"]["matched/b.jpg"]["mode"] == "symlink"


def test_changed_source_is_recopied(inputs: Path, outputs: Path) -> None:
    results = [res(inputs, "b.jpg", MatchStatus.MATCH)]
    export_results(results, outputs, mode="copy")
    (inputs / "b.jpg").write_bytes(b"new and longer content")
    stats = export_results(results, outputs, mode="copy")
    assert stats.replaced == 1
    assert (outputs / "matched" / "b.jpg").read_bytes() == b"new and longer content"


def test_sources_untouched_and_nothing_written_outside(
    tmp_path: Path, inputs: Path, outputs: Path
) -> None:
    before = snapshot(tmp_path, exclude=outputs)
    for mode in ("copy", "hardlink", "symlink"):
        results = [
            res(inputs, "2024/a.jpg", MatchStatus.MATCH),
            res(inputs, "deep/x/y/c.png", MatchStatus.REVIEW, 0.4),
        ]
        export_results(results, outputs, mode=mode)
        write_reports(results, outputs, model_fingerprint="f" * 16, settings_summary=SETTINGS)
        export_results([], outputs, mode=mode)
    after = snapshot(tmp_path, exclude=outputs)
    assert after == before


def test_missing_source_counts_failed(inputs: Path, outputs: Path) -> None:
    ghost = ImageResult("ghost.jpg", inputs / "ghost.jpg", MatchStatus.MATCH, 0.9, 1, None)
    stats = export_results([ghost, res(inputs, "b.jpg", MatchStatus.MATCH)], outputs, mode="copy")
    assert stats.failed == 1
    assert stats.created == 1
    assert (outputs / "matched" / "b.jpg").exists()


# --- manifest and stale cleanup ---------------------------------------------------------------


def test_manifest_content(inputs: Path, outputs: Path) -> None:
    export_results(
        [
            res(inputs, "b.jpg", MatchStatus.MATCH),
            res(inputs, "2024/a.jpg", MatchStatus.REVIEW, 0.4),
        ],
        outputs,
        mode="copy",
    )
    m = manifest(outputs)
    assert m["version"] == 1
    assert list(m["entries"]) == ["_review/2024/a.jpg", "matched/b.jpg"]
    assert m["entries"]["matched/b.jpg"] == {
        "src": str((inputs / "b.jpg").absolute()),
        "mode": "copy",
    }


def test_stale_cleanup_only_removes_tool_files(inputs: Path, outputs: Path) -> None:
    export_results(
        [
            res(inputs, "2024/a.jpg", MatchStatus.MATCH),
            res(inputs, "deep/x/y/c.png", MatchStatus.MATCH),
            res(inputs, "b.jpg", MatchStatus.MATCH),
        ],
        outputs,
        mode="copy",
    )
    user_top = outputs / "matched" / "mine.jpg"
    user_top.write_bytes(b"user file")
    user_sibling = outputs / "matched" / "2024" / "keep.jpg"
    user_sibling.write_bytes(b"user file 2")
    stats = export_results([res(inputs, "b.jpg", MatchStatus.MATCH)], outputs, mode="copy")
    assert stats.removed == 2
    assert not (outputs / "matched" / "2024" / "a.jpg").exists()
    assert not (outputs / "matched" / "deep").exists()  # empty parents pruned
    assert (outputs / "matched").is_dir()  # stops at matched/
    assert user_top.read_bytes() == b"user file"
    assert user_sibling.read_bytes() == b"user file 2"  # dir with a user file is kept
    assert (outputs / "matched" / "b.jpg").exists()
    assert list(manifest(outputs)["entries"]) == ["matched/b.jpg"]
    # Sources are never removed.
    assert (inputs / "2024" / "a.jpg").exists()
    assert (inputs / "deep" / "x" / "y" / "c.png").exists()


def test_status_change_moves_between_dirs(inputs: Path, outputs: Path) -> None:
    export_results([res(inputs, "b.jpg", MatchStatus.MATCH)], outputs, mode="copy")
    export_results([res(inputs, "b.jpg", MatchStatus.REVIEW, 0.4)], outputs, mode="copy")
    assert not (outputs / "matched" / "b.jpg").exists()
    assert (outputs / "_review" / "b.jpg").exists()
    assert (outputs / "matched").is_dir()


def test_stale_symlink_removed_not_source(inputs: Path, outputs: Path) -> None:
    export_results([res(inputs, "b.jpg", MatchStatus.MATCH)], outputs, mode="symlink")
    export_results([], outputs, mode="symlink")
    assert not os.path.lexists(outputs / "matched" / "b.jpg")
    assert (inputs / "b.jpg").read_bytes() == b"content of b.jpg"


def test_missing_manifest_skips_cleanup(inputs: Path, outputs: Path) -> None:
    export_results([res(inputs, "b.jpg", MatchStatus.MATCH)], outputs, mode="copy")
    (outputs / MANIFEST_NAME).unlink()
    stats = export_results([], outputs, mode="copy")
    assert stats.removed == 0
    assert (outputs / "matched" / "b.jpg").exists()
    assert manifest(outputs)["entries"] == {}


def test_corrupt_manifest_skips_cleanup(inputs: Path, outputs: Path) -> None:
    export_results([res(inputs, "b.jpg", MatchStatus.MATCH)], outputs, mode="copy")
    (outputs / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    export_results([], outputs, mode="copy")
    assert (outputs / "matched" / "b.jpg").exists()
    assert manifest(outputs)["version"] == 1


def test_no_temp_files_left(inputs: Path, outputs: Path) -> None:
    export_results(
        [res(inputs, "b.jpg", MatchStatus.MATCH), res(inputs, "d.jpg", MatchStatus.REVIEW, 0.4)],
        outputs,
        mode="copy",
    )
    write_reports([], outputs, model_fingerprint="0" * 16, settings_summary=SETTINGS)
    leftovers = [p for p in snapshot(outputs) if ".tmp-" in Path(p).name]
    assert leftovers == []


# --- reports ----------------------------------------------------------------------------------


def _report_results(inputs: Path) -> list[ImageResult]:
    return [
        res(inputs, "d.jpg", MatchStatus.NO_FACE, n=0),
        res(inputs, "b.jpg", MatchStatus.MATCH, 0.51234567, 2, (10.4, 20.6, 110.2, 140.9)),
        res(inputs, "ภาพ/e f.jpg", MatchStatus.REVIEW, 0.4, 1, (0, 0, 50, 50)),
        res(inputs, "2024/a.jpg", MatchStatus.ERROR, n=0, error="OSError: bad, file"),
        res(inputs, "2025/a.jpg", MatchStatus.NO_MATCH, None, 3, None),
    ]


def test_write_reports_csv(inputs: Path, outputs: Path) -> None:
    csv_path, json_path = write_reports(
        _report_results(inputs), outputs, model_fingerprint="ab" * 8, settings_summary=SETTINGS
    )
    assert csv_path == outputs / "report.csv"
    assert json_path == outputs / "report.json"
    raw = csv_path.read_bytes()
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")
    assert text.endswith("\n")
    rows = list(csv.reader(io.StringIO(text)))
    assert tuple(rows[0]) == REPORT_COLUMNS
    assert rows[1:] == [
        ["2024/a.jpg", "error", "", "0", "", "OSError: bad, file"],
        ["2025/a.jpg", "no_match", "", "3", "", ""],
        ["b.jpg", "match", "0.5123", "2", "10,21,110,141", ""],
        ["d.jpg", "no_face", "", "0", "", ""],
        ["ภาพ/e f.jpg", "review", "0.4", "1", "0,0,50,50", ""],
    ]


def test_write_reports_json(inputs: Path, outputs: Path) -> None:
    _, json_path = write_reports(
        _report_results(inputs), outputs, model_fingerprint="ab" * 8, settings_summary=SETTINGS
    )
    text = json_path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert "ภาพ/e f.jpg" in text  # ensure_ascii=False
    assert '\n  "version": 1' in text  # indent=2
    data = json.loads(text)
    assert list(data) == ["version", "model_fingerprint", "settings", "summary", "results"]
    assert data["version"] == 1
    assert data["model_fingerprint"] == "ab" * 8
    assert data["settings"] == SETTINGS
    assert data["summary"] == {
        "match": 1,
        "review": 1,
        "no_match": 1,
        "no_face": 1,
        "error": 1,
        "total": 5,
    }
    assert [r["path"] for r in data["results"]] == sorted(r["path"] for r in data["results"])
    first = data["results"][0]
    assert list(first) == list(REPORT_COLUMNS)
    assert first["best_score"] is None
    b = next(r for r in data["results"] if r["path"] == "b.jpg")
    assert b == {
        "path": "b.jpg",
        "status": "match",
        "best_score": 0.5123,
        "n_faces": 2,
        "best_bbox": "10,21,110,141",
        "error": "",
    }


def test_reports_deterministic_and_order_independent(inputs: Path, tmp_path: Path) -> None:
    results = _report_results(inputs)
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    write_reports(results, out1, model_fingerprint="c" * 16, settings_summary=SETTINGS)
    write_reports(results[::-1], out2, model_fingerprint="c" * 16, settings_summary=SETTINGS)
    for name in ("report.csv", "report.json"):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()
    before = (out1 / "report.json").read_bytes()
    write_reports(results, out1, model_fingerprint="c" * 16, settings_summary=SETTINGS)
    assert (out1 / "report.json").read_bytes() == before


def test_atomic_write_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "r.txt"
    atomic_write_text(p, "first ✓\n")
    assert p.read_text(encoding="utf-8") == "first ✓\n"
    atomic_write_text(p, "second\n")
    assert p.read_text(encoding="utf-8") == "second\n"

    def boom(*a: object, **k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    monkeypatch.setattr(export.os, "replace", boom)
    with pytest.raises(OSError):
        atomic_write_text(p, "third\n")
    assert p.read_text(encoding="utf-8") == "second\n"


# --- fixed behaviours (review iteration 1) ----------------------------------------------------


def test_hardlink_then_copy_becomes_real_copy(inputs: Path, outputs: Path) -> None:
    results = [res(inputs, "b.jpg", MatchStatus.MATCH)]
    export_results(results, outputs, mode="hardlink")
    dest = outputs / "matched" / "b.jpg"
    assert os.path.samefile(dest, inputs / "b.jpg")
    stats = export_results(results, outputs, mode="copy")
    assert stats.replaced == 1
    assert dest.is_file() and not dest.is_symlink()
    assert not os.path.samefile(dest, inputs / "b.jpg")
    assert dest.read_bytes() == (inputs / "b.jpg").read_bytes()
    assert manifest(outputs)["entries"]["matched/b.jpg"]["mode"] == "copy"
    again = export_results(results, outputs, mode="copy")
    assert (again.skipped, again.replaced) == (1, 0)


def test_copy_then_hardlink_becomes_hardlink(inputs: Path, outputs: Path) -> None:
    results = [res(inputs, "b.jpg", MatchStatus.MATCH)]
    export_results(results, outputs, mode="copy")
    dest = outputs / "matched" / "b.jpg"
    assert not os.path.samefile(dest, inputs / "b.jpg")
    stats = export_results(results, outputs, mode="hardlink")
    assert stats.replaced == 1
    assert os.path.samefile(dest, inputs / "b.jpg")
    assert manifest(outputs)["entries"]["matched/b.jpg"]["mode"] == "hardlink"


def test_symlink_pointing_elsewhere_is_replaced(inputs: Path, outputs: Path) -> None:
    results = [res(inputs, "b.jpg", MatchStatus.MATCH)]
    export_results(results, outputs, mode="symlink")
    dest = outputs / "matched" / "b.jpg"
    dest.unlink()
    os.symlink((inputs / "d.jpg").absolute(), dest)  # our manifest entry, wrong target
    stats = export_results(results, outputs, mode="symlink")
    assert stats.replaced == 1
    assert os.readlink(dest) == str((inputs / "b.jpg").absolute())
    assert (inputs / "d.jpg").read_bytes() == b"content of d.jpg"
    again = export_results(results, outputs, mode="symlink")
    assert (again.skipped, again.replaced) == (1, 0)


def test_relative_symlink_to_src_is_not_done(inputs: Path, outputs: Path) -> None:
    # "done" requires readlink(dest) == str(abs_src) exactly.
    results = [res(inputs, "b.jpg", MatchStatus.MATCH)]
    export_results(results, outputs, mode="symlink")
    dest = outputs / "matched" / "b.jpg"
    dest.unlink()
    os.symlink(os.path.relpath(inputs / "b.jpg", dest.parent), dest)
    stats = export_results(results, outputs, mode="symlink")
    assert stats.replaced == 1
    assert os.readlink(dest) == str((inputs / "b.jpg").absolute())


@pytest.mark.parametrize("mode", ["copy", "hardlink", "symlink"])
def test_user_file_in_the_way_is_untouched(inputs: Path, outputs: Path, mode: str) -> None:
    dest = outputs / "matched" / "b.jpg"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"the user's own different file")
    stats = export_results([res(inputs, "b.jpg", MatchStatus.MATCH)], outputs, mode=mode)
    assert stats.failed == 1
    assert stats.created == 0
    assert not dest.is_symlink()
    assert dest.read_bytes() == b"the user's own different file"
    assert "matched/b.jpg" not in manifest(outputs)["entries"]
    # And a later run with no results never deletes it.
    export_results([], outputs, mode=mode)
    assert dest.read_bytes() == b"the user's own different file"


def test_not_indexed_keeps_previous_export(inputs: Path, outputs: Path) -> None:
    export_results(
        [res(inputs, "b.jpg", MatchStatus.MATCH), res(inputs, "d.jpg", MatchStatus.MATCH)],
        outputs,
        mode="copy",
    )
    not_indexed = "not indexed; run 'photos-search scan'"
    stats = export_results(
        [
            res(inputs, "b.jpg", MatchStatus.ERROR, n=0, error=not_indexed),
            res(inputs, "d.jpg", MatchStatus.NO_MATCH, 0.1),
        ],
        outputs,
        mode="copy",
    )
    assert stats.removed == 1
    assert (outputs / "matched" / "b.jpg").exists()  # unknown now → kept
    assert not (outputs / "matched" / "d.jpg").exists()  # indexed and no_match → removed
    entries = manifest(outputs)["entries"]
    assert "matched/b.jpg" in entries
    assert "matched/d.jpg" not in entries
    # Once b is indexed and no longer matches, it is cleaned up.
    stats = export_results([res(inputs, "b.jpg", MatchStatus.NO_MATCH, 0.1)], outputs, mode="copy")
    assert stats.removed == 1
    assert not (outputs / "matched" / "b.jpg").exists()


def test_other_error_still_cleans_up(inputs: Path, outputs: Path) -> None:
    export_results([res(inputs, "b.jpg", MatchStatus.MATCH)], outputs, mode="copy")
    export_results(
        [res(inputs, "b.jpg", MatchStatus.ERROR, n=0, error="OSError: truncated")],
        outputs,
        mode="copy",
    )
    assert not (outputs / "matched" / "b.jpg").exists()


def test_symlinked_dir_inside_matched_is_never_written_through(
    tmp_path: Path, inputs: Path, outputs: Path
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (outputs / "matched").mkdir(parents=True)
    os.symlink(elsewhere, outputs / "matched" / "2024", target_is_directory=True)
    stats = export_results([res(inputs, "2024/a.jpg", MatchStatus.MATCH)], outputs, mode="copy")
    assert stats.failed == 1
    assert list(elsewhere.iterdir()) == []
    assert "matched/2024/a.jpg" not in manifest(outputs)["entries"]


def test_symlinked_dir_never_deleted_through(tmp_path: Path, inputs: Path, outputs: Path) -> None:
    export_results([res(inputs, "2024/a.jpg", MatchStatus.MATCH)], outputs, mode="copy")
    # The user swaps the exported folder for a symlink to their own folder with the same name.
    real = outputs / "matched" / "2024"
    (real / "a.jpg").unlink()
    real.rmdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "a.jpg").write_bytes(b"precious")
    os.symlink(elsewhere, real, target_is_directory=True)
    export_results([], outputs, mode="copy")
    assert (elsewhere / "a.jpg").read_bytes() == b"precious"
    assert (outputs / "matched" / "2024").is_symlink()
