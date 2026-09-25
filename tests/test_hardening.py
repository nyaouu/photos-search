"""Phase 4 hardening cases (BUILD_PROMPT Phase 4) not already covered elsewhere.

Covered elsewhere (see the Phase 4 report): EXIF orientations, HEIC, alpha, grayscale, CMYK,
decode failures, unit-level symlink scanning, duplicate names in export, enrollment rules and
pipeline-level Ctrl+C. This file adds the missing end-to-end and CLI-level checks.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import (
    FAKE_FINGERPRINT,
    OTHER_A,
    OTHER_B,
    OTHER_C,
    OWNER,
    CliProject,
    FakeEngine,
    FakeIdentity,
    assert_db_consistent,
    draw_faces,
    identity_for_seed,
    near,
    record_for,
    save_image,
    unit_vector,
)
from PIL import Image
from typer.testing import CliRunner

from photos_search.cli import app
from photos_search.imageio import decode_image, scan_images
from photos_search.types import DecodedImage, DecodeFailure, MatchStatus

runner = CliRunner(env={"COLUMNS": "200", "TERM": "dumb"})
FACE = (40, 40, 200, 200)
VALID_STATUSES = {s.value for s in MatchStatus}


def _out(result) -> str:
    """stdout and stderr, interleaved (CliRunner's ``output`` already mixes both)."""
    return result.output or ""


def _flat(text: str) -> str:
    return " ".join(text.split())


def _invoke(*args: str):
    return runner.invoke(app, list(args))


def _run(*extra: str):
    return _invoke("run", "--workers", "0", "--batch-size", "4", *extra)


def _csv_rows(outputs: Path) -> list[dict[str, str]]:
    text = (outputs / "report.csv").read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def _json(outputs: Path) -> dict:
    return json.loads((outputs / "report.json").read_text(encoding="utf-8"))


def _owner_ref(project: CliProject, name: str = "me.png") -> Path:
    return save_image(draw_faces((320, 240), [(OWNER, FACE)]), project.root / "refs" / name)


def _input(project: CliProject, rel: str, faces=((OWNER, FACE),)) -> Path:
    return save_image(draw_faces((320, 240), list(faces)), project.root / "inputs" / rel)


# --- 2. HEIF extension --------------------------------------------------------------------------


def test_heif_extension_decodes(tmp_path: Path) -> None:
    p = save_image(draw_faces((120, 80), [(OWNER, (10, 10, 70, 70))]), tmp_path / "x.HEIF")
    assert [r.rel_path for r in scan_images(tmp_path)] == ["x.HEIF"]
    res = decode_image(record_for(p, tmp_path), 1920)
    assert isinstance(res, DecodedImage), getattr(res, "error", "")
    assert res.image.shape == (80, 120, 3)


# --- 6-8. bad files are errors and the run continues (end to end) -----------------------------


def test_bad_files_are_errors_and_run_continues(
    cli_project: CliProject, bad_file_factory: Callable[[str, str], Path]
) -> None:
    _owner_ref(cli_project)
    _input(cli_project, "a_good.png")
    bad_file_factory("b_truncated.jpg", "truncated")
    bad_file_factory("c_garbage.png", "garbage")
    bad_file_factory("d_zero.jpg", "zero")
    _input(cli_project, "e_good.png", [(OTHER_A, FACE)])
    result = _run()
    assert result.exit_code == 0, _out(result)
    rows = {r["path"]: r for r in _csv_rows(cli_project.outputs)}
    assert rows["a_good.png"]["status"] == "match"
    assert rows["e_good.png"]["status"] == "no_match"
    for name in ("b_truncated.jpg", "c_garbage.png", "d_zero.jpg"):
        assert rows[name]["status"] == "error", name
        assert rows[name]["error"], name
        assert rows[name]["best_score"] == ""
    assert_db_consistent(cli_project.cache_db)


def test_truncated_jpeg_decode_is_error(
    tmp_path: Path, bad_file_factory: Callable[[str, str], Path]
) -> None:
    p = bad_file_factory("t.jpg", "truncated")
    assert isinstance(decode_image(record_for(p, tmp_path / "inputs"), 1920), DecodeFailure)


# --- 9. huge image ------------------------------------------------------------------------------

HUGE = (8660, 5774)  # 50.0 MP


@pytest.fixture(scope="module")
def huge_jpeg(tmp_path_factory: pytest.TempPathFactory) -> Path:
    import numpy as np

    g = np.linspace(0, 255, HUGE[0], dtype=np.uint8)
    row = np.stack([g, g[::-1], np.full_like(g, 128)], axis=1)
    arr = np.broadcast_to(row[None], (HUGE[1], HUGE[0], 3)).copy()
    path = tmp_path_factory.mktemp("huge") / "huge.jpg"
    Image.fromarray(arr, "RGB").save(path, quality=20)
    return path


def test_huge_image_decodes_downscaled(huge_jpeg: Path) -> None:
    res = decode_image(record_for(huge_jpeg, huge_jpeg.parent), 1920)
    assert isinstance(res, DecodedImage), getattr(res, "error", "")
    h, w = res.image.shape[:2]
    assert max(h, w) == 1920
    assert (res.orig_width, res.orig_height) == HUGE
    assert res.scale == pytest.approx(1920 / HUGE[0], rel=1e-3)
    assert w / h == pytest.approx(HUGE[0] / HUGE[1], rel=0.01)


_PEAK_SCRIPT = """
import resource, sys
from pathlib import Path
from photos_search.imageio import decode_image
from photos_search.types import ImageRecord, DecodedImage
p = Path(sys.argv[1]); st = p.stat()
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
d = decode_image(ImageRecord(p, p.name, st.st_size, st.st_mtime_ns), 1920)
assert isinstance(d, DecodedImage), d
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
scale = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
print((peak - base) * scale)
"""


def test_huge_image_peak_memory_bounded(huge_jpeg: Path) -> None:
    # A full-resolution RGB decode alone is 8660*5774*3 = 150 MB; the draft path stays far below.
    out = subprocess.run(
        [sys.executable, "-c", _PEAK_SCRIPT, str(huge_jpeg)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    growth = int(out.stdout.strip().splitlines()[-1])
    full_rgb = HUGE[0] * HUGE[1] * 3
    assert growth < full_rgb * 0.75, f"peak RSS grew by {growth / 2**20:.0f} MB"


# --- 10 + 12. unicode names and duplicate names end to end --------------------------------------


@pytest.mark.parametrize("workers", ["0", "2"])
def test_unicode_and_duplicates_end_to_end(cli_project: CliProject, workers: str) -> None:
    _owner_ref(cli_project, "ฉัน ref.png")
    names = [
        "ภาพ ถ่าย/รูป 1.png",
        "café dir/é x.png",
        "2024/IMG 0001.png",
        "2025/IMG 0001.png",
        "日本/写真 two.png",
    ]
    for n in names:
        _input(cli_project, n)
    _input(cli_project, "zz other.png", [(OTHER_B, FACE)])
    result = _invoke("run", "--workers", workers, "--batch-size", "2")
    assert result.exit_code == 0, _out(result)
    rows = _csv_rows(cli_project.outputs)
    by_path = {r["path"]: r for r in rows}
    assert sorted(by_path) == sorted([*names, "zz other.png"])
    assert [r["path"] for r in rows] == sorted(r["path"] for r in rows)
    for n in names:
        assert by_path[n]["status"] == "match", n
        dest = cli_project.outputs / "matched" / n
        assert dest.read_bytes() == (cli_project.root / "inputs" / n).read_bytes()
    assert by_path["zz other.png"]["status"] == "no_match"
    data = _json(cli_project.outputs)
    assert [r["path"] for r in data["results"]] == [r["path"] for r in rows]
    raw = (cli_project.outputs / "report.json").read_text(encoding="utf-8")
    assert "ภาพ ถ่าย/รูป 1.png" in raw  # not \\u-escaped
    manifest = json.loads((cli_project.outputs / ".manifest.json").read_text(encoding="utf-8"))
    assert {f"matched/{n}" for n in names} == set(manifest["entries"])


# --- 11. symlinks -------------------------------------------------------------------------------


def test_symlinked_file_indexed_and_exported(cli_project: CliProject, tmp_path: Path) -> None:
    _owner_ref(cli_project)
    outside = save_image(draw_faces((320, 240), [(OWNER, FACE)]), tmp_path / "elsewhere" / "o.png")
    os.symlink(outside, cli_project.root / "inputs" / "linked.png")
    os.symlink(tmp_path / "nowhere.png", cli_project.root / "inputs" / "dangling.png")
    result = _run()
    assert result.exit_code == 0, _out(result)
    rows = {r["path"]: r for r in _csv_rows(cli_project.outputs)}
    assert rows["linked.png"]["status"] == "match"
    assert "dangling.png" not in rows or rows["dangling.png"]["status"] == "error"
    dest = cli_project.outputs / "matched" / "linked.png"
    assert dest.read_bytes() == outside.read_bytes()
    assert outside.exists()


def test_symlink_loop_does_not_hang(tmp_path: Path) -> None:
    root = tmp_path / "inputs"
    (root / "a" / "b").mkdir(parents=True)
    (root / "a" / "b" / "x.jpg").write_bytes(b"x")
    os.symlink(root, root / "a" / "b" / "loop", target_is_directory=True)
    os.symlink(root / "a", root / "a" / "b" / "up", target_is_directory=True)
    os.symlink(root / "self", root / "self")  # a self-referencing link
    found: list[list[str]] = []
    errors: list[BaseException] = []

    def scan() -> None:
        try:
            found.append([r.rel_path for r in scan_images(root)])
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    t = threading.Thread(target=scan, daemon=True)
    t.start()
    t.join(10)
    assert not t.is_alive(), "scan hung on a symlink loop"
    assert not errors, errors
    assert found == [["a/b/x.jpg"]]


def test_dangling_symlink_decode_is_failure(tmp_path: Path) -> None:
    from photos_search.types import ImageRecord

    link = tmp_path / "d.jpg"
    os.symlink(tmp_path / "missing.jpg", link)
    assert isinstance(decode_image(ImageRecord(link, "d.jpg", 1, 1), 1920), DecodeFailure)


# --- 13. empty inputs ---------------------------------------------------------------------------


def test_empty_inputs_run(cli_project: CliProject, monkeypatch: pytest.MonkeyPatch) -> None:
    import photos_search.cli as cli_mod

    _owner_ref(cli_project)
    src = _input(cli_project, "x.png")
    first = _run()
    assert first.exit_code == 0, _out(first)
    outs = cli_project.outputs
    before = {
        p.relative_to(outs).as_posix(): p.read_bytes() for p in outs.rglob("*") if p.is_file()
    }
    assert {"report.csv", "report.json", ".manifest.json", "matched/x.png"} <= set(before)
    cache_before = cli_project.cache_db.read_bytes()

    src.unlink()  # inputs/ is now empty

    def no_engine(settings: object) -> None:
        raise AssertionError("an engine must not be constructed when inputs/ is empty")

    monkeypatch.setattr(cli_mod, "_make_engine", no_engine)
    result = _run()
    out = _flat(_out(result))
    assert result.exit_code == 0, out
    assert "Traceback" not in out
    assert "no images found under" in out
    assert "keeping 1 previous exports (stale cleanup skipped)" in out
    assert "nothing written: previous reports and exports kept" in out
    after = {p.relative_to(outs).as_posix(): p.read_bytes() for p in outs.rglob("*") if p.is_file()}
    assert after == before  # reports, manifest and exports byte-identical
    assert cli_project.cache_db.read_bytes() == cache_before  # cache not pruned


# --- 14. refs ----------------------------------------------------------------------------------


def test_zero_face_ref_excluded_with_warning(cli_project: CliProject) -> None:
    _owner_ref(cli_project, "a_good.png")
    save_image(draw_faces((320, 240), []), cli_project.root / "refs" / "b_empty.png")
    _input(cli_project, "x.png")
    result = _run()
    out = _flat(_out(result))
    assert result.exit_code == 0, out
    assert "no face detected" in out
    assert "b_empty.png" in out
    assert _csv_rows(cli_project.outputs)[0]["status"] == "match"


@pytest.mark.parametrize("command", ["run", "enroll"])
def test_all_refs_unusable_exit_1(cli_project: CliProject, command: str) -> None:
    save_image(draw_faces((320, 240), []), cli_project.root / "refs" / "empty.png")
    save_image(  # a face that is too small (60 px < 80 px)
        draw_faces((320, 240), [(OWNER, (10, 10, 70, 70))]), cli_project.root / "refs" / "small.png"
    )
    _input(cli_project, "x.png")
    result = _invoke(command)
    out = _flat(_out(result))
    assert result.exit_code == 1, out
    assert "Traceback" not in out
    assert "no usable reference faces" in out
    assert not (cli_project.outputs / "report.csv").exists()


@pytest.mark.parametrize("command", ["run", "enroll"])
def test_one_usable_ref_warning_shown_once(cli_project: CliProject, command: str) -> None:
    _owner_ref(cli_project)
    _input(cli_project, "x.png")
    result = _invoke(command, "--workers", "0") if command == "run" else _invoke(command)
    out = _flat(_out(result))
    assert result.exit_code == 0, out
    assert out.count("only 1 usable ref") == 1, out


def test_ref_with_two_faces_largest_and_ambiguous(cli_project: CliProject) -> None:
    save_image(
        draw_faces((400, 300), [(OTHER_A, (10, 10, 140, 140)), (OWNER, (200, 50, 360, 210))]),
        cli_project.root / "refs" / "pair.png",
    )
    _input(cli_project, "me.png", [(OWNER, FACE)])
    _input(cli_project, "friend.png", [(OTHER_A, FACE)])
    result = _invoke("enroll")
    assert result.exit_code == 0, _out(result)
    assert "ambiguous: several large faces" in _flat(_out(result))
    result = _run()
    assert result.exit_code == 0, _out(result)
    rows = {r["path"]: r["status"] for r in _csv_rows(cli_project.outputs)}
    assert rows == {"friend.png": "no_match", "me.png": "match"}


# --- 15. Ctrl+C through the CLI -----------------------------------------------------------------


def test_cli_run_ctrl_c_exit_130_and_resume(cli_project: CliProject) -> None:
    _owner_ref(cli_project)
    for i in range(6):
        _input(cli_project, f"img{i}.png")
    # detect call 1 is the ref; call 4 is the third input.
    cli_project.engines = [
        FakeEngine.with_colors(raise_on_detect_call=4, exc_factory=KeyboardInterrupt),
        FakeEngine.with_colors(),
    ]
    result = runner.invoke(app, ["run", "--workers", "0", "--batch-size", "1"])
    assert result.exit_code == 130, _out(result)
    assert not (cli_project.outputs / "report.csv").exists()
    assert not (cli_project.outputs / "report.json").exists()
    assert_db_consistent(cli_project.cache_db)

    result = runner.invoke(app, ["run", "--workers", "0", "--batch-size", "1"])
    assert result.exit_code == 0, _out(result)
    second = cli_project.engines[1]
    assert 1 <= second.detect_calls < 6  # resumed: only the remainder was processed
    assert len(_csv_rows(cli_project.outputs)) == 6
    assert_db_consistent(cli_project.cache_db)


def _files_under(outputs: Path) -> set[str]:
    found = set()
    for sub in ("matched", "_review"):
        base = outputs / sub
        if base.exists():
            found |= {
                p.relative_to(outputs).as_posix()
                for p in base.rglob("*")
                if p.is_file() or p.is_symlink()
            }
    return found


def test_cli_ctrl_c_during_export(cli_project: CliProject, monkeypatch: pytest.MonkeyPatch) -> None:
    import photos_search.export as export_mod

    owner = identity_for_seed(1)
    close = FakeIdentity(near(owner.embedding, 0.6, 77), unit_vector(78))
    cli_project.engines = [FakeEngine.with_colors({OWNER: owner, OTHER_C: close})]
    _owner_ref(cli_project)
    _input(cli_project, "a_close.png", [(OTHER_C, FACE)])  # score 0.6: match at default 0.45
    for name in ("b.png", "c.png", "d.png"):
        _input(cli_project, name)
    outs = cli_project.outputs

    real_create = export_mod._Exporter.create
    calls = [0]

    def create(self, src, dest):
        calls[0] += 1
        if calls[0] == 2:
            raise KeyboardInterrupt
        return real_create(self, src, dest)

    with monkeypatch.context() as m:
        m.setattr(export_mod._Exporter, "create", create)
        result = _run()
    assert result.exit_code == 130, _out(result)
    assert calls[0] == 2
    assert [p.name for p in outs.rglob("*") if ".tmp-" in p.name] == []
    manifest_path = outs / ".manifest.json"
    assert manifest_path.exists(), "manifest must be written when export is interrupted"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))["entries"]
    on_disk = _files_under(outs)
    assert "matched/a_close.png" in on_disk
    assert on_disk <= set(entries), on_disk - set(entries)
    assert_db_consistent(cli_project.cache_db)

    # Next run: a_close.png drops to review; its stale matched copy must be cleaned up.
    result = _run("--threshold", "0.7")
    out = _flat(_out(result))
    assert result.exit_code == 0, out
    removed = re.search(r"(\d+) removed", out)
    assert removed is not None and int(removed.group(1)) >= 1, out
    assert not (outs / "matched" / "a_close.png").exists()
    assert (outs / "_review" / "a_close.png").exists()
    rows = {r["path"]: r["status"] for r in _csv_rows(outs)}
    assert rows == {"a_close.png": "review", "b.png": "match", "c.png": "match", "d.png": "match"}
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))["entries"]
    assert _files_under(outs) == set(entries)
    assert [p.name for p in outs.rglob("*") if ".tmp-" in p.name] == []


# --- 16. structured logging ---------------------------------------------------------------------


def test_run_log_file(
    cli_project: CliProject, bad_file_factory: Callable[[str, str], Path]
) -> None:
    _owner_ref(cli_project)
    _input(cli_project, "sub dir/good.png")
    bad_file_factory("broken/garbage.jpg", "garbage")
    result = _run()
    assert result.exit_code == 0, _out(result)
    logs = sorted((cli_project.root / ".cache" / "logs").glob("run-*.log"))
    assert logs, "no run log written"
    assert re.fullmatch(r"run-\d{8}-\d{6}-\d+\.log", logs[-1].name)  # -<pid> required
    text = logs[-1].read_text(encoding="utf-8")
    error_lines = [ln for ln in text.splitlines() if "broken/garbage.jpg" in ln]
    assert error_lines, "per-file error line with the rel_path is missing"
    assert any("WARNING" in ln or "ERROR" in ln for ln in error_lines)
    assert "summary" in text.lower(), "run summary missing from the log"
    # No embeddings or image content: no long runs of floats, no huge lines, no binary.
    for ln in text.splitlines():
        assert len(ln) < 5000
        assert len(re.findall(r"-?\d+\.\d{3,}", ln)) < 32, ln[:200]
    assert "\x00" not in text


# --- regression: run then match are byte-identical (fake engine) -------------------------------


def test_run_then_match_byte_identical_fake(
    cli_project: CliProject, bad_file_factory: Callable[[str, str], Path]
) -> None:
    _owner_ref(cli_project)
    _input(cli_project, "a.png")
    _input(cli_project, "sub/b.png", [(OTHER_A, FACE)])
    _input(cli_project, "c.png", [])
    bad_file_factory("d.jpg", "garbage")
    result = _run()
    assert result.exit_code == 0, _out(result)
    csv1 = (cli_project.outputs / "report.csv").read_bytes()
    json1 = (cli_project.outputs / "report.json").read_bytes()
    detect_calls = cli_project.engines[-1].detect_calls
    result = _invoke("match")
    assert result.exit_code == 0, _out(result)
    assert (cli_project.outputs / "report.csv").read_bytes() == csv1
    assert (cli_project.outputs / "report.json").read_bytes() == json1
    assert cli_project.engines[-1].detect_calls == detect_calls  # match never ran the engine


# --- fully cached `run` skips the engine (perf experiment #10) ---------------------------------


def test_fully_cached_run_skips_engine(
    cli_project: CliProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    import photos_search.cli as cli_mod

    _owner_ref(cli_project)
    _input(cli_project, "a.png")
    _input(cli_project, "sub/b.png", [(OTHER_A, FACE)])
    result = _run()
    assert result.exit_code == 0, _out(result)
    csv1 = (cli_project.outputs / "report.csv").read_bytes()
    json1 = (cli_project.outputs / "report.json").read_bytes()

    constructed: list[int] = []

    def no_engine(settings: object) -> FakeEngine:
        constructed.append(1)
        raise AssertionError("the engine must not be constructed for a fully cached run")

    monkeypatch.setattr(cli_mod, "_make_engine", no_engine)
    result = _run()
    assert result.exit_code == 0, _out(result)
    assert constructed == []
    assert (cli_project.outputs / "report.csv").read_bytes() == csv1
    assert (cli_project.outputs / "report.json").read_bytes() == json1

    # A new input needs indexing: now the engine IS constructed.
    engine = FakeEngine.with_colors()

    def make_engine(settings: object) -> FakeEngine:
        constructed.append(1)
        return engine

    monkeypatch.setattr(cli_mod, "_make_engine", make_engine)
    _input(cli_project, "c.png")
    result = _run()
    assert result.exit_code == 0, _out(result)
    assert constructed == [1]
    assert engine.detect_calls == 1  # only the new file
    rows = {r["path"]: r["status"] for r in _csv_rows(cli_project.outputs)}
    assert rows == {"a.png": "match", "c.png": "match", "sub/b.png": "no_match"}


def test_changed_ref_run_constructs_engine(
    cli_project: CliProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    import photos_search.cli as cli_mod

    _owner_ref(cli_project)
    _input(cli_project, "a.png")
    assert _run().exit_code == 0
    save_image(  # a new ref file: not enrolled yet
        draw_faces((320, 240), [(OWNER, (30, 30, 210, 210))]), cli_project.root / "refs" / "b.png"
    )
    made: list[int] = []
    engine = FakeEngine.with_colors()

    def make_engine(settings: object) -> FakeEngine:
        made.append(1)
        return engine

    monkeypatch.setattr(cli_mod, "_make_engine", make_engine)
    result = _run()
    assert result.exit_code == 0, _out(result)
    assert made == [1]
    assert engine.detect_calls == 1  # just the new ref; the input stays cached


def test_ref_added_during_engine_free_run_race(
    cli_project: CliProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new ref appears right after the "fully cached?" check (``_fully_cached_index``).
    Snapshot semantics: this run succeeds with the refs its check saw (no engine, no
    ValueError, identical reports); the NEXT run constructs the engine and enrolls the new ref."""
    import photos_search.cli as cli_mod
    from photos_search.imageio import scan_images
    from photos_search.index import FaceIndex

    _owner_ref(cli_project, "a.png")
    _input(cli_project, "x.png")
    _input(cli_project, "y.png", [(OTHER_A, FACE)])
    assert _run().exit_code == 0
    report1 = (cli_project.outputs / "report.csv").read_bytes()

    real_check = cli_mod._fully_cached_index
    new_ref = cli_project.root / "refs" / "b.png"
    checks: list[object] = []

    def racing_check(settings, records):
        result = real_check(settings, records)
        checks.append(result)
        save_image(draw_faces((320, 240), [(OWNER, (30, 30, 210, 210))]), new_ref)
        return result

    made: list[FakeEngine] = []

    def make_engine(settings: object) -> FakeEngine:
        made.append(FakeEngine.with_colors())
        return made[-1]

    def new_ref_enrolled() -> bool:
        recs = [r for r in scan_images(cli_project.root / "refs") if r.rel_path == "b.png"]
        assert len(recs) == 1
        with FaceIndex(cli_project.cache_db, FAKE_FINGERPRINT) as idx:
            return idx.load_refs(recs) != [None]

    monkeypatch.setattr(cli_mod, "_fully_cached_index", racing_check)
    monkeypatch.setattr(cli_mod, "_make_engine", make_engine)
    result = _run()
    out = _out(result)
    assert result.exit_code == 0, out
    assert "Traceback" not in out
    assert "engine required" not in out
    assert checks and checks[0] is not None  # the check saw a fully cached run
    assert made == []  # no engine this run
    assert not new_ref_enrolled()  # the snapshot's refs were used
    assert (cli_project.outputs / "report.csv").read_bytes() == report1

    monkeypatch.setattr(cli_mod, "_fully_cached_index", real_check)
    result = _run()
    assert result.exit_code == 0, _out(result)
    assert len(made) == 1  # the next run builds the engine for the new ref
    assert made[0].detect_calls == 1  # only the new ref is decoded; inputs stay cached
    assert new_ref_enrolled()
    assert (cli_project.outputs / "report.csv").read_bytes() == report1  # same verdicts
