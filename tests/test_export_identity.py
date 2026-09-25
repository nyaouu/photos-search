"""Export identity and manifest hygiene (§6.3, code-review follow-up).

- "Source scanned" is decided by file identity ``(st_dev, st_ino)``, not by path strings, so a
  symlinked, differently-cased or differently-normalised spelling of the same inputs folder is
  still "scanned" and stale exports move buckets instead of piling up as ``kept_unscanned``.
- Two manifest keys that name the same file on disk (case or Unicode aliases) never cause the
  desired export to be deleted.
- Manifest hygiene: manually deleted exports are dropped or re-created; a file the user replaced
  (different size/mtime) is never overwritten or removed; old manifests without size/mtime still
  work and gain the fields on the next write.
- ``cli.match_and_export`` with no results writes nothing.

Filesystem-dependent cases detect case sensitivity and Unicode normalisation at runtime and skip
when the behaviour under test cannot occur.
"""

from __future__ import annotations

import json
import logging
import os
import unicodedata
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    OTHER_A,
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

from photos_search import cli
from photos_search.cli import app
from photos_search.export import MANIFEST_NAME, export_results
from photos_search.types import (
    EMBEDDING_DIM,
    FaceMatrix,
    Gallery,
    ImageRecord,
    ImageResult,
    MatchStatus,
)

runner = CliRunner(env={"COLUMNS": "200", "TERM": "dumb"})
FACE = (40, 40, 200, 200)
NFD_DIR = unicodedata.normalize("NFD", "Café ภาพ")
NFC_DIR = unicodedata.normalize("NFC", NFD_DIR)


# --------------------------------------------------------------------------------- fs probes


def _case_insensitive(root: Path) -> bool:
    probe = root / "CaseProbe.tmp"
    probe.write_bytes(b"")
    try:
        return (root / "caseprobe.tmp").exists()
    finally:
        probe.unlink()


def _normalisation_preserving_and_insensitive(root: Path) -> bool:
    """True when an NFD name is stored as NFD and is also reachable by its NFC spelling."""
    assert NFD_DIR != NFC_DIR
    probe = root / "nprobe"
    probe.mkdir()
    try:
        (probe / NFD_DIR).mkdir()
        preserved = os.listdir(probe) == [NFD_DIR]
        reachable = (probe / NFC_DIR).is_dir()
        return preserved and reachable
    finally:
        for name in os.listdir(probe):
            (probe / name).rmdir()
        probe.rmdir()


def _require_case_insensitive(root: Path) -> None:
    if not _case_insensitive(root):
        pytest.skip("tmp filesystem is case-sensitive")


# --------------------------------------------------------------------------------- helpers


def _res(src: Path, rel: str, status: MatchStatus, score: float = 0.5) -> ImageResult:
    return ImageResult(
        rel_path=rel,
        abs_path=src,
        status=status,
        best_score=score,
        n_faces=1,
        best_bbox=(1.0, 2.0, 3.0, 4.0),
    )


def _entries(outputs: Path) -> dict[str, dict]:
    return json.loads((outputs / MANIFEST_NAME).read_text(encoding="utf-8"))["entries"]


def _files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink())


def _export_files(outputs: Path) -> list[str]:
    return [
        p.relative_to(outputs).as_posix()
        for sub in ("matched", "_review")
        if (outputs / sub).exists()
        for p in _files(outputs / sub)
    ]


@pytest.fixture
def inputs(tmp_path: Path) -> Path:
    root = tmp_path / "inputs"
    root.mkdir()
    for rel in ["b.jpg", "d.jpg"]:
        (root / rel).write_bytes(f"content of {rel}".encode())
    return root


@pytest.fixture
def outputs(tmp_path: Path) -> Path:
    return tmp_path / "outputs"


def _r(inputs: Path, rel: str, status: MatchStatus, score: float = 0.5) -> ImageResult:
    return _res((inputs / rel).absolute(), rel, status, score)


# ------------------------------------------------------------ 1. identity-based "scanned" (CLI)


def _cli_setup(project: CliProject) -> Path:
    owner = identity_for_seed(1)
    moderate = FakeIdentity(near(owner.embedding, 0.60, 57), unit_vector(58))  # match, not review
    project.engines = [FakeEngine.with_colors({OWNER: owner, OTHER_A: moderate})]
    save_image(draw_faces((320, 240), [(OWNER, FACE)]), project.root / "refs" / "me.png")
    return save_image(
        draw_faces((320, 240), [(OTHER_A, FACE)]), project.root / "inputs" / "a" / "x.jpg"
    )


def _run_match_then_review_via(project: CliProject, alias: Path) -> None:
    src = _cli_setup(project)
    src_bytes = src.read_bytes()
    outs = project.outputs
    first = runner.invoke(app, ["run", "--workers", "0"])
    assert first.exit_code == 0, first.output
    assert (outs / "matched" / "a" / "x.jpg").is_file()

    # Same directory, different spelling; stricter thresholds turn the MATCH into REVIEW.
    second = runner.invoke(
        app,
        [
            "run",
            "--workers",
            "0",
            "--inputs",
            str(alias),
            "--threshold",
            "0.7",
            "--review-threshold",
            "0.5",
        ],
    )
    out = " ".join(second.output.split())
    assert second.exit_code == 0, out
    assert "kept (source not scanned)" not in out
    assert not (outs / "matched" / "a" / "x.jpg").exists()  # the stale matched copy is removed
    assert (outs / "_review" / "a" / "x.jpg").read_bytes() == src_bytes
    assert _export_files(outs) == ["_review/a/x.jpg"]
    assert list(_entries(outs)) == ["_review/a/x.jpg"]
    summary = json.loads((outs / "report.json").read_text(encoding="utf-8"))["summary"]
    assert summary["review"] == 1
    assert summary["match"] == 0
    assert src.read_bytes() == src_bytes  # the source is never touched


def test_symlinked_inputs_alias_counts_as_scanned(cli_project: CliProject) -> None:
    alias = cli_project.root / "inputs_alias"
    alias.symlink_to(cli_project.root / "inputs", target_is_directory=True)
    _run_match_then_review_via(cli_project, alias)


def test_case_spelled_inputs_alias_counts_as_scanned(cli_project: CliProject) -> None:
    _require_case_insensitive(cli_project.root)
    _run_match_then_review_via(cli_project, cli_project.root / "INPUTS")


# ------------------------------------------------------ 1. identity-based "scanned" (export API)


@pytest.mark.parametrize("alias_kind", ["symlink", "case"])
def test_export_results_alias_abs_path_counts_as_scanned(
    tmp_path: Path, inputs: Path, outputs: Path, alias_kind: str
) -> None:
    if alias_kind == "symlink":
        alias = tmp_path / "alias"
        alias.symlink_to(inputs, target_is_directory=True)
    else:
        _require_case_insensitive(tmp_path)
        alias = tmp_path / "INPUTS"
    export_results([_r(inputs, "b.jpg", MatchStatus.MATCH)], outputs, mode="copy")
    # Unresolved alias spelling of the same source (e.g. config did not canonicalise it).
    stats = export_results(
        [_res((alias / "b.jpg").absolute(), "b.jpg", MatchStatus.REVIEW, 0.4)],
        outputs,
        mode="copy",
    )
    assert stats.kept_unscanned == 0
    assert stats.removed == 1
    assert stats.created == 1
    assert _export_files(outputs) == ["_review/b.jpg"]
    assert list(_entries(outputs)) == ["_review/b.jpg"]
    assert (inputs / "b.jpg").read_bytes() == b"content of b.jpg"


def test_nfc_manifest_key_for_nfd_folder_leaves_no_stale_duplicate(
    tmp_path: Path, outputs: Path
) -> None:
    if not _normalisation_preserving_and_insensitive(tmp_path):
        pytest.skip("filesystem normalises names itself or is normalisation-sensitive")
    inputs = tmp_path / "inputs"
    (inputs / NFD_DIR).mkdir(parents=True)
    src_nfd = inputs / NFD_DIR / "x.jpg"
    src_nfd.write_bytes(b"photo bytes")
    src_nfc = (inputs / NFC_DIR / "x.jpg").absolute()
    assert src_nfc.exists()
    assert str(src_nfc) != str(src_nfd.absolute())

    # An earlier scan recorded the NFC spelling (key and src).
    first = export_results(
        [_res(src_nfc, f"{NFC_DIR}/x.jpg", MatchStatus.MATCH)], outputs, mode="copy"
    )
    assert first.created == 1
    assert list(_entries(outputs)) == [f"matched/{NFC_DIR}/x.jpg"]

    # This scan sees the on-disk NFD spelling of the same folder.
    for _ in range(2):  # and stays stable on a re-run
        stats = export_results(
            [_res(src_nfd.absolute(), f"{NFD_DIR}/x.jpg", MatchStatus.MATCH)],
            outputs,
            mode="copy",
        )
        assert stats.failed == 0
        assert stats.kept_unscanned == 0
        files = _files(outputs / "matched")
        assert len(files) == 1, files  # no stale duplicate on disk
        assert files[0].read_bytes() == b"photo bytes"  # and the desired export survives
        keys = list(_entries(outputs))
        assert len(keys) == 1, keys  # no stale duplicate entry for the same file
        assert unicodedata.normalize("NFC", keys[0]) == f"matched/{NFC_DIR}/x.jpg"
    assert src_nfd.read_bytes() == b"photo bytes"


# ------------------------------------------------------------------ 3. case-alias dest keys


@pytest.mark.parametrize(
    ("old_rel", "new_rel"), [("Photo.jpg", "photo.jpg"), ("Trip/a.jpg", "trip/a.jpg")]
)
def test_case_alias_keys_never_delete_the_desired_export(
    tmp_path: Path, outputs: Path, old_rel: str, new_rel: str
) -> None:
    _require_case_insensitive(tmp_path)
    inputs = tmp_path / "inputs"
    old_src = inputs / old_rel
    old_src.parent.mkdir(parents=True)
    old_src.write_bytes(b"photo bytes")
    export_results([_res(old_src.absolute(), old_rel, MatchStatus.MATCH)], outputs, mode="copy")
    assert list(_entries(outputs)) == [f"matched/{old_rel}"]

    # Case-only rename of the source (file or folder); the stale key differs only by case.
    old_top = inputs / old_rel.split("/")[0]
    old_top.rename(inputs / new_rel.split("/")[0])
    new_src = (inputs / new_rel).absolute()
    assert os.listdir(inputs) == [new_rel.split("/")[0]]

    for _ in range(2):
        stats = export_results([_res(new_src, new_rel, MatchStatus.MATCH)], outputs, mode="copy")
        assert stats.failed == 0
        dest = outputs / "matched" / new_rel
        assert dest.is_file()  # the desired export is never deleted
        assert dest.read_bytes() == b"photo bytes"
        assert len(_files(outputs / "matched")) == 1
        assert f"matched/{new_rel}" in _entries(outputs)
    assert new_src.read_bytes() == b"photo bytes"


def test_case_alias_desired_key_survives_status_move(tmp_path: Path, outputs: Path) -> None:
    """Stale MATCH key 'matched/Photo.jpg' + desired REVIEW for 'photo.jpg': moves, not lost."""
    _require_case_insensitive(tmp_path)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "Photo.jpg").write_bytes(b"photo bytes")
    export_results(
        [_res((inputs / "Photo.jpg").absolute(), "Photo.jpg", MatchStatus.MATCH)],
        outputs,
        mode="copy",
    )
    (inputs / "Photo.jpg").rename(inputs / "photo.jpg")
    stats = export_results(
        [_res((inputs / "photo.jpg").absolute(), "photo.jpg", MatchStatus.REVIEW, 0.4)],
        outputs,
        mode="copy",
    )
    assert stats.failed == 0
    assert (outputs / "_review" / "photo.jpg").read_bytes() == b"photo bytes"
    assert _export_files(outputs) == ["_review/photo.jpg"]
    assert list(_entries(outputs)) == ["_review/photo.jpg"]


# --------------------------------------------------------------------- 2. manifest hygiene


def test_manually_deleted_export_with_missing_source_drops_entry(
    inputs: Path, outputs: Path
) -> None:
    export_results(
        [_r(inputs, "b.jpg", MatchStatus.MATCH), _r(inputs, "d.jpg", MatchStatus.MATCH)],
        outputs,
        mode="copy",
    )
    (outputs / "matched" / "b.jpg").unlink()  # the user deleted the export...
    (inputs / "b.jpg").unlink()  # ...and the source is gone too
    stats = export_results([_r(inputs, "d.jpg", MatchStatus.MATCH)], outputs, mode="copy")
    assert stats.kept_missing == 0
    assert stats.failed == 0
    assert list(_entries(outputs)) == ["matched/d.jpg"]
    assert _export_files(outputs) == ["matched/d.jpg"]


def test_manually_deleted_export_with_present_source_is_recreated(
    inputs: Path, outputs: Path
) -> None:
    export_results([_r(inputs, "b.jpg", MatchStatus.MATCH)], outputs, mode="copy")
    (outputs / "matched" / "b.jpg").unlink()
    stats = export_results([_r(inputs, "b.jpg", MatchStatus.MATCH)], outputs, mode="copy")
    assert stats.created == 1
    assert stats.failed == 0
    assert (outputs / "matched" / "b.jpg").read_bytes() == b"content of b.jpg"
    assert list(_entries(outputs)) == ["matched/b.jpg"]


def _replace_with_user_file(dest: Path) -> tuple[bytes, int]:
    """Replace the export with a new file (new inode) of a different size and mtime."""
    dest.unlink()
    dest.write_bytes(b"the owner's own edited version, a different size")
    st = dest.stat()
    os.utime(dest, ns=(st.st_atime_ns, st.st_mtime_ns - 3_600_000_000_000))
    return dest.read_bytes(), dest.stat().st_mtime_ns


@pytest.mark.parametrize("mode", ["copy", "hardlink"])
@pytest.mark.parametrize(
    "new_status", [MatchStatus.MATCH, MatchStatus.REVIEW, MatchStatus.NO_MATCH]
)
def test_user_replaced_export_is_never_overwritten_or_removed(
    inputs: Path,
    outputs: Path,
    caplog: pytest.LogCaptureFixture,
    mode: str,
    new_status: MatchStatus,
) -> None:
    export_results([_r(inputs, "b.jpg", MatchStatus.MATCH)], outputs, mode=mode)
    dest = outputs / "matched" / "b.jpg"
    user_bytes, user_mtime = _replace_with_user_file(dest)

    for run in range(2):  # stays protected on every later run
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="photos_search.export"):
            stats = export_results([_r(inputs, "b.jpg", new_status, 0.4)], outputs, mode=mode)
        assert dest.read_bytes() == user_bytes
        assert dest.stat().st_mtime_ns == user_mtime
        assert stats.removed == 0
        assert stats.replaced == 0
        # First run: our entry is found replaced -> warning + failed, entry dropped. Later runs:
        # it is an ordinary user file, a failure only where an export wants that path (MATCH).
        in_the_way = run == 0 or new_status is MatchStatus.MATCH
        assert stats.failed == (1 if in_the_way else 0)
        if in_the_way:
            warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
            assert any("b.jpg" in r.getMessage() for r in warnings), caplog.text
        assert "matched/b.jpg" not in _entries(outputs)
    if new_status is MatchStatus.REVIEW:
        assert (outputs / "_review" / "b.jpg").read_bytes() == b"content of b.jpg"
    assert (inputs / "b.jpg").read_bytes() == b"content of b.jpg"


def _strip_to_old_format(outputs: Path) -> None:
    path = outputs / MANIFEST_NAME
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["entries"] = {k: {"src": v["src"], "mode": v["mode"]} for k, v in doc["entries"].items()}
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _has_size_and_mtime(entry: dict) -> bool:
    return any("size" in k for k in entry) and any("mtime" in k for k in entry)


def test_old_format_manifest_still_works_and_gains_fields(inputs: Path, outputs: Path) -> None:
    export_results(
        [_r(inputs, "b.jpg", MatchStatus.MATCH), _r(inputs, "d.jpg", MatchStatus.MATCH)],
        outputs,
        mode="copy",
    )
    assert all(_has_size_and_mtime(e) for e in _entries(outputs).values())
    _strip_to_old_format(outputs)
    assert not any(_has_size_and_mtime(e) for e in _entries(outputs).values())

    # b unchanged (skipped), d no longer a match (stale cleanup of an old-format entry).
    stats = export_results(
        [_r(inputs, "b.jpg", MatchStatus.MATCH), _r(inputs, "d.jpg", MatchStatus.NO_MATCH, 0.1)],
        outputs,
        mode="copy",
    )
    assert stats.failed == 0
    assert stats.skipped == 1
    assert stats.removed == 1
    assert _export_files(outputs) == ["matched/b.jpg"]
    entries = _entries(outputs)
    assert list(entries) == ["matched/b.jpg"]
    assert _has_size_and_mtime(entries["matched/b.jpg"])
    assert entries["matched/b.jpg"]["src"] == str((inputs / "b.jpg").absolute())


# ---------------------------------------------------------- 4. match_and_export, no results


class _EmptyIndex:
    model_fingerprint = "0" * 16

    def load_face_matrix(self, records: object) -> FaceMatrix:
        return FaceMatrix(
            records=(),
            indexed=np.zeros(0, dtype=np.bool_),
            n_faces=np.zeros(0, dtype=np.int32),
            errors=(),
            embeddings=np.zeros((0, EMBEDDING_DIM), dtype=np.float32),
            face_image=np.zeros(0, dtype=np.int32),
            bboxes=np.zeros((0, 4), dtype=np.float32),
            min_side=np.zeros(0, dtype=np.float32),
            det_scores=np.zeros(0, dtype=np.float32),
        )


def _gallery() -> Gallery:
    return Gallery(
        refs=(),
        embeddings=unit_vector(1)[None],
        ref_index=np.zeros(1, dtype=np.int32),
        pairwise=np.eye(1, dtype=np.float32),
        mean_sim=(),
        flip_augment=False,
    )


def _tree(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


def test_match_and_export_with_no_results_writes_nothing(settings_factory) -> None:
    settings = settings_factory()
    records: list[ImageRecord] = []
    assert cli.match_and_export(settings, _EmptyIndex(), _gallery(), records) == []
    assert _tree(settings.outputs) == {}  # no report.csv / report.json / manifest


def test_match_and_export_with_no_results_keeps_previous_outputs(settings_factory) -> None:
    settings = settings_factory()
    src = settings.inputs / "b.jpg"
    src.write_bytes(b"content of b.jpg")
    export_results(
        [_res(src, "b.jpg", MatchStatus.MATCH)], settings.outputs, mode=settings.export_mode
    )
    (settings.outputs / "report.csv").write_text("previous csv\n", encoding="utf-8")
    (settings.outputs / "report.json").write_text('{"previous": true}\n', encoding="utf-8")
    before = _tree(settings.outputs)
    assert "matched/b.jpg" in before

    assert cli.match_and_export(settings, _EmptyIndex(), _gallery(), []) == []
    assert _tree(settings.outputs) == before
    assert src.read_bytes() == b"content of b.jpg"
