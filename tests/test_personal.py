"""Opt-in smoke test on the owner's real refs/ and inputs/ (``uv run pytest -m personal``).

Privacy rules: this test asserts structural facts only (exit codes, row counts, valid statuses).
It never prints or stores image content, file names, or embeddings:
- CLI output is captured by CliRunner and never included in assertion messages;
- logging is disabled for the duration (pytest would otherwise show captured log lines);
- exports are symlinks (no copies of photos), and the temporary outputs and cache (which hold
  embeddings and file names) are deleted in ``finally``;
- any unexpected exception becomes a bare ``pytest.fail`` naming only the exception type, with
  ``pytrace=False`` and ``from None`` so no traceback, message or path is displayed.

It intentionally runs with the DEFAULT settings: it chdirs into a temporary directory, so the
repository's ``photos-search.toml`` (if any) is not loaded. Only refs, inputs, outputs, cache
dir and export mode are passed explicitly.
"""

from __future__ import annotations

import csv
import io
import logging
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

pytestmark = [pytest.mark.personal, pytest.mark.integration]

REPO = Path(__file__).resolve().parents[1]
VALID = {"match", "review", "no_match", "no_face", "error"}


def test_personal_enroll_and_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from photos_search.cli import app
    from photos_search.imageio import scan_images

    refs, inputs = REPO / "refs", REPO / "inputs"
    if not refs.is_dir() or not inputs.is_dir():
        pytest.skip("refs/ or inputs/ missing")
    work = tmp_path / "personal"
    work.mkdir()
    monkeypatch.chdir(work)
    common = [
        "--refs",
        str(refs),
        "--cache-dir",
        str(work / ".cache"),
    ]
    runner = CliRunner()
    logging.disable(logging.CRITICAL)
    failure: str | None = None
    try:
        enroll_code = int(runner.invoke(app, ["enroll", *common]).exit_code)
        run_code = int(
            runner.invoke(
                app,
                [
                    "run",
                    *common,
                    "--inputs",
                    str(inputs),
                    "--outputs",
                    str(work / "outputs"),
                    "--export-mode",
                    "symlink",
                ],
            ).exit_code
        )
        n_inputs = len(scan_images(inputs))
        n_rows = n_bad_status = -1
        report = work / "outputs" / "report.csv"
        if report.exists():
            rows = list(csv.DictReader(io.StringIO(report.read_text(encoding="utf-8"))))
            n_rows = len(rows)
            n_bad_status = sum(1 for r in rows if r.get("status") not in VALID)
        if enroll_code != 0:
            failure = f"enroll exit code {enroll_code}"
        elif run_code != 0:
            failure = f"run exit code {run_code}"
        elif n_rows != n_inputs:
            failure = f"report has {n_rows} rows for {n_inputs} inputs"
        elif n_bad_status != 0:
            failure = f"{n_bad_status} rows with an invalid status"
    except Exception as e:  # never let an exception message or traceback show paths
        raise pytest.fail.Exception(f"unexpected {type(e).__name__}", pytrace=False) from None
    finally:
        logging.disable(logging.NOTSET)
        root = logging.getLogger()
        for h in list(root.handlers):
            if getattr(h, "_photos_search_handler", False):
                root.removeHandler(h)
                h.close()
        shutil.rmtree(work, ignore_errors=True)
    if failure is not None:
        pytest.fail(failure, pytrace=False)
