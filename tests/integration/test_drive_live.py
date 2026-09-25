"""Live Google Drive check (opt-in: ``-m drive_live``; DRIVE_PROMPT §8 Phase 5).

Runs only when ``PHOTOS_SEARCH_DRIVE_API_KEY`` and ``PHOTOS_SEARCH_DRIVE_TEST_URL`` are set, and
only with ``-m drive_live`` (``tests/conftest.py`` skips it otherwise). It only sends GET
requests (the client allows nothing else), and writes only under ``tmp_path``: cwd, refs,
outputs and cache all live there, and there is no local ``inputs/``, so the run is Drive-only.
The key is never printed; the test asserts it does not appear in any output or written file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from photos_search.sources.base import API_KEY_ENV

pytestmark = pytest.mark.drive_live

TEST_URL_ENV = "PHOTOS_SEARCH_DRIVE_TEST_URL"


@pytest.fixture
def live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    key = os.environ.get(API_KEY_ENV, "").strip()
    url = os.environ.get(TEST_URL_ENV, "").strip()
    if not key or not url:
        pytest.skip(f"set {API_KEY_ENV} and {TEST_URL_ENV} to run the live Drive test")
    monkeypatch.chdir(tmp_path)  # no .env, no photos-search.toml, no inputs/
    return key, url


def _cli(*args: str):
    from typer.testing import CliRunner

    from photos_search.cli import app

    return CliRunner(env={"COLUMNS": "200", "TERM": "dumb"}).invoke(app, list(args))


def _ref(refs: Path) -> None:
    """The public InsightFace sample ``t1`` upscaled 2x (as in benchmarks/run_bench.py)."""
    insightface_data = pytest.importorskip("insightface.data")
    import numpy as np
    from PIL import Image

    rgb = np.ascontiguousarray(insightface_data.get_image("t1")[:, :, ::-1])
    img = Image.fromarray(rgb, "RGB")
    refs.mkdir(parents=True, exist_ok=True)
    img.resize((img.width * 2, img.height * 2)).save(refs / "ref.png")


def test_live_drive_ls_and_run(live: tuple[str, str], tmp_path: Path) -> None:
    key, url = live
    ls = _cli("drive", "ls", url, "--json")
    assert ls.exit_code == 0, f"drive ls failed or the listing is incomplete (exit {ls.exit_code})"
    doc = json.loads(ls.stdout[ls.stdout.index("{") :])
    assert doc["complete"] is True, doc["incomplete_reasons"]
    assert doc["errors"] == []
    assert doc["images"] >= 1, "the test folder has no images"
    assert not (tmp_path / "outputs").exists()  # drive ls writes nothing
    assert not (tmp_path / ".cache").exists()

    _ref(tmp_path / "refs")
    out, cache = tmp_path / "outputs", tmp_path / ".cache"
    r = _cli("run", "--drive", url, "--outputs", str(out), "--cache-dir", str(cache))
    assert r.exit_code == 0, f"run --drive exited {r.exit_code}"
    assert (out / "report.csv").is_file() and (out / "report.json").is_file()
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    drive_sources = [s for s in report["sources"] if s["kind"] == "drive"]
    assert len(drive_sources) == 1 and drive_sources[0]["complete"] is True
    assert drive_sources[0]["n_images"] == doc["images"]  # every listed image is reported
    n_rows = sum(1 for row in report["results"] if row["source_kind"] == "drive")
    assert n_rows >= doc["images"]
    assert (out / ".drive" / f"{doc['root_id']}.json").is_file()

    # An unchanged folder re-runs from the cache: no image is downloaded again.
    r2 = _cli("run", "--drive", url, "--outputs", str(out), "--cache-dir", str(cache))
    assert r2.exit_code == 0, f"second run --drive exited {r2.exit_code}"
    assert " 0 downloaded" in " ".join(r2.output.split())

    for text in (ls.output, r.output, r2.output):
        assert key not in text
    needle = key.encode()
    for p in tmp_path.rglob("*"):
        if p.is_file():
            assert needle not in p.read_bytes(), p.name
