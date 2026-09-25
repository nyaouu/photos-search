"""Real-model equivalence: the same image bytes give the same decisions locally and from Drive.

DRIVE_PROMPT §8 Phase 5 / DESIGN §15 "Equivalence". The public InsightFace sample images (plus
copies of ``t1`` at other sizes, an EXIF-rotated copy, PNG and HEIC) are written into a nested
local tree and served, byte for byte, from a respx ``FakeDrive`` folder with the same nesting.
``photos-search run --inputs`` and ``photos-search run --drive`` then run with the REAL engine.
Every file must get the same status, best_score (1e-6), n_faces and bbox, and every Drive export
must be byte-identical to the served bytes. The ref is ``t1`` upscaled 2x, as in
``benchmarks/run_bench.py``. No real network; everything is under ``tmp_path``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import respx

pytestmark = pytest.mark.integration

insightface = pytest.importorskip("insightface")

from drive import FakeDrive, fid  # noqa: E402
from PIL import Image  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

import photos_search.cli as cli_mod  # noqa: E402
from photos_search.cli import app  # noqa: E402
from photos_search.sources.base import API_KEY_ENV, ApiKeyLookup, DriveSettings  # noqa: E402
from photos_search.sources.drive_client import DriveClient  # noqa: E402

KEY = "AIzaFAKEFAKEFAKEFAKEFAKEFAKEFAKEFAKE123"
ROOT = fid("1EquivRootFolder")
URL = f"https://drive.google.com/drive/folders/{ROOT}"
ROOT_NAME = "Equivalence set"
runner = CliRunner(env={"COLUMNS": "200", "TERM": "dumb"})


@pytest.fixture(scope="module")
def engine() -> Any:
    from photos_search import engine as eng

    if not all(
        (eng.DEFAULT_MODEL_DIR / n).exists() for n in (eng.DET_MODEL_NAME, eng.REC_MODEL_NAME)
    ):
        pytest.skip("buffalo_l models not installed")
    e = eng.FaceEngine(providers=eng.select_providers("auto"), batch_size=32)
    e.warmup()
    return e


def _encode(img: Image.Image, fmt: str, **kw: Any) -> bytes:
    if fmt == "HEIF":
        import pillow_heif

        pillow_heif.register_heif_opener()
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()


def _sample(name: str, to_rgb: bool = False) -> np.ndarray:
    from insightface.data import get_image

    img = get_image(name, to_rgb=to_rgb)
    assert img is not None, name
    return np.ascontiguousarray(img)


def _corpus() -> dict[str, bytes]:
    """rel_path → bytes (nested: top level, ``sizes/``, ``sizes/formats/``, ``others/``)."""
    t1 = Image.fromarray(_sample("t1", to_rgb=True), "RGB")
    w, h = t1.size
    files: dict[str, bytes] = {
        "t1.jpg": _encode(t1, "JPEG", quality=92),
        "sizes/t1_half.jpg": _encode(t1.resize((w // 2, h // 2), Image.Resampling.LANCZOS), "JPEG"),
        "sizes/t1_1.5x.jpg": _encode(
            t1.resize((w * 3 // 2, h * 3 // 2), Image.Resampling.LANCZOS), "JPEG", quality=90
        ),
        "sizes/formats/t1.png": _encode(t1, "PNG"),
    }
    exif = Image.Exif()
    exif[0x0112] = 6
    files["sizes/t1_rotated.jpg"] = _encode(
        t1.transpose(Image.Transpose.ROTATE_90), "JPEG", quality=92, exif=exif
    )
    with contextlib.suppress(ImportError, OSError, KeyError):  # no HEIC encoder: skip it
        files["sizes/formats/t1.heic"] = _encode(t1, "HEIF", quality=90)
    for name in ("Tom_Hanks_54745", "mask_white", "mask_blue"):
        rgb = Image.fromarray(_sample(name, to_rgb=True), "RGB")
        files[f"others/{name}.png"] = _encode(rgb, "PNG")
    return files


def _mime(rel: str) -> str:
    return {".jpg": "image/jpeg", ".png": "image/png", ".heic": "image/heic"}[Path(rel).suffix]


def _serve(files: dict[str, bytes]) -> FakeDrive:
    fake = FakeDrive(page_size=3)  # several pages per folder
    fake.folder(ROOT, ROOT_NAME)
    folders: dict[str, str] = {"": ROOT}
    for i, (rel, data) in enumerate(sorted(files.items())):
        parts = rel.split("/")
        parent = ""
        for part in parts[:-1]:
            path = f"{parent}/{part}" if parent else part
            if path not in folders:
                folders[path] = fid(f"1EqFolder{len(folders):02d}")
                fake.folder(folders[path], part, folders[parent])
            parent = path
        fake.file(fid(f"1EqFile{i:03d}"), parts[-1], folders[parent], content=data, mime=_mime(rel))
    fake.doc(fid("1EqDoc"), "notes", ROOT)  # a Google-native file mixed in
    return fake


def _rows(outputs: Path) -> dict[str, dict[str, Any]]:
    doc = json.loads((outputs / "report.json").read_text(encoding="utf-8"))
    return {r["path"]: r for r in doc["results"]}


def _nums(value: Any) -> list[float]:
    if isinstance(value, str):
        return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", value)]
    return [float(x) for x in value]


def _files(base: Path) -> dict[str, bytes]:
    if not base.exists():
        return {}
    return {p.relative_to(base).as_posix(): p.read_bytes() for p in base.rglob("*") if p.is_file()}


def test_drive_and_local_runs_make_identical_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli_mod, "_make_engine", lambda settings: engine)
    monkeypatch.setenv(API_KEY_ENV, KEY)

    def make_client(lookup: ApiKeyLookup, settings: DriveSettings, stop: threading.Event):
        assert lookup.key is not None
        fast = dataclasses.replace(settings, max_backoff_s=1.0, rate_per_s=100.0, burst=100)
        return DriveClient(lookup.key, fast, version="test", cancel=stop, sleep=lambda s: None)

    monkeypatch.setattr(cli_mod, "_make_drive_client", make_client)

    refs = tmp_path / "refs"
    refs.mkdir()
    up = Image.fromarray(_sample("t1", to_rgb=True), "RGB")
    up.resize((up.width * 2, up.height * 2)).save(refs / "ref.png")

    files = _corpus()
    local = tmp_path / "local_inputs"
    for rel, data in files.items():
        (local / rel).parent.mkdir(parents=True, exist_ok=True)
        (local / rel).write_bytes(data)

    common = ["--refs", str(refs), "--workers", "2"]
    r_local = runner.invoke(
        app,
        ["run", *common, "--inputs", str(local), "--outputs", "out_local", "--cache-dir", "c1"],
    )
    assert r_local.exit_code == 0, r_local.output

    fake = _serve(files)
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as router:
        fake.install(router)
        r_drive = runner.invoke(
            app,
            ["run", *common, "--drive", URL, "--outputs", "out_drive", "--cache-dir", "c2"],
        )
    assert r_drive.exit_code == 0, r_drive.output
    assert all(r.method == "GET" for r in fake.requests)

    local_rows = _rows(tmp_path / "out_local")
    drive_rows = _rows(tmp_path / "out_drive")
    dir_name = next(
        p.name for p in (tmp_path / "out_drive" / "matched" / "drive").iterdir() if p.is_dir()
    )
    assert dir_name.startswith(ROOT_NAME)
    assert set(local_rows) == set(files)
    assert set(drive_rows) == {f"drive/{dir_name}/{rel}" for rel in files}

    statuses = []
    for rel in files:
        a, b = local_rows[rel], drive_rows[f"drive/{dir_name}/{rel}"]
        statuses.append(a["status"])
        assert b["status"] == a["status"], rel
        assert b["n_faces"] == a["n_faces"], rel
        if a["best_score"] is None:
            assert b["best_score"] is None, rel
        else:
            assert abs(b["best_score"] - a["best_score"]) <= 1e-6, rel
        if a["best_bbox"] is None:
            assert b["best_bbox"] is None, rel
        else:
            assert _nums(b["best_bbox"]) == pytest.approx(_nums(a["best_bbox"]), abs=1e-6), rel
        assert b["error"] == a["error"], rel
        assert b["source_kind"] == "drive" and b["error_reason"] == ""
    assert statuses.count("match") >= 4, statuses  # the t1 copies match the t1 ref
    assert "no_match" in statuses or "no_face" in statuses, statuses

    # Exports: the same files in the same buckets, and Drive exports are the served bytes.
    local_out, drive_out = tmp_path / "out_local", tmp_path / "out_drive"
    for bucket in ("matched", "_review"):
        l_files = _files(local_out / bucket)
        d_files = _files(drive_out / bucket / "drive" / dir_name)
        assert set(d_files) == set(l_files), bucket
        for rel, data in d_files.items():
            assert data == files[rel], rel
            assert data == l_files[rel], rel
    assert _files(local_out / "matched"), "nothing was exported"
