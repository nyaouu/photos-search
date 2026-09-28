"""Shared fixtures: a deterministic FakeEngine, synthetic embeddings, and image-file factories.

Only ``photos_search.types`` is imported at module level so that a missing implementation module
breaks only the test files that need it, never the whole session.

Synthetic "faces" are solid colored rectangles on a black background. ``FakeEngine.detect`` finds
every registered color and returns its bounding box; ``align`` returns a 112x112 crop filled with
the face color plus a marker stripe on the left; ``embed`` maps the crop color back to the
registered identity (and the stripe side tells a plain crop from a horizontally flipped one).
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from photos_search.types import (
    ALIGNED_SIZE,
    EMBEDDING_DIM,
    Detection,
    FloatArray,
    ImageRecord,
    UInt8Array,
)

type RGB = tuple[int, int, int]
type Box = tuple[int, int, int, int]

FAKE_FINGERPRINT = "0123456789abcdef"

OWNER: RGB = (220, 40, 40)
OTHER_A: RGB = (40, 220, 40)
OTHER_B: RGB = (40, 40, 220)
OTHER_C: RGB = (220, 220, 40)
POISON: RGB = (40, 220, 220)
"""A color that makes ``FakeEngine.detect`` raise RuntimeError (per-image detector failure)."""

MARKER_BGR = np.array([255, 0, 255], dtype=np.uint8)
MARKER_WIDTH = 8


# --------------------------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------------------------


def unit_vector(seed: int, dim: int = EMBEDDING_DIM) -> FloatArray:
    """A deterministic random L2-normalized float32 vector."""
    v = np.random.default_rng(seed).standard_normal(dim)
    return (v / np.linalg.norm(v)).astype(np.float32)


def normalize(v: np.ndarray) -> FloatArray:
    v = np.asarray(v, dtype=np.float64)
    return (v / np.linalg.norm(v)).astype(np.float32)


def near(base: FloatArray, cos: float, seed: int) -> FloatArray:
    """A unit vector whose cosine similarity with unit ``base`` is exactly ``cos`` (float64)."""
    r = np.random.default_rng(seed).standard_normal(base.shape[0])
    b = base.astype(np.float64)
    r -= r.dot(b) * b
    r /= np.linalg.norm(r)
    return (cos * b + np.sqrt(max(0.0, 1.0 - cos * cos)) * r).astype(np.float32)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)


@pytest.fixture
def unit_embeddings() -> Callable[[int, int], FloatArray]:
    """``make(n, seed)`` → (n, 512) float32 L2-normalized rows."""

    def make(n: int, seed: int = 0) -> FloatArray:
        m = np.random.default_rng(seed).standard_normal((n, EMBEDDING_DIM))
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        return m.astype(np.float32)

    return make


# --------------------------------------------------------------------------------------------
# FakeEngine
# --------------------------------------------------------------------------------------------


@dataclass
class FakeIdentity:
    embedding: FloatArray
    flip_embedding: FloatArray
    det_score: float = 0.9


def identity_for_seed(seed: int, det_score: float = 0.9) -> FakeIdentity:
    emb = unit_vector(seed)
    return FakeIdentity(
        embedding=emb, flip_embedding=near(emb, 0.9, seed + 100_000), det_score=det_score
    )


def _color_vector(bgr: Sequence[int]) -> FloatArray:
    digest = hashlib.sha256(bytes(int(c) for c in bgr)).digest()
    return unit_vector(int.from_bytes(digest[:4], "little"))


@dataclass
class FakeEngine:
    """Deterministic ``EngineProtocol`` implementation driven by colored rectangles."""

    identities: dict[RGB, FakeIdentity] = field(default_factory=dict)
    fingerprint: str = FAKE_FINGERPRINT
    raise_on_detect_call: int | None = None
    """1-based detect call number that raises ``exc_factory()``."""
    exc_factory: Callable[[], BaseException] = KeyboardInterrupt
    on_detect: Callable[[int], None] | None = None
    """Called with the 1-based detect call number before detecting (test synchronisation)."""
    tol: int = 40
    min_pixels: int = 16
    batch_size: int = 32
    detect_calls: int = 0
    align_calls: int = 0
    embed_calls: list[int] = field(default_factory=list)

    @classmethod
    def with_colors(
        cls, colors: Mapping[RGB, int | FakeIdentity] | None = None, **kwargs: Any
    ) -> FakeEngine:
        if colors is None:
            colors = {OWNER: 1, OTHER_A: 2, OTHER_B: 3, OTHER_C: 4}
        ids = {
            rgb: (v if isinstance(v, FakeIdentity) else identity_for_seed(v))
            for rgb, v in colors.items()
        }
        return cls(identities=ids, **kwargs)

    # --- EngineProtocol ---------------------------------------------------------------------

    @property
    def providers(self) -> tuple[str, ...]:
        return ("CPUExecutionProvider",)

    @property
    def provider_tag(self) -> str:
        return "det=cpu;rec=cpu"

    @property
    def model_fingerprint(self) -> str:
        return self.fingerprint

    def _mask(self, img: UInt8Array, rgb: RGB) -> np.ndarray:
        bgr = np.array(rgb[::-1], dtype=np.int16)
        diff = np.abs(img.astype(np.int16) - bgr)
        return np.all(diff <= self.tol, axis=2)

    def detect(self, img: UInt8Array) -> list[Detection]:
        self.detect_calls += 1
        if self.on_detect is not None:
            self.on_detect(self.detect_calls)
        if self.raise_on_detect_call is not None and self.detect_calls == self.raise_on_detect_call:
            raise self.exc_factory()
        assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8
        if int(self._mask(img, POISON).sum()) >= self.min_pixels:
            raise RuntimeError("fake detector failure")
        dets: list[Detection] = []
        for rgb, ident in self.identities.items():
            mask = self._mask(img, rgb)
            if int(mask.sum()) < self.min_pixels:
                continue
            ys, xs = np.nonzero(mask)
            x1, y1 = float(xs.min()), float(ys.min())
            x2, y2 = float(xs.max() + 1), float(ys.max() + 1)
            w, h = x2 - x1, y2 - y1
            kps = np.array(
                [
                    [x1 + 0.3 * w, y1 + 0.35 * h],
                    [x1 + 0.7 * w, y1 + 0.35 * h],
                    [x1 + 0.5 * w, y1 + 0.5 * h],
                    [x1 + 0.35 * w, y1 + 0.75 * h],
                    [x1 + 0.65 * w, y1 + 0.75 * h],
                ],
                dtype=np.float32,
            )
            dets.append(Detection(bbox=(x1, y1, x2, y2), kps=kps, det_score=ident.det_score))
        dets.sort(key=lambda d: -d.det_score)
        return dets

    def align(self, img: UInt8Array, kps: FloatArray) -> UInt8Array:
        self.align_calls += 1
        cx, cy = (round(float(v)) for v in kps[2])
        h, w = img.shape[:2]
        patch = img[max(0, cy - 2) : min(h, cy + 3), max(0, cx - 2) : min(w, cx + 3)]
        color = np.median(patch.reshape(-1, 3), axis=0).astype(np.uint8)
        crop = np.empty((ALIGNED_SIZE, ALIGNED_SIZE, 3), dtype=np.uint8)
        crop[:] = color
        crop[:, :MARKER_WIDTH] = MARKER_BGR
        return crop

    def _identify(self, bgr: np.ndarray) -> FakeIdentity | None:
        for rgb, ident in self.identities.items():
            if np.all(np.abs(bgr.astype(np.int16) - np.array(rgb[::-1])) <= self.tol):
                return ident
        return None

    def embed(self, crops: Sequence[UInt8Array]) -> FloatArray:
        self.embed_calls.append(len(crops))
        out = np.zeros((len(crops), EMBEDDING_DIM), dtype=np.float32)
        for i, crop in enumerate(crops):
            assert crop.shape == (ALIGNED_SIZE, ALIGNED_SIZE, 3)
            center = crop[ALIGNED_SIZE // 2, ALIGNED_SIZE // 2]
            flipped = bool(np.array_equal(crop[ALIGNED_SIZE // 2, -1], MARKER_BGR)) and not bool(
                np.array_equal(crop[ALIGNED_SIZE // 2, 0], MARKER_BGR)
            )
            ident = self._identify(center)
            if ident is None:
                vec = _color_vector(center)
                out[i] = normalize(vec[::-1]) if flipped else vec
            else:
                out[i] = ident.flip_embedding if flipped else ident.embedding
        return out


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine.with_colors()


# --------------------------------------------------------------------------------------------
# Images and records
# --------------------------------------------------------------------------------------------


def draw_faces(
    size: tuple[int, int] = (320, 240),
    faces: Sequence[tuple[RGB, Box]] = (),
    bg: RGB = (0, 0, 0),
) -> Image.Image:
    """An RGB PIL image of ``size`` (w, h) with solid rectangles ``(rgb, (x1, y1, x2, y2))``."""
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:] = bg
    for rgb, (x1, y1, x2, y2) in faces:
        arr[y1:y2, x1:x2] = rgb
    return Image.fromarray(arr, "RGB")


def record_for(path: Path, root: Path) -> ImageRecord:
    """An ImageRecord for an existing file, independent of ``imageio``."""
    st = path.stat()
    return ImageRecord(
        path=path.absolute(),
        rel_path=path.absolute().relative_to(root.absolute()).as_posix(),
        size=st.st_size,
        mtime_ns=st.st_mtime_ns,
    )


def save_image(
    img: Image.Image, path: Path, fmt: str | None = None, *, orientation: int | None = None
) -> Path:
    """Save ``img``; ``fmt`` defaults from the suffix. ``orientation`` adds an EXIF tag."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt is None:
        fmt = {
            ".jpg": "JPEG",
            ".jpeg": "JPEG",
            ".png": "PNG",
            ".webp": "WEBP",
            ".bmp": "BMP",
            ".heic": "HEIF",
            ".heif": "HEIF",
            ".avif": "AVIF",
            ".avifs": "AVIF",
            ".tif": "TIFF",
            ".tiff": "TIFF",
            ".gif": "GIF",
            ".jfif": "JPEG",
            ".jpe": "JPEG",
            ".mpo": "MPO",
        }[path.suffix.lower()]
    kwargs: dict[str, Any] = {}
    if fmt == "HEIF":
        import pillow_heif

        pillow_heif.register_heif_opener()
        kwargs["quality"] = 95
    if fmt in ("JPEG", "AVIF"):
        kwargs["quality"] = 95
    if fmt == "MPO":
        # A single-frame MPO reopens as plain JPEG; a second (identical) frame keeps it an MPO.
        kwargs.update(quality=95, save_all=True, append_images=[img.copy()])
    if fmt == "WEBP":
        kwargs["lossless"] = True
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        kwargs["exif"] = exif
    img.save(path, format=fmt, **kwargs)
    return path


@pytest.fixture
def image_factory(tmp_path: Path) -> Callable[..., Path]:
    """``make(rel, faces=..., size=..., fmt=None, orientation=None, root=tmp/inputs)`` → path."""

    def make(
        rel: str,
        faces: Sequence[tuple[RGB, Box]] = (),
        size: tuple[int, int] = (320, 240),
        fmt: str | None = None,
        orientation: int | None = None,
        root: Path | None = None,
    ) -> Path:
        base = root if root is not None else tmp_path / "inputs"
        return save_image(draw_faces(size, faces), base / rel, fmt, orientation=orientation)

    return make


@pytest.fixture
def bad_file_factory(tmp_path: Path) -> Callable[[str, str], Path]:
    """``make(rel, kind)`` with kind in {zero, truncated, garbage}; root is tmp/inputs."""

    def make(rel: str, kind: str) -> Path:
        path = tmp_path / "inputs" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "zero":
            path.write_bytes(b"")
        elif kind == "garbage":
            path.write_bytes(b"this is not an image at all \x00\x01\x02" * 50)
        elif kind == "truncated":
            full = path.with_name("full-" + path.name)
            save_image(draw_faces((400, 300), [(OWNER, (50, 50, 200, 200))]), full, "JPEG")
            data = full.read_bytes()
            full.unlink()
            path.write_bytes(data[: len(data) // 3])
        else:
            raise ValueError(kind)
        return path

    return make


# --------------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------------


@pytest.fixture
def settings_factory(tmp_path: Path) -> Callable[..., Any]:
    """``make(**overrides)`` → ``config.Settings`` with refs/inputs/outputs/cache under tmp."""

    def make(**overrides: Any) -> Any:
        from photos_search.config import Settings

        dirs = {
            "refs": tmp_path / "refs",
            "inputs": tmp_path / "inputs",
            "outputs": tmp_path / "outputs",
            "cache_dir": tmp_path / ".cache",
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {**{k: v.resolve() for k, v in dirs.items()}, "workers": 0}
        kwargs.update(overrides)
        return Settings(**kwargs)

    return make


# --------------------------------------------------------------------------------------------
# DB helpers
# --------------------------------------------------------------------------------------------


def assert_db_consistent(db_path: Path) -> None:
    """No orphan faces, n_faces matches the face rows, and integrity_check is ok."""
    assert db_path.exists()
    conn = sqlite3.connect(os.fspath(db_path))
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        orphans = conn.execute(
            "SELECT count(*) FROM faces WHERE image_id NOT IN (SELECT id FROM images)"
        ).fetchone()[0]
        assert orphans == 0
        mismatched = conn.execute(
            "SELECT count(*) FROM images i WHERE i.n_faces != "
            "(SELECT count(*) FROM faces f WHERE f.image_id = i.id)"
        ).fetchone()[0]
        assert mismatched == 0
    finally:
        conn.close()


# --------------------------------------------------------------------------------------------
# Opt-in tests (personal data, live Google Drive)
# --------------------------------------------------------------------------------------------


OPT_IN_MARKERS: dict[str, str] = {
    "personal": "personal data test; opt in with -m personal",
    "drive_live": "live Google Drive test; opt in with -m drive_live",
}
"""Markers whose tests are skipped unless ``-m`` explicitly mentions the marker name."""


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip opt-in tests (``personal``, ``drive_live``) unless ``-m`` mentions their marker."""
    markexpr = config.getoption("markexpr", default="") or ""
    for marker, reason in OPT_IN_MARKERS.items():
        if marker in markexpr:
            continue
        skip = pytest.mark.skip(reason=reason)
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)


# --------------------------------------------------------------------------------------------
# CLI with a FakeEngine
# --------------------------------------------------------------------------------------------


@dataclass
class CliProject:
    root: Path
    engines: list[FakeEngine]
    """Engines handed out by the patched ``cli._make_engine``, in order (last one repeats)."""

    @property
    def cache_db(self) -> Path:
        return self.root / ".cache" / "index.sqlite3"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"


@pytest.fixture
def cli_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """cwd = tmp_path with empty refs/ and inputs/; ``cli._make_engine`` returns FakeEngines and
    ``cli.resolve_fingerprint`` returns the fake fingerprint, so no model is ever loaded."""
    import logging

    import photos_search.cli as cli_mod

    monkeypatch.chdir(tmp_path)
    (tmp_path / "refs").mkdir()
    (tmp_path / "inputs").mkdir()
    project = CliProject(root=tmp_path.resolve(), engines=[FakeEngine.with_colors()])
    served = [0]

    def make_engine(settings: Any) -> FakeEngine:
        i = min(served[0], len(project.engines) - 1)
        served[0] += 1
        return project.engines[i]

    monkeypatch.setattr(cli_mod, "_make_engine", make_engine)
    monkeypatch.setattr(cli_mod, "resolve_fingerprint", lambda settings: FAKE_FINGERPRINT)
    yield project
    root_logger = logging.getLogger()
    for h in list(root_logger.handlers):
        if getattr(h, "_photos_search_handler", False):
            root_logger.removeHandler(h)
            h.close()
