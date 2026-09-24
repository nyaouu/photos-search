"""config.py: defaults, TOML loading, precedence, path safety, threshold clamping (DESIGN §8.3)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from photos_search import config
from photos_search.config import (
    CONFIG_FILENAME,
    ConfigError,
    Settings,
    check_paths,
    default_workers,
    load_settings,
    settings_to_dict,
)


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A clean cwd with refs/ and inputs/ and no photos-search.toml."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "refs").mkdir()
    (tmp_path / "inputs").mkdir()
    return tmp_path.resolve()


def write_toml(dir_: Path, text: str) -> Path:
    path = dir_ / CONFIG_FILENAME
    path.write_text(text, encoding="utf-8")
    return path


# --- constants and defaults -------------------------------------------------------------------


def test_constants() -> None:
    assert config.PROVIDERS == ("auto", "coreml", "cuda", "cpu")
    assert config.EXPORT_MODES == ("copy", "hardlink", "symlink")
    assert frozenset({320, 480, 640, 800, 960, 1024, 1280}) == config.DET_SIZES
    assert CONFIG_FILENAME == "photos-search.toml"
    assert issubclass(ConfigError, ValueError)


def test_settings_defaults() -> None:
    s = Settings()
    assert s.refs == Path("refs")
    assert s.inputs == Path("inputs")
    assert s.outputs == Path("outputs")
    assert s.cache_dir == Path(".cache")
    assert s.threshold == 0.45
    assert s.review_threshold == 0.35
    assert s.min_face_px == 40
    assert s.det_size == 640
    assert s.det_thresh == 0.5
    assert s.max_side == 1920
    assert s.batch_size == 32
    assert s.workers == default_workers()
    assert s.provider == "auto"
    assert s.export_mode == "copy"
    assert s.flip_augment is False
    assert s.verbose is False


@pytest.mark.parametrize(
    ("cpus", "expected"), [(None, 2), (1, 1), (3, 1), (4, 2), (10, 8), (64, 8)]
)
def test_default_workers(monkeypatch: pytest.MonkeyPatch, cpus: int | None, expected: int) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    assert default_workers() == expected


def test_derived_paths() -> None:
    s = Settings(cache_dir=Path("/c"), outputs=Path("/o"))
    assert s.cache_path == Path("/c/index.sqlite3")
    assert s.log_dir == Path("/c/logs")
    assert s.matched_dir == Path("/o/matched")
    assert s.review_dir == Path("/o/_review")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": 0.3, "review_threshold": 0.4},
        {"threshold": 1.01},
        {"review_threshold": 0.0, "threshold": 0.45},
        {"review_threshold": -0.1},
        {"min_face_px": -1},
        {"det_size": 500},
        {"det_thresh": 0.0},
        {"det_thresh": 1.0},
        {"max_side": 319},
        {"batch_size": 0},
        {"batch_size": 257},
        {"workers": -1},
        {"provider": "gpu"},
        {"export_mode": "move"},
    ],
)
def test_settings_post_init_rejects(kwargs: dict[str, object]) -> None:
    with pytest.raises(ConfigError):
        Settings(**kwargs)  # type: ignore[arg-type]


def test_settings_post_init_accepts_edges() -> None:
    Settings(threshold=1.0, review_threshold=1.0)
    Settings(threshold=0.4, review_threshold=0.4)
    Settings(min_face_px=0, max_side=320, batch_size=256, workers=0, det_size=1280)
    Settings(batch_size=1, det_size=320, provider="cpu", export_mode="symlink")


# --- load_settings ----------------------------------------------------------------------------


def test_load_defaults_resolve_paths(workdir: Path) -> None:
    s = load_settings()
    assert s.refs == workdir / "refs"
    assert s.inputs == workdir / "inputs"
    assert s.outputs == workdir / "outputs"
    assert s.cache_dir == workdir / ".cache"
    for p in (s.refs, s.inputs, s.outputs, s.cache_dir):
        assert p.is_absolute()
    assert s.threshold == 0.45
    assert s.review_threshold == 0.35


def test_load_toml_values(workdir: Path) -> None:
    write_toml(
        workdir,
        'refs = "myrefs"\nthreshold = 0.47\nworkers = 6\nexport_mode = "hardlink"\n'
        "flip_augment = true\nmin_face_px = 60\n",
    )
    s = load_settings()
    assert s.refs == workdir / "myrefs"
    assert s.threshold == 0.47
    assert s.workers == 6
    assert s.export_mode == "hardlink"
    assert s.flip_augment is True
    assert s.min_face_px == 60


def test_load_explicit_config_path(workdir: Path, tmp_path: Path) -> None:
    other = tmp_path / "conf"
    other.mkdir()
    path = write_toml(other, "workers = 3\n")
    s = load_settings(config_path=path)
    assert s.workers == 3


def test_precedence_cli_over_toml_over_default(workdir: Path) -> None:
    write_toml(workdir, "threshold = 0.47\nworkers = 6\nbatch_size = 16\n")
    s = load_settings({"threshold": 0.5, "workers": 2})
    assert s.threshold == 0.5  # CLI
    assert s.workers == 2  # CLI
    assert s.batch_size == 16  # toml
    assert s.max_side == 1920  # default


def test_none_overrides_are_ignored(workdir: Path) -> None:
    write_toml(workdir, "workers = 6\n")
    s = load_settings({"workers": None, "threshold": None, "inputs": None})
    assert s.workers == 6
    assert s.threshold == 0.45
    assert s.inputs == workdir / "inputs"


def test_path_override_expanduser_and_relative(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = workdir / "home"
    (home / "pics").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    s = load_settings({"inputs": Path("~/pics"), "outputs": "out/sub"})
    assert s.inputs == (home / "pics").resolve()
    assert s.outputs == workdir / "out" / "sub"


@pytest.mark.parametrize(
    ("toml", "key"),
    [
        ("bogus_key = 1\n", "bogus_key"),
        ('workers = "six"\n', "workers"),
        ('threshold = "high"\n', "threshold"),
        ('provider = "gpu"\n', "provider"),
        ("det_size = 500\n", "det_size"),
    ],
)
def test_toml_invalid_raises_config_error_naming_key(workdir: Path, toml: str, key: str) -> None:
    write_toml(workdir, toml)
    with pytest.raises(ConfigError, match=key):
        load_settings()


def test_unknown_override_key_raises(workdir: Path) -> None:
    with pytest.raises(ConfigError, match="nope"):
        load_settings({"nope": 1})


def test_malformed_toml_raises_config_error(workdir: Path) -> None:
    write_toml(workdir, "threshold = = 0.4\n")
    with pytest.raises(ConfigError):
        load_settings()


# --- path nesting -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "value", "other"),
    [
        ("outputs", "inputs/out", "inputs"),
        ("outputs", "inputs", "inputs"),
        ("outputs", "refs/out", "refs"),
        ("cache_dir", "inputs/.cache", "inputs"),
        ("cache_dir", "refs", "refs"),
        ("inputs", "outputs/in", "outputs"),
        ("refs", "outputs/refs", "outputs"),
    ],
)
def test_unsafe_nesting_raises(workdir: Path, key: str, value: str, other: str) -> None:
    (workdir / value).mkdir(parents=True, exist_ok=True)
    with pytest.raises(ConfigError) as exc:
        load_settings({key: value})
    msg = str(exc.value)
    assert str(workdir / value) in msg  # names both paths
    assert str(workdir / other) in msg


def test_sibling_prefix_is_not_nesting(workdir: Path) -> None:
    # "inputs2" starts with "inputs" as a string but is not inside it.
    s = load_settings({"outputs": "inputs2"})
    assert s.outputs == workdir / "inputs2"


def test_check_paths_directly(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    ok = Settings(
        refs=root / "r", inputs=root / "i", outputs=root / "o", cache_dir=root / "c", workers=0
    )
    check_paths(ok)
    bad = Settings(
        refs=root / "r", inputs=root / "i", outputs=root / "i" / "o", cache_dir=root / "c"
    )
    with pytest.raises(ConfigError):
        check_paths(bad)


# --- threshold clamping -----------------------------------------------------------------------


def test_explicit_low_threshold_clamps_review(workdir: Path) -> None:
    s = load_settings({"threshold": 0.30})
    assert s.threshold == 0.30
    assert s.review_threshold == 0.30


def test_explicit_threshold_above_default_review_no_clamp(workdir: Path) -> None:
    s = load_settings({"threshold": 0.40})
    assert s.threshold == 0.40
    assert s.review_threshold == 0.35


def test_explicit_high_review_clamps_threshold(workdir: Path) -> None:
    s = load_settings({"review_threshold": 0.50})
    assert s.review_threshold == 0.50
    assert s.threshold == 0.50


def test_both_explicit_inconsistent_raises(workdir: Path) -> None:
    with pytest.raises(ConfigError, match="review_threshold"):
        load_settings({"threshold": 0.40, "review_threshold": 0.50})


def test_both_explicit_consistent_ok(workdir: Path) -> None:
    s = load_settings({"threshold": 0.50, "review_threshold": 0.40})
    assert (s.threshold, s.review_threshold) == (0.50, 0.40)


def test_toml_counts_as_explicit_for_clamping(workdir: Path) -> None:
    write_toml(workdir, "threshold = 0.30\n")
    s = load_settings()
    assert s.review_threshold == 0.30


def test_toml_and_cli_both_explicit_raise(workdir: Path) -> None:
    write_toml(workdir, "threshold = 0.30\n")
    with pytest.raises(ConfigError):
        load_settings({"review_threshold": 0.40})


# --- settings_to_dict -------------------------------------------------------------------------


def test_settings_to_dict_json_safe(workdir: Path) -> None:
    s = load_settings()
    d = settings_to_dict(s)
    assert d["inputs"] == str(workdir / "inputs")
    assert d["threshold"] == 0.45
    json.dumps(d)
