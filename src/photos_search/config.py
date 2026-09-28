"""Settings, config-file loading, path resolution and safety checks (DESIGN §8.3, §9.1)."""

from __future__ import annotations

import dataclasses
import logging
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from photos_search.sources.base import DRIVE_TOML_TABLE, DriveSettings

logger = logging.getLogger(__name__)

PROVIDERS: tuple[str, ...] = ("auto", "coreml", "cuda", "cpu")
EXPORT_MODES: tuple[str, ...] = ("copy", "hardlink", "symlink")
DET_SIZES: frozenset[int] = frozenset({320, 480, 640, 800, 960, 1024, 1280})
CONFIG_FILENAME = "photos-search.toml"

_PATH_FIELDS: tuple[str, ...] = ("refs", "inputs", "outputs", "cache_dir")
_INT_FIELDS: tuple[str, ...] = ("min_face_px", "det_size", "max_side", "batch_size", "workers")
_FLOAT_FIELDS: tuple[str, ...] = ("threshold", "review_threshold", "det_thresh")
_BOOL_FIELDS: tuple[str, ...] = ("flip_augment", "verbose", "prune_exports")
_STR_FIELDS: tuple[str, ...] = ("provider", "export_mode")


class ConfigError(ValueError):
    """Invalid settings, config file, or unsafe path layout (fatal)."""


def default_workers() -> int:
    """max(1, min(8, (os.cpu_count() or 4) - 2))."""
    return max(1, min(8, (os.cpu_count() or 4) - 2))


@dataclass(frozen=True, slots=True)
class Settings:
    """All tunables. Construct through ``load_settings`` to get resolved, checked paths."""

    refs: Path = Path("refs")
    inputs: Path = Path("inputs")
    outputs: Path = Path("outputs")
    cache_dir: Path = Path(".cache")
    threshold: float = 0.45
    review_threshold: float = 0.35
    min_face_px: int = 40
    det_size: int = 640
    det_thresh: float = 0.5
    max_side: int = 1920
    batch_size: int = 32
    workers: int = field(default_factory=default_workers)
    provider: str = "auto"
    export_mode: str = "copy"
    flip_augment: bool = False
    verbose: bool = False
    prune_exports: bool = False
    """Allow a stale cleanup that the mass-removal guard would otherwise skip (§6.3)."""

    def __post_init__(self) -> None:
        """Validate scalar fields (paths are resolved and checked by ``load_settings``)."""
        if not (0.0 < self.review_threshold <= self.threshold <= 1.0):
            raise ConfigError(
                f"thresholds must satisfy 0 < review_threshold <= threshold <= 1 "
                f"(got review_threshold={self.review_threshold}, threshold={self.threshold})"
            )
        if self.min_face_px < 0:
            raise ConfigError(f"min_face_px must be >= 0 (got {self.min_face_px})")
        if self.det_size not in DET_SIZES:
            raise ConfigError(f"det_size must be one of {sorted(DET_SIZES)} (got {self.det_size})")
        if not (0.0 < self.det_thresh < 1.0):
            raise ConfigError(f"det_thresh must be in (0, 1) (got {self.det_thresh})")
        if self.max_side < 320:
            raise ConfigError(f"max_side must be >= 320 (got {self.max_side})")
        if not (1 <= self.batch_size <= 256):
            raise ConfigError(f"batch_size must be in [1, 256] (got {self.batch_size})")
        if self.workers < 0:
            raise ConfigError(f"workers must be >= 0 (got {self.workers})")
        if self.provider not in PROVIDERS:
            raise ConfigError(f"provider must be one of {list(PROVIDERS)} (got {self.provider!r})")
        if self.export_mode not in EXPORT_MODES:
            raise ConfigError(
                f"export_mode must be one of {list(EXPORT_MODES)} (got {self.export_mode!r})"
            )

    @property
    def cache_path(self) -> Path:
        return self.cache_dir / "index.sqlite3"

    @property
    def log_dir(self) -> Path:
        return self.cache_dir / "logs"

    @property
    def matched_dir(self) -> Path:
        return self.outputs / "matched"

    @property
    def review_dir(self) -> Path:
        return self.outputs / "_review"


_FIELD_NAMES: frozenset[str] = frozenset(f.name for f in dataclasses.fields(Settings))


def _coerce(key: str, value: Any, source: str) -> Any:
    """Type-check one raw value from TOML or CLI overrides and return the typed value."""
    if key not in _FIELD_NAMES:
        raise ConfigError(f"unknown setting {key!r} in {source}")
    if key in _PATH_FIELDS:
        if isinstance(value, str | os.PathLike):
            return Path(value)
        raise ConfigError(f"setting {key!r} in {source} must be a path string")
    if key in _BOOL_FIELDS:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"setting {key!r} in {source} must be a boolean")
    if key in _INT_FIELDS:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        raise ConfigError(f"setting {key!r} in {source} must be an integer")
    if key in _FLOAT_FIELDS:
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
        raise ConfigError(f"setting {key!r} in {source} must be a number")
    if key in _STR_FIELDS:
        if isinstance(value, str):
            return value.lower()
        raise ConfigError(f"setting {key!r} in {source} must be a string")
    raise ConfigError(f"unsupported setting {key!r} in {source}")  # pragma: no cover


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc


def _read_toml(path: Path) -> dict[str, Any]:
    data = _load_toml(path)
    # The [drive] table is DriveSettings' (load_drive_settings), never a Settings key (ADR-030).
    data.pop(DRIVE_TOML_TABLE, None)
    return {k: _coerce(k, v, str(path)) for k, v in data.items()}


def _config_file(config_path: Path | None) -> Path | None:
    """The toml to read (None when the default file does not exist)."""
    path = config_path if config_path is not None else Path.cwd() / CONFIG_FILENAME
    if path.is_file():
        return path
    if config_path is not None:
        raise ConfigError(f"config file not found: {config_path}")
    return None


def toml_keys(*, config_path: Path | None = None) -> frozenset[str]:
    """Top-level setting names set in the config file (the ``[drive]`` table excluded); used to
    tell an explicit ``inputs`` from the default (ADR-032)."""
    path = _config_file(config_path)
    return frozenset() if path is None else frozenset(_read_toml(path))


def _resolve(p: Path, base: Path) -> Path:
    p = p.expanduser()
    if not p.is_absolute():
        p = base / p
    return p.resolve()


def _within(a: Path, b: Path) -> bool:
    """True when a equals b or is inside b (both resolved)."""
    return a == b or a.is_relative_to(b)


def check_paths(settings: Settings) -> None:
    """Raise ConfigError on unsafe nesting (§8.3). Paths must already be resolved."""
    pairs = (
        ("outputs", "inputs"),
        ("outputs", "refs"),
        ("cache_dir", "inputs"),
        ("cache_dir", "refs"),
        ("inputs", "outputs"),
        ("refs", "outputs"),
    )
    for a, b in pairs:
        pa: Path = getattr(settings, a)
        pb: Path = getattr(settings, b)
        if _within(pa, pb):
            raise ConfigError(f"unsafe path layout: {a} ({pa}) is inside or equal to {b} ({pb})")


def load_settings(
    overrides: Mapping[str, Any] | None = None,
    *,
    config_path: Path | None = None,
) -> Settings:
    """Precedence: defaults < toml < overrides. Keys whose value is None are ignored.

    Resolves all paths (§8.3), applies the threshold clamping rules, constructs Settings, and
    calls ``check_paths``. Returns absolute paths.
    """
    cwd = Path.cwd()
    path = config_path if config_path is not None else cwd / CONFIG_FILENAME
    values: dict[str, Any] = {}
    if path.is_file():
        values.update(_read_toml(path))
    elif config_path is not None:
        raise ConfigError(f"config file not found: {config_path}")
    for k, v in (overrides or {}).items():
        if v is not None:
            values[k] = _coerce(k, v, "command-line options")

    for key in _PATH_FIELDS:
        default = Settings.__dataclass_fields__[key].default
        raw = values.get(key, default)
        values[key] = _resolve(Path(raw), cwd)

    defaults_threshold = 0.45
    defaults_review = 0.35
    t_explicit = "threshold" in values
    r_explicit = "review_threshold" in values
    if t_explicit and not r_explicit:
        if values["threshold"] < defaults_review:
            logger.info(
                "threshold %.2f < default review_threshold; clamping review_threshold to it",
                values["threshold"],
            )
            values["review_threshold"] = values["threshold"]
    elif r_explicit and not t_explicit:
        if values["review_threshold"] > defaults_threshold:
            logger.info(
                "review_threshold %.2f > default threshold; clamping threshold to it",
                values["review_threshold"],
            )
            values["threshold"] = values["review_threshold"]
    elif t_explicit and r_explicit and values["review_threshold"] > values["threshold"]:
        raise ConfigError(
            f"review_threshold ({values['review_threshold']:.2f}) must be <= "
            f"threshold ({values['threshold']:.2f})"
        )

    settings = Settings(**values)
    check_paths(settings)
    return settings


_FIELD_TYPES: dict[object, type] = {
    "float": float,
    float: float,
    "bool": bool,
    bool: bool,
    "str": str,
    str: str,
}
_DRIVE_FIELDS: dict[str, type] = {
    f.name: _FIELD_TYPES.get(f.type, int) for f in dataclasses.fields(DriveSettings)
}
DRIVE_KEY_IN_CONFIG_MESSAGE = (
    "the Drive API key must not be stored in photos-search.toml; use "
    "PHOTOS_SEARCH_DRIVE_API_KEY or .env"
)


def _coerce_drive(key: str, value: Any, source: str) -> int | float | bool | str:
    if key not in _DRIVE_FIELDS:
        if "key" in key.casefold():
            raise ConfigError(DRIVE_KEY_IN_CONFIG_MESSAGE)  # never echo the value
        raise ConfigError(f"unknown drive setting {key!r} in {source}")
    kind = _DRIVE_FIELDS[key]
    if kind is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"drive setting {key!r} in {source} must be true or false")
    if kind is str:
        if isinstance(value, str):
            return value
        raise ConfigError(f"drive setting {key!r} in {source} must be a string")
    if isinstance(value, bool):
        raise ConfigError(f"drive setting {key!r} in {source} must be a number")
    if _DRIVE_FIELDS[key] is int:
        if isinstance(value, int):
            return value
        raise ConfigError(f"drive setting {key!r} in {source} must be an integer")
    if isinstance(value, int | float):
        return float(value)
    raise ConfigError(f"drive setting {key!r} in {source} must be a number")


def load_drive_settings(
    overrides: Mapping[str, Any] | None = None,
    *,
    config_path: Path | None = None,
) -> DriveSettings:
    """``DriveSettings`` with precedence defaults < ``[drive]`` toml table < overrides (keys
    whose value is None are ignored). Invalid values raise ``ConfigError``. The API key is never
    a setting (ADR-030)."""
    values: dict[str, Any] = {}
    path = _config_file(config_path)
    if path is not None:
        table = _load_toml(path).get(DRIVE_TOML_TABLE)
        if table is not None:
            if not isinstance(table, dict):
                raise ConfigError(f"[{DRIVE_TOML_TABLE}] in {path} must be a table")
            for k, v in table.items():
                values[k] = _coerce_drive(str(k), v, str(path))
    for k, v in (overrides or {}).items():
        if v is not None:
            values[k] = _coerce_drive(k, v, "command-line options")
    try:
        return DriveSettings(**values)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def drive_settings_to_dict(settings: DriveSettings) -> dict[str, Any]:
    """JSON-safe dict for the ``drive settings:`` INFO line (contains no secret)."""
    return {f.name: getattr(settings, f.name) for f in dataclasses.fields(settings)}


def settings_to_dict(settings: Settings) -> dict[str, Any]:
    """JSON-safe dict (paths as str) for logs and doctor."""
    out: dict[str, Any] = {}
    for f in dataclasses.fields(settings):
        v = getattr(settings, f.name)
        out[f.name] = str(v) if isinstance(v, Path) else v
    return out
