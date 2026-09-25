"""config: the ``[drive]`` toml table -> DriveSettings (docs/drive/DESIGN.md §13.3, ADR-030)."""

from __future__ import annotations

from pathlib import Path

import pytest

from photos_search.config import (
    DRIVE_KEY_IN_CONFIG_MESSAGE,
    ConfigError,
    Settings,
    drive_settings_to_dict,
    load_drive_settings,
    load_settings,
    settings_to_dict,
    toml_keys,
)
from photos_search.sources.base import DriveSettings


@pytest.fixture
def cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def write_toml(cwd: Path, text: str) -> Path:
    path = cwd / "photos-search.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_without_config(cwd: Path) -> None:
    assert load_drive_settings() == DriveSettings()
    assert toml_keys() == frozenset()


def test_precedence_defaults_toml_cli(cwd: Path) -> None:
    write_toml(cwd, "[drive]\nconcurrency = 4\ntimeout_s = 10\nmax_files = 7\n")
    s = load_drive_settings({"concurrency": 2, "max_depth": None})
    assert (s.concurrency, s.timeout_s, s.max_files, s.max_depth) == (2, 10.0, 7, 100)
    assert isinstance(s.timeout_s, float)


def test_drive_table_does_not_change_settings(cwd: Path) -> None:
    write_toml(cwd, 'inputs = "pics"\n[drive]\nconcurrency = 4\n')
    s = load_settings()
    assert settings_to_dict(s).keys() == settings_to_dict(Settings()).keys()
    assert s.inputs == (cwd / "pics").resolve()
    assert toml_keys() == frozenset({"inputs"})


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        ("concurrency = 0", "concurrency"),
        ("timeout_s = 25", "timeout_s"),
        ('concurrency = "8"', "integer"),
        ("concurrency = true", "number"),
        ("concurrency = 1.5", "integer"),
        ('timeout_s = "x"', "number"),
        ("bogus = 1", "unknown drive setting 'bogus'"),
        ("max_file_mb = 600", "inflight_mb"),
    ],
)
def test_invalid_values(cwd: Path, body: str, fragment: str) -> None:
    write_toml(cwd, f"[drive]\n{body}\n")
    with pytest.raises(ConfigError, match=fragment):
        load_drive_settings()


@pytest.mark.parametrize("name", ["api_key", "key", "API_KEY", "drive_key_value"])
def test_key_in_config_is_rejected_without_echo(cwd: Path, name: str) -> None:
    secret = "AIzaFAKEFAKEFAKEFAKEFAKEFAKEFAKEFAKE123"
    write_toml(cwd, f'[drive]\n{name} = "{secret}"\n')
    with pytest.raises(ConfigError) as info:
        load_drive_settings()
    assert str(info.value) == DRIVE_KEY_IN_CONFIG_MESSAGE
    assert secret not in str(info.value)


def test_drive_not_a_table(cwd: Path) -> None:
    write_toml(cwd, "drive = 3\n")
    with pytest.raises(ConfigError, match="must be a table"):
        load_drive_settings()


def test_cli_override_types(cwd: Path) -> None:
    with pytest.raises(ConfigError, match="command-line"):
        load_drive_settings({"concurrency": "x"})
    with pytest.raises(ConfigError, match="unknown drive setting"):
        load_drive_settings({"nope": 1})


def test_explicit_config_path(cwd: Path) -> None:
    with pytest.raises(ConfigError, match="config file not found"):
        load_drive_settings(config_path=cwd / "missing.toml")
    other = cwd / "other.toml"
    other.write_text("[drive]\nburst = 3\n", encoding="utf-8")
    assert load_drive_settings(config_path=other).burst == 3
    assert toml_keys(config_path=other) == frozenset()


def test_invalid_toml(cwd: Path) -> None:
    write_toml(cwd, "[drive\n")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_drive_settings()


def test_top_level_unknown_error_unchanged(cwd: Path) -> None:
    write_toml(cwd, 'api_key = "x"\n')
    with pytest.raises(ConfigError, match="unknown setting 'api_key'"):
        load_settings()


def test_settings_dict_has_no_secret() -> None:
    d = drive_settings_to_dict(DriveSettings())
    assert d["concurrency"] == 8 and not any("key" in k for k in d)
