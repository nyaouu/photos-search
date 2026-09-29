"""T9: pasted Drive links with shell escapes, quotes and brackets (docs/tiered/DESIGN.md §9)."""

from __future__ import annotations

import pytest

from photos_search.sources.base import DriveUrlError, LinkKind
from photos_search.sources.drive_url import normalize_link_text, parse_drive_url

ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz0123"
FOLDER = f"https://drive.google.com/drive/folders/{ID}"


@pytest.mark.parametrize(
    "value",
    [
        # The exact failing shape from the live run: zsh keeps "\?" and "\=" inside double quotes.
        f"{FOLDER}\\?usp\\=sharing",
        f'"{FOLDER}\\?usp\\=sharing"',
        f'"{FOLDER}?usp=sharing"',
        f"'{FOLDER}?usp=sharing'",
        f"`{FOLDER}`",
        f"\u201c{FOLDER}\u201d",
        f"\u2018{FOLDER}\u2019",
        f"<{FOLDER}>",
        f'  "<{FOLDER}?usp=sharing>"  ',
        f"{FOLDER}\\?usp\\=sharing\\&foo\\=bar",
        f"http://drive.google.com/drive/folders/{ID}",
        f"drive.google.com/drive/folders/{ID}?usp=sharing",
        f"\t{FOLDER}\n",
    ],
)
def test_pasted_folder_links_parse(value: str) -> None:
    link = parse_drive_url(value)
    assert link.file_id == ID
    assert link.kind is LinkKind.FOLDER
    assert link.canonical_url == FOLDER


def test_escaped_resource_key_is_kept() -> None:
    link = parse_drive_url(f"{FOLDER}\\?resourcekey\\=0-AbC_d")
    assert link.resource_key == "0-AbC_d"


def test_escaped_bare_id() -> None:
    assert parse_drive_url(f'"{ID}"').file_id == ID


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ('"a"', "a"),
        ("'<a>'", "a"),
        ('"a', '"a'),  # unmatched quotes are not stripped
        ("a\\b", "ab"),
        ("  ", ""),
        ('""', ""),
    ],
)
def test_normalize_link_text(value: str, expected: str) -> None:
    assert normalize_link_text(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        '""',
        "<>",
        '"https://example.com/drive/folders/1AbCdEfGhIjKlMnOp"',
        "<javascript:alert(1)>",
        '"https://photos.google.com/share/x"',
    ],
)
def test_normalized_garbage_still_rejected(value: str) -> None:
    with pytest.raises(DriveUrlError):
        parse_drive_url(value)
