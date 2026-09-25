"""parse_drive_url: every accepted and rejected format of DESIGN §8."""

from __future__ import annotations

import pytest

from photos_search.sources.base import DriveUrlError, LinkKind, ParseDriveUrlFn
from photos_search.sources.drive_url import canonical_url, parse_drive_url

from . import FAKE_KEY

ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"

_: ParseDriveUrlFn = parse_drive_url


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        (f"https://drive.google.com/drive/folders/{ID}", LinkKind.FOLDER),
        (f"https://drive.google.com/drive/folders/{ID}/", LinkKind.FOLDER),
        (f"https://drive.google.com/drive/folders/{ID}?usp=sharing", LinkKind.FOLDER),
        (f"https://drive.google.com/drive/u/0/folders/{ID}", LinkKind.FOLDER),
        (f"https://drive.google.com/drive/u/12/folders/{ID}?usp=drive_link", LinkKind.FOLDER),
        (f"https://drive.google.com/drive/mobile/folders/{ID}", LinkKind.FOLDER),
        (f"https://drive.google.com/folderview?id={ID}", LinkKind.FOLDER),
        (f"https://drive.google.com/file/d/{ID}/view?usp=sharing", LinkKind.FILE),
        (f"https://drive.google.com/file/d/{ID}/edit", LinkKind.FILE),
        (f"https://drive.google.com/file/d/{ID}/preview", LinkKind.FILE),
        (f"https://drive.google.com/file/d/{ID}", LinkKind.FILE),
        (f"https://drive.google.com/file/u/1/d/{ID}/view", LinkKind.FILE),
        (f"https://drive.google.com/open?id={ID}", LinkKind.UNKNOWN),
        (f"https://drive.google.com/uc?id={ID}&export=download", LinkKind.FILE),
        (f"https://drive.google.com/uc?export=download&id={ID}", LinkKind.FILE),
        (f"drive.google.com/drive/folders/{ID}", LinkKind.FOLDER),
        (f"http://drive.google.com/drive/folders/{ID}", LinkKind.FOLDER),
        (f"HTTPS://DRIVE.GOOGLE.COM/drive/folders/{ID}", LinkKind.FOLDER),
        (f"  https://drive.google.com/drive/folders/{ID}#frag  ", LinkKind.FOLDER),
        (ID, LinkKind.UNKNOWN),
        (f"  {ID}\n", LinkKind.UNKNOWN),
    ],
)
def test_accepted(value: str, kind: LinkKind) -> None:
    link = parse_drive_url(value)
    assert link.file_id == ID
    assert link.kind is kind
    assert link.resource_key is None
    assert link.canonical_url == canonical_url(ID, kind)
    assert "usp" not in link.canonical_url


def test_canonical_urls() -> None:
    assert parse_drive_url(ID).canonical_url == f"https://drive.google.com/open?id={ID}"
    assert (
        parse_drive_url(f"https://drive.google.com/file/d/{ID}/edit?usp=x").canonical_url
        == f"https://drive.google.com/file/d/{ID}/view"
    )
    assert (
        parse_drive_url(f"https://drive.google.com/drive/u/3/folders/{ID}").canonical_url
        == f"https://drive.google.com/drive/folders/{ID}"
    )


@pytest.mark.parametrize("param", ["resourcekey", "resourceKey", "RESOURCEKEY"])
def test_resource_key_case_insensitive(param: str) -> None:
    link = parse_drive_url(f"https://drive.google.com/drive/folders/{ID}?{param}=0-abc_DEF")
    assert link.resource_key == "0-abc_DEF"
    assert link.resource_keys == {ID: "0-abc_DEF"}
    assert (
        link.canonical_url == f"https://drive.google.com/drive/folders/{ID}?resourcekey=0-abc_DEF"
    )


def test_resource_key_on_open_and_file() -> None:
    link = parse_drive_url(f"https://drive.google.com/open?id={ID}&resourcekey=0-k")
    assert link.canonical_url == f"https://drive.google.com/open?id={ID}&resourcekey=0-k"
    link = parse_drive_url(f"https://drive.google.com/file/d/{ID}/view?usp=sharing&resourcekey=0-k")
    assert link.canonical_url == f"https://drive.google.com/file/d/{ID}/view?resourcekey=0-k"


def test_empty_resource_key_is_ignored() -> None:
    assert (
        parse_drive_url(f"https://drive.google.com/drive/folders/{ID}?resourcekey=").resource_key
        is None
    )


def test_invalid_resource_key() -> None:
    with pytest.raises(DriveUrlError, match="resource key"):
        parse_drive_url(f"https://drive.google.com/drive/folders/{ID}?resourcekey=a%2Fb")


@pytest.mark.parametrize(
    "value",
    [
        "https://photos.google.com/share/AF1QipAbc",
        "https://photos.app.goo.gl/abcdEFGH12345",
        "photos.app.goo.gl/abcdEFGH12345",
    ],
)
def test_google_photos_rejected(value: str) -> None:
    with pytest.raises(DriveUrlError, match="Google Photos links are not supported"):
        parse_drive_url(value)


@pytest.mark.parametrize("kind", ["document", "spreadsheets", "presentation", "forms"])
def test_google_docs_rejected(kind: str) -> None:
    with pytest.raises(DriveUrlError, match="Docs/Sheets/Slides"):
        parse_drive_url(f"https://docs.google.com/{kind}/d/{ID}/edit")


@pytest.mark.parametrize(
    "value",
    [
        "https://drive.google.com/drive/my-drive",
        "https://drive.google.com/drive/shared-with-me",
        "https://drive.google.com/drive/recent",
        "https://drive.google.com/drive/search?q=beach",
        "https://drive.google.com/drive/folders/",
        "https://drive.google.com/",
        "https://drive.google.com/open",
        f"https://drive.google.com/file/d/{ID}/view/extra",
        f"https://drive.google.com/drive/folders/{ID}/extra",
    ],
)
def test_not_specific_rejected(value: str) -> None:
    with pytest.raises(DriveUrlError, match="does not point to a specific folder or file"):
        parse_drive_url(value)


@pytest.mark.parametrize(
    "value",
    [
        "https://goo.gl/abcdef",
        "https://example.com/drive/folders/" + ID,
        "https://drive.google.com.evil.com/drive/folders/" + ID,
        "file:///etc/passwd",
        "javascript:alert(1)",
        "ftp://drive.google.com/drive/folders/" + ID,
        f"https://user@drive.google.com/drive/folders/{ID}",
        f"https://user:pw@drive.google.com/drive/folders/{ID}",
        f"https://drive.google.com:8443/drive/folders/{ID}",
        f"https://drive.google.com:443/drive/folders/{ID}",
        f"https://drive.google.com:bad/drive/folders/{ID}",
        f"https://docs.google.com/file/d/{ID}/edit",
    ],
)
def test_not_drive_rejected(value: str) -> None:
    with pytest.raises(DriveUrlError, match="not a Google Drive link"):
        parse_drive_url(value)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "short",
        "abc$defghijklmnop",
        f"https://drive.google.com/drive/folders/{ID}$",
        "https://drive.google.com/drive/folders/tooshort",
        f"https://drive.google.com/open?id={ID}!",
        "https://drive.google.com/open?id=",
        "x" * 129,
    ],
)
def test_bad_id_rejected(value: str) -> None:
    with pytest.raises(DriveUrlError, match="not a valid Google Drive id"):
        parse_drive_url(value)


def test_error_message_redacts_and_truncates() -> None:
    value = f"https://example.com/?key={FAKE_KEY}&x=" + "y" * 400
    with pytest.raises(DriveUrlError) as info:
        parse_drive_url(value)
    text = str(info.value)
    assert FAKE_KEY not in text
    assert len(text) < 260
    assert text.endswith("...")


def test_non_printable_input_is_masked() -> None:
    with pytest.raises(DriveUrlError) as info:
        parse_drive_url("https://example.com/\x1b[31mred")
    assert "\x1b" not in str(info.value)


def test_non_string_input() -> None:
    with pytest.raises(DriveUrlError):
        parse_drive_url(None)  # type: ignore[arg-type]
