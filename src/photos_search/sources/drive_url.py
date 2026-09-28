"""Parse a ``--drive`` argument into a ``DriveLink`` (DESIGN §8). No network.

Accepted: folder links (``/drive/folders/<id>``, ``/drive/u/<n>/folders/<id>``,
``/drive/mobile/folders/<id>``, ``/folderview?id=``), file links (``/file/d/<id>[/view|/edit|
/preview]``, ``/file/u/<n>/d/<id>``, ``/uc?id=``), ``/open?id=`` and bare ids (resolved later by
``files.get``), with or without a scheme, and an optional ``resourcekey`` query parameter
(case-insensitive). Surrounding quotes or angle brackets and shell escapes (``\\?``, ``\\=``)
are removed first (T9). Everything else raises ``DriveUrlError`` with a plain message.
"""

from __future__ import annotations

import re
from typing import Final
from urllib.parse import parse_qsl, urlsplit

from photos_search.sources.base import (
    DriveLink,
    DriveUrlError,
    LinkKind,
    is_valid_drive_id,
    is_valid_resource_key,
    redact,
)

__all__ = ["canonical_url", "normalize_link_text", "parse_drive_url"]

DRIVE_HOST: Final = "drive.google.com"
PHOTOS_HOSTS: Final[frozenset[str]] = frozenset({"photos.google.com", "photos.app.goo.gl"})
DOCS_HOST: Final = "docs.google.com"
DOCS_PATHS: Final[frozenset[str]] = frozenset(
    {"document", "spreadsheets", "presentation", "forms", "drawings"}
)
FILE_SUFFIXES: Final[frozenset[str]] = frozenset({"view", "edit", "preview"})

MSG_NOT_DRIVE: Final = "not a Google Drive link"
MSG_PHOTOS: Final = (
    "Google Photos links are not supported; share the photos from Google Drive instead"
)
MSG_DOCS: Final = "Google Docs/Sheets/Slides files are not images"
MSG_NOT_SPECIFIC: Final = (
    "this link does not point to a specific folder or file; use the folder's Share link"
)
MSG_BAD_ID: Final = "not a valid Google Drive id"
MSG_BAD_RESOURCE_KEY: Final = "not a valid Google Drive resource key"

_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*):")
_DIGITS_RE = re.compile(r"\d{1,3}")
MAX_ECHO: Final = 200


def _echo(value: str) -> str:
    shown = redact(value)
    shown = "".join(c if c.isprintable() else "?" for c in shown)
    if len(shown) > MAX_ECHO:
        shown = shown[:MAX_ECHO] + "..."
    return shown


def _fail(message: str, value: str) -> DriveUrlError:
    shown = _echo(value)
    return DriveUrlError(f"{message}: {shown}" if shown else message)


def canonical_url(file_id: str, kind: LinkKind, resource_key: str | None = None) -> str:
    """``DriveLink.canonical_url`` for an id, kind and optional resource key (DESIGN §8)."""
    if kind is LinkKind.FOLDER:
        url, sep = f"https://{DRIVE_HOST}/drive/folders/{file_id}", "?"
    elif kind is LinkKind.FILE:
        url, sep = f"https://{DRIVE_HOST}/file/d/{file_id}/view", "?"
    else:
        url, sep = f"https://{DRIVE_HOST}/open?id={file_id}", "&"
    if resource_key:
        url += f"{sep}resourcekey={resource_key}"
    return url


def _link(file_id: str, kind: LinkKind, resource_key: str | None, value: str) -> DriveLink:
    if not is_valid_drive_id(file_id):
        raise _fail(MSG_BAD_ID, value)
    return DriveLink(
        file_id=file_id,
        kind=kind,
        resource_key=resource_key,
        canonical_url=canonical_url(file_id, kind, resource_key),
    )


def _strip_user_segment(segments: list[str], i: int) -> int:
    """Skip an optional ``u/<n>`` account segment at ``segments[i]``."""
    if len(segments) > i + 1 and segments[i] == "u" and _DIGITS_RE.fullmatch(segments[i + 1]):
        return i + 2
    return i


def _parse_path(segments: list[str], query_id: str | None) -> tuple[str | None, LinkKind]:
    """``(id, kind)`` from the path of a drive.google.com URL; id None = not a specific item."""
    if not segments:
        return None, LinkKind.UNKNOWN
    head = segments[0]
    if head == "drive":
        i = _strip_user_segment(segments, 1)
        if len(segments) > i and segments[i] == "mobile":
            i += 1
        if len(segments) == i + 2 and segments[i] == "folders":
            return segments[i + 1], LinkKind.FOLDER
        return None, LinkKind.UNKNOWN
    if head == "file":
        i = _strip_user_segment(segments, 1)
        rest = segments[i:]
        if (
            len(rest) >= 2
            and rest[0] == "d"
            and (len(rest) == 2 or (len(rest) == 3 and rest[2] in FILE_SUFFIXES))
        ):
            return rest[1], LinkKind.FILE
        return None, LinkKind.UNKNOWN
    if len(segments) == 1 and query_id is not None:
        if head == "open":
            return query_id, LinkKind.UNKNOWN
        if head == "uc":
            return query_id, LinkKind.FILE
        if head == "folderview":
            return query_id, LinkKind.FOLDER
    return None, LinkKind.UNKNOWN


_QUOTE_PAIRS: Final[tuple[tuple[str, str], ...]] = (
    ('"', '"'),
    ("'", "'"),
    ("`", "`"),
    ("\u201c", "\u201d"),  # double smart quotes
    ("\u2018", "\u2019"),  # single smart quotes
    ("<", ">"),
)


def normalize_link_text(value: str) -> str:
    """Undo the usual copy-and-paste damage (docs/tiered/DESIGN.md §9, T9): trim whitespace,
    strip matching surrounding quotes or angle brackets (repeatedly), and remove every backslash
    (shell escapes such as ``\\?``, ``\\=``, ``\\&``; a backslash never occurs in a Drive URL)."""
    text = value.strip()
    changed = True
    while changed and len(text) >= 2:
        changed = False
        for opening, closing in _QUOTE_PAIRS:
            if text.startswith(opening) and text.endswith(closing):
                text = text[len(opening) : len(text) - len(closing)].strip()
                changed = True
                break
    return text.replace("\\", "").strip()


def parse_drive_url(value: str, /) -> DriveLink:
    """Parse a Drive folder/file link or a bare id (DESIGN §8 table). Raises ``DriveUrlError``.

    The input is first cleaned by ``normalize_link_text`` (quotes, ``<...>``, shell escapes)."""
    raw = normalize_link_text(value) if isinstance(value, str) else ""
    if not raw:
        raise DriveUrlError(MSG_BAD_ID)

    if "://" in raw:
        url_text = raw
    else:
        scheme = _SCHEME_RE.match(raw)
        if scheme is not None and "." not in scheme.group(1):
            # "javascript:...", "mailto:...", "file:..." and other non-web schemes.
            raise _fail(MSG_NOT_DRIVE, raw)
        if is_valid_drive_id(raw):
            return _link(raw, LinkKind.UNKNOWN, None, raw)
        if "/" not in raw and "." not in raw:
            raise _fail(MSG_BAD_ID, raw)
        url_text = "https://" + raw

    try:
        parts = urlsplit(url_text)
        port = parts.port
    except ValueError as exc:
        raise _fail(MSG_NOT_DRIVE, raw) from exc
    if parts.scheme.lower() not in ("http", "https"):
        raise _fail(MSG_NOT_DRIVE, raw)
    if "@" in parts.netloc or port is not None or ":" in parts.netloc:
        raise _fail(MSG_NOT_DRIVE, raw)
    host = (parts.hostname or "").lower().rstrip(".")
    segments = [s for s in parts.path.split("/") if s]

    if host in PHOTOS_HOSTS:
        raise _fail(MSG_PHOTOS, raw)
    if host == DOCS_HOST and segments and segments[0] in DOCS_PATHS:
        raise _fail(MSG_DOCS, raw)
    if host != DRIVE_HOST:
        raise _fail(MSG_NOT_DRIVE, raw)

    query = parse_qsl(parts.query, keep_blank_values=True)
    query_id = next((v for k, v in query if k == "id"), None)
    resource_key: str | None = None
    for k, v in query:
        if k.lower() == "resourcekey" and v:
            if not is_valid_resource_key(v):
                raise _fail(MSG_BAD_RESOURCE_KEY, raw)
            resource_key = v
            break

    file_id, kind = _parse_path(segments, query_id)
    if file_id is None:
        raise _fail(MSG_NOT_SPECIFIC, raw)
    return _link(file_id, kind, resource_key, raw)
