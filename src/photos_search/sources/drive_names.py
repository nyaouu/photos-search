"""Deterministic, collision-free local names for Drive items (DESIGN §10, ADR-029).

- ``sanitize_component``: one raw Drive name → one safe path component (§10.2 steps 1-7).
- ``collision_key``: ``NFC(casefold(NFC(name)))``, the APFS-safe equality used for collisions.
- ``assign_names``: final names of one folder's named children (§10.2 step 8).
- ``assign_root_dirs``: the ``<sanitized name>__<id[:8]>`` directory of every root (§10.1).

Every result is non-empty, at most ``MAX_NAME_BYTES`` UTF-8 bytes, never ``.``/``..``, never
starts with ``.``, and contains no ``/``, ``\\``, NUL, controls, or format characters (except
ZWJ/ZWNJ). Results depend only on the set of inputs, never on their order.
"""

from __future__ import annotations

import hashlib
import os
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Final

from photos_search.sources.base import MAX_EXTENSION_BYTES, MAX_NAME_BYTES, SHORT_ID_LEN

__all__ = [
    "assign_names",
    "assign_root_dirs",
    "collision_key",
    "sanitize_component",
    "with_suffix",
]

_KEEP_FORMAT: Final[frozenset[str]] = frozenset({"\u200c", "\u200d"})
"""ZWNJ and ZWJ: needed by emoji sequences and some scripts."""
_ALWAYS_REPLACE: Final[frozenset[str]] = frozenset({"/", "\\", "\x00", "\u2028", "\u2029"})
_REPLACE_CATEGORIES: Final[frozenset[str]] = frozenset({"Cc", "Cs", "Cf"})
_NUMBERED_TIERS: Final = 3
"""Tiers 2..3 use ``__<id>_<tier-1>``; later tiers add a hash of the id (ids that differ only
in letter case collide under casefold forever otherwise)."""
_MAX_ROUNDS: Final = 64


def _replace_char(ch: str) -> bool:
    if ch in _ALWAYS_REPLACE:
        return True
    if ch in _KEEP_FORMAT:
        return False
    return unicodedata.category(ch) in _REPLACE_CATEGORIES


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8", "surrogatepass"))


def _truncate(text: str, max_bytes: int) -> str:
    """Cut ``text`` at a code-point boundary to at most ``max_bytes`` UTF-8 bytes; a cut text
    has its trailing dots and spaces stripped again ("_" when nothing is left)."""
    if _utf8_len(text) <= max_bytes:
        return text or "_"
    if max_bytes < 1:  # pragma: no cover - suffixes and extensions are far below the cap
        return "_"
    text = text.encode("utf-8")[:max_bytes].decode("utf-8", "ignore")
    text = unicodedata.normalize("NFC", text)
    while _utf8_len(text) > max_bytes:  # pragma: no cover - NFC of an NFC prefix
        text = text[:-1]
    text = text.rstrip(". ")
    return text or "_"


def _split_ext(name: str) -> tuple[str, str]:
    """``os.path.splitext`` with the extension kept only if it is at most
    ``MAX_EXTENSION_BYTES`` UTF-8 bytes (dot included)."""
    stem, ext = os.path.splitext(name)
    if not ext or _utf8_len(ext) > MAX_EXTENSION_BYTES:
        return name, ""
    return stem, ext


def sanitize_component(name: str, /) -> str:
    """One safe path component for a raw Drive name (DESIGN §10.2 steps 1-7; idempotent)."""
    text = unicodedata.normalize("NFC", name)
    text = "".join("_" if _replace_char(ch) else ch for ch in text)
    text = text.rstrip(". ")
    if text.startswith("."):
        text = "_" + text[1:]
    if not text:
        text = "_"
    if _utf8_len(text) > MAX_NAME_BYTES:
        stem, ext = _split_ext(text)
        stem = _truncate(stem, MAX_NAME_BYTES - _utf8_len(ext))
        text = stem + ext
    return text


def collision_key(name: str, /) -> str:
    """``NFC(casefold(NFC(name)))``: two names with equal keys cannot coexist on APFS."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).casefold())


def _suffix(file_id: str, tier: int) -> str:
    if tier == 0:
        return file_id[:SHORT_ID_LEN]
    if tier == 1:
        return file_id
    if tier <= _NUMBERED_TIERS:
        return f"{file_id}_{tier - 1}"
    digest = hashlib.sha256(file_id.encode("utf-8")).hexdigest()
    width = min(len(digest), 8 + 4 * (tier - _NUMBERED_TIERS - 1))
    return f"{file_id}_{digest[:width]}"


def with_suffix(base: str, suffix: str) -> str:
    """``stem + "__" + suffix + ext`` (extension split as in §10.2 step 6), with the stem
    truncated so the result is at most ``MAX_NAME_BYTES`` bytes."""
    stem, ext = _split_ext(base)
    tail = "__" + suffix + ext
    return _truncate(stem, MAX_NAME_BYTES - _utf8_len(tail)) + tail


def _append_suffix(base: str, suffix: str) -> str:
    """``base + "__" + suffix`` with no extension handling (root dirs, §10.1)."""
    tail = "__" + suffix
    return _truncate(base, MAX_NAME_BYTES - _utf8_len(tail)) + tail


def _groups(names: dict[str, str]) -> list[list[str]]:
    by_key: defaultdict[str, list[str]] = defaultdict(list)
    for file_id in sorted(names):
        by_key[collision_key(names[file_id])].append(file_id)
    return [ids for ids in by_key.values() if len(ids) > 1]


def _resolve(
    entries: Sequence[tuple[str, str]],
    make: Callable[[str, str], str],
    *,
    suffix_all: bool,
) -> dict[str, str]:
    """Shared step-8 loop. ``suffix_all`` starts every entry at tier 0 (root dirs); otherwise
    only the members of colliding groups do (children of one folder)."""
    base: dict[str, str] = {}
    for file_id, raw in sorted(entries):
        base[file_id] = sanitize_component(raw)
    tier: dict[str, int] = {}
    names = dict(base)
    if suffix_all:
        start: list[str] = list(base)
    else:
        start = [file_id for group in _groups(base) for file_id in group]
    for file_id in start:
        tier[file_id] = 0
        names[file_id] = make(base[file_id], _suffix(file_id, 0))
    for _ in range(_MAX_ROUNDS):
        colliding = _groups(names)
        if not colliding:
            return names
        for group in colliding:
            for file_id in group:
                if file_id in tier:
                    tier[file_id] += 1
                    names[file_id] = make(base[file_id], _suffix(file_id, tier[file_id]))
    raise RuntimeError("could not assign unique names")  # pragma: no cover - ids are unique


def assign_names(entries: Sequence[tuple[str, str]], /) -> dict[str, str]:
    """Final names for the named children of ONE folder: ``{file_id: name}`` (DESIGN §10.2
    step 8). Every member of a colliding group gets ``__<id[:8]>`` before its extension;
    re-checks escalate suffixed members to ``__<full id>`` and then ``__<id>_<n>`` until the
    folder is unique. Unsuffixed names never change."""
    return _resolve(entries, with_suffix, suffix_all=False)


def assign_root_dirs(roots: Sequence[tuple[str, str]], /) -> dict[str, str]:
    """``{root_id: dir_name}`` for every root of a command (DESIGN §10.1): normally
    ``<sanitized name>__<id[:8]>`` (appended, no extension handling); colliding groups use the
    full id, re-checked until unique. Independent of the order of ``roots``."""
    return _resolve(roots, _append_suffix, suffix_all=True)
