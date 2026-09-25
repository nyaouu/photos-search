"""Name sanitizer, collision keys, per-folder names and root dirs (DESIGN §10)."""

from __future__ import annotations

import itertools
import random
import unicodedata

import pytest

from photos_search.imageio import IMAGE_EXTENSIONS
from photos_search.sources.base import (
    DRIVE_TEMP_NAME_RE,
    MAX_NAME_BYTES,
    AssignNamesFn,
    AssignRootDirsFn,
    CollisionKeyFn,
    SanitizeComponentFn,
)
from photos_search.sources.drive_names import (
    assign_names,
    assign_root_dirs,
    collision_key,
    sanitize_component,
    with_suffix,
)

_s: SanitizeComponentFn = sanitize_component
_c: CollisionKeyFn = collision_key
_a: AssignNamesFn = assign_names
_r: AssignRootDirsFn = assign_root_dirs

ZWJ = chr(0x200D)
ZWNJ = chr(0x200C)
RLO = chr(0x202E)
ACUTE = chr(0x0301)
E_ACUTE = chr(0x00E9)
THAI = "ทะเล"


def _check_invariants(name: str) -> None:
    assert name
    assert name not in (".", "..")
    assert not name.startswith(".")
    assert "/" not in name
    assert "\x00" not in name
    assert "\\" not in name
    assert len(name.encode("utf-8")) <= MAX_NAME_BYTES
    assert not name.endswith((".", " "))
    assert unicodedata.normalize("NFC", name) == name
    assert DRIVE_TEMP_NAME_RE.match(name) is None
    for ch in name:
        cat = unicodedata.category(ch)
        assert cat not in ("Cc", "Cs")
        assert cat != "Cf" or ch in (ZWJ, ZWNJ)
        assert ch not in (chr(0x2028), chr(0x2029))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a/b.jpg", "a_b.jpg"),
        ("..", "_"),
        (".", "_"),
        ("", "_"),
        ("...", "_"),
        (".hidden.jpg", "_hidden.jpg"),
        ("trip. ", "trip"),
        ("a\tb.jpg", "a_b.jpg"),
        ("a\\b.jpg", "a_b.jpg"),
        ("a\x00b.jpg", "a_b.jpg"),
        ("a\nb\rc.jpg", "a_b_c.jpg"),
        (f"{THAI} 2024.jpg", f"{THAI} 2024.jpg"),
        ("\U0001f389 party.JPG", "\U0001f389 party.JPG"),
        (f"\U0001f468{ZWJ}\U0001f469{ZWJ}\U0001f467 family.jpg", None),
        (f"cafe{ACUTE}.jpg", f"caf{E_ACUTE}.jpg"),
        (f"invoice{RLO}gpj.jpg", "invoice_gpj.jpg"),
        (f"a{chr(0x200B)}b{chr(0xFEFF)}c{chr(0xAD)}d.jpg", "a_b_c_d.jpg"),
        (f"x{chr(0x2028)}y{chr(0x2029)}.png", "x_y_.png"),
        ("time 10:30.jpg", "time 10:30.jpg"),
        ("  spaced  .jpg", "  spaced  .jpg"),
    ],
)
def test_sanitize_examples(raw: str, expected: str | None) -> None:
    out = sanitize_component(raw)
    assert out == (raw if expected is None else expected)
    _check_invariants(out)


def test_zwnj_kept() -> None:
    raw = f"a{ZWNJ}b.jpg"
    assert sanitize_component(raw) == raw


def test_lone_surrogate_replaced() -> None:
    assert sanitize_component("a\ud800b.jpg") == "a_b.jpg"


def test_emoji_tag_sequence_loses_tags() -> None:
    flag = "\U0001f3f4" + "".join(chr(0xE0000 + ord(c)) for c in "gbeng") + chr(0xE007F)
    assert sanitize_component(flag + ".jpg") == "\U0001f3f4" + "_" * 6 + ".jpg"


def test_long_thai_name_is_cut_at_code_point_keeping_extension() -> None:
    raw = THAI * 25 + ".jpg"  # 4 chars * 3 bytes * 25 = 300 bytes + .jpg
    out = sanitize_component(raw)
    assert out.endswith(".jpg")
    assert len(out.encode("utf-8")) <= MAX_NAME_BYTES
    assert out[:-4] == raw[: len(out) - 4]
    _check_invariants(out)


def test_long_name_with_long_extension_truncates_everything() -> None:
    raw = "a" * 250 + "." + "b" * 30
    out = sanitize_component(raw)
    assert len(out.encode()) == MAX_NAME_BYTES
    assert out == "a" * MAX_NAME_BYTES


def test_long_name_truncation_strips_trailing_dots_and_spaces() -> None:
    raw = "a" * 195 + "  ..." + "b" * 10 + ".jpg"
    out = sanitize_component(raw)
    assert out == "a" * 195 + ".jpg"


def test_image_suffix_is_preserved() -> None:
    for ext in IMAGE_EXTENSIONS:
        for stem in ("x", ".x", "a/b", THAI * 30, "trip. "):
            out = sanitize_component(stem + ext)
            assert out.endswith(ext)
            assert out.lower().endswith(ext.lower())


def test_sanitize_is_idempotent_on_random_strings() -> None:
    rng = random.Random(1234)
    pool = [
        "a",
        "Z",
        ".",
        " ",
        "/",
        "\\",
        "\x00",
        "\t",
        "\x85",
        ZWJ,
        ZWNJ,
        RLO,
        ACUTE,
        "e",
        THAI[0],
        THAI[1],
        "\U0001f389",
        chr(0xFEFF),
        chr(0x2028),
        ":",
        "_",
        ".jpg",
        ".JPEG",
        "\ud800",
    ]
    for _ in range(3000):
        raw = "".join(rng.choice(pool) for _ in range(rng.randint(0, 120)))
        once = sanitize_component(raw)
        _check_invariants(once)
        assert sanitize_component(once) == once


def test_collision_key() -> None:
    assert collision_key("Beach.JPG") == collision_key("beach.jpg")
    assert collision_key(f"cafe{ACUTE}") == collision_key(f"CAF{chr(0xC9)}")
    assert collision_key("Straße") == collision_key("STRASSE")
    j_caron = chr(0x01F0)  # casefold gives a non-NFC sequence
    key = collision_key(j_caron)
    assert unicodedata.normalize("NFC", key) == key


def test_assign_names_no_collision() -> None:
    assert assign_names([("1AAAAAAAAAAA", "a.jpg"), ("1BBBBBBBBBBB", "b.jpg")]) == {
        "1AAAAAAAAAAA": "a.jpg",
        "1BBBBBBBBBBB": "b.jpg",
    }
    assert assign_names([]) == {}


def test_assign_names_duplicates_every_member_gets_a_suffix() -> None:
    a, z = "1AbCdEfGhIjKlMn", "1ZyXwVuTsRqPoNm"
    assert assign_names([(a, "IMG_1.jpg"), (z, "IMG_1.jpg")]) == {
        a: "IMG_1__1AbCdEfG.jpg",
        z: "IMG_1__1ZyXwVuT.jpg",
    }


def test_assign_names_real_file_named_like_a_suffix_keeps_its_name() -> None:
    a, z, q = "1AbCdEfGhIjKlMn", "1ZyXwVuTsRqPoNm", "1QQQQQQQQQQQQQQ"
    entries = [(a, "IMG_1.jpg"), (z, "IMG_1.jpg"), (q, "IMG_1__1AbCdEfG.jpg")]
    expected = {
        a: f"IMG_1__{a}.jpg",
        z: "IMG_1__1ZyXwVuT.jpg",
        q: "IMG_1__1AbCdEfG.jpg",
    }
    for perm in itertools.permutations(entries):
        assert assign_names(list(perm)) == expected


def test_assign_names_case_collisions() -> None:
    a, b = "1AAAAAAAxxxxxx", "1BBBBBBBxxxxxx"
    assert assign_names([(a, "Beach.jpg"), (b, "beach.jpg")]) == {
        a: "Beach__1AAAAAAA.jpg",
        b: "beach__1BBBBBBB.jpg",
    }
    c, d = "1CCCCCCCxxxxxx", "1DDDDDDDxxxxxx"
    assert assign_names([(c, "Trip"), (d, "trip")]) == {c: "Trip__1CCCCCCC", d: "trip__1DDDDDDD"}


def test_assign_names_equal_prefixes_escalate_to_full_id() -> None:
    a, b = "1AAAAAAAaaaaaa", "1AAAAAAAbbbbbb"
    assert assign_names([(a, "x.jpg"), (b, "x.jpg")]) == {a: f"x__{a}.jpg", b: f"x__{b}.jpg"}


def test_assign_names_ids_differing_only_in_case_terminate_unique() -> None:
    a, b = "1abcdefghijklm", "1ABCDEFGHIJKLM"
    names = assign_names([(a, "x.jpg"), (b, "x.jpg")])
    assert collision_key(names[a]) != collision_key(names[b])
    assert all(n.endswith(".jpg") for n in names.values())


def test_assign_names_sanitizes_and_collides_after_sanitizing() -> None:
    a, b = "1AAAAAAAAAAAAA", "1BBBBBBBBBBBBB"
    names = assign_names([(a, "a/b.jpg"), (b, "a_b.jpg")])
    assert names == {a: "a_b__1AAAAAAA.jpg", b: "a_b__1BBBBBBB.jpg"}


def test_assign_names_nfc_nfd_collide() -> None:
    a, b = "1AAAAAAAAAAAAA", "1BBBBBBBBBBBBB"
    names = assign_names([(a, f"cafe{ACUTE}.jpg"), (b, f"caf{E_ACUTE}.jpg")])
    assert names[a] == f"caf{E_ACUTE}__1AAAAAAA.jpg"
    assert names[b] == f"caf{E_ACUTE}__1BBBBBBB.jpg"


def test_assign_names_order_independent_permutations() -> None:
    entries = [
        ("1AAAAAAAaaaaaa", "x.jpg"),
        ("1AAAAAAAbbbbbb", "X.JPG"),
        ("1CCCCCCCcccccc", "x__1AAAAAAA.jpg"),
        ("1DDDDDDDdddddd", f"\U0001f468{ZWJ}\U0001f469 x.jpg"),
        ("1EEEEEEEeeeeee", "y.jpg"),
    ]
    first = assign_names(entries)
    keys = {collision_key(n) for n in first.values()}
    assert len(keys) == len(entries)
    for perm in itertools.permutations(entries):
        assert assign_names(list(perm)) == first
    for name in first.values():
        _check_invariants(name)


def test_assign_names_long_names_stay_under_cap() -> None:
    a, b = "1AAAAAAAAAAAAA", "1BBBBBBBBBBBBB"
    raw = THAI * 25 + ".jpg"
    names = assign_names([(a, raw), (b, raw)])
    for name in names.values():
        assert len(name.encode()) <= MAX_NAME_BYTES
        assert name.endswith(".jpg")
        _check_invariants(name)
    assert names[a] != names[b]


def test_with_suffix_without_extension() -> None:
    assert with_suffix("Trip", "1CCCCCCC") == "Trip__1CCCCCCC"
    assert with_suffix("a.b.jpg", "X") == "a.b__X.jpg"


def test_assign_root_dirs() -> None:
    rid = "1XyZabcdEFghijk"
    assert assign_root_dirs([(rid, "Wedding / Day 1")]) == {rid: "Wedding _ Day 1__1XyZabcd"}
    assert assign_root_dirs([("1FILEidABCDEFG", "IMG_1.jpg")]) == {
        "1FILEidABCDEFG": "IMG_1.jpg__1FILEidA"
    }
    assert assign_root_dirs([]) == {}


def test_assign_root_dirs_collisions_use_full_id_and_are_order_independent() -> None:
    a, b, c = "1SAMEPREFaaaaa", "1SAMEPREFbbbbb", "1OTHERxxxxxxxx"
    roots = [(a, "Trip"), (b, "trip"), (c, "Trip")]
    expected = {a: f"Trip__{a}", b: f"trip__{b}", c: "Trip__1OTHERxx"}
    for perm in itertools.permutations(roots):
        assert assign_root_dirs(list(perm)) == expected


def test_assign_root_dirs_long_name() -> None:
    rid = "1LONGROOTidxxxx"
    out = assign_root_dirs([(rid, THAI * 40)])[rid]
    assert out.endswith("__1LONGROO")
    assert len(out.encode()) <= MAX_NAME_BYTES
    _check_invariants(out)
