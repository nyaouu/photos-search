"""Tier 1 thumbnails (docs/tiered/DESIGN.md §5.2, §8, §9 T8; ADR-042, ADR-044, ADR-049):
``DriveClient.fetch_thumbnail`` and ``DriveSource.fetch_thumbnail`` against the respx
FakeDrive, with exact request counts per host class."""

from __future__ import annotations

import gzip
import io
import pickle
import threading
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import respx
from conftest import OWNER, draw_faces
from PIL import Image

from photos_search.sources.base import (
    API_KEY_HEADER,
    CapabilityUrl,
    DriveCircuitOpen,
    DriveError,
    DriveErrorReason,
    DriveSettings,
    FetchError,
    HostClass,
    RequestPurpose,
    ThumbHint,
)
from photos_search.sources.drive import DriveSource, resolve_link
from photos_search.sources.drive_client import DriveClient, thumbnail_url
from photos_search.sources.drive_names import assign_root_dirs
from photos_search.sources.drive_url import parse_drive_url

from . import (
    FAKE_KEY,
    THUMB_BASE,
    FakeDrive,
    drive_settings,
    fid,
    jpeg_bytes,
    make_client,
)

R = DriveErrorReason
ROOT = fid("1ThumbRoot")
FACE = (100, 100, 400, 400)


def img(w: int = 800, h: int = 600) -> Image.Image:
    return draw_faces((w, h), [(OWNER, (w // 8, h // 6, w // 2, h // 2))])


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as r:
        yield r


def fake_with(n: int = 1, behavior: str = "ok", **kw: object) -> FakeDrive:
    fake = FakeDrive()
    fake.folder(ROOT, "thumbs")
    for i in range(n):
        node = fake.image(fid(f"1Img{i:02d}"), f"img{i:02d}.jpg", ROOT, img(), **kw)  # type: ignore[arg-type]
        node.thumb_behavior = behavior
    return fake


def link(fake: FakeDrive, i: int = 0) -> CapabilityUrl:
    node = fake.nodes[fid(f"1Img{i:02d}")]
    return CapabilityUrl(node.to_json()["thumbnailLink"])


HINT = ThumbHint(800, 600, 0, requested_px=400)


def settings(**kw: object) -> DriveSettings:
    kw.setdefault("thumb_size", 400)
    return drive_settings(**kw)


def assert_no_key(requests: list[httpx.Request]) -> None:
    for r in requests:
        assert API_KEY_HEADER.lower() not in {k.lower() for k in r.headers}
        assert FAKE_KEY not in str(r.url)
        assert "cookie" not in {k.lower() for k in r.headers}
        assert "x-goog-drive-resource-keys" not in {k.lower() for k in r.headers}


# --------------------------------------------------------------------------------------------
# thumbnail_url (ADR-049)
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (f"{THUMB_BASE}tok=s220", f"{THUMB_BASE}tok=s400"),
        (f"{THUMB_BASE}tok=w400-h300-p", f"{THUMB_BASE}tok=s400"),
        (f"{THUMB_BASE}tok=s220-c", f"{THUMB_BASE}tok=s400"),
        (f"{THUMB_BASE}tok", f"{THUMB_BASE}tok=s400"),
        (
            "  https://LH6.googleusercontent.com/a/b=s1  ",
            "https://lh6.googleusercontent.com/a/b=s400",
        ),
        (
            "https://lh3.googleusercontent.com:443/t=s9",
            "https://lh3.googleusercontent.com/t=s400",
        ),
    ],
)
def test_thumbnail_url_rewrites_only_the_trailing_suffix(given: str, expected: str) -> None:
    assert str(thumbnail_url(given, 400)) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "http://lh3.googleusercontent.com/t=s220",
        "https://lh3.googleusercontent.com:8443/t=s220",
        "https://user:pw@lh3.googleusercontent.com/t=s220",
        "https://lh3.googleusercontent.com/t=s220#frag",
        "https://drive-thirdparty.googleusercontent.com/t=s220",
        "https://doc-0s-1c-docs.googleusercontent.com/t=s220",
        "https://lh123.googleusercontent.com/t=s220",
        "https://lh3.googleusercontent.com.evil.example/t=s220",
        "https://evil.example/lh3.googleusercontent.com/t=s220",
        "https://www.googleapis.com/drive/v3/files/x=s220",
        "not a url at all",
        "https://",
    ],
)
def test_thumbnail_links_outside_the_allow_list_are_never_fetched(
    router: respx.MockRouter, bad: str
) -> None:
    fake = fake_with().install(router)
    client, _ = make_client(settings())
    with pytest.raises(ValueError):
        thumbnail_url(bad, 400)
    with pytest.raises(DriveError) as info:
        client.fetch_thumbnail(CapabilityUrl(bad), hint=HINT)
    assert info.value.reason is R.BAD_THUMBNAIL
    assert fake.all_requests == []
    assert "googleusercontent" not in info.value.message and "evil" not in info.value.message


def test_fetch_thumbnail_requires_a_capability_url(router: respx.MockRouter) -> None:
    fake_with().install(router)
    client, _ = make_client(settings())
    with pytest.raises(TypeError):
        client.fetch_thumbnail(f"{THUMB_BASE}x=s220", hint=HINT)  # type: ignore[arg-type]


def test_capability_url_is_masked_and_not_picklable() -> None:
    url = CapabilityUrl(f"{THUMB_BASE}CANARY=s220")
    assert "CANARY" not in repr(url) and "CANARY" not in str(url) and "CANARY" not in f"{url}"
    with pytest.raises(TypeError):
        pickle.dumps(url)
    import copy

    assert copy.deepcopy(url) is url and copy.copy(url) is url
    assert url == CapabilityUrl(f"  {THUMB_BASE}CANARY=s220 ") and hash(url)
    with pytest.raises(ValueError):
        CapabilityUrl("   ")


# --------------------------------------------------------------------------------------------
# DriveClient.fetch_thumbnail
# --------------------------------------------------------------------------------------------


def test_ok_thumbnail_is_sized_like_google_and_sent_without_the_key(
    router: respx.MockRouter,
) -> None:
    fake = fake_with().install(router)
    client, _ = make_client(settings())
    with client.fetch_thumbnail(link(fake), hint=HINT) as blob:
        assert blob.thumb == HINT
        with Image.open(io.BytesIO(blob.data)) as im:
            assert im.size == (400, 300)
    assert fake.counts() == {"list": 0, "get": 0, "media": 0, "thumb": 1}
    (req,) = fake.thumb_requests
    assert str(req.url).endswith("=s400") and req.method == "GET"
    assert req.headers["accept"] == "image/*"
    assert_no_key(fake.thumb_requests)
    led = client.ledger.entries()
    assert [(e.host, e.purpose, e.status, e.outcome) for e in led] == [
        (HostClass.THUMB, RequestPurpose.THUMBNAIL, 200, "ok")
    ]
    assert client.byte_budget.used == 0  # released with the blob


def test_original_smaller_than_the_requested_size(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "r")
    fake.image(fid("1Img00"), "small.jpg", ROOT, img(360, 240))
    fake.install(router)
    client, _ = make_client(settings())
    blob = client.fetch_thumbnail(link(fake), hint=ThumbHint(360, 240, 0, 400))
    with blob, Image.open(io.BytesIO(blob.data)) as im:
        assert im.size == (360, 240)  # Google never upscales past the original


@pytest.mark.parametrize(
    ("behavior", "reason"),
    [
        ("missing", R.THUMBNAIL_UNAVAILABLE),
        ("expired_403", R.THUMBNAIL_UNAVAILABLE),
        ("not_image", R.BAD_THUMBNAIL),
    ],
)
def test_item_failures_are_not_retried_and_do_not_block(
    router: respx.MockRouter, behavior: str, reason: DriveErrorReason
) -> None:
    fake = fake_with(behavior=behavior).install(router)
    client, clock = make_client(settings())
    with pytest.raises(DriveError) as info:
        client.fetch_thumbnail(link(fake), hint=HINT)
    assert info.value.reason is reason
    assert fake.counts()["thumb"] == 1 and clock.sleeps == []
    assert not client.breaker_for(HostClass.THUMB).is_open and not client.breaker.is_open


@pytest.mark.parametrize(
    ("status", "ctype", "body"),
    [
        (200, "text/html; charset=utf-8", b"<html><body>Nothing to see</body></html>"),
        (200, "text/plain", jpeg_bytes(img())),
        (200, "image/svg+xml", b"<svg xmlns='http://www.w3.org/2000/svg'/>"),
        (200, "image/tiff", b"II*\x00" + b"\x00" * 64),
        (200, "image/jpeg", b""),
        (400, "text/plain", b"bad request"),
    ],
)
def test_bad_thumbnail_responses(
    router: respx.MockRouter, status: int, ctype: str, body: bytes
) -> None:
    fake = fake_with().install(router)
    fake.fail(
        "thumb",
        fid("1Img00"),
        httpx.Response(status, content=body, headers={"content-type": ctype}),
    )
    client, _ = make_client(settings())
    with pytest.raises(DriveError) as info:
        client.fetch_thumbnail(link(fake), hint=HINT)
    assert info.value.reason is R.BAD_THUMBNAIL
    assert fake.counts()["thumb"] == 1
    assert not client.breaker.is_open


def test_encoded_or_oversized_thumbnails_are_refused(router: respx.MockRouter) -> None:
    fake = fake_with().install(router)
    big = b"\xff\xd8\xff" + b"\x00" * (1024 * 1024 + 10)
    gz = gzip.compress(jpeg_bytes(img()))
    fake.fail(
        "thumb",
        fid("1Img00"),
        httpx.Response(
            200, content=gz, headers={"content-type": "image/jpeg", "content-encoding": "gzip"}
        ),
        httpx.Response(200, content=big, headers={"content-type": "image/jpeg"}),
    )
    client, _ = make_client(settings(max_thumb_mb=1))
    for _ in range(2):
        with pytest.raises(DriveError) as info:
            client.fetch_thumbnail(link(fake), hint=HINT)
        assert info.value.reason is R.BAD_THUMBNAIL
    assert fake.counts()["thumb"] == 2


def test_thumbnail_redirect_without_a_location_is_refused(router: respx.MockRouter) -> None:
    fake = fake_with().install(router)
    fake.fail("thumb", fid("1Img00"), httpx.Response(302))
    client, _ = make_client(settings())
    with pytest.raises(DriveError) as info:
        client.fetch_thumbnail(link(fake), hint=HINT)
    assert info.value.reason is R.BAD_THUMBNAIL
    assert fake.counts()["thumb"] == 1


@pytest.mark.parametrize("behavior", ["html_block_200", "html_block_403", "sorry_redirect"])
def test_hard_block_opens_only_the_thumb_breaker_and_stops_thumb_traffic(
    router: respx.MockRouter, behavior: str
) -> None:
    fake = fake_with(n=3, behavior=behavior).install(router)
    client, clock = make_client(settings())
    with pytest.raises(DriveError) as info:
        client.fetch_thumbnail(link(fake, 0), hint=HINT)
    assert info.value.reason is R.AUTOMATED_TRAFFIC
    assert not isinstance(info.value, DriveCircuitOpen)
    thumb = client.breaker_for(HostClass.THUMB)
    assert thumb.is_open and thumb.error is info.value
    assert not client.breaker_for(HostClass.API).is_open
    assert not client.breaker_for(HostClass.MEDIA).is_open
    assert client.breaker.global_error is None
    assert client.breaker.error is info.value  # "did Google stop us?" sees the THUMB block
    for i in (1, 2):
        with pytest.raises(DriveCircuitOpen):
            client.fetch_thumbnail(link(fake, i), hint=HINT)
    assert fake.counts() == {"list": 0, "get": 0, "media": 0, "thumb": 1}  # never retried
    assert clock.sleeps == []
    # API and MEDIA keep working: a THUMB block is not a Drive block.
    assert [p.files for p in client.list_children(ROOT)]
    with client.download_bytes(fid("1Img00"), expected_size=None, md5=None) as blob:
        assert blob.data.startswith(b"\xff\xd8")
    assert fake.counts() == {"list": 1, "get": 0, "media": 1, "thumb": 1}
    summary = client.ledger.summary()
    assert summary.blocks == 1 and summary.breaker_events == 1
    if behavior == "sorry_redirect":
        assert summary.by_purpose.get("hop") == 1  # recorded, never sent


def test_redirect_to_a_google_login_page_is_a_block(router: respx.MockRouter) -> None:
    fake = fake_with().install(router)
    fake.fail(
        "thumb",
        fid("1Img00"),
        httpx.Response(302, headers={"location": "https://accounts.google.com/ServiceLogin?x=1"}),
    )
    client, _ = make_client(settings())
    with pytest.raises(DriveError) as info:
        client.fetch_thumbnail(link(fake), hint=HINT)
    assert info.value.reason is R.AUTOMATED_TRAFFIC
    assert client.breaker_for(HostClass.THUMB).is_open
    assert fake.counts()["thumb"] == 1


@pytest.mark.parametrize(
    "location",
    [
        "https://evil.example/x",
        "https://doc-00-1c-docs.googleusercontent.com/x",
        "http://lh5.googleusercontent.com/x",
        "https://lh5.googleusercontent.com:444/x",
        "https://user@lh5.googleusercontent.com/x",
        "https://lh5.googleusercontent.com/x#frag",
    ],
)
def test_refused_thumbnail_hops_are_never_followed(router: respx.MockRouter, location: str) -> None:
    fake = fake_with().install(router)
    fake.fail("thumb", fid("1Img00"), httpx.Response(302, headers={"location": location}))
    client, _ = make_client(settings())
    with pytest.raises(DriveError) as info:
        client.fetch_thumbnail(link(fake), hint=HINT)
    assert info.value.reason is R.BAD_THUMBNAIL
    assert fake.counts()["thumb"] == 1
    assert not client.breaker_for(HostClass.THUMB).is_open


def test_allowed_redirect_is_followed_without_the_key(router: respx.MockRouter) -> None:
    fake = fake_with(behavior="redirect_ok").install(router)
    client, _ = make_client(settings())
    with client.fetch_thumbnail(link(fake), hint=HINT) as blob:
        assert blob.data.startswith(b"\xff\xd8")
    assert [r.url.host for r in fake.thumb_requests] == [
        "lh3.googleusercontent.com",
        "lh5.googleusercontent.com",
    ]
    assert_no_key(fake.thumb_requests)
    assert client.ledger.summary().by_purpose == {"hop": 1, "thumbnail": 1}


def test_too_many_thumbnail_redirects(router: respx.MockRouter) -> None:
    fake = fake_with().install(router)
    loop = httpx.Response(302, headers={"location": f"{THUMB_BASE}{fid('1Img00')}-g0=s400"})
    fake.fail("thumb", fid("1Img00"), *([loop] * 10))
    client, _ = make_client(settings())
    with pytest.raises(DriveError) as info:
        client.fetch_thumbnail(link(fake), hint=HINT)
    assert info.value.reason is R.BAD_THUMBNAIL
    assert fake.counts()["thumb"] == 6  # the request plus MAX_REDIRECTS hops


def test_server_errors_and_timeouts_are_retried_within_attempts(router: respx.MockRouter) -> None:
    fake = fake_with(n=2).install(router)
    fake.nodes[fid("1Img00")].thumb_behavior = "server_error"
    fake.nodes[fid("1Img01")].thumb_behavior = "timeout"
    client, clock = make_client(settings(max_attempts=3))
    with pytest.raises(DriveError) as info:
        client.fetch_thumbnail(link(fake, 0), hint=HINT)
    assert info.value.reason is R.SERVER_ERROR
    with pytest.raises(DriveError) as info2:
        client.fetch_thumbnail(link(fake, 1), hint=HINT)
    assert info2.value.reason is R.TIMEOUT
    assert fake.counts()["thumb"] == 6 and len(clock.sleeps) == 4
    assert client.retry_budget.spent == 4
    assert not client.breaker_for(HostClass.THUMB).is_open


def test_429_retry_after_pauses_and_halves_the_thumb_class(router: respx.MockRouter) -> None:
    fake = fake_with().install(router)
    fake.fail(
        "thumb",
        fid("1Img00"),
        httpx.Response(
            429, text="slow down", headers={"retry-after": "1", "content-type": "text/plain"}
        ),
    )
    client, clock = make_client(settings())
    ctl = client.controller(HostClass.THUMB)
    assert ctl.limit == 4
    with client.fetch_thumbnail(link(fake), hint=HINT):
        pass
    assert clock.sleeps == [1.0]
    assert ctl.limit == 2
    assert fake.counts()["thumb"] == 2
    assert client.ledger.summary().n_429 == 1


def test_thumb_failure_breaker_five_in_a_row(router: respx.MockRouter) -> None:
    fake = fake_with(n=8, behavior="missing").install(router)
    client, _ = make_client(settings())
    for i in range(5):
        with pytest.raises(DriveError) as info:
            client.fetch_thumbnail(link(fake, i), hint=HINT)
        assert not isinstance(info.value, DriveCircuitOpen)
    thumb = client.breaker_for(HostClass.THUMB)
    assert thumb.is_open and thumb.error is not None
    assert thumb.error.reason is R.THUMBNAIL_UNAVAILABLE
    for i in range(5, 8):
        with pytest.raises(DriveCircuitOpen):
            client.fetch_thumbnail(link(fake, i), hint=HINT)
    assert fake.counts()["thumb"] == 5
    assert not client.breaker_for(HostClass.MEDIA).is_open


def test_thumb_failure_streak_is_reset_by_a_success(router: respx.MockRouter) -> None:
    fake = fake_with(n=9, behavior="missing").install(router)
    fake.nodes[fid("1Img04")].thumb_behavior = "ok"
    client, _ = make_client(settings())
    for i in range(9):
        if i == 4:
            client.fetch_thumbnail(link(fake, i), hint=HINT).close()
            continue
        with pytest.raises(DriveError):
            client.fetch_thumbnail(link(fake, i), hint=HINT)
    assert not client.breaker_for(HostClass.THUMB).is_open
    assert fake.counts()["thumb"] == 9


def test_cancel_before_a_thumbnail_request(router: respx.MockRouter) -> None:
    fake = fake_with().install(router)
    cancel = threading.Event()
    cancel.set()
    client, _ = make_client(settings(), cancel=cancel)
    with pytest.raises(DriveError) as info:
        client.fetch_thumbnail(link(fake), hint=HINT)
    assert info.value.reason is R.CANCELLED
    assert fake.all_requests == []


# --------------------------------------------------------------------------------------------
# DriveSource.fetch_thumbnail: too small, orientation, T8 refresh
# --------------------------------------------------------------------------------------------


def source(
    router: respx.MockRouter, fake: FakeDrive, s: DriveSettings
) -> tuple[DriveSource, DriveClient]:
    fake.install(router)
    client, _ = make_client(s)
    lnk = parse_drive_url(ROOT)
    meta = resolve_link(client, lnk)
    dirs = assign_root_dirs([(meta.id, meta.name)])
    src = DriveSource(lnk, client, s, root_meta=meta, dir_name=dirs[meta.id])
    list(src.discover())
    return src, client


def rec(src: DriveSource, i: int = 0):
    return src.items[f"drive:{fid(f'1Img{i:02d}')}"].thumb_record()


def test_source_thumbnail_ok_carries_the_hint(router: respx.MockRouter) -> None:
    fake = fake_with(rotation=2)
    src, _ = source(router, fake, settings(thumb_orientation="metadata"))
    fake.clear()
    with src.fetch_thumbnail(rec(src)) as blob:
        assert blob.thumb == ThumbHint(800, 600, 2, 400, "metadata")
    assert fake.counts() == {"list": 0, "get": 0, "media": 0, "thumb": 1}


def test_too_small_thumbnail_is_refused_before_caching(router: respx.MockRouter) -> None:
    fake = fake_with(n=6, behavior="too_small")
    src, client = source(router, fake, settings())
    fake.clear()
    with pytest.raises(FetchError) as info:
        src.fetch_thumbnail(rec(src))
    assert info.value.reason == "bad_thumbnail" and "thumb_too_small" in info.value.message
    assert src.take_failures([rec(src).path.as_posix()])  # recorded once
    assert src.take_failures([str(rec(src).path)]) == {}
    # ... and it counts toward the THUMB failure breaker (5 in a row).
    for i in range(1, 5):
        with pytest.raises(FetchError):
            src.fetch_thumbnail(rec(src, i))
    assert client.breaker_for(HostClass.THUMB).is_open
    with pytest.raises(FetchError) as info2:
        src.fetch_thumbnail(rec(src, 5))
    assert info2.value.suppressed
    assert fake.counts()["thumb"] == 5


def test_missing_link_fails_without_a_request(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "r")
    fake.image(fid("1Img00"), "a.jpg", ROOT, img(), thumb=False)
    src, _ = source(router, fake, settings())
    fake.clear()
    with pytest.raises(FetchError) as info:
        src.fetch_thumbnail(rec(src))
    assert info.value.reason == "thumbnail_unavailable"
    assert fake.all_requests == []


@pytest.mark.parametrize("rotation", [0, 1, 2, 3])
def test_upright_thumbnails_pass_the_orientation_guard(
    router: respx.MockRouter, rotation: int
) -> None:
    """Google renders thumbnails upright (ADR-044 default): for an odd rotation the upright
    image is portrait while the metadata width/height are the stored landscape pixels."""
    upright = img(600, 800) if rotation % 2 else img()
    fake = FakeDrive()
    fake.folder(ROOT, "r")
    fake.image(fid("1Img00"), "a.jpg", ROOT, img(), rotation=rotation, thumb_image=upright)
    src, _ = source(router, fake, settings())
    src.fetch_thumbnail(rec(src)).close()


@pytest.mark.parametrize("rotation", [1, 3])
def test_raw_thumbnail_of_a_rotated_original_is_an_orientation_mismatch(
    router: respx.MockRouter, rotation: int
) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "r")
    fake.image(fid("1Img00"), "a.jpg", ROOT, img(), rotation=rotation)  # thumbnail not rotated
    src, _ = source(router, fake, settings())
    with pytest.raises(FetchError) as info:
        src.fetch_thumbnail(rec(src))
    assert info.value.reason == "bad_thumbnail"
    assert "orientation_mismatch" in info.value.message
    src2, _ = source(router, fake, settings(escalate_orientation_mismatch=False))
    src2.fetch_thumbnail(rec(src2)).close()


@pytest.mark.parametrize("rotation", [1, 3])
def test_metadata_orientation_mode_accepts_a_raw_thumbnail(
    router: respx.MockRouter, rotation: int
) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "r")
    fake.image(fid("1Img00"), "a.jpg", ROOT, img(), rotation=rotation)  # raw (not rotated)
    src, _ = source(router, fake, settings(thumb_orientation="metadata"))
    src.fetch_thumbnail(rec(src)).close()


def test_expired_link_refreshed_once_when_the_listing_is_old(router: respx.MockRouter) -> None:
    fake = fake_with(n=2)
    src, _ = source(router, fake, settings(thumb_refresh_after_s=0.0))
    fake.expire_thumb(fid("1Img00"))
    fake.clear()
    with src.fetch_thumbnail(rec(src, 0)):
        pass
    assert fake.counts() == {"list": 0, "get": 1, "media": 0, "thumb": 2}
    assert src.thumb_refreshes == 1
    refresh = [r for r in fake.requests if not r.url.path.endswith("/files")]
    assert refresh and refresh[0].url.params.get("alt") is None
    # The refreshed link is kept: a second fetch needs no refresh.
    fake.clear()
    src.fetch_thumbnail(rec(src, 0)).close()
    assert fake.counts() == {"list": 0, "get": 0, "media": 0, "thumb": 1}


def test_expired_link_is_not_refreshed_while_the_listing_is_fresh(
    router: respx.MockRouter,
) -> None:
    fake = fake_with()
    src, _ = source(router, fake, settings())  # thumb_refresh_after_s = 1800
    fake.expire_thumb(fid("1Img00"))
    fake.clear()
    with pytest.raises(FetchError) as info:
        src.fetch_thumbnail(rec(src))
    assert info.value.reason == "thumbnail_unavailable"
    assert fake.counts() == {"list": 0, "get": 0, "media": 0, "thumb": 1}
    assert src.thumb_refreshes == 0


def test_refresh_without_a_thumbnail_keeps_the_original_error(router: respx.MockRouter) -> None:
    fake = fake_with()
    src, _ = source(router, fake, settings(thumb_refresh_after_s=0.0))
    node = fake.nodes[fid("1Img00")]
    fake.expire_thumb(node.id)
    node.has_thumbnail = False
    fake.clear()
    with pytest.raises(FetchError) as info:
        src.fetch_thumbnail(rec(src))
    assert info.value.reason == "thumbnail_unavailable"
    assert fake.counts() == {"list": 0, "get": 1, "media": 0, "thumb": 1}


def test_blocked_thumb_class_never_spends_a_refresh(router: respx.MockRouter) -> None:
    fake = fake_with(n=2, behavior="html_block_200")
    src, _ = source(router, fake, settings(thumb_refresh_after_s=0.0))
    fake.clear()
    for i in range(2):
        with pytest.raises(FetchError) as info:
            src.fetch_thumbnail(rec(src, i))
        assert info.value.reason == "automated_traffic"
    assert fake.counts() == {"list": 0, "get": 0, "media": 0, "thumb": 1}
    assert src.fatal is not None and src.fatal.reason is R.AUTOMATED_TRAFFIC


def test_canary_link_never_appears_in_errors_or_reprs(
    router: respx.MockRouter, tmp_path: Path
) -> None:
    canary = "CANARYx7Qp2LmZ"
    fake = FakeDrive()
    fake.folder(ROOT, "r")
    node = fake.image(fid("1Img00"), "a.jpg", ROOT, img())
    node.thumb_link = f"https://lh3.googleusercontent.com/drive-storage/{canary}=s220"
    src, client = source(router, fake, settings())
    item = src.items[f"drive:{node.id}"]
    assert item.thumbnail_link is not None and canary in item.thumbnail_link.get_url()
    assert canary not in repr(item) and canary not in str(item)
    assert canary not in repr(src.items)
    with pytest.raises(FetchError) as info:
        src.fetch_thumbnail(item.thumb_record())  # the fake does not know the token: 404
    for text in (str(info.value), repr(info.value), info.value.message):
        assert canary not in text and "googleusercontent" not in text
    assert all(canary not in repr(e) for e in client.ledger.entries())
    del tmp_path


def test_orientation_mismatches_never_open_the_thumb_failure_breaker(
    router: respx.MockRouter,
) -> None:
    """Final review finding 1: a metadata/thumbnail disagreement escalates that file but must
    not count toward the THUMB failure breaker (it says nothing about the host's health)."""
    fake = fake_with(n=8, rotation=1)  # raw thumbnails of a quarter-turn original: mismatch
    src, client = source(router, fake, settings())
    fake.clear()
    for i in range(8):
        with pytest.raises(FetchError) as info:
            src.fetch_thumbnail(rec(src, i))
        assert info.value.reason == "bad_thumbnail"
    assert not client.breaker_for(HostClass.THUMB).is_open
    assert fake.counts()["thumb"] == 8
