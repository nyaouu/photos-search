"""Per-host-class breakers, hard blocks, budgets and --drive-wait-on-block in ``DriveClient``
(docs/tiered/DESIGN.md §7-8, ADR-042, ADR-045), with exact request counts per class."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import respx
from conftest import OWNER, draw_faces

from photos_search.sources.base import (
    CapabilityUrl,
    DriveCircuitOpen,
    DriveError,
    DriveErrorReason,
    HostClass,
    RequestPurpose,
    ThumbHint,
)
from photos_search.sources.drive_client import DriveClient

from . import (
    BLOCK_HTML,
    SORRY_URL,
    FakeDrive,
    drive_settings,
    error_response,
    fid,
    make_client,
)

R = DriveErrorReason
ROOT = fid("1BreakRoot")
IMG = draw_faces((800, 600), [(OWNER, (100, 100, 400, 400))])
HTML = {"content-type": "text/html; charset=UTF-8"}
HINT = ThumbHint(800, 600, 0, 400)


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as r:
        yield r


def fake_n(router: respx.MockRouter, n: int = 4) -> FakeDrive:
    fake = FakeDrive()
    fake.folder(ROOT, "r")
    for i in range(n):
        fake.image(fid(f"1F{i:02d}"), f"f{i:02d}.jpg", ROOT, IMG)
    return fake.install(router)


def ids(n: int) -> list[str]:
    return [fid(f"1F{i:02d}") for i in range(n)]


def link(fake: FakeDrive, i: int) -> CapabilityUrl:
    return CapabilityUrl(fake.nodes[fid(f"1F{i:02d}")].to_json()["thumbnailLink"])


def download(client: DriveClient, file_id: str) -> bytes:
    with client.download_bytes(file_id, expected_size=None, md5=None) as blob:
        return blob.data


# --------------------------------------------------------------------------------------------
# Hard blocks on MEDIA
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=BLOCK_HTML, headers=HTML),
        httpx.Response(403, content=BLOCK_HTML, headers=HTML),
        httpx.Response(302, headers={"location": SORRY_URL}),
        error_response(403, "error_403_download_quota.json"),
    ],
    ids=["html-200", "html-403", "sorry-redirect", "download-quota"],
)
def test_media_hard_block_is_never_retried_and_stops_media_only(
    router: respx.MockRouter, response: httpx.Response
) -> None:
    fake = fake_n(router)
    first = ids(4)[0]
    fake.fail("media", first, response)
    client, clock = make_client(drive_settings(thumb_size=400))
    with pytest.raises(DriveError) as info:
        download(client, first)
    reason = info.value.reason
    assert reason in (R.AUTOMATED_TRAFFIC, R.DOWNLOAD_QUOTA_EXCEEDED)
    assert clock.sleeps == []
    assert client.breaker_for(HostClass.MEDIA).is_open
    assert not client.breaker_for(HostClass.API).is_open
    assert not client.breaker_for(HostClass.THUMB).is_open
    assert client.breaker.global_error is None
    for fid_ in ids(4)[1:]:
        with pytest.raises(DriveCircuitOpen):
            download(client, fid_)
        with pytest.raises(DriveCircuitOpen):
            client.download_to(
                fid_, Path("/nonexistent/never-created"), expected_size=None, md5=None
            )
    assert fake.counts() == {"list": 0, "get": 0, "media": 1, "thumb": 0}
    # Listing, metadata and thumbnails keep working (ADR-038, ADR-042).
    list(client.list_children(ROOT))
    client.get_metadata(first)
    client.fetch_thumbnail(link(fake, 0), hint=HINT).close()
    assert fake.counts() == {"list": 1, "get": 1, "media": 1, "thumb": 1}
    assert client.ledger.summary().blocks == 1


def test_html_200_without_a_marker_on_api_is_a_bad_response(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    fake.fail("get", ROOT, httpx.Response(200, text="<html>portal</html>", headers=HTML))
    client, _ = make_client()
    with pytest.raises(DriveError) as info:
        client.get_metadata(ROOT)
    assert info.value.reason is R.BAD_RESPONSE
    assert not client.breaker.is_open
    assert fake.counts()["get"] == 1


def test_api_block_stops_media_too_but_not_thumbnails(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    fake.fail("list", ROOT, httpx.Response(403, content=BLOCK_HTML, headers=HTML))
    client, _ = make_client(drive_settings(thumb_size=400))
    with pytest.raises(DriveError) as info:
        list(client.list_children(ROOT))
    assert info.value.reason is R.AUTOMATED_TRAFFIC
    assert client.breaker_for(HostClass.API).is_open
    assert client.breaker_for(HostClass.MEDIA).is_open
    assert not client.breaker_for(HostClass.THUMB).is_open
    with pytest.raises(DriveCircuitOpen):
        client.get_metadata(ROOT)
    with pytest.raises(DriveCircuitOpen):
        download(client, ids(1)[0])
    client.fetch_thumbnail(link(fake, 0), hint=HINT).close()
    assert fake.counts() == {"list": 1, "get": 0, "media": 0, "thumb": 1}
    kinds = [e.kind for e in client.ledger.events()]
    assert kinds == ["open", "open"]  # api and media


def test_persistent_api_rate_limit_stops_media(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    fake.fail("get", ROOT, *[error_response(429, "error_429_rate_limit.json")] * 3)
    client, clock = make_client(drive_settings(max_attempts=3))
    with pytest.raises(DriveError) as info:
        client.get_metadata(ROOT)
    assert info.value.reason is R.RATE_LIMITED
    assert len(clock.sleeps) == 2
    assert client.breaker_for(HostClass.API).is_open
    assert client.breaker_for(HostClass.MEDIA).is_open
    with pytest.raises(DriveCircuitOpen):
        download(client, ids(1)[0])
    assert fake.counts() == {"list": 0, "get": 3, "media": 0, "thumb": 0}
    assert client.ledger.summary().n_429 == 3


def test_media_rate_limit_halves_media_and_pauses_the_class(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    first = ids(1)[0]
    fake.fail(
        "media", first, error_response(429, "error_429_rate_limit.json", {"retry-after": "3"})
    )
    client, clock = make_client(drive_settings(max_backoff_s=2.0))
    ctl = client.controller(HostClass.MEDIA)
    assert ctl.limit == 4
    assert download(client, first)
    assert clock.sleeps == [2.0]  # Retry-After capped by max_backoff_s
    assert ctl.limit == 2
    assert fake.counts()["media"] == 2


def test_aimd_limit_grows_after_healthy_responses(router: respx.MockRouter) -> None:
    fake_n(router)
    client, _ = make_client(drive_settings(aimd_increase_after=2, api_start=1, api_max=3))
    ctl = client.controller(HostClass.API)
    assert ctl.limit == 1
    for _ in range(4):
        client.get_metadata(ROOT)
    assert ctl.limit == 3
    for _ in range(4):
        client.get_metadata(ROOT)
    assert ctl.limit == 3


# --------------------------------------------------------------------------------------------
# Budgets
# --------------------------------------------------------------------------------------------


def test_retry_budget_exhaustion_raises_at_once(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    fake.fail("get", ROOT, *[error_response(503, "error_500_backend.json")] * 10)
    client, clock = make_client(drive_settings(max_attempts=5, retry_budget=1))
    with pytest.raises(DriveError) as info:
        client.get_metadata(ROOT)
    assert info.value.reason is R.SERVER_ERROR
    assert fake.counts()["get"] == 2 and len(clock.sleeps) == 1
    assert client.retry_budget.spent == 1
    with pytest.raises(DriveError):
        client.get_metadata(ROOT)
    assert fake.counts()["get"] == 3  # no retry left at all
    assert client.ledger.summary().retries == 1


def test_request_budget_is_exact_and_not_recorded_as_sent(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    client, _ = make_client(drive_settings(max_requests=3, thumb_size=400))
    client.get_metadata(ROOT)
    list(client.list_children(ROOT))
    client.fetch_thumbnail(link(fake, 0), hint=HINT).close()
    with pytest.raises(DriveError) as info:
        download(client, ids(1)[0])
    assert info.value.reason is R.REQUEST_BUDGET
    assert client.breaker.global_error is info.value  # stops every class
    with pytest.raises(DriveCircuitOpen):
        client.fetch_thumbnail(link(fake, 1), hint=HINT)
    with pytest.raises(DriveCircuitOpen):
        client.get_metadata(ROOT)
    assert len(fake.all_requests) == 3
    assert client.request_budget.used == 3
    assert client.ledger.count() == 3  # the refused request was never sent


def test_request_budget_counts_redirect_hops(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    for i in range(2):
        fake.nodes[fid(f"1F{i:02d}")].thumb_behavior = "redirect_ok"
    client, _ = make_client(drive_settings(max_requests=3, thumb_size=400))
    client.fetch_thumbnail(link(fake, 0), hint=HINT).close()  # 2 requests (request + hop)
    with pytest.raises(DriveError) as info:
        client.fetch_thumbnail(link(fake, 1), hint=HINT)  # 1 sent, the hop is refused
    assert info.value.reason is R.REQUEST_BUDGET
    assert len(fake.all_requests) == 3


def test_legacy_bucket_throttles_api_only(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    client, _ = make_client(drive_settings(rate_per_s=0.2, burst=1, thumb_size=400))
    t0 = time.monotonic()
    client.get_metadata(ROOT)  # the one API token
    for i in range(4):
        client.fetch_thumbnail(link(fake, i), hint=HINT).close()
        assert download(client, ids(4)[i])
    assert time.monotonic() - t0 < 2.0  # thumbnails and media never wait for the API bucket
    assert fake.counts() == {"list": 0, "get": 1, "media": 4, "thumb": 4}


# --------------------------------------------------------------------------------------------
# Ledger accuracy
# --------------------------------------------------------------------------------------------


def test_ledger_labels_purposes_and_records_the_sorry_hop_once(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    first = ids(1)[0]
    fake.fail("media", first, httpx.Response(302, headers={"location": SORRY_URL}))
    client, _ = make_client()
    client.get_metadata(ROOT, purpose=RequestPurpose.REFRESH)
    with pytest.raises(DriveError):
        download(client, first)
    rows = [(e.host, e.purpose, e.status, e.outcome) for e in client.ledger.entries()]
    # One record per request sent: the alt=media request answered 302 is the "hop" record;
    # the /sorry/ target itself is never requested.
    assert rows == [
        (HostClass.API, RequestPurpose.REFRESH, 200, "ok"),
        (HostClass.MEDIA, RequestPurpose.HOP, 302, "automated_traffic"),
    ]
    assert len(fake.all_requests) == 2


def test_cancelled_request_is_not_recorded(router: respx.MockRouter) -> None:
    import threading

    fake_n(router)
    cancel = threading.Event()
    client, _ = make_client(cancel=cancel)
    cancel.set()
    with pytest.raises(DriveError):
        client.get_metadata(ROOT)
    assert client.ledger.count() == 0


# --------------------------------------------------------------------------------------------
# --drive-wait-on-block (0.001 min = 60 ms)
# --------------------------------------------------------------------------------------------


def test_media_wait_on_block_probe_success_resumes_slowly(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    first, second, third = ids(3)
    fake.fail("media", first, httpx.Response(403, content=BLOCK_HTML, headers=HTML))
    client, _ = make_client(drive_settings(wait_on_block_min=0.001, media_rate=10.0))
    with pytest.raises(DriveError):
        download(client, first)
    assert client.breaker_for(HostClass.MEDIA).is_open
    t0 = time.monotonic()
    assert download(client, second)  # waits, then is the single probe
    assert time.monotonic() - t0 >= 0.05
    assert not client.breaker_for(HostClass.MEDIA).is_open
    ctl = client.controller(HostClass.MEDIA)
    assert ctl.limit == 1 and ctl.rate == pytest.approx(5.0)
    assert download(client, third)
    assert fake.counts()["media"] == 3
    assert [e.kind for e in client.ledger.events()] == ["open", "wait", "probe_ok"]


def test_media_probe_through_a_redirect_hop_succeeds(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    first, second = ids(2)
    fake.fail("media", first, httpx.Response(403, content=BLOCK_HTML, headers=HTML))
    router.get(url__regex=r"^https://doc-0s-media\.googleusercontent\.com/").mock(
        return_value=httpx.Response(200, content=b"\xff\xd8\xffprobe-bytes")
    )
    fake.fail(
        "media",
        second,
        httpx.Response(302, headers={"location": "https://doc-0s-media.googleusercontent.com/x"}),
    )
    client, _ = make_client(drive_settings(wait_on_block_min=0.001))
    with pytest.raises(DriveError):
        download(client, first)
    assert download(client, second) == b"\xff\xd8\xffprobe-bytes"
    assert not client.breaker_for(HostClass.MEDIA).is_open


def test_media_wait_on_block_failed_probe_stops_the_class(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    first, second, third = ids(3)
    block = httpx.Response(403, content=BLOCK_HTML, headers=HTML)
    fake.fail("media", first, block)
    fake.fail("media", second, httpx.Response(403, content=BLOCK_HTML, headers=HTML))
    client, _ = make_client(drive_settings(wait_on_block_min=0.001))
    with pytest.raises(DriveError):
        download(client, first)
    with pytest.raises(DriveError) as info:
        download(client, second)  # the probe: exactly one request, blocked again
    assert info.value.reason is R.AUTOMATED_TRAFFIC
    with pytest.raises(DriveCircuitOpen):
        download(client, third)
    assert fake.counts()["media"] == 2
    assert [e.kind for e in client.ledger.events()] == ["open", "wait", "probe_failed"]


def test_thumb_probe_never_sends_media(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    fake.nodes[fid("1F00")].thumb_behavior = "html_block_200"
    client, _ = make_client(drive_settings(wait_on_block_min=0.001, thumb_size=400))
    with pytest.raises(DriveError):
        client.fetch_thumbnail(link(fake, 0), hint=HINT)
    client.fetch_thumbnail(link(fake, 1), hint=HINT).close()  # the probe
    client.fetch_thumbnail(link(fake, 2), hint=HINT).close()
    assert fake.counts() == {"list": 0, "get": 0, "media": 0, "thumb": 3}
    assert client.controller(HostClass.THUMB).limit == 1
    assert not client.breaker_for(HostClass.MEDIA).is_open


def test_global_breaker_is_never_waited_on(router: respx.MockRouter) -> None:
    fake = fake_n(router)
    fake.fail("get", ROOT, error_response(400, "error_400_invalid_key.json"))
    client, _ = make_client(drive_settings(wait_on_block_min=0.001, thumb_size=400))
    with pytest.raises(DriveError) as info:
        client.get_metadata(ROOT)
    assert info.value.reason is R.INVALID_KEY
    for call in (
        lambda: download(client, ids(1)[0]),
        lambda: client.fetch_thumbnail(link(fake, 0), hint=HINT),
        lambda: client.get_metadata(ROOT),
    ):
        with pytest.raises(DriveCircuitOpen):
            call()
    assert len(fake.all_requests) == 1
