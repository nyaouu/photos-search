"""TokenBucket, ByteBudget, RetryPolicy, redirect validation and the httpx client factory."""

from __future__ import annotations

import email.utils
import logging
import random
import threading
import time

import httpx
import pytest

from photos_search.http_client import (
    ByteBudget,
    RedirectRefused,
    RetryPolicy,
    TokenBucket,
    build_httpx_client,
    is_allowed_redirect_host,
    next_hop_url,
    parse_retry_after,
)
from photos_search.sources.base import API_KEY_HEADER, DriveCancelled

from . import drive_settings

# -- TokenBucket -------------------------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_token_bucket_burst_then_refill() -> None:
    clock = FakeClock()
    bucket = TokenBucket(2.0, 3, clock=clock)
    assert [bucket.try_acquire() for _ in range(3)] == [0.0, 0.0, 0.0]
    wait = bucket.try_acquire()
    assert wait == pytest.approx(0.5)
    clock.now += 0.5
    assert bucket.try_acquire() == 0.0
    clock.now += 100
    assert [bucket.try_acquire() for _ in range(3)] == [0.0, 0.0, 0.0]  # capped at burst
    assert bucket.try_acquire() > 0


def test_token_bucket_acquire_waits_and_can_be_cancelled() -> None:
    bucket = TokenBucket(50.0, 1)
    bucket.acquire()
    bucket.acquire()  # no cancel event: plain sleep
    start = time.monotonic()
    bucket.acquire(threading.Event())  # waits ~20 ms for the next token
    assert time.monotonic() - start < 1.0
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(DriveCancelled):
        bucket.acquire(cancel)


def test_token_bucket_cancel_while_waiting() -> None:
    bucket = TokenBucket(0.1, 1)
    bucket.acquire()
    cancel = threading.Event()
    threading.Timer(0.05, cancel.set).start()
    with pytest.raises(DriveCancelled):
        bucket.acquire(cancel)


def test_token_bucket_validation() -> None:
    with pytest.raises(ValueError):
        TokenBucket(0, 1)
    with pytest.raises(ValueError):
        TokenBucket(1, 0)


# -- ByteBudget --------------------------------------------------------------------------------


def test_byte_budget_reserve_shrink_release() -> None:
    budget = ByteBudget(100)
    r = budget.reserve(60)
    assert budget.used == 60 and r.size == 60
    r.shrink(10)
    assert budget.used == 10
    r.shrink(50)  # never grows
    assert budget.used == 10
    r()
    r.release()  # idempotent
    assert budget.used == 0
    assert budget.total == 100


def test_byte_budget_waits_for_release() -> None:
    budget = ByteBudget(100)
    first = budget.reserve(80)
    got: list[int] = []

    def worker() -> None:
        got.append(budget.reserve(50).size)

    t = threading.Thread(target=worker)
    t.start()
    time.sleep(0.05)
    assert got == []
    first.release()
    t.join(2)
    assert got == [50]


def test_byte_budget_cancel_and_limits() -> None:
    budget = ByteBudget(10)
    budget.reserve(10)
    cancel = threading.Event()
    threading.Timer(0.05, cancel.set).start()
    with pytest.raises(DriveCancelled):
        budget.reserve(1, cancel)
    with pytest.raises(ValueError):
        budget.reserve(11)
    with pytest.raises(ValueError):
        ByteBudget(0)
    done = threading.Event()
    done.set()
    with pytest.raises(DriveCancelled):
        ByteBudget(5).reserve(1, done)


# -- RetryPolicy -------------------------------------------------------------------------------


def test_retry_policy_google_formula() -> None:
    policy = RetryPolicy(max_attempts=5, max_backoff_s=32.0)
    rng = random.Random(7)
    for n in range(8):
        d = policy.delay(n, rng)
        assert min(2**n, 32) <= d <= min(2**n + 1, 32)
    assert policy.delay(100, rng) == 32.0


def test_retry_policy_retry_after_capped() -> None:
    policy = RetryPolicy(max_attempts=5, max_backoff_s=10.0)
    rng = random.Random(0)
    assert policy.delay(0, rng, retry_after=3.0) == 3.0
    assert policy.delay(0, rng, retry_after=120.0) == 10.0
    assert policy.delay(0, rng, retry_after=-5.0) == 0.0


def test_retry_policy_validation() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(max_backoff_s=-1)


def test_parse_retry_after() -> None:
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("7") == 7.0
    assert parse_retry_after("soon") is None
    now = 1_000_000.0
    date = email.utils.formatdate(now + 30, usegmt=True)
    assert parse_retry_after(date, now=now) == pytest.approx(30, abs=1)
    assert parse_retry_after("Mon, 01 Jan 2024 00:00:00", now=now) is None  # no zone
    assert parse_retry_after(email.utils.formatdate(time.time() + 5, usegmt=True)) is not None


# -- Redirects ---------------------------------------------------------------------------------

BASE = httpx.URL("https://www.googleapis.com/drive/v3/files/abc?alt=media")


@pytest.mark.parametrize(
    "location",
    [
        "https://doc-0s-3k-docs.googleusercontent.com/docs/securesc/x?e=download",
        "https://googleusercontent.com/x",
        "https://LH3.GoogleUserContent.com/x",
        "https://a.googleusercontent.com:443/x",
    ],
)
def test_redirect_allowed(location: str) -> None:
    url = next_hop_url(BASE, location)
    assert url.scheme == "https"
    assert is_allowed_redirect_host(url.host)


@pytest.mark.parametrize(
    ("location", "why"),
    [
        (None, "Location"),
        ("  ", "Location"),
        ("http://a.googleusercontent.com/x", "non-https"),
        ("https://evil.example.com/x", "outside"),
        ("https://googleusercontent.com.evil.com/x", "outside"),
        ("https://evilgoogleusercontent.com/x", "outside"),
        ("https://user:pw@a.googleusercontent.com/x", "user information"),
        ("https://a.googleusercontent.com:8443/x", "port"),
        ("/drive/v3/files/abc?alt=media", "outside"),  # relative: resolved to googleapis
        ("ftp://a.googleusercontent.com/x", "non-https"),
        ("https://[::1/x", "invalid"),
    ],
)
def test_redirect_refused(location: str | None, why: str) -> None:
    with pytest.raises(RedirectRefused, match=why):
        next_hop_url(BASE, location)


def test_relative_redirect_is_resolved_against_response_url() -> None:
    base = httpx.URL("https://a.googleusercontent.com/one/two")
    assert str(next_hop_url(base, "../three?x=1")) == "https://a.googleusercontent.com/three?x=1"


# -- httpx client ------------------------------------------------------------------------------


def test_build_httpx_client_defaults(caplog: pytest.LogCaptureFixture) -> None:
    logging.getLogger("httpx").setLevel(logging.DEBUG)
    settings = drive_settings(timeout_s=12.0, concurrency=6)
    with build_httpx_client(settings, version="9.9") as client:
        assert client.follow_redirects is False
        assert client.trust_env is False
        assert client.headers["User-Agent"] == "photos-search/9.9"
        assert client.headers["Accept"] == "application/json"
        assert API_KEY_HEADER not in client.headers
        assert client.timeout.read == 12.0
        assert client.timeout.connect == 5.0
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("httpcore").level == logging.WARNING


def test_client_stores_no_response_cookies() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Set-Cookie": "sid=abc; Domain=googleapis.com"})

    with build_httpx_client(
        drive_settings(), version="1", transport=httpx.MockTransport(handler)
    ) as client:
        client.get("https://www.googleapis.com/drive/v3/files")
        assert len(client.cookies.jar) == 0
