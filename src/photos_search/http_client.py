"""HTTP plumbing for the read-only Google Drive client (DESIGN §7.1, §7.2, §7.4).

- ``TokenBucket``: a shared, lock-protected request rate limit (every request and redirect hop
  takes one token).
- ``ByteBudget``: bounds the bytes of in-memory downloads that are in flight or waiting to be
  decoded.
- ``RetryPolicy``: Google's documented backoff ``min(2**n + U(0, 1 s), max_backoff)``, or the
  server's ``Retry-After`` (capped the same way) when it is present (ADR-031).
- ``next_hop_url``: validation of a manual redirect hop (https, default port, no userinfo,
  ``*.googleusercontent.com`` only). The API key is never sent on a hop.
- ``build_httpx_client``: the pooled ``httpx.Client`` with explicit timeouts, ``verify=True``,
  ``trust_env=False``, ``follow_redirects=False``, no cookies, and no API key in its defaults.

This module never reads or stores the API key.
"""

from __future__ import annotations

import email.utils
import logging
import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Final

import httpx

from photos_search.sources.base import (
    USER_AGENT_TEMPLATE,
    DriveCancelled,
    DriveSettings,
)

__all__ = [
    "ALLOWED_REDIRECT_DOMAIN",
    "MAX_REDIRECTS",
    "REDIRECT_STATUSES",
    "ByteBudget",
    "RedirectRefused",
    "Reservation",
    "RetryPolicy",
    "TokenBucket",
    "build_httpx_client",
    "is_allowed_redirect_host",
    "next_hop_url",
    "parse_retry_after",
]

POLL_S: Final = 0.1
"""Longest single wait slice of every blocking helper, so the cancel event is seen quickly."""

MAX_REDIRECTS: Final = 5
REDIRECT_STATUSES: Final[frozenset[int]] = frozenset({301, 302, 303, 307, 308})
ALLOWED_REDIRECT_DOMAIN: Final = "googleusercontent.com"
"""A redirect hop may go only to this host or one of its subdomains (``alt=media`` content)."""


# --------------------------------------------------------------------------------------------
# Rate limit
# --------------------------------------------------------------------------------------------


class TokenBucket:
    """Classic token bucket shared by all threads of one client.

    ``acquire(cancel)`` takes one token, waiting in slices of at most ``POLL_S`` seconds while
    polling ``cancel`` (``DriveCancelled`` when it is set).
    """

    def __init__(
        self,
        rate_per_s: float,
        burst: int,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate_per_s <= 0 or burst < 1:
            raise ValueError("rate_per_s must be > 0 and burst >= 1")
        self._rate = float(rate_per_s)
        self._burst = float(burst)
        self._clock = clock
        self._tokens = float(burst)
        self._stamp = clock()
        self._lock = threading.Lock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._stamp)
        self._stamp = now
        self._tokens = min(self._burst, self._tokens + elapsed * self._rate)

    def try_acquire(self) -> float:
        """Take a token if one is available and return 0.0; else return the seconds to wait."""
        with self._lock:
            self._refill()
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return 0.0
            return (1.0 - self._tokens) / self._rate

    def acquire(self, cancel: threading.Event | None = None) -> None:
        while True:
            if cancel is not None and cancel.is_set():
                raise DriveCancelled()
            wait = self.try_acquire()
            if wait <= 0.0:
                return
            wait = min(wait, POLL_S)
            if cancel is None:
                time.sleep(wait)
            elif cancel.wait(wait):
                raise DriveCancelled()


# --------------------------------------------------------------------------------------------
# Byte budget
# --------------------------------------------------------------------------------------------


class Reservation:
    """A reservation in a ``ByteBudget``. Calling it (or ``release()``) returns the bytes;
    idempotent. ``shrink(n)`` lowers the reservation to ``n`` bytes (never raises it)."""

    __slots__ = ("_budget", "_lock", "_n")

    def __init__(self, budget: ByteBudget, n: int) -> None:
        self._budget = budget
        self._n = n
        self._lock = threading.Lock()

    @property
    def size(self) -> int:
        return self._n

    def shrink(self, n: int) -> None:
        with self._lock:
            n = max(0, n)
            if n < self._n:
                self._budget._give_back(self._n - n)
                self._n = n

    def release(self) -> None:
        with self._lock:
            n, self._n = self._n, 0
        if n:
            self._budget._give_back(n)

    def __call__(self) -> None:
        self.release()


class ByteBudget:
    """Condition-based counter of in-flight bytes (DESIGN §7.4), served in FIFO order.

    Every ``reserve`` call takes a ticket; a waiter proceeds only when its ticket is at the head
    of the queue AND ``used + n <= total``. So a large reservation (an unknown size reserves
    ``max_file_bytes``) can never be starved by a stream of small ones. Waiting polls ``cancel``
    every ``POLL_S``; a cancelled waiter leaves the queue and wakes the others."""

    def __init__(self, total_bytes: int) -> None:
        if total_bytes < 1:
            raise ValueError("total_bytes must be >= 1")
        self._total = total_bytes
        self._used = 0
        self._cond = threading.Condition()
        self._queue: deque[int] = deque()
        self._next_ticket = 0

    @property
    def total(self) -> int:
        return self._total

    @property
    def used(self) -> int:
        with self._cond:
            return self._used

    def reserve(self, n: int, cancel: threading.Event | None = None) -> Reservation:
        n = max(0, int(n))
        if n > self._total:
            # Cannot happen with validated settings (max_file_mb <= inflight_mb); never deadlock.
            raise ValueError(f"reservation of {n} bytes exceeds the budget of {self._total}")
        with self._cond:
            ticket = self._next_ticket
            self._next_ticket += 1
            self._queue.append(ticket)
            try:
                while self._queue[0] != ticket or self._used + n > self._total:
                    if cancel is not None and cancel.is_set():
                        raise DriveCancelled()
                    self._cond.wait(POLL_S)
                if cancel is not None and cancel.is_set():
                    raise DriveCancelled()
                self._used += n
            finally:
                self._queue.remove(ticket)
                self._cond.notify_all()
        return Reservation(self, n)

    def _give_back(self, n: int) -> None:
        with self._cond:
            self._used = max(0, self._used - n)
            self._cond.notify_all()


# --------------------------------------------------------------------------------------------
# Retry policy
# --------------------------------------------------------------------------------------------


_DIGITS_RE: Final = re.compile(r"[0-9]+")


def parse_retry_after(value: str | None, *, now: float | None = None) -> float | None:
    """``Retry-After`` as seconds (delta-seconds or an HTTP date); None when absent/invalid."""
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        if _DIGITS_RE.fullmatch(value):  # ASCII only: "\u00b2".isdigit() is True
            return float(value)
        when = email.utils.parsedate_to_datetime(value)
        if when.tzinfo is None:
            return None
        current = time.time() if now is None else now
        return when.timestamp() - current
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Total tries and backoff cap (ADR-031). ``delay(n)`` is the wait before retry ``n``
    (0-based): ``min(2**n + U(0, 1), max_backoff_s)``, or ``min(max(retry_after, 0),
    max_backoff_s)`` when the server sent ``Retry-After``."""

    max_attempts: int = 5
    max_backoff_s: float = 32.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.max_backoff_s < 0:
            raise ValueError("max_backoff_s must be >= 0")

    def delay(
        self, retry_index: int, rng: random.Random, retry_after: float | None = None
    ) -> float:
        if retry_after is not None:
            return min(max(retry_after, 0.0), self.max_backoff_s)
        exp = 2.0 ** min(max(retry_index, 0), 30)
        return min(exp + rng.uniform(0.0, 1.0), self.max_backoff_s)


# --------------------------------------------------------------------------------------------
# Redirect hops
# --------------------------------------------------------------------------------------------


class RedirectRefused(ValueError):
    """A redirect ``Location`` that the client refuses to follow (message never has a URL)."""


def is_allowed_redirect_host(host: str) -> bool:
    host = host.lower().rstrip(".")
    return host == ALLOWED_REDIRECT_DOMAIN or host.endswith("." + ALLOWED_REDIRECT_DOMAIN)


def next_hop_url(response_url: httpx.URL, location: str | None) -> httpx.URL:
    """Resolve ``location`` against the response URL and validate the hop.

    Allowed: scheme ``https``, the default port, no userinfo, and a host equal to or ending in
    ``.googleusercontent.com``. Raises ``RedirectRefused`` otherwise.
    """
    if not location or not location.strip():
        raise RedirectRefused("redirect without a Location header")
    try:
        url = response_url.join(location.strip())
    except (httpx.InvalidURL, ValueError, TypeError) as exc:
        raise RedirectRefused("redirect to an invalid URL") from exc
    if url.scheme != "https":
        raise RedirectRefused("redirect to a non-https URL")
    if url.userinfo:
        raise RedirectRefused("redirect to a URL with user information")
    if url.port is not None and url.port != 443:
        raise RedirectRefused("redirect to a non-default port")
    if not is_allowed_redirect_host(url.host):
        raise RedirectRefused("redirect to a host outside googleusercontent.com")
    return url


# --------------------------------------------------------------------------------------------
# httpx client
# --------------------------------------------------------------------------------------------


def _no_cookies() -> CookieJar:
    """A cookie jar that never stores anything (no state is carried between requests). Passed
    to httpx as a ``CookieJar`` so the policy is kept (a ``Cookies`` wrapper would be copied)."""
    return CookieJar(policy=DefaultCookiePolicy(allowed_domains=[]))


def build_httpx_client(
    settings: DriveSettings,
    *,
    version: str,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Client:
    """The one pooled client of a command (DESIGN §7.1). The API key is NOT a default header;
    ``DriveClient`` adds it per request, only for ``www.googleapis.com``."""
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    n = settings.concurrency
    return httpx.Client(
        timeout=httpx.Timeout(settings.timeout_s, connect=settings.connect_timeout_s),
        limits=httpx.Limits(max_connections=n, max_keepalive_connections=n),
        follow_redirects=False,
        verify=True,
        trust_env=False,
        http2=False,
        cookies=_no_cookies(),
        headers={
            "User-Agent": USER_AGENT_TEMPLATE.format(version=version),
            "Accept": "application/json",
            # Only encodings the client inflates itself, capped (never br/zstd).
            "Accept-Encoding": "gzip",
        },
        transport=transport,
    )
