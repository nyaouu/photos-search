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
from typing import Any, Final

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
    "Admission",
    "ByteBudget",
    "HostController",
    "PacingConfig",
    "RedirectRefused",
    "RequestBudget",
    "Reservation",
    "RetryBudget",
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
# Per-host-class pacing, AIMD concurrency and breaker (docs/tiered/DESIGN.md §7-8, ADR-042/045)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PacingConfig:
    rate_per_s: float
    burst: int
    start: int
    max_limit: int
    jitter: float = 0.25
    increase_after: int = 20
    wait_on_block_s: float = 0.0
    byte_rate: float = 0.0
    """Bytes per second (0 = no byte-rate cap)."""
    fail_streak: int = 0
    """Open the breaker after this many item failures in a row (0 = off; THUMB uses 5)."""
    fail_ratio: float = 0.0
    """... or when failures exceed this share of at least ``fail_min_attempts`` (0 = off)."""
    fail_min_attempts: int = 20


class Admission:
    """One admitted request of a ``HostController`` (``finish`` exactly once)."""

    __slots__ = ("_done", "probe")

    def __init__(self, probe: bool) -> None:
        self.probe = probe
        self._done = False


class HostController:
    """Admission control for one host class.

    ``admit(cancel)`` blocks (in ``POLL_S`` slices, cancel-aware) until: the class breaker allows
    it (or this caller is the single wait-on-block probe), any class-wide pause set by another
    thread is over, the AIMD limit has room, and a token is available (plus jitter when it had
    to wait). ``finish(admission, ok=...)`` releases the slot. Outcome hooks: ``on_healthy``
    (AIMD increase), ``on_rate_limited`` (multiplicative decrease + class pause), and the item
    failure counters for the THUMB failure breaker. Breaker trips go through ``trip``.
    """

    def __init__(
        self,
        name: str,
        config: PacingConfig,
        breaker: Any,
        *,
        rng: random.Random,
        wait: Callable[[float], None],
        max_pause_s: float,
        clock: Callable[[], float] = time.monotonic,
        on_event: Callable[[str, str, str], None] | None = None,
        global_breaker: Any = None,
    ) -> None:
        if config.start < 1 or config.max_limit < config.start:
            raise ValueError("pacing start must be >= 1 and <= max_limit")
        self.name = name
        self._cfg = config
        self._breaker = breaker
        self._rng = rng
        self._wait = wait
        self._max_pause = max_pause_s
        self._clock = clock
        self._on_event = on_event
        self._global = global_breaker
        self._bucket = TokenBucket(config.rate_per_s, config.burst, clock=clock)
        self._cond = threading.Condition()
        self._limit = config.start
        self._in_flight = 0
        self._healthy = 0
        self._pause_until = 0.0
        self._pause_owner: int | None = None
        # wait-on-block state: "closed" -> "waiting" -> "probing" -> "closed" | "failed"
        self._block_state = "closed"
        self._opened_at = 0.0
        self._waited = False
        self._fail_streak = 0
        self._fail_n = 0
        self._attempts = 0
        self._byte_bucket = (
            TokenBucket(config.byte_rate, max(1, int(config.byte_rate)), clock=clock)
            if config.byte_rate > 0
            else None
        )

    # -- introspection -------------------------------------------------------------------------

    @property
    def limit(self) -> int:
        with self._cond:
            return self._limit

    @property
    def in_flight(self) -> int:
        with self._cond:
            return self._in_flight

    @property
    def breaker(self) -> Any:
        return self._breaker

    @property
    def rate(self) -> float:
        return self._bucket._rate

    # -- admission -------------------------------------------------------------------------------

    def _check_cancel(self, cancel: threading.Event | None) -> None:
        if cancel is not None and cancel.is_set():
            raise DriveCancelled()

    def _sleep_slice(self, seconds: float, cancel: threading.Event | None) -> None:
        seconds = min(max(seconds, 0.0), POLL_S)
        if cancel is None:
            time.sleep(seconds)
        elif cancel.wait(seconds):
            raise DriveCancelled()

    def _breaker_gate(self, cancel: threading.Event | None) -> bool:
        """Return True when this caller is the probe. Raise ``DriveCircuitOpen`` when open."""
        while True:
            self._check_cancel(cancel)
            err = self._breaker.error
            if err is None:
                return False
            remaining = 0.0
            with self._cond:
                state = self._block_state
                if state == "closed":
                    if self._cfg.wait_on_block_s <= 0 or self._waited:
                        self._block_state = "failed"
                        state = "failed"
                    else:
                        self._block_state = "waiting"
                        self._waited = True
                        self._opened_at = self._clock()
                        state = "waiting"
                        if self._on_event:
                            self._on_event(self.name, "wait", str(err.reason))
                if state == "failed":
                    self._breaker.check()  # raises DriveCircuitOpen
                    return False  # pragma: no cover - check() raised
                if state == "waiting":
                    remaining = self._opened_at + self._cfg.wait_on_block_s - self._clock()
                    if remaining <= 0:
                        self._block_state = "probing"
                        return True  # this caller is the single probe
            if state == "waiting":
                self._sleep_slice(remaining, cancel)
                continue
            # probing: everyone else waits for the outcome
            self._sleep_slice(POLL_S, cancel)

    def admit(self, cancel: threading.Event | None = None) -> Admission:
        probe = self._breaker_gate(cancel)
        me = threading.get_ident()
        with self._cond:
            pause = self._pause_until - self._clock()
            owner = self._pause_owner
        if pause > 0 and owner != me:
            self._wait(min(pause, self._max_pause))
        with self._cond:
            while self._in_flight >= self._limit and not probe:
                self._check_cancel(cancel)
                self._cond.wait(POLL_S)
            self._in_flight += 1
        try:
            waited = False
            while True:
                self._check_cancel(cancel)
                wait = self._bucket.try_acquire()
                if wait <= 0.0:
                    break
                waited = True
                self._sleep_slice(wait, cancel)
            if waited and self._cfg.jitter > 0:
                extra = self._rng.uniform(0.0, self._cfg.jitter / self._bucket._rate)
                while extra > 0:
                    step = min(extra, POLL_S)
                    self._sleep_slice(step, cancel)
                    extra -= step
            # A block may have opened while this caller waited for a slot or a token: nothing
            # more may be sent to the class after its first hard block (review CR impl-1).
            if not probe:
                self._breaker.check()
            if self._global is not None:
                self._global.check()
        except BaseException:
            self._release()
            raise
        return Admission(probe)

    def _release(self) -> None:
        with self._cond:
            self._in_flight = max(0, self._in_flight - 1)
            self._cond.notify_all()

    def finish(self, admission: Admission, *, ok: bool) -> None:
        if admission._done:
            return
        admission._done = True
        self._release()
        if admission.probe:
            if ok:
                self._breaker.reset()  # before leaving "probing", so no waiter sees open+closed
            with self._cond:
                if ok:
                    self._block_state = "closed"
                    self._limit = 1
                    self._healthy = 0
                    self._bucket = TokenBucket(
                        max(0.01, self._bucket._rate / 2),
                        max(1, int(self._bucket._burst) // 2),
                        clock=self._clock,
                    )
                else:
                    self._block_state = "failed"
            if self._on_event:
                self._on_event(self.name, "probe_ok" if ok else "probe_failed", "")

    # -- outcomes --------------------------------------------------------------------------------

    def on_healthy(self) -> None:
        with self._cond:
            self._healthy += 1
            if self._healthy >= self._cfg.increase_after and self._limit < self._cfg.max_limit:
                self._limit += 1
                self._healthy = 0
                self._cond.notify_all()

    def on_rate_limited(self, pause_s: float) -> None:
        """Multiplicative decrease and a class-wide pause of ``pause_s`` (capped)."""
        with self._cond:
            self._limit = max(1, self._limit // 2)
            self._healthy = 0
            until = self._clock() + min(max(pause_s, 0.0), self._max_pause)
            if until > self._pause_until:
                self._pause_until = until
                self._pause_owner = threading.get_ident()

    def trip(self, error: Any) -> bool:
        opened = bool(self._breaker.trip(error))
        if opened and self._on_event:
            self._on_event(self.name, "open", str(error.reason))
        return opened

    def note_item(self, *, failed: bool, error: Any = None) -> bool:
        """Count one item outcome for the failure breaker; True when it opened the breaker."""
        cfg = self._cfg
        if cfg.fail_streak <= 0 and cfg.fail_ratio <= 0:
            return False
        with self._cond:
            self._attempts += 1
            if failed:
                self._fail_streak += 1
                self._fail_n += 1
            else:
                self._fail_streak = 0
            streak = cfg.fail_streak > 0 and self._fail_streak >= cfg.fail_streak
            ratio = (
                cfg.fail_ratio > 0
                and self._attempts >= cfg.fail_min_attempts
                and self._fail_n / self._attempts > cfg.fail_ratio
            )
        if failed and error is not None and (streak or ratio):
            return self.trip(error)
        return False

    def throttle_bytes(self, n: int, cancel: threading.Event | None = None) -> None:
        """Byte-rate cap (MEDIA ``media_mbps``): wait until ``n`` more bytes are allowed."""
        bucket = self._byte_bucket
        if bucket is None or n <= 0:
            return
        need = float(n)
        while need > 0:
            self._check_cancel(cancel)
            take = min(need, bucket._burst)
            with bucket._lock:
                bucket._refill()
                if bucket._tokens >= take:
                    bucket._tokens -= take
                    need -= take
                    continue
                wait = (take - bucket._tokens) / bucket._rate
            self._sleep_slice(wait, cancel)


class RetryBudget:
    """Retries allowed per command across every request (DESIGN §7). ``try_spend`` is atomic."""

    def __init__(self, total: int) -> None:
        self._left = max(0, int(total))
        self._spent = 0
        self._lock = threading.Lock()

    def try_spend(self) -> bool:
        with self._lock:
            if self._left <= 0:
                return False
            self._left -= 1
            self._spent += 1
            return True

    @property
    def spent(self) -> int:
        with self._lock:
            return self._spent


class RequestBudget:
    """``--drive-max-requests``: a hard cap on HTTP requests per command (0 = unlimited)."""

    def __init__(self, total: int) -> None:
        self._total = max(0, int(total))
        self._used = 0
        self._lock = threading.Lock()

    def try_take(self) -> bool:
        with self._lock:
            if self._total and self._used >= self._total:
                return False
            self._used += 1
            return True

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def total(self) -> int:
        return self._total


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
