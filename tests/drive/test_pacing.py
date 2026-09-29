"""http_client pacing primitives (docs/tiered/DESIGN.md §7-8, ADR-042, ADR-045): the token
bucket, ``HostController`` (bucket + jitter + AIMD + class pause + breaker gate with the
wait-on-block probe + failure-rate breaker + byte throttle), ``RetryBudget`` and
``RequestBudget``. A fake clock drives every wait, so nothing here really sleeps."""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest

import photos_search.http_client as hc
from photos_search.http_client import (
    POLL_S,
    HostController,
    PacingConfig,
    RequestBudget,
    RetryBudget,
    TokenBucket,
)
from photos_search.sources.base import (
    CircuitBreaker,
    DriveCancelled,
    DriveCircuitOpen,
    DriveError,
    DriveErrorReason,
    ErrorScope,
)

R = DriveErrorReason


@dataclass
class FakeTime:
    """Stands in for the ``time`` module inside ``http_client``: ``sleep`` advances the clock."""

    now: float = 1000.0
    sleeps: list[float] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def monotonic(self) -> float:
        with self.lock:
            return self.now

    def time(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        with self.lock:
            self.sleeps.append(seconds)
            self.now += seconds
        time.sleep(0.0005)  # let other threads run (no busy spin)

    def advance(self, seconds: float) -> None:
        with self.lock:
            self.now += seconds


@pytest.fixture
def ft(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeTime]:
    fake = FakeTime()
    monkeypatch.setattr(hc, "time", fake)
    yield fake


def run_error(reason: DriveErrorReason = R.AUTOMATED_TRAFFIC) -> DriveError:
    return DriveError(reason, scope=ErrorScope.RUN)


def controller(
    ft: FakeTime,
    *,
    breaker: CircuitBreaker | None = None,
    events: list[tuple[str, str, str]] | None = None,
    waits: list[float] | None = None,
    max_pause_s: float = 2.0,
    seed: int = 7,
    **cfg: Any,
) -> HostController:
    base: dict[str, Any] = {
        "rate_per_s": 100.0,
        "burst": 100,
        "start": 2,
        "max_limit": 4,
        "jitter": 0.0,
    }
    base.update(cfg)
    wait_list = waits if waits is not None else []

    def wait(s: float) -> None:
        wait_list.append(s)
        ft.advance(s)

    return HostController(
        "media",
        PacingConfig(**base),
        breaker if breaker is not None else CircuitBreaker(),
        rng=random.Random(seed),
        wait=wait,
        max_pause_s=max_pause_s,
        clock=ft.monotonic,
        on_event=(lambda h, k, r: events.append((h, k, r))) if events is not None else None,
    )


def in_thread(fn: Any) -> tuple[threading.Thread, dict[str, Any]]:
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:
            box["exc"] = exc

    t = threading.Thread(target=target, daemon=True)
    t.start()
    return t, box


# --------------------------------------------------------------------------------------------
# TokenBucket
# --------------------------------------------------------------------------------------------


def test_token_bucket_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        TokenBucket(0, 1)
    with pytest.raises(ValueError):
        TokenBucket(1.0, 0)


def test_token_bucket_burst_then_wait_then_refill(ft: FakeTime) -> None:
    bucket = TokenBucket(2.0, 2, clock=ft.monotonic)
    assert bucket.try_acquire() == 0.0
    assert bucket.try_acquire() == 0.0
    assert bucket.try_acquire() == pytest.approx(0.5)
    ft.advance(0.5)
    assert bucket.try_acquire() == 0.0
    ft.advance(100.0)  # refill is capped at the burst
    assert [bucket.try_acquire() for _ in range(3)][:2] == [0.0, 0.0]


def test_token_bucket_acquire_waits_in_poll_slices_and_honours_cancel(ft: FakeTime) -> None:
    bucket = TokenBucket(1.0, 1, clock=ft.monotonic)
    bucket.acquire()
    bucket.acquire()  # waits 1 s of fake time, in slices of at most POLL_S
    assert ft.sleeps and max(ft.sleeps) <= POLL_S + 1e-9
    assert sum(ft.sleeps) == pytest.approx(1.0)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(DriveCancelled):
        bucket.acquire(cancel)


def test_token_bucket_acquire_cancel_while_waiting(ft: FakeTime) -> None:
    del ft  # the real Event.wait is used when a cancel event is given
    bucket = TokenBucket(0.1, 1)
    bucket.acquire()
    cancel = threading.Event()
    threading.Timer(0.05, cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(DriveCancelled):
        bucket.acquire(cancel)
    assert time.monotonic() - t0 < 2.0


# --------------------------------------------------------------------------------------------
# HostController: admission, limit, AIMD, pauses, jitter
# --------------------------------------------------------------------------------------------


def test_pacing_config_start_and_max_are_checked(ft: FakeTime) -> None:
    with pytest.raises(ValueError):
        controller(ft, start=0)
    with pytest.raises(ValueError):
        controller(ft, start=5, max_limit=4)


def test_admit_counts_in_flight_and_finish_is_idempotent(ft: FakeTime) -> None:
    ctl = controller(ft)
    a = ctl.admit()
    b = ctl.admit()
    assert ctl.in_flight == 2 and ctl.limit == 2
    assert not a.probe
    ctl.finish(a, ok=True)
    ctl.finish(a, ok=True)  # second call is a no-op
    assert ctl.in_flight == 1
    ctl.finish(b, ok=False)
    assert ctl.in_flight == 0
    assert ctl.rate == 100.0
    assert isinstance(ctl.breaker, CircuitBreaker)


def test_admit_blocks_at_the_aimd_limit_until_a_slot_is_released(ft: FakeTime) -> None:
    del ft
    ctl = HostController(
        "api",
        PacingConfig(rate_per_s=100.0, burst=100, start=1, max_limit=1, jitter=0.0),
        CircuitBreaker(),
        rng=random.Random(1),
        wait=lambda s: None,
        max_pause_s=1.0,
    )
    first = ctl.admit()
    t, box = in_thread(ctl.admit)
    t.join(0.3)
    assert t.is_alive(), "the second request must wait for the only slot"
    ctl.finish(first, ok=True)
    t.join(5.0)
    assert not t.is_alive() and "value" in box
    assert ctl.in_flight == 1


def test_admit_waiting_for_a_slot_is_cancellable(ft: FakeTime) -> None:
    del ft
    ctl = HostController(
        "api",
        PacingConfig(rate_per_s=100.0, burst=100, start=1, max_limit=1, jitter=0.0),
        CircuitBreaker(),
        rng=random.Random(1),
        wait=lambda s: None,
        max_pause_s=1.0,
    )
    ctl.admit()
    cancel = threading.Event()
    t, box = in_thread(lambda: ctl.admit(cancel))
    time.sleep(0.05)
    cancel.set()
    t.join(5.0)
    assert isinstance(box.get("exc"), DriveCancelled)
    assert ctl.in_flight == 1  # the cancelled caller never took a slot


def test_aimd_additive_increase_capped_and_multiplicative_decrease(ft: FakeTime) -> None:
    ctl = controller(ft, start=1, max_limit=3, increase_after=3)
    for _ in range(2):
        ctl.on_healthy()
    assert ctl.limit == 1
    ctl.on_healthy()
    assert ctl.limit == 2
    for _ in range(3):
        ctl.on_healthy()
    assert ctl.limit == 3
    for _ in range(30):
        ctl.on_healthy()
    assert ctl.limit == 3  # capped by max
    ctl.on_rate_limited(0.0)
    assert ctl.limit == 1  # 3 // 2
    ctl.on_rate_limited(0.0)
    assert ctl.limit == 1  # never below 1
    # The healthy counter was reset by the decrease: 2 healthy responses are not enough.
    ctl.on_healthy()
    ctl.on_healthy()
    assert ctl.limit == 1
    ctl.on_healthy()
    assert ctl.limit == 2


def test_rate_limit_pauses_the_whole_class_except_the_caller(ft: FakeTime) -> None:
    waits: list[float] = []
    ctl = controller(ft, waits=waits, max_pause_s=2.0)
    ctl.on_rate_limited(5.0)  # capped at max_pause_s
    # The thread that saw the 429 waits through its own backoff, not the class pause.
    a = ctl.admit()
    assert waits == []
    ctl.finish(a, ok=True)
    t, box = in_thread(ctl.admit)
    t.join(5.0)
    assert "value" in box
    assert waits == [pytest.approx(2.0)]
    # After the pause is over nobody waits.
    ctl.finish(box["value"], ok=True)
    t2, box2 = in_thread(ctl.admit)
    t2.join(5.0)
    assert "value" in box2 and waits == [pytest.approx(2.0)]


def test_a_shorter_pause_never_shortens_a_longer_one(ft: FakeTime) -> None:
    waits: list[float] = []
    ctl = controller(ft, waits=waits, max_pause_s=10.0)
    ctl.on_rate_limited(4.0)
    ctl.on_rate_limited(1.0)
    t, box = in_thread(ctl.admit)
    t.join(5.0)
    assert "value" in box and waits == [pytest.approx(4.0)]


def test_jitter_only_when_the_request_had_to_wait_for_a_token(ft: FakeTime) -> None:
    ctl = controller(ft, rate_per_s=10.0, burst=1, jitter=0.5, seed=42)
    ctl.finish(ctl.admit(), ok=True)
    assert ft.sleeps == []  # a token was available: no wait, no jitter
    ctl.finish(ctl.admit(), ok=True)
    expected_jitter = random.Random(42).uniform(0.0, 0.5 / 10.0)
    assert sum(ft.sleeps) == pytest.approx(0.1 + expected_jitter, abs=1e-6)
    assert max(ft.sleeps) <= POLL_S + 1e-9


def test_admit_cancelled_while_waiting_for_a_token_releases_its_slot(ft: FakeTime) -> None:
    del ft
    ctl = HostController(
        "thumb",
        PacingConfig(rate_per_s=0.2, burst=1, start=2, max_limit=2, jitter=0.0),
        CircuitBreaker(),
        rng=random.Random(1),
        wait=lambda s: None,
        max_pause_s=1.0,
    )
    ctl.admit()
    cancel = threading.Event()
    threading.Timer(0.05, cancel.set).start()
    with pytest.raises(DriveCancelled):
        ctl.admit(cancel)
    assert ctl.in_flight == 1


def test_admit_with_cancel_already_set(ft: FakeTime) -> None:
    ctl = controller(ft)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(DriveCancelled):
        ctl.admit(cancel)
    assert ctl.in_flight == 0


# --------------------------------------------------------------------------------------------
# Breaker gate and --drive-wait-on-block
# --------------------------------------------------------------------------------------------


def test_open_breaker_without_wait_refuses_at_once(ft: FakeTime) -> None:
    events: list[tuple[str, str, str]] = []
    ctl = controller(ft, events=events)
    err = run_error()
    assert ctl.trip(err) is True
    assert ctl.trip(run_error()) is False  # already open: reported once
    with pytest.raises(DriveCircuitOpen) as info:
        ctl.admit()
    assert info.value.first is err
    assert events == [("media", "open", "automated_traffic")]
    assert ctl.in_flight == 0
    assert ft.sleeps == []


def test_item_scope_errors_never_trip(ft: FakeTime) -> None:
    events: list[tuple[str, str, str]] = []
    ctl = controller(ft, events=events)
    assert ctl.trip(DriveError(R.NOT_FOUND)) is False
    assert not ctl.breaker.is_open and events == []


def test_wait_on_block_single_probe_success_resumes_at_limit_1_half_rate(ft: FakeTime) -> None:
    events: list[tuple[str, str, str]] = []
    ctl = controller(
        ft, events=events, wait_on_block_s=30.0, start=3, max_limit=4, rate_per_s=8.0, burst=4
    )
    ctl.trip(run_error())
    t0 = ft.monotonic()
    probe = ctl.admit()
    assert probe.probe is True
    assert ft.monotonic() - t0 == pytest.approx(30.0)  # waited the whole block window
    assert all(s <= POLL_S + 1e-9 for s in ft.sleeps)
    # While the probe is out, every other caller waits (no second probe).
    t, box = in_thread(ctl.admit)
    time.sleep(0.05)
    assert t.is_alive()
    ctl.finish(probe, ok=True)
    t.join(5.0)
    assert "value" in box and box["value"].probe is False
    assert not ctl.breaker.is_open
    assert ctl.limit == 1
    assert ctl.rate == pytest.approx(4.0)
    assert [e[1] for e in events] == ["open", "wait", "probe_ok"]
    # One wait per class per command: the next block stops at once.
    ctl.finish(box["value"], ok=True)
    ctl.trip(run_error())
    with pytest.raises(DriveCircuitOpen):
        ctl.admit()
    assert [e[1] for e in events] == ["open", "wait", "probe_ok", "open"]


def test_wait_on_block_failed_probe_stays_open_for_the_command(ft: FakeTime) -> None:
    events: list[tuple[str, str, str]] = []
    ctl = controller(ft, events=events, wait_on_block_s=5.0)
    ctl.trip(run_error())
    probe = ctl.admit()
    assert probe.probe
    t, box = in_thread(ctl.admit)
    time.sleep(0.05)
    ctl.finish(probe, ok=False)
    t.join(5.0)
    assert isinstance(box.get("exc"), DriveCircuitOpen)
    with pytest.raises(DriveCircuitOpen):
        ctl.admit()
    assert ctl.breaker.is_open
    assert [e[1] for e in events] == ["open", "wait", "probe_failed"]


def test_wait_on_block_is_cancellable(ft: FakeTime) -> None:
    del ft
    ctl = HostController(
        "thumb",
        PacingConfig(rate_per_s=10.0, burst=1, start=1, max_limit=1, wait_on_block_s=60.0),
        CircuitBreaker(),
        rng=random.Random(1),
        wait=lambda s: None,
        max_pause_s=1.0,
    )
    ctl.trip(run_error())
    cancel = threading.Event()
    threading.Timer(0.05, cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(DriveCancelled):
        ctl.admit(cancel)
    assert time.monotonic() - t0 < 2.0


# --------------------------------------------------------------------------------------------
# Failure-rate breaker (THUMB, review CR-2)
# --------------------------------------------------------------------------------------------


def test_failure_breaker_off_by_default(ft: FakeTime) -> None:
    ctl = controller(ft)
    for _ in range(50):
        assert ctl.note_item(failed=True, error=run_error()) is False
    assert not ctl.breaker.is_open


def test_failure_streak_of_five_opens_and_a_success_resets_it(ft: FakeTime) -> None:
    ctl = controller(ft, fail_streak=5, fail_ratio=0.2)
    err = run_error(R.THUMBNAIL_UNAVAILABLE)
    for _ in range(4):
        assert ctl.note_item(failed=True, error=err) is False
    assert ctl.note_item(failed=False) is False  # reset
    for _ in range(4):
        assert ctl.note_item(failed=True, error=err) is False
    assert not ctl.breaker.is_open
    assert ctl.note_item(failed=True, error=err) is True
    assert ctl.breaker.error is err


def test_failure_without_an_error_never_trips(ft: FakeTime) -> None:
    ctl = controller(ft, fail_streak=2)
    for _ in range(5):
        assert ctl.note_item(failed=True) is False
    assert not ctl.breaker.is_open


def test_failure_ratio_needs_20_attempts_and_more_than_20_percent(ft: FakeTime) -> None:
    ctl = controller(ft, fail_streak=5, fail_ratio=0.2, fail_min_attempts=20)
    err = run_error(R.THUMBNAIL_UNAVAILABLE)
    # F S S S x 5 = 20 attempts, 5 failures (25 %) but the 20th attempt is a success.
    for i in range(20):
        failed = i % 4 == 0
        assert ctl.note_item(failed=failed, error=err if failed else None) is False, i
    assert not ctl.breaker.is_open
    assert ctl.note_item(failed=True, error=err) is True  # 6/21 > 20 %


def test_failure_ratio_exactly_20_percent_does_not_trip(ft: FakeTime) -> None:
    ctl = controller(ft, fail_ratio=0.2, fail_min_attempts=20)
    err = run_error(R.BAD_THUMBNAIL)
    outcomes = [i % 5 == 4 for i in range(20)]  # 4 failures in 20, last one a failure
    assert [ctl.note_item(failed=f, error=err) for f in outcomes] == [False] * 20
    assert not ctl.breaker.is_open


# --------------------------------------------------------------------------------------------
# Byte-rate cap
# --------------------------------------------------------------------------------------------


def test_throttle_bytes_waits_for_the_byte_budget(ft: FakeTime) -> None:
    ctl = controller(ft, byte_rate=100.0)
    ctl.throttle_bytes(0)
    ctl.throttle_bytes(-5)
    assert ft.sleeps == []
    ctl.throttle_bytes(250)  # 100 now, then 1.0 s for the next 100, 0.5 s for the last 50
    assert sum(ft.sleeps) == pytest.approx(1.5)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(DriveCancelled):
        ctl.throttle_bytes(10, cancel)


def test_throttle_bytes_is_a_no_op_without_a_cap(ft: FakeTime) -> None:
    ctl = controller(ft)
    ctl.throttle_bytes(10**9)
    assert ft.sleeps == []


# --------------------------------------------------------------------------------------------
# Budgets
# --------------------------------------------------------------------------------------------


def test_retry_budget() -> None:
    b = RetryBudget(2)
    assert [b.try_spend() for _ in range(3)] == [True, True, False]
    assert b.spent == 2
    assert RetryBudget(0).try_spend() is False
    assert RetryBudget(-3).try_spend() is False


def test_retry_budget_is_atomic_across_threads() -> None:
    b = RetryBudget(100)
    got: list[bool] = []
    lock = threading.Lock()

    def spend() -> None:
        for _ in range(50):
            ok = b.try_spend()
            with lock:
                got.append(ok)

    threads = [threading.Thread(target=spend) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(got) == 100 and b.spent == 100


def test_request_budget() -> None:
    unlimited = RequestBudget(0)
    assert all(unlimited.try_take() for _ in range(1000))
    assert unlimited.used == 1000 and unlimited.total == 0
    b = RequestBudget(3)
    assert [b.try_take() for _ in range(5)] == [True, True, True, False, False]
    assert b.used == 3 and b.total == 3
    assert RequestBudget(-1).total == 0


def test_a_block_that_opens_while_waiting_for_a_slot_refuses_the_waiter(ft: FakeTime) -> None:
    """Nothing more goes to a class after its first hard block, even for callers that were
    already queued for a slot (ADR-042)."""
    del ft
    ctl = HostController(
        "media",
        PacingConfig(rate_per_s=100.0, burst=100, start=1, max_limit=1, jitter=0.0),
        CircuitBreaker(),
        rng=random.Random(1),
        wait=lambda s: None,
        max_pause_s=1.0,
    )
    first = ctl.admit()
    t, box = in_thread(ctl.admit)
    time.sleep(0.05)
    assert t.is_alive()
    ctl.trip(run_error())
    ctl.finish(first, ok=False)
    t.join(5.0)
    assert isinstance(box.get("exc"), DriveCircuitOpen)
    assert ctl.in_flight == 0
