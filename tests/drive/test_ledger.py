"""Request ledger (docs/tiered/DESIGN.md §9 T10, ADR-048): records shape, never identity."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import threading
from pathlib import Path

import pytest

from photos_search.sources.base import HostClass, RequestPurpose
from photos_search.sources.ledger import (
    LEDGER_FILENAME,
    BreakerEvent,
    LedgerSummary,
    RequestLedger,
    load_deferred,
    load_runs,
)

H = HostClass
P = RequestPurpose


class Clock:
    def __init__(self) -> None:
        self.t = 50.0

    def __call__(self) -> float:
        return self.t


def sample() -> tuple[RequestLedger, Clock]:
    clock = Clock()
    led = RequestLedger(clock=clock)
    clock.t += 0.5
    led.record(H.API, P.GET, status=200, n_bytes=300, latency_s=0.0123, retry=False)
    led.record(H.API, P.LIST, status=200, n_bytes=4000, latency_s=0.1, retry=False)
    led.record(H.API, P.LIST, status=429, n_bytes=50, latency_s=0.2, retry=False, outcome="x")
    led.record(H.API, P.LIST, status=200, n_bytes=4000, latency_s=0.1, retry=True)
    led.record(H.THUMB, P.THUMBNAIL, status=200, n_bytes=70_000, latency_s=0.05, retry=False)
    led.record(
        H.THUMB,
        P.THUMBNAIL,
        status=200,
        n_bytes=900,
        latency_s=0.05,
        retry=False,
        outcome="automated_traffic",
    )
    led.record(
        H.MEDIA,
        P.MEDIA_ANALYSIS,
        status=403,
        n_bytes=-5,
        latency_s=-1.0,
        retry=False,
        outcome="download_quota_exceeded",
    )
    led.record(H.MEDIA, P.HOP, status=302, n_bytes=0, latency_s=0.0, retry=False, outcome="hop")
    led.event("thumb", "open", "automated_traffic")
    led.event("thumb", "wait", "automated_traffic")
    led.event("global", "open", "Invalid Key! see https://x")
    return led, clock


def test_record_fields_are_normalized() -> None:
    led, _clock = sample()
    first = led.entries()[0]
    assert first.t == 0.5 and first.host is H.API and first.purpose is P.GET
    assert first.latency_ms == 12.3 and first.retry is False and first.outcome == "ok"
    quota = led.entries()[6]
    assert quota.bytes == 0 and quota.latency_ms == 0.0  # clamped, never negative
    assert led.now() == 0.5
    assert led.started_at > 0


@pytest.mark.parametrize(
    ("given", "stored"),
    [
        ("ok", "ok"),
        ("OK", "ok"),
        ("rate_limited", "rate_limited"),
        ("hop", "hop"),
        ("", "other"),
        ("free text with spaces", "other"),
        ("https://lh3.googleusercontent.com/secret", "other"),
        ("drive:1AbC", "other"),
        ("a" * 41, "other"),
        ("a" * 40, "a" * 40),
        ("naïve", "other"),
    ],
)
def test_outcome_codes_are_sanitized(given: str, stored: str) -> None:
    led = RequestLedger()
    led.record(H.API, P.GET, status=200, n_bytes=1, latency_s=0.0, retry=False, outcome=given)
    led.event("api", "open", given)
    assert led.entries()[0].outcome == stored
    assert led.events()[0].reason == stored


def test_count_and_summary() -> None:
    led, _clock = sample()
    assert led.count() == 8
    assert led.count(H.API) == 4
    assert led.count(purpose=P.LIST) == 3
    assert led.count(H.MEDIA, P.HOP) == 1
    assert led.count(H.THUMB, P.LIST) == 0
    s = led.summary()
    assert s.n_requests == 8
    assert dict(s.by_host) == {"api": 4, "thumb": 2, "media": 2}
    assert dict(s.by_purpose) == {
        "get": 1,
        "list": 3,
        "thumbnail": 2,
        "media_analysis": 1,
        "hop": 1,
    }
    assert dict(s.bytes_by_host) == {"api": 8350, "thumb": 70_900, "media": 0}
    assert s.retries == 1 and s.n_429 == 1 and s.blocks == 2
    assert s.breaker_events == 2  # "open" events only
    doc = s.to_dict()
    assert list(doc["by_host"]) == ["api", "media", "thumb"]  # sorted
    assert doc["n_requests"] == 8
    assert LedgerSummary().to_dict()["n_requests"] == 0
    assert led.events()[0] == BreakerEvent(0.5, "thumb", "open", "automated_traffic")


def test_records_from_many_threads() -> None:
    led = RequestLedger()

    def work() -> None:
        for _ in range(200):
            led.record(H.THUMB, P.THUMBNAIL, status=200, n_bytes=1, latency_s=0.0, retry=False)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert led.count(H.THUMB) == 1600
    assert led.summary().bytes_by_host == {"thumb": 1600}


def test_save_creates_0600_file_with_shape_only(tmp_path: Path) -> None:
    led, _clock = sample()
    path = tmp_path / "cache" / LEDGER_FILENAME
    led.save(
        path,
        run_id="run1",
        command="run",
        extra={"images": 3, "deferred": 1},
        deferred={"drive:1FileAAAAAAAAAAAA": "automated_traffic", "drive:1B": "Not A Code!"},
    )
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    conn = sqlite3.connect(path)
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(requests)")]
        assert cols == [
            "run_id",
            "seq",
            "t",
            "host_class",
            "purpose",
            "status",
            "bytes",
            "latency_ms",
            "retry",
            "outcome",
        ]
        rows = conn.execute("SELECT * FROM requests ORDER BY seq").fetchall()
        assert len(rows) == 8
        assert rows[0][:6] == ("run1", 0, 0.5, "api", "get", 200)
        deferred = dict(conn.execute("SELECT source_id, reason FROM deferred").fetchall())
        assert deferred == {"drive:1FileAAAAAAAAAAAA": "automated_traffic", "drive:1B": "other"}
        (summary,) = conn.execute("SELECT summary FROM runs").fetchone()
    finally:
        conn.close()
    doc = json.loads(summary)
    assert doc["images"] == 3 and doc["ledger"]["n_requests"] == 8
    assert [e["kind"] for e in doc["events"]] == ["open", "wait", "open"]
    assert "https" not in summary and "Invalid" not in summary


def test_save_tightens_an_existing_file_and_appends_runs(tmp_path: Path) -> None:
    path = tmp_path / LEDGER_FILENAME
    first = RequestLedger()
    first.record(H.API, P.LIST, status=200, n_bytes=1, latency_s=0.0, retry=False)
    first.save(path, run_id="a", command="scan", deferred={"drive:x1": "cancelled"})
    os.chmod(path, 0o644)
    second = RequestLedger()
    second.save(path, run_id="b", command="run", deferred={"drive:y2": "request_budget"})
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    runs = load_runs(path, limit=5)
    assert [r["run_id"] for r in runs] == ["b", "a"]  # newest first
    assert runs[1]["command"] == "scan" and runs[1]["summary"]["ledger"]["n_requests"] == 1
    assert runs[0]["ended_at"] >= runs[0]["started_at"]
    assert [r["run_id"] for r in load_runs(path, limit=1)] == ["b"]
    assert len(load_runs(path, limit=0)) == 1  # at least one
    # Only the most recent run's deferred set is resumed.
    assert load_deferred(path) == {"drive:y2": "request_budget"}


def test_same_run_id_saved_twice_replaces(tmp_path: Path) -> None:
    path = tmp_path / LEDGER_FILENAME
    led = RequestLedger()
    led.record(H.API, P.LIST, status=200, n_bytes=1, latency_s=0.0, retry=False)
    led.save(path, run_id="r", command="run")
    led.save(path, run_id="r", command="run")
    assert len(load_runs(path)) == 1
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("SELECT count(*) FROM requests").fetchone()[0] == 1
    finally:
        conn.close()


def test_loaders_without_a_ledger(tmp_path: Path) -> None:
    missing = tmp_path / "nope.sqlite3"
    assert load_runs(missing) == []
    assert load_deferred(missing) == {}
    garbage = tmp_path / "garbage.sqlite3"
    garbage.write_bytes(b"this is not a database" * 100)
    assert load_runs(garbage) == []
    assert load_deferred(garbage) == {}
    empty = tmp_path / "empty.sqlite3"
    sqlite3.connect(empty).close()
    assert load_runs(empty) == []
    assert load_deferred(empty) == {}


def test_load_deferred_with_no_runs_and_bad_summaries(tmp_path: Path) -> None:
    path = tmp_path / LEDGER_FILENAME
    RequestLedger().save(path, run_id="only", command="run")
    assert load_deferred(path) == {}
    conn = sqlite3.connect(path)
    try:
        conn.execute("UPDATE runs SET summary = 'not json'")
        conn.execute(
            "INSERT INTO runs VALUES ('arr', 'run', 1.0, 2.0, '[1, 2]')"
        )  # older, not a dict
        conn.commit()
    finally:
        conn.close()
    runs = load_runs(path)
    assert [r["summary"] for r in runs] == [{}, {}]
    conn = sqlite3.connect(path)
    try:
        conn.execute("DELETE FROM runs")
        conn.commit()
    finally:
        conn.close()
    assert load_deferred(path) == {}


def test_save_never_follows_a_symlink_on_first_create(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.txt"
    link = tmp_path / LEDGER_FILENAME
    link.symlink_to(target)  # dangling: exists() is False, O_EXCL|O_NOFOLLOW refuses it
    with pytest.raises(OSError):
        RequestLedger().save(link, run_id="r", command="run")
    assert not target.exists()
