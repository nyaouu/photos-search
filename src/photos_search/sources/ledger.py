"""Request ledger (docs/tiered/DESIGN.md §9 T10, ADR-048).

Every HTTP request of a Drive command (redirect hops included) adds one ``LedgerEntry``: host
class, purpose, status, bytes, latency, retry flag and an outcome code. **Never** a URL, a query,
a header, a file id or a name. Entries live in memory (thread-safe) and are written once per
command to ``<cache_dir>/drive_ledger.sqlite3`` (file mode 0600). The ``deferred`` table is the
one documented exception: it stores ``drive:<fileId>`` and a reason code, so the next run can
take those files first (ADR-046).
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import stat
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from photos_search.sources.base import HostClass, RequestPurpose

__all__ = [
    "LEDGER_FILENAME",
    "BreakerEvent",
    "LedgerEntry",
    "LedgerSummary",
    "RequestLedger",
    "load_deferred",
    "load_runs",
]

LEDGER_FILENAME: Final = "drive_ledger.sqlite3"
OK: Final = "ok"
_OUTCOME_CHARS: Final = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_")

_DDL: Final = (
    """CREATE TABLE IF NOT EXISTS runs (
    run_id     TEXT PRIMARY KEY,
    command    TEXT NOT NULL,
    started_at REAL NOT NULL,
    ended_at   REAL NOT NULL,
    summary    TEXT NOT NULL
)""",
    """CREATE TABLE IF NOT EXISTS requests (
    run_id     TEXT    NOT NULL,
    seq        INTEGER NOT NULL,
    t          REAL    NOT NULL,
    host_class TEXT    NOT NULL,
    purpose    TEXT    NOT NULL,
    status     INTEGER NOT NULL,
    bytes      INTEGER NOT NULL,
    latency_ms REAL    NOT NULL,
    retry      INTEGER NOT NULL,
    outcome    TEXT    NOT NULL,
    PRIMARY KEY (run_id, seq)
) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS deferred (
    run_id    TEXT NOT NULL,
    source_id TEXT NOT NULL,
    reason    TEXT NOT NULL,
    PRIMARY KEY (run_id, source_id)
) WITHOUT ROWID""",
)


def _outcome_code(value: str) -> str:
    """Outcome codes are enum-like (``ok``, a reason value, ``hop``); never free text."""
    v = str(value).lower()
    return v if v and len(v) <= 40 and set(v) <= _OUTCOME_CHARS else "other"


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    t: float
    """Seconds since the ledger was created."""
    host: HostClass
    purpose: RequestPurpose
    status: int
    """HTTP status, or 0 when no response arrived (network error, timeout, cancel)."""
    bytes: int
    """Body bytes received (raw, as on the wire)."""
    latency_ms: float
    retry: bool
    """True for the second and later attempts of one logical request."""
    outcome: str
    """``ok`` or a reason code (``DriveErrorReason`` value, ``hop``)."""


@dataclass(frozen=True, slots=True)
class BreakerEvent:
    t: float
    host: str
    """``HostClass`` value or ``"global"``."""
    kind: str
    """``open``, ``probe_ok``, ``probe_failed``, ``wait``."""
    reason: str


@dataclass(frozen=True, slots=True)
class LedgerSummary:
    """Aggregates for the run summary, ``drive stats`` and the benchmarks."""

    n_requests: int = 0
    by_host: Mapping[str, int] = field(default_factory=dict)
    by_purpose: Mapping[str, int] = field(default_factory=dict)
    bytes_by_host: Mapping[str, int] = field(default_factory=dict)
    retries: int = 0
    n_429: int = 0
    blocks: int = 0
    """Responses classified as a hard block (``automated_traffic``, ``download_quota_exceeded``)."""
    breaker_events: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_requests": self.n_requests,
            "by_host": dict(sorted(self.by_host.items())),
            "by_purpose": dict(sorted(self.by_purpose.items())),
            "bytes_by_host": dict(sorted(self.bytes_by_host.items())),
            "retries": self.retries,
            "n_429": self.n_429,
            "blocks": self.blocks,
            "breaker_events": self.breaker_events,
        }


_BLOCK_OUTCOMES: Final = frozenset({"automated_traffic", "download_quota_exceeded"})


class RequestLedger:
    """Thread-safe, append-only request log of one command."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._t0 = clock()
        self._wall0 = time.time()
        self._lock = threading.Lock()
        self._entries: list[LedgerEntry] = []
        self._events: list[BreakerEvent] = []

    @property
    def started_at(self) -> float:
        return self._wall0

    def now(self) -> float:
        return self._clock() - self._t0

    def record(
        self,
        host: HostClass,
        purpose: RequestPurpose,
        *,
        status: int,
        n_bytes: int,
        latency_s: float,
        retry: bool,
        outcome: str = OK,
    ) -> None:
        entry = LedgerEntry(
            t=round(self.now(), 4),
            host=host,
            purpose=purpose,
            status=int(status),
            bytes=max(0, int(n_bytes)),
            latency_ms=round(max(0.0, latency_s) * 1000.0, 2),
            retry=bool(retry),
            outcome=_outcome_code(outcome),
        )
        with self._lock:
            self._entries.append(entry)

    def event(self, host: str, kind: str, reason: str) -> None:
        ev = BreakerEvent(round(self.now(), 4), str(host), kind, _outcome_code(reason))
        with self._lock:
            self._events.append(ev)

    def entries(self) -> tuple[LedgerEntry, ...]:
        with self._lock:
            return tuple(self._entries)

    def events(self) -> tuple[BreakerEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def count(self, host: HostClass | None = None, purpose: RequestPurpose | None = None) -> int:
        with self._lock:
            return sum(
                1
                for e in self._entries
                if (host is None or e.host is host) and (purpose is None or e.purpose is purpose)
            )

    def summary(self) -> LedgerSummary:
        entries = self.entries()
        events = self.events()
        by_host: dict[str, int] = {}
        by_purpose: dict[str, int] = {}
        bytes_by_host: dict[str, int] = {}
        for e in entries:
            by_host[str(e.host)] = by_host.get(str(e.host), 0) + 1
            by_purpose[str(e.purpose)] = by_purpose.get(str(e.purpose), 0) + 1
            bytes_by_host[str(e.host)] = bytes_by_host.get(str(e.host), 0) + e.bytes
        return LedgerSummary(
            n_requests=len(entries),
            by_host=by_host,
            by_purpose=by_purpose,
            bytes_by_host=bytes_by_host,
            retries=sum(1 for e in entries if e.retry),
            n_429=sum(1 for e in entries if e.status == 429),
            blocks=sum(1 for e in entries if e.outcome in _BLOCK_OUTCOMES),
            breaker_events=sum(1 for ev in events if ev.kind == "open"),
        )

    def save(
        self,
        path: Path,
        *,
        run_id: str,
        command: str,
        extra: Mapping[str, Any] | None = None,
        deferred: Mapping[str, str] | None = None,
    ) -> None:
        """Write this command's records (one transaction). Creates ``path`` with mode 0600."""
        entries = self.entries()
        doc = {"ledger": self.summary().to_dict(), **(dict(extra) if extra else {})}
        doc["events"] = [
            {"t": ev.t, "host": ev.host, "kind": ev.kind, "reason": ev.reason}
            for ev in self.events()
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            os.close(fd)
        else:
            if not stat.S_ISREG(st.st_mode):
                raise OSError(f"refusing to write the request ledger: {path} is not a file")
        old_umask = os.umask(0o077)  # the -journal file too
        try:
            conn = sqlite3.connect(
                f"{path.absolute().as_uri()}?nofollow=1", uri=True, isolation_level=None
            )
        finally:
            os.umask(old_umask)
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
            for stmt in _DDL:
                conn.execute(stmt)
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO runs (run_id, command, started_at, ended_at, summary) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (run_id, command, self._wall0, time.time(), json.dumps(doc, sort_keys=True)),
                )
                conn.executemany(
                    "INSERT OR REPLACE INTO requests (run_id, seq, t, host_class, purpose, status, "
                    "bytes, latency_ms, retry, outcome) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            run_id,
                            i,
                            e.t,
                            str(e.host),
                            str(e.purpose),
                            e.status,
                            e.bytes,
                            e.latency_ms,
                            int(e.retry),
                            e.outcome,
                        )
                        for i, e in enumerate(entries)
                    ],
                )
                if deferred:
                    conn.executemany(
                        "INSERT OR REPLACE INTO deferred (run_id, source_id, reason) "
                        "VALUES (?, ?, ?)",
                        [(run_id, sid, _outcome_code(r)) for sid, r in sorted(deferred.items())],
                    )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()
        with contextlib.suppress(OSError, NotImplementedError):
            os.chmod(path, 0o600, follow_symlinks=False)


def _connect_ro(path: Path) -> sqlite3.Connection | None:
    if not path.is_file():
        return None
    try:
        return sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error:
        return None


def load_runs(path: Path, limit: int = 5) -> list[dict[str, Any]]:
    """The last ``limit`` runs, newest first: ``run_id``, ``command``, ``started_at``,
    ``ended_at``, and the summary document. ``[]`` when there is no ledger."""
    conn = _connect_ro(path)
    if conn is None:
        return []
    try:
        rows = conn.execute(
            "SELECT run_id, command, started_at, ended_at, summary FROM runs "
            "ORDER BY started_at DESC LIMIT ?",
            (max(1, int(limit)),),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    out: list[dict[str, Any]] = []
    for run_id, command, started, ended, summary in rows:
        try:
            doc = json.loads(summary)
        except ValueError:
            doc = {}
        out.append(
            {
                "run_id": run_id,
                "command": command,
                "started_at": started,
                "ended_at": ended,
                "summary": doc if isinstance(doc, dict) else {},
            }
        )
    return out


def load_deferred(path: Path) -> dict[str, str]:
    """``{source_id: reason}`` deferred by the most recent run that reached the tiered pass (a
    run that failed earlier, e.g. while listing, does not erase the previous deferred set)."""
    conn = _connect_ro(path)
    if conn is None:
        return {}
    try:
        # The newest run that got as far as the tiered pass (its summary counts images).
        row = conn.execute(
            "SELECT run_id FROM runs WHERE summary LIKE '%\"images\"%' "
            "OR run_id IN (SELECT run_id FROM deferred) ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return {}
        rows = conn.execute(
            "SELECT source_id, reason FROM deferred WHERE run_id = ?", (row[0],)
        ).fetchall()
    except sqlite3.Error:
        return {}
    finally:
        conn.close()
    return {str(s): str(r) for s, r in rows}
