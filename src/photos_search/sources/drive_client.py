"""Read-only Google Drive v3 client with an API key (DESIGN §7, ADR-031, ADR-036).

Rules enforced here:
- Only ``GET``. ``_api_get`` and ``_redirect_get`` are the only places that send a request.
- The API key is read from ``SecretStr`` only in ``_api_get``, after checking that the URL is
  ``https://www.googleapis.com``, and is sent only in the ``X-Goog-Api-Key`` header. It is never
  a default header, never in a URL, never on a redirect hop, never logged or raised.
- ``supportsAllDrives=true`` on every call; ``X-Goog-Drive-Resource-Keys`` when keys are known.
- Retries with backoff for the ``CLIENT_RETRIED`` reasons; RUN-scope errors trip the shared
  ``CircuitBreaker`` and every later call fails fast without network.
- Downloads are streamed with a per-file cap counted on decoded bytes, size and md5 checks, and
  (in memory) a reservation in the byte budget taken before the first byte.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import random
import re
import threading
import time
import zlib
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Final

import httpx
from dotenv import dotenv_values

from photos_search.http_client import (
    MAX_REDIRECTS,
    POLL_S,
    REDIRECT_STATUSES,
    ByteBudget,
    RedirectRefused,
    RetryPolicy,
    TokenBucket,
    build_httpx_client,
    next_hop_url,
    parse_retry_after,
)
from photos_search.sources.base import (
    API_KEY_ENV,
    API_KEY_HEADER,
    DOCTOR_PROBE_FILE_ID,
    DOTENV_FILENAME,
    DRIVE_API_BASE,
    DRIVE_API_HOST,
    GET_FIELDS,
    LIST_FIELDS,
    LIST_PAGE_SIZE,
    RESOURCE_KEYS_HEADER,
    USER_MESSAGES,
    ApiKeyLookup,
    CircuitBreaker,
    DriveAccessError,
    DriveCancelled,
    DriveCircuitOpen,
    DriveConfigError,
    DriveDownloadError,
    DriveError,
    DriveErrorReason,
    DriveFileMeta,
    DriveNetworkError,
    DrivePage,
    DriveRateLimitError,
    DriveSettings,
    ErrorScope,
    FetchedBlob,
    KeyCheck,
    SecretStr,
    is_valid_drive_id,
    is_valid_resource_key,
    redact,
    register_secret,
)

__all__ = [
    "DriveClient",
    "ErrorDetails",
    "classify_http_error",
    "format_resource_keys",
    "is_retryable",
    "load_api_key",
    "make_error",
    "parse_error_body",
    "parse_file_meta",
    "parse_page",
]

_log = logging.getLogger(__name__)

R = DriveErrorReason

CHUNK_BYTES: Final = 1024 * 1024
MAX_JSON_BYTES = 32 * 1024 * 1024
"""Cap on a (decompressed) list/get body: a files.list page of 1000 entries is well below 2 MB.
Read at call time (tests lower it)."""
MAX_ERROR_BODY_BYTES: Final = 64 * 1024
RETRY_STATUSES: Final[frozenset[int]] = frozenset({500, 502, 503, 504})
VALIDATE_TIMEOUT_S: Final = 5.0

_MEDIA_HEADERS: Final[Mapping[str, str]] = {"Accept": "*/*", "Accept-Encoding": "identity"}
"""Downloads ask for the raw bytes; a response that is encoded anyway is refused."""
_DECODERS: Final[Mapping[str, int]] = {
    "gzip": 16 + zlib.MAX_WBITS,
    "x-gzip": 16 + zlib.MAX_WBITS,
    "deflate": zlib.MAX_WBITS,
}
"""The only encodings inflated (one layer, capped) for JSON and error bodies."""
MSG_ENCODING: Final = "Google Drive sent a response with an unsupported content encoding"

_RETRYABLE: Final[frozenset[DriveErrorReason]] = frozenset(
    {R.RATE_LIMITED, R.NETWORK, R.TIMEOUT, R.TRUNCATED, R.MD5_MISMATCH}
)

_REASON_CLASS: Final[Mapping[DriveErrorReason, type[DriveError]]] = {
    R.MISSING_KEY: DriveConfigError,
    R.INVALID_KEY: DriveConfigError,
    R.API_NOT_ENABLED: DriveConfigError,
    R.KEY_RESTRICTED: DriveConfigError,
    R.DAILY_LIMIT: DriveConfigError,
    R.NOT_FOUND: DriveAccessError,
    R.FORBIDDEN: DriveAccessError,
    R.DOWNLOAD_DISABLED: DriveDownloadError,
    R.DOWNLOAD_QUOTA_EXCEEDED: DriveDownloadError,
    R.TOO_LARGE: DriveDownloadError,
    R.TRUNCATED: DriveDownloadError,
    R.MD5_MISMATCH: DriveDownloadError,
    R.RATE_LIMITED: DriveRateLimitError,
    R.AUTOMATED_TRAFFIC: DriveRateLimitError,
    R.SERVER_ERROR: DriveRateLimitError,
    R.NETWORK: DriveNetworkError,
    R.TIMEOUT: DriveNetworkError,
}
"""DESIGN §7.3 "class per reason"; ``bad_request``/``bad_response`` use ``DriveError``."""

_KEY_RESTRICTED_INFO: Final = frozenset(
    {"API_KEY_SERVICE_BLOCKED", "API_KEY_HTTP_REFERRER_BLOCKED", "API_KEY_IP_ADDRESS_BLOCKED"}
)
_RATE_REASONS: Final = frozenset({"rateLimitExceeded", "userRateLimitExceeded"})
_DAILY_REASONS: Final = frozenset({"dailyLimitExceeded", "dailyLimitExceededUnreg"})


# --------------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------------


def make_error(
    reason: DriveErrorReason,
    message: str | None = None,
    *,
    status: int | None = None,
    scope: ErrorScope | None = None,
) -> DriveError:
    """The ``DriveError`` subclass for ``reason`` (message redacted by the constructor)."""
    if reason is R.CANCELLED:
        return DriveCancelled(message)
    cls = _REASON_CLASS.get(reason, DriveError)
    return cls(reason, message, status=status, scope=scope)


@dataclass(frozen=True, slots=True)
class ErrorDetails:
    """Everything the classifier reads from an error body (every field optional)."""

    code: int | None = None
    message: str = ""
    status: str = ""
    reasons: frozenset[str] = frozenset()
    """``error.errors[].reason`` (legacy shape)."""
    info_reasons: frozenset[str] = frozenset()
    """``error.details[]`` ``google.rpc.ErrorInfo`` ``reason`` values (AIP-193 shape)."""


_REASON_SCAN_RE: Final = re.compile(rb'"reason"\s*:\s*"([A-Za-z_]{1,64})"')
_MESSAGE_SCAN_RE: Final = re.compile(rb'"message"\s*:\s*"([^"\\]{0,512})"')


def _scan_error_body(body: bytes) -> ErrorDetails:
    """Fallback for a body that is not complete JSON (an error body truncated at
    ``MAX_ERROR_BODY_BYTES``): pick ``"reason"``/``"message"`` values out of the bytes. Upper
    case reasons are ErrorInfo reasons, the others legacy ``errors[].reason`` values."""
    found = {m.decode("ascii") for m in _REASON_SCAN_RE.findall(body)}
    msg = _MESSAGE_SCAN_RE.search(body)
    return ErrorDetails(
        message=msg.group(1).decode("utf-8", "replace") if msg else "",
        reasons=frozenset(r for r in found if not r.isupper()),
        info_reasons=frozenset(r for r in found if r.isupper()),
    )


def parse_error_body(body: bytes) -> ErrorDetails:
    """Parse a Google error body defensively (legacy ``errors[]`` and/or ``details[]``)."""
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return _scan_error_body(body)
    if not isinstance(data, dict):
        return ErrorDetails()
    err: Any = data.get("error")
    if isinstance(err, str):
        return ErrorDetails(message=err)
    if not isinstance(err, dict):
        return ErrorDetails()
    code = err.get("code")
    message = err.get("message")
    status = err.get("status")
    reasons: set[str] = set()
    errors = err.get("errors")
    if isinstance(errors, list):
        for e in errors:
            if isinstance(e, dict) and isinstance(e.get("reason"), str):
                reasons.add(e["reason"])
    infos: set[str] = set()
    details = err.get("details")
    if isinstance(details, list):
        for d in details:
            if (
                isinstance(d, dict)
                and str(d.get("@type", "")).endswith("google.rpc.ErrorInfo")
                and isinstance(d.get("reason"), str)
            ):
                infos.add(d["reason"])
    return ErrorDetails(
        code=code if isinstance(code, int) and not isinstance(code, bool) else None,
        message=message if isinstance(message, str) else "",
        status=status if isinstance(status, str) else "",
        reasons=frozenset(reasons),
        info_reasons=frozenset(infos),
    )


def _classify_reason(status: int, d: ErrorDetails) -> DriveErrorReason:
    """First match wins, top to bottom (DESIGN §7.3 table)."""
    if (
        "API_KEY_INVALID" in d.info_reasons
        or "keyInvalid" in d.reasons
        or "api key not valid" in d.message.lower()
    ):
        return R.INVALID_KEY
    if "SERVICE_DISABLED" in d.info_reasons or "accessNotConfigured" in d.reasons:
        return R.API_NOT_ENABLED
    if d.info_reasons & _KEY_RESTRICTED_INFO:
        return R.KEY_RESTRICTED
    if d.reasons & _DAILY_REASONS:
        return R.DAILY_LIMIT
    if status == 429 or (
        status == 403
        and (bool(d.reasons & _RATE_REASONS) or "RATE_LIMIT_EXCEEDED" in d.info_reasons)
    ):
        return R.RATE_LIMITED
    if "downloadQuotaExceeded" in d.reasons:
        return R.DOWNLOAD_QUOTA_EXCEEDED
    if "cannotDownloadFile" in d.reasons:
        return R.DOWNLOAD_DISABLED
    if status == 404:
        return R.NOT_FOUND
    if status in (401, 403):
        return R.FORBIDDEN
    if 500 <= status < 600:
        return R.SERVER_ERROR
    if status == 400:
        return R.BAD_REQUEST
    return R.BAD_RESPONSE


_AUTOMATED_TRAFFIC_MARKER: Final = b"automated queries"
"""Text of Google's HTML "Sorry..." block page, served with a 403 (observed live, 2026-09-26)."""


def classify_http_error(status: int, body: bytes) -> DriveError:
    """Map a non-2xx response to a classified ``DriveError`` (plain message, status kept).

    A 403 carrying Google's HTML anti-automation page (not a JSON error) is AUTOMATED_TRAFFIC,
    not FORBIDDEN: the file is shared fine, but this network is temporarily blocked (ADR-038).
    """
    if status == 403 and _AUTOMATED_TRAFFIC_MARKER in body:
        return make_error(R.AUTOMATED_TRAFFIC, status=status)
    return make_error(_classify_reason(status, parse_error_body(body)), status=status)


def is_retryable(error: DriveError) -> bool:
    """True for the reasons the client retries (ADR-031); 5xx only for 500/502/503/504."""
    if error.reason is R.SERVER_ERROR:
        return error.status is None or error.status in RETRY_STATUSES
    return error.reason in _RETRYABLE


class _Retry(Exception):
    """Internal: a retryable failure of one attempt."""

    def __init__(
        self,
        error: DriveError,
        retry_after: float | None = None,
        *,
        limit: int | None = None,
    ) -> None:
        super().__init__(error.message)
        self.error = error
        self.retry_after = retry_after
        self.limit = limit


# --------------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------------


def format_resource_keys(resource_keys: Mapping[str, str] | None) -> str | None:
    """``id1/key1,id2/key2`` sorted by id (invalid pairs are dropped, never sent)."""
    if not resource_keys:
        return None
    pairs = [
        f"{fid}/{key}"
        for fid, key in sorted(resource_keys.items())
        if isinstance(fid, str)
        and isinstance(key, str)
        and is_valid_drive_id(fid)
        and is_valid_resource_key(key)
    ]
    return ",".join(pairs) or None


def _opt_str(obj: Mapping[str, Any], key: str) -> str | None:
    v = obj.get(key)
    return v if isinstance(v, str) and v else None


def parse_file_meta(obj: Any) -> DriveFileMeta:
    """One File resource → ``DriveFileMeta``. ValueError when id/name/mimeType are unusable."""
    if not isinstance(obj, dict):
        raise ValueError("file entry is not an object")
    fid, name, mime = obj.get("id"), obj.get("name"), obj.get("mimeType")
    if not isinstance(fid, str) or not is_valid_drive_id(fid):
        raise ValueError("file entry without a valid id")
    if not isinstance(name, str) or not isinstance(mime, str):
        raise ValueError("file entry without name or mimeType")
    size: int | None = None
    raw_size = obj.get("size")
    if isinstance(raw_size, str | int) and not isinstance(raw_size, bool):
        try:
            size = int(raw_size)
        except ValueError:
            size = None
        if size is not None and size < 0:
            size = None
    can_download: bool | None = None
    caps = obj.get("capabilities")
    if isinstance(caps, dict) and isinstance(caps.get("canDownload"), bool):
        can_download = caps["canDownload"]
    target_id = target_mime = target_rk = None
    sc = obj.get("shortcutDetails")
    if isinstance(sc, dict):
        target_id = _opt_str(sc, "targetId")
        target_mime = _opt_str(sc, "targetMimeType")
        target_rk = _opt_str(sc, "targetResourceKey")
    md5 = _opt_str(obj, "md5Checksum")
    return DriveFileMeta(
        id=fid,
        name=name,
        mime_type=mime,
        size=size,
        md5=md5.lower() if md5 else None,
        modified_time=_opt_str(obj, "modifiedTime"),
        resource_key=_opt_str(obj, "resourceKey"),
        web_view_link=_opt_str(obj, "webViewLink"),
        can_download=can_download,
        shortcut_target_id=target_id,
        shortcut_target_mime_type=target_mime,
        shortcut_target_resource_key=target_rk,
        drive_id=_opt_str(obj, "driveId"),
    )


def parse_page(obj: Any) -> DrivePage:
    """One ``files.list`` response → ``DrivePage``. ValueError on an unusable shape."""
    if not isinstance(obj, dict):
        raise ValueError("list response is not an object")
    files = obj.get("files", [])
    if not isinstance(files, list):
        raise ValueError("list response without a files array")
    token = obj.get("nextPageToken")
    return DrivePage(
        files=tuple(parse_file_meta(f) for f in files),
        next_page_token=token if isinstance(token, str) and token else None,
        incomplete_search=obj.get("incompleteSearch") is True,
    )


# --------------------------------------------------------------------------------------------
# API key
# --------------------------------------------------------------------------------------------


_API_KEY_RE: Final = re.compile(r"[A-Za-z0-9_-]{8,}")
MSG_BAD_KEY_CHARS: Final = (
    f"the Google Drive API key in {API_KEY_ENV} contains characters that an API key cannot "
    "contain (or is too short); copy the key again from the Google Cloud console"
)


def _checked_key(value: str) -> SecretStr:
    """Wrap and register a key; raise ``DriveConfigError(INVALID_KEY)`` (message never shows
    the value) unless it is at least 8 characters of ``[A-Za-z0-9_-]``."""
    stripped = value.strip()
    register_secret(stripped)
    if _API_KEY_RE.fullmatch(stripped) is None:
        raise DriveConfigError(R.INVALID_KEY, MSG_BAD_KEY_CHARS)
    return SecretStr(stripped)


def load_api_key(
    *, environ: Mapping[str, str] | None = None, dotenv_path: Path | None = None
) -> ApiKeyLookup:
    """``PHOTOS_SEARCH_DRIVE_API_KEY`` from the environment, else from ``.env`` in the cwd (read
    with ``dotenv_values``: ``os.environ`` is never modified). Empty values count as missing.
    The key is wrapped in ``SecretStr`` and registered for ``redact()`` immediately."""
    env = os.environ if environ is None else environ
    value = env.get(API_KEY_ENV)
    if value and value.strip():
        return ApiKeyLookup(_checked_key(value), "env")
    path = dotenv_path if dotenv_path is not None else Path.cwd() / DOTENV_FILENAME
    try:
        values = dotenv_values(path, interpolate=False) if path.is_file() else {}
    except (OSError, UnicodeDecodeError):
        values = {}
    value = values.get(API_KEY_ENV)
    if value and value.strip():
        return ApiKeyLookup(_checked_key(value), DOTENV_FILENAME)
    return ApiKeyLookup(None, "")


# --------------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------------


class DriveClient:
    """Thread-safe, read-only Drive v3 client (satisfies ``DriveClientProtocol``)."""

    def __init__(
        self,
        api_key: SecretStr,
        settings: DriveSettings,
        *,
        version: str,
        cancel: threading.Event | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        if not isinstance(api_key, SecretStr):
            raise TypeError("api_key must be a SecretStr")
        register_secret(api_key)
        if _API_KEY_RE.fullmatch(api_key.get_secret_value()) is None:
            raise DriveConfigError(R.INVALID_KEY, MSG_BAD_KEY_CHARS)
        self._key = api_key
        self._settings = settings
        self._cancel = cancel if cancel is not None else threading.Event()
        self._sleep = sleep
        self._rng = rng if rng is not None else random.Random()
        self._http = build_httpx_client(settings, version=version, transport=transport)
        self._bucket = TokenBucket(settings.rate_per_s, settings.burst)
        self._sem = threading.BoundedSemaphore(settings.concurrency)
        self._budget = ByteBudget(settings.inflight_bytes)
        self._policy = RetryPolicy(settings.max_attempts, settings.max_backoff_s)
        self._breaker = CircuitBreaker()
        self._closed = False

    # -- public API --------------------------------------------------------------------------

    @property
    def breaker(self) -> CircuitBreaker:
        return self._breaker

    @property
    def byte_budget(self) -> ByteBudget:
        return self._budget

    @property
    def settings(self) -> DriveSettings:
        return self._settings

    def get_metadata(
        self, file_id: str, *, resource_keys: Mapping[str, str] | None = None
    ) -> DriveFileMeta:
        self._require_id(file_id)
        params = {"fields": GET_FIELDS, "supportsAllDrives": "true"}

        def handle(resp: httpx.Response) -> DriveFileMeta:
            data = self._read_json(resp)
            try:
                return parse_file_meta(data)
            except ValueError as exc:
                raise make_error(R.BAD_RESPONSE) from exc

        return self._call(f"/files/{file_id}", params, resource_keys, handle)

    def list_children(
        self, folder_id: str, *, resource_keys: Mapping[str, str] | None = None
    ) -> Iterator[DrivePage]:
        self._require_id(folder_id)
        base = {
            "q": f"'{folder_id}' in parents and trashed = false",
            "fields": LIST_FIELDS,
            "pageSize": str(LIST_PAGE_SIZE),
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }

        def handle(resp: httpx.Response) -> DrivePage:
            data = self._read_json(resp)
            try:
                return parse_page(data)
            except ValueError as exc:
                raise make_error(R.BAD_RESPONSE) from exc

        token: str | None = None
        seen: set[str] = set()
        while True:
            params = dict(base)
            if token is not None:
                params["pageToken"] = token
            page = self._call("/files", params, resource_keys, handle)
            yield page
            if page.next_page_token is None:
                return
            if page.next_page_token in seen:
                raise make_error(R.BAD_RESPONSE, "Google Drive repeated a page token")
            seen.add(page.next_page_token)
            token = page.next_page_token

    def download_bytes(
        self,
        file_id: str,
        *,
        expected_size: int | None,
        md5: str | None,
        resource_keys: Mapping[str, str] | None = None,
    ) -> FetchedBlob:
        self._require_id(file_id)
        cap = self._settings.max_file_bytes
        self._precheck_size(expected_size, cap)
        self._breaker.check()
        reservation = self._budget.reserve(expected_size or cap, self._cancel)
        try:
            chunks: list[bytes] = []

            def handle(resp: httpx.Response) -> int:
                chunks.clear()
                return self._stream_body(resp, chunks.append, expected_size, md5, cap)

            n = self._call(
                f"/files/{file_id}", self._media_params(), resource_keys, handle, media=True
            )
            data = b"".join(chunks)
            chunks.clear()
            reservation.shrink(n)
            return FetchedBlob(data, reservation.release)
        except BaseException:
            reservation.release()
            raise

    def download_to(
        self,
        file_id: str,
        dest: Path,
        *,
        expected_size: int | None,
        md5: str | None,
        resource_keys: Mapping[str, str] | None = None,
    ) -> int:
        self._require_id(file_id)
        cap = self._settings.max_file_bytes
        self._precheck_size(expected_size, cap)
        self._breaker.check()
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(dest, flags, 0o644)
        try:
            with os.fdopen(fd, "wb") as fh:

                def handle(resp: httpx.Response) -> int:
                    fh.seek(0)
                    fh.truncate()
                    return self._stream_body(resp, fh.write, expected_size, md5, cap)

                n = self._call(
                    f"/files/{file_id}", self._media_params(), resource_keys, handle, media=True
                )
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            # We created dest (O_EXCL), so a partial file is ours to remove (the caller also
            # cleans up; defense in depth).
            with contextlib.suppress(OSError):
                os.unlink(dest)
            raise
        return n

    def validate_key(self) -> KeyCheck:
        """One ``files.get`` on ``DOCTOR_PROBE_FILE_ID`` (one attempt, 5 s timeout).

        Google checks the key before the file, so a file-level error means the key and the API
        are fine. Observed live (2026-09-25): a valid key gets 403 ``forbidden`` for id ``"0"``;
        an invalid key gets 400 with ``API_KEY_INVALID``. 404 ``notFound`` is treated the same.
        Never raises for connectivity (§19.3); never trips."""
        params = {"fields": "id", "supportsAllDrives": "true"}
        timeout = httpx.Timeout(VALIDATE_TIMEOUT_S, connect=VALIDATE_TIMEOUT_S)
        try:
            self._call(
                f"/files/{DOCTOR_PROBE_FILE_ID}",
                params,
                None,
                self._read_json,
                max_attempts=1,
                timeout=timeout,
                trip=False,
            )
        except DriveCircuitOpen as exc:
            return KeyCheck(True, "", str(exc.reason), exc.message)
        except DriveNetworkError:
            return KeyCheck(True, "", "offline", "")
        except DriveConfigError as exc:
            return KeyCheck(True, "", str(exc.reason), exc.message)
        except DriveError as exc:
            if exc.reason in (R.NOT_FOUND, R.FORBIDDEN):
                return KeyCheck(True, "", "ok", "")
            return KeyCheck(True, "", "unknown", exc.message)
        return KeyCheck(True, "", "ok", "")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._http.close()

    def __enter__(self) -> DriveClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "closed" if self._closed else "open"
        return f"DriveClient(host={DRIVE_API_HOST!r}, {state})"

    # -- request machinery -------------------------------------------------------------------

    @staticmethod
    def _require_id(file_id: str) -> None:
        if not isinstance(file_id, str) or not is_valid_drive_id(file_id):
            raise make_error(R.BAD_REQUEST, "not a valid Google Drive id")

    @staticmethod
    def _precheck_size(expected_size: int | None, cap: int) -> None:
        if expected_size is not None and expected_size > cap:
            raise make_error(R.TOO_LARGE)

    @staticmethod
    def _media_params() -> dict[str, str]:
        return {"alt": "media", "supportsAllDrives": "true"}

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise DriveCancelled()

    def _wait(self, delay: float) -> None:
        if self._sleep is time.sleep:
            if self._cancel.wait(delay):
                raise DriveCancelled()
        else:
            self._sleep(delay)
            self._check_cancel()

    @contextmanager
    def _slot(self) -> Iterator[None]:
        """At most ``concurrency`` requests in flight (polling the cancel event)."""
        while not self._sem.acquire(timeout=POLL_S):
            self._check_cancel()
        try:
            yield
        finally:
            self._sem.release()

    def _finish(self, error: DriveError, trip: bool) -> DriveError:
        if trip and error.scope is ErrorScope.RUN and self._breaker.trip(error):
            _log.debug(redact(f"Google Drive circuit breaker opened: {error.reason}"))
        return error

    def _call[T](
        self,
        path: str,
        params: Mapping[str, str],
        resource_keys: Mapping[str, str] | None,
        handler: Callable[[httpx.Response], T],
        *,
        media: bool = False,
        max_attempts: int | None = None,
        timeout: httpx.Timeout | None = None,
        trip: bool = True,
    ) -> T:
        attempts = max_attempts if max_attempts is not None else self._policy.max_attempts
        failures = 0
        while True:
            self._breaker.check()
            self._check_cancel()
            try:
                return self._attempt(path, params, resource_keys, handler, media, timeout)
            except _Retry as retry:
                failures += 1
                limit = attempts if retry.limit is None else min(attempts, retry.limit)
                err = retry.error
                if failures >= limit:
                    raise self._finish(err, trip) from None
                delay = self._policy.delay(failures - 1, self._rng, retry.retry_after)
                status = f", HTTP {err.status}" if err.status is not None else ""
                _log.debug(
                    redact(
                        f"Google Drive request failed ({err.reason}{status}); "
                        f"retry {failures}/{limit - 1} in {delay:.1f}s"
                    )
                )
                self._wait(delay)
            except (DriveCancelled, DriveCircuitOpen):
                raise
            except DriveError as err:
                raise self._finish(err, trip) from None

    def _attempt[T](
        self,
        path: str,
        params: Mapping[str, str],
        resource_keys: Mapping[str, str] | None,
        handler: Callable[[httpx.Response], T],
        media: bool,
        timeout: httpx.Timeout | None,
    ) -> T:
        with self._slot():
            try:
                resp = self._open(path, params, resource_keys, media, timeout)
                try:
                    if 200 <= resp.status_code < 300:
                        return handler(resp)
                    body = self._read_limited(resp, MAX_ERROR_BODY_BYTES)
                    err = classify_http_error(resp.status_code, body)
                    if is_retryable(err):
                        raise _Retry(err, parse_retry_after(resp.headers.get("retry-after")))
                    raise err
                finally:
                    resp.close()
            except httpx.TimeoutException:
                raise _Retry(make_error(R.TIMEOUT)) from None
            except httpx.TransportError:
                raise _Retry(make_error(R.NETWORK)) from None
            except (
                httpx.HTTPError,
                httpx.StreamError,
                httpx.InvalidURL,
                httpx.CookieConflict,
                zlib.error,
                ValueError,
                TypeError,
            ):
                # Decoding errors, malformed responses and protocol misuse: never let a raw
                # httpx/ValueError escape the client (the fetch adapter would see it).
                raise make_error(R.BAD_RESPONSE) from None

    def _open(
        self,
        path: str,
        params: Mapping[str, str],
        resource_keys: Mapping[str, str] | None,
        media: bool,
        timeout: httpx.Timeout | None,
    ) -> httpx.Response:
        """Send the API request and follow at most ``MAX_REDIRECTS`` validated hops."""
        resp = self._api_get(path, params, resource_keys, media, timeout)
        hops = 0
        while resp.status_code in REDIRECT_STATUSES:
            location = resp.headers.get("location")
            base_url = resp.url
            resp.close()
            hops += 1
            if hops > MAX_REDIRECTS:
                raise make_error(R.BAD_RESPONSE, "Google Drive redirected too many times")
            try:
                url = next_hop_url(base_url, location)
            except RedirectRefused as exc:
                raise make_error(
                    R.BAD_RESPONSE, f"{USER_MESSAGES[R.BAD_RESPONSE]} ({exc})"
                ) from None
            self._breaker.check()
            self._check_cancel()
            resp = self._redirect_get(url, media, timeout)
        return resp

    def _api_get(
        self,
        path: str,
        params: Mapping[str, str],
        resource_keys: Mapping[str, str] | None,
        media: bool,
        timeout: httpx.Timeout | None,
    ) -> httpx.Response:
        """The ONLY place that reads the API key; only for https://www.googleapis.com."""
        url = httpx.URL(DRIVE_API_BASE + path)
        if url.scheme != "https" or url.host != DRIVE_API_HOST or url.port not in (None, 443):
            raise make_error(R.BAD_REQUEST, "refusing to send the API key to this address")
        headers: dict[str, str] = {}
        if media:
            headers.update(_MEDIA_HEADERS)
        rk = format_resource_keys(resource_keys)
        if rk is not None:
            headers[RESOURCE_KEYS_HEADER] = rk
        headers[API_KEY_HEADER] = self._key.get_secret_value()
        request = self._http.build_request(
            "GET",
            url,
            params=dict(params),
            headers=headers,
            timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT,
        )
        return self._send(request)

    def _redirect_get(
        self, url: httpx.URL, media: bool, timeout: httpx.Timeout | None
    ) -> httpx.Response:
        """A redirect hop: never the API key nor resource keys (only the client defaults)."""
        request = self._http.build_request(
            "GET",
            url,
            headers=dict(_MEDIA_HEADERS) if media else None,
            timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT,
        )
        return self._send(request)

    def _send(self, request: httpx.Request) -> httpx.Response:
        self._bucket.acquire(self._cancel)
        return self._http.send(request, stream=True)

    # -- bodies ------------------------------------------------------------------------------

    @staticmethod
    def _codings(resp: httpx.Response) -> list[str]:
        """``Content-Encoding`` tokens other than ``identity`` (lower-case, in order)."""
        tokens = resp.headers.get_list("content-encoding", split_commas=True)
        return [t for t in (x.strip().lower() for x in tokens) if t and t != "identity"]

    def _iter_body(self, resp: httpx.Response, limit: int) -> Iterator[bytes]:
        """Body bytes read with ``iter_raw`` (httpx never decodes them). An uncompressed body
        is passed through; one ``gzip``/``deflate`` layer is inflated with a capped
        ``decompressobj`` that stops once more than ``limit`` bytes were produced, so a
        compression bomb never materializes. Other or chained encodings: ``bad_response``.

        Once per RAW chunk (whether or not anything is yielded): the cancel event, the wall
        deadline (``2 x timeout_s``, ``timeout`` retry) and a cap of ``limit`` compressed bytes
        (``bad_response``), so a stream that inflates to nothing cannot hang the read."""
        codings = self._codings(resp)
        if codings and (len(codings) != 1 or codings[0] not in _DECODERS):
            raise make_error(R.BAD_RESPONSE, MSG_ENCODING)
        inflater = zlib.decompressobj(_DECODERS[codings[0]]) if codings else None
        deadline = time.monotonic() + 2 * self._settings.timeout_s
        received = 0
        produced = 0
        for chunk in resp.iter_raw(CHUNK_BYTES):
            self._check_cancel()
            if time.monotonic() > deadline:
                raise _Retry(make_error(R.TIMEOUT))
            received += len(chunk)
            if inflater is None:
                if received > limit:
                    # Identity body over the cap: keep its first ``limit + 1`` bytes (callers
                    # see the overflow: JSON fails, error bodies are truncated) and stop.
                    yield chunk[: len(chunk) - (received - limit) + 1]
                    return
                yield chunk
                continue
            if received > limit:
                raise make_error(R.BAD_RESPONSE)
            data = chunk
            while data:
                out = inflater.decompress(data, limit - produced + 1)
                produced += len(out)
                if out:
                    yield out
                if produced > limit or inflater.eof:
                    return
                data = inflater.unconsumed_tail

    def _read_limited(self, resp: httpx.Response, limit: int) -> bytes:
        """At most ``limit`` bytes of an error body; anything unreadable gives b"" (the
        status code alone then classifies the error). Cancellation still propagates."""
        buf = bytearray()
        try:
            for chunk in self._iter_body(resp, limit):
                buf += chunk
                if len(buf) >= limit:
                    break
        except DriveCancelled:
            raise
        except (DriveError, httpx.HTTPError, httpx.StreamError, zlib.error):
            return bytes(buf[:limit]) if not self._codings(resp) else b""
        return bytes(buf[:limit])

    def _read_json(self, resp: httpx.Response) -> Any:
        limit = MAX_JSON_BYTES
        buf = bytearray()
        for chunk in self._iter_body(resp, limit):
            buf += chunk
            if len(buf) > limit:
                raise make_error(R.BAD_RESPONSE)
        try:
            return json.loads(bytes(buf))
        except (ValueError, UnicodeDecodeError):
            raise make_error(R.BAD_RESPONSE) from None

    def _stream_body(
        self,
        resp: httpx.Response,
        sink: Callable[[bytes], object],
        expected_size: int | None,
        md5: str | None,
        cap: int,
    ) -> int:
        """Stream the raw body to ``sink`` with the cap, size and md5 checks (DESIGN §7.5).
        Any ``Content-Encoding`` is refused (``bad_response``) before a byte is read, and the
        body is read with ``iter_raw``, so the cap counts exactly the bytes received."""
        if self._codings(resp):
            raise make_error(R.BAD_RESPONSE, MSG_ENCODING)
        digest = hashlib.md5(usedforsecurity=False)
        n = 0
        for chunk in resp.iter_raw(CHUNK_BYTES):
            self._check_cancel()
            n += len(chunk)
            if n > cap:
                raise make_error(R.TOO_LARGE)
            if expected_size is not None and n > expected_size:
                # Drive's size is wrong: retried once, then reported.
                raise _Retry(
                    make_error(
                        R.TRUNCATED, "the download is larger than the file size Drive reported"
                    ),
                    limit=2,
                )
            digest.update(chunk)
            sink(chunk)
        if expected_size is not None and n < expected_size:
            raise _Retry(make_error(R.TRUNCATED))
        if md5 and digest.hexdigest() != md5.lower():
            raise _Retry(make_error(R.MD5_MISMATCH))
        return n
