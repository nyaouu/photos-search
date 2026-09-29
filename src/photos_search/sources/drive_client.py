"""Read-only Google Drive v3 client with an API key (DESIGN §7, ADR-031, ADR-036; tiered
design docs/tiered/DESIGN.md §7-10, ADR-042, ADR-045, ADR-048, ADR-049).

Rules enforced here:
- Only ``GET``. ``_api_get``, ``_redirect_get`` and ``_thumb_get`` are the only places that build
  a request, and ``_send`` is the only place that sends one.
- The API key is read from ``SecretStr`` only in ``_api_get``, after checking that the URL is
  ``https://www.googleapis.com``, and is sent only in the ``X-Goog-Api-Key`` header. It is never
  a default header, never in a URL, never on a redirect hop, never on a thumbnail request, never
  logged or raised.
- ``supportsAllDrives=true`` on every call; ``X-Goog-Drive-Resource-Keys`` when keys are known.
- Every request is admitted by the ``HostController`` of its class (API, MEDIA, THUMB): token
  bucket with jitter, AIMD concurrency, class-wide ``Retry-After`` pauses, and the class
  breaker. The legacy ``rate_per_s``/``burst`` bucket still caps all classes together.
- Retries with backoff for the ``CLIENT_RETRIED`` reasons, within a global retry budget.
  Hard blocks (Google's HTML "sorry" page on any status or redirect, ``downloadQuotaExceeded``)
  are never retried and open their class breaker; other RUN-scope errors open the global one.
- Every request (and hop) is recorded in the ``RequestLedger`` (never a URL or header).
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
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Final

import httpx
from dotenv import dotenv_values

from photos_search.http_client import (
    MAX_REDIRECTS,
    REDIRECT_STATUSES,
    Admission,
    ByteBudget,
    HostController,
    PacingConfig,
    RedirectRefused,
    RequestBudget,
    RetryBudget,
    RetryPolicy,
    TokenBucket,
    build_httpx_client,
    next_hop_url,
    parse_retry_after,
)
from photos_search.sources.base import (
    API_KEY_ENV,
    API_KEY_HEADER,
    CLASS_BREAKER_REASONS,
    DOCTOR_PROBE_FILE_ID,
    DOTENV_FILENAME,
    DRIVE_API_BASE,
    DRIVE_API_HOST,
    GET_FIELDS,
    LIST_BATCH_QUERY_MAX,
    LIST_FIELDS,
    LIST_FIELDS_WITH_PARENTS,
    LIST_PAGE_SIZE,
    RESOURCE_KEYS_HEADER,
    THUMB_HOST_RE,
    THUMB_IMAGE_MAGIC,
    USER_MESSAGES,
    ApiKeyLookup,
    CapabilityUrl,
    CircuitBreaker,
    CompositeBreaker,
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
    HostClass,
    KeyCheck,
    RequestPurpose,
    SecretStr,
    ThumbHint,
    is_valid_drive_id,
    is_valid_resource_key,
    redact,
    register_secret,
)
from photos_search.sources.ledger import RequestLedger

__all__ = [
    "DriveClient",
    "ErrorDetails",
    "classify_http_error",
    "format_resource_keys",
    "is_block_page",
    "is_retryable",
    "load_api_key",
    "make_error",
    "parse_error_body",
    "parse_file_meta",
    "parse_page",
    "thumbnail_url",
]

_log = logging.getLogger(__name__)

R = DriveErrorReason

CHUNK_BYTES: Final = 1024 * 1024
MAX_JSON_BYTES = 32 * 1024 * 1024
"""Cap on a (decompressed) list/get body: a files.list page of 1000 entries is well below 2 MB.
Read at call time (tests lower it)."""
MAX_ERROR_BODY_BYTES: Final = 64 * 1024
RETRY_STATUSES: Final[frozenset[int]] = frozenset({500, 502, 503, 504})
_NOT_SENT: Final = frozenset({"request_budget", "automated_traffic", "cancelled"})
"""Outcomes with status 0 whose final request was never sent (or already recorded as a hop).
A cancel during the wait for a response is also not a completed request."""
_UNHEALTHY: Final = frozenset(
    {"automated_traffic", "download_quota_exceeded", "rate_limited", "network", "timeout"}
)
"""Outcomes that never count as a healthy response (AIMD) or a successful probe."""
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
_BLOCK_MARKERS: Final[tuple[bytes, ...]] = (
    _AUTOMATED_TRAFFIC_MARKER,
    b"unusual traffic",
    b"/sorry/",
    b"captcha",
)
"""Lower-cased markers of Google's anti-automation pages (API_NOTES §6; ADR-042)."""


def is_block_page(body: bytes) -> bool:
    """True when ``body`` looks like Google's HTML block/CAPTCHA page (any status)."""
    head = body[:MAX_ERROR_BODY_BYTES].lower()
    return any(m in head for m in _BLOCK_MARKERS)


def _is_html(resp: httpx.Response) -> bool:
    ctype = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    return ctype in ("text/html", "application/xhtml+xml")


def _is_sorry_location(location: str | None) -> bool:
    """A redirect to Google's block page (``/sorry/...`` on any host)."""
    if not location:
        return False
    try:
        path = httpx.URL(location.strip()).path
    except (httpx.InvalidURL, ValueError, TypeError):
        return False
    return path.lower().startswith("/sorry")


def classify_http_error(status: int, body: bytes) -> DriveError:
    """Map a non-2xx response to a classified ``DriveError`` (plain message, status kept).

    A body carrying Google's HTML anti-automation page (not a JSON error) is AUTOMATED_TRAFFIC,
    not FORBIDDEN: the file is shared fine, but this network is temporarily blocked (ADR-038,
    widened to every status and marker by ADR-042).
    """
    if is_block_page(body) and not body.lstrip().startswith(b"{"):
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
    link = _opt_str(obj, "thumbnailLink")
    has_thumb = obj.get("hasThumbnail")
    width = height = rotation = None
    imm = obj.get("imageMediaMetadata")
    if isinstance(imm, dict):
        width = _opt_int(imm.get("width"), 1, 1_000_000)
        height = _opt_int(imm.get("height"), 1, 1_000_000)
        rotation = _opt_int(imm.get("rotation"), 0, 3)
    parents_raw = obj.get("parents")
    parents: tuple[str, ...] = ()
    if isinstance(parents_raw, list):
        parents = tuple(p for p in parents_raw if isinstance(p, str) and is_valid_drive_id(p))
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
        thumbnail_link=CapabilityUrl(link) if link else None,
        has_thumbnail=has_thumb if isinstance(has_thumb, bool) else None,
        width=width,
        height=height,
        rotation=rotation,
        parents=parents,
    )


def _opt_int(value: Any, lo: int, hi: int) -> int | None:
    """An integer in ``[lo, hi]`` (Drive sends JSON numbers; strings of digits are accepted)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and value.isascii() and value.isdigit():
        value = int(value)
    if isinstance(value, int) and lo <= value <= hi:
        return value
    return None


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


_THUMB_SUFFIX_RE: Final = re.compile(
    r"=(?:s\d{1,5}(?:-[a-z0-9-]*)?|w\d{1,5}-h\d{1,5}(?:-[a-z0-9-]*)?)$"
)
"""The trailing size suffix of a ``thumbnailLink`` path (``=s220``, ``=w400-h300-p``...)."""
_THUMB_TYPES: Final = frozenset({"image/jpeg", "image/png", "image/webp", "image/gif"})
_THUMB_HEADERS: Final[Mapping[str, str]] = {"Accept": "image/*", "Accept-Encoding": "identity"}
_THUMB_UNAVAILABLE_STATUSES: Final = frozenset({403, 404, 410})


class _ThumbRefused(ValueError):
    """A thumbnail URL or hop that fails the THUMB rules (message never has a URL)."""


def _check_thumb_url(url: httpx.URL) -> httpx.URL:
    if url.scheme != "https":
        raise _ThumbRefused("thumbnail link is not https")
    if url.userinfo:
        raise _ThumbRefused("thumbnail link has user information")
    if url.port is not None and url.port != 443:
        raise _ThumbRefused("thumbnail link uses a non-default port")
    if url.fragment:
        raise _ThumbRefused("thumbnail link has a fragment")
    host = url.host.lower().rstrip(".")
    if not host.isascii() or THUMB_HOST_RE.fullmatch(host) is None:
        raise _ThumbRefused("thumbnail host is not an allowed Google thumbnail host")
    return url


def thumbnail_url(link: str, size: int) -> httpx.URL:
    """``link`` with its trailing size suffix replaced by ``=s<size>`` (appended when absent),
    validated before and after the rewrite (ADR-049). Raises ``ValueError`` (no URL in it)."""
    try:
        url = _check_thumb_url(httpx.URL(link.strip()))
    except (httpx.InvalidURL, TypeError) as exc:
        raise _ThumbRefused("thumbnail link is not a valid URL") from exc
    path = url.path
    base = _THUMB_SUFFIX_RE.sub("", path)
    new_path = f"{base}=s{int(size)}"
    try:
        out = url.copy_with(path=new_path)
    except (httpx.InvalidURL, ValueError, TypeError) as exc:
        raise _ThumbRefused("thumbnail link could not be rewritten") from exc
    return _check_thumb_url(out)


def _sniff_image(data: bytes) -> bool:
    if any(data.startswith(m) for m in THUMB_IMAGE_MAGIC):
        return True
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"


@dataclass(slots=True)
class _Call:
    """One logical request (all its attempts) for the ledger and the controllers."""

    host: HostClass
    purpose: RequestPurpose
    attempt: int = 0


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
        ledger: RequestLedger | None = None,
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
        self._budget = ByteBudget(settings.inflight_bytes)
        self._policy = RetryPolicy(settings.max_attempts, settings.max_backoff_s)
        self._retry_budget = RetryBudget(settings.retry_budget)
        self._request_budget = RequestBudget(settings.max_requests)
        self._ledger = ledger if ledger is not None else RequestLedger()
        self._class_breakers: dict[HostClass, CircuitBreaker] = {
            h: CircuitBreaker() for h in HostClass
        }
        self._breaker = CompositeBreaker(self._class_breakers)
        self._ctl: dict[HostClass, HostController] = {
            h: HostController(
                str(h),
                self._pacing(h),
                self._class_breakers[h],
                rng=self._rng,
                wait=self._wait,
                max_pause_s=settings.max_backoff_s,
                on_event=self._ledger.event,
                global_breaker=None,
            )
            for h in HostClass
        }
        for ctl in self._ctl.values():
            ctl._global = self._breaker
        self._closed = False

    def _pacing(self, host: HostClass) -> PacingConfig:
        s = self._settings
        cap = max(1, s.concurrency)
        prefix = {HostClass.API: "api", HostClass.MEDIA: "media", HostClass.THUMB: "thumb"}[host]
        max_limit = min(int(getattr(s, f"{prefix}_max")), cap)
        start = min(int(getattr(s, f"{prefix}_start")), max_limit)
        return PacingConfig(
            rate_per_s=float(getattr(s, f"{prefix}_rate")),
            burst=int(getattr(s, f"{prefix}_burst")),
            start=start,
            max_limit=max_limit,
            jitter=s.jitter,
            increase_after=s.aimd_increase_after,
            wait_on_block_s=s.wait_on_block_min * 60.0,
            byte_rate=s.media_mbps * 1024 * 1024 if host is HostClass.MEDIA else 0.0,
            fail_streak=5 if host is HostClass.THUMB else 0,
            fail_ratio=0.2 if host is HostClass.THUMB else 0.0,
        )

    # -- public API --------------------------------------------------------------------------

    @property
    def breaker(self) -> CompositeBreaker:
        return self._breaker

    def breaker_for(self, host: HostClass) -> CircuitBreaker:
        return self._class_breakers[host]

    def controller(self, host: HostClass) -> HostController:
        return self._ctl[host]

    @property
    def ledger(self) -> RequestLedger:
        return self._ledger

    @property
    def byte_budget(self) -> ByteBudget:
        return self._budget

    @property
    def retry_budget(self) -> RetryBudget:
        return self._retry_budget

    @property
    def request_budget(self) -> RequestBudget:
        return self._request_budget

    @property
    def settings(self) -> DriveSettings:
        return self._settings

    def get_metadata(
        self,
        file_id: str,
        *,
        resource_keys: Mapping[str, str] | None = None,
        purpose: RequestPurpose = RequestPurpose.GET,
    ) -> DriveFileMeta:
        self._require_id(file_id)
        params = {"fields": GET_FIELDS, "supportsAllDrives": "true"}

        def handle(resp: httpx.Response) -> DriveFileMeta:
            data = self._read_json(resp)
            try:
                return parse_file_meta(data)
            except ValueError as exc:
                raise make_error(R.BAD_RESPONSE) from exc

        return self._call(
            f"/files/{file_id}", params, resource_keys, handle, _Call(HostClass.API, purpose)
        )

    def list_children(
        self, folder_id: str, *, resource_keys: Mapping[str, str] | None = None
    ) -> Iterator[DrivePage]:
        self._require_id(folder_id)
        return self._list(
            f"'{folder_id}' in parents and trashed = false", LIST_FIELDS, resource_keys
        )

    def list_children_multi(
        self, folder_ids: list[str], *, resource_keys: Mapping[str, str] | None = None
    ) -> Iterator[DrivePage]:
        """Every page of one OR'ed-parents query over ``folder_ids`` (ADR-043). Each file
        carries ``parents``; the caller attributes files and falls back when they are missing."""
        if not folder_ids or len(folder_ids) > LIST_BATCH_QUERY_MAX:
            raise make_error(R.BAD_REQUEST, "invalid number of folders for one query")
        for f in folder_ids:
            self._require_id(f)
        ors = " or ".join(f"'{f}' in parents" for f in folder_ids)
        return self._list(f"({ors}) and trashed = false", LIST_FIELDS_WITH_PARENTS, resource_keys)

    def _list(
        self, q: str, fields: str, resource_keys: Mapping[str, str] | None
    ) -> Iterator[DrivePage]:
        base = {
            "q": q,
            "fields": fields,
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
            page = self._call(
                "/files", params, resource_keys, handle, _Call(HostClass.API, RequestPurpose.LIST)
            )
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
        purpose: RequestPurpose = RequestPurpose.MEDIA_ANALYSIS,
    ) -> FetchedBlob:
        self._require_id(file_id)
        cap = self._settings.max_file_bytes
        self._precheck_size(expected_size, cap)
        self._precheck_breakers(HostClass.MEDIA)
        reservation = self._budget.reserve(expected_size or cap, self._cancel)
        try:
            chunks: list[bytes] = []

            def handle(resp: httpx.Response) -> int:
                chunks.clear()
                return self._stream_body(resp, chunks.append, expected_size, md5, cap)

            n = self._call(
                f"/files/{file_id}",
                self._media_params(),
                resource_keys,
                handle,
                _Call(HostClass.MEDIA, purpose),
                media=True,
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
        purpose: RequestPurpose = RequestPurpose.MEDIA_EXPORT,
    ) -> int:
        self._require_id(file_id)
        cap = self._settings.max_file_bytes
        self._precheck_size(expected_size, cap)
        self._precheck_breakers(HostClass.MEDIA)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(dest, flags, 0o644)
        try:
            with os.fdopen(fd, "wb") as fh:

                def handle(resp: httpx.Response) -> int:
                    fh.seek(0)
                    fh.truncate()
                    return self._stream_body(resp, fh.write, expected_size, md5, cap)

                n = self._call(
                    f"/files/{file_id}",
                    self._media_params(),
                    resource_keys,
                    handle,
                    _Call(HostClass.MEDIA, purpose),
                    media=True,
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

    def fetch_thumbnail(
        self,
        link: CapabilityUrl,
        *,
        hint: ThumbHint,
        validate: Callable[[bytes], None] | None = None,
    ) -> FetchedBlob:
        """GET a thumbnail (DESIGN §5.2): THUMB class, no key, allow-listed hosts only, image
        type and signature checked, capped. Item failures count toward the THUMB failure
        breaker (review finding CR-2)."""
        if not isinstance(link, CapabilityUrl):
            raise TypeError("link must be a CapabilityUrl")
        size = hint.requested_px or self._settings.thumb_size
        try:
            url = thumbnail_url(link.get_url(), size)
        except ValueError:
            raise make_error(R.BAD_THUMBNAIL, "the thumbnail link is not an allowed URL") from None
        cap = self._settings.max_thumb_bytes
        self._precheck_breakers(HostClass.THUMB)
        buf = bytearray()

        def handle(resp: httpx.Response) -> int:
            buf.clear()
            ctype = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if _is_html(resp):
                body = self._read_limited(resp, MAX_ERROR_BODY_BYTES)
                if is_block_page(body):
                    raise make_error(R.AUTOMATED_TRAFFIC, status=resp.status_code)
                raise make_error(R.BAD_THUMBNAIL, status=resp.status_code)
            if ctype not in _THUMB_TYPES or self._codings(resp):
                raise make_error(R.BAD_THUMBNAIL, status=resp.status_code)
            deadline = time.monotonic() + 2 * self._settings.timeout_s
            for chunk in resp.iter_raw(CHUNK_BYTES):
                self._check_cancel()
                if time.monotonic() > deadline:
                    raise _Retry(make_error(R.TIMEOUT))
                buf.extend(chunk)
                if len(buf) > cap:
                    raise make_error(R.BAD_THUMBNAIL, "the thumbnail is larger than allowed")
            if not buf or not _sniff_image(bytes(buf[:16])):
                raise make_error(R.BAD_THUMBNAIL, status=resp.status_code)
            return len(buf)

        ctl = self._ctl[HostClass.THUMB]
        try:
            n = self._call_url(url, handle, _Call(HostClass.THUMB, RequestPurpose.THUMBNAIL))
        except DriveError as exc:
            if exc.reason in (R.THUMBNAIL_UNAVAILABLE, R.BAD_THUMBNAIL):
                trip = make_error(
                    R.THUMBNAIL_UNAVAILABLE,
                    "Google Drive thumbnails keep failing; the remaining images are deferred",
                    scope=ErrorScope.RUN,
                )
                ctl.note_item(failed=True, error=trip)
            raise
        data = bytes(buf)
        buf.clear()
        if validate is not None:
            try:
                validate(data)  # e.g. too small / orientation (raises BAD_THUMBNAIL)
            except DriveError as exc:
                if exc.reason is R.BAD_THUMBNAIL and getattr(exc, "thumb_failure", True):
                    ctl.note_item(
                        failed=True,
                        error=make_error(
                            R.THUMBNAIL_UNAVAILABLE,
                            "Google Drive thumbnails keep failing; the remaining images are "
                            "deferred",
                            scope=ErrorScope.RUN,
                        ),
                    )
                raise
        ctl.note_item(failed=False)
        reservation = self._budget.reserve(n, self._cancel)
        return FetchedBlob(data, reservation.release, thumb=hint)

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
                _Call(HostClass.API, RequestPurpose.DOCTOR),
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

    def _precheck_breakers(self, host: HostClass) -> None:
        """Fail fast (no network, no budget reservation) when the global breaker or an open,
        non-waiting class breaker refuses ``host``."""
        self._breaker.check()
        b = self._class_breakers[host]
        if b.is_open and self._settings.wait_on_block_min <= 0:
            b.check()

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

    def _finish(self, error: DriveError, host: HostClass, trip: bool) -> DriveError:
        """Trip the right breaker for a RUN-scope error (ADR-042) and return the error."""
        if not trip or error.scope is not ErrorScope.RUN or isinstance(error, DriveCircuitOpen):
            return error
        if error.reason in CLASS_BREAKER_REASONS:
            # alt=media is served by the same host and project quota as the API, so an API
            # block or rate limit stops MEDIA too; a MEDIA block leaves listing working (ADR-038,
            # ADR-042); THUMB is independent.
            hosts = [host, HostClass.MEDIA] if host is HostClass.API else [host]
            opened = False
            for h in hosts:
                opened = self._ctl[h].trip(error) or opened
            where = "/".join(str(h) for h in hosts)
        else:
            opened = self._breaker.trip(error)
            where = "global"
            if opened:
                self._ledger.event("global", "open", str(error.reason))
        if opened:
            _log.debug(redact(f"Google Drive {where} circuit breaker opened: {error.reason}"))
        return error

    def _call[T](
        self,
        path: str,
        params: Mapping[str, str],
        resource_keys: Mapping[str, str] | None,
        handler: Callable[[httpx.Response], T],
        call: _Call,
        *,
        media: bool = False,
        max_attempts: int | None = None,
        timeout: httpx.Timeout | None = None,
        trip: bool = True,
    ) -> T:
        def attempt() -> T:
            return self._attempt(path, params, resource_keys, handler, media, timeout, call)

        return self._retrying(attempt, call, max_attempts=max_attempts, trip=trip)

    def _call_url[T](
        self, url: httpx.URL, handler: Callable[[httpx.Response], T], call: _Call
    ) -> T:
        def attempt() -> T:
            return self._thumb_attempt(url, handler, call)

        return self._retrying(attempt, call, max_attempts=None, trip=True)

    def _retrying[T](
        self,
        attempt: Callable[[], T],
        call: _Call,
        *,
        max_attempts: int | None,
        trip: bool,
    ) -> T:
        attempts = max_attempts if max_attempts is not None else self._policy.max_attempts
        failures = 0
        ctl = self._ctl[call.host]
        while True:
            self._breaker.check()
            self._check_cancel()
            try:
                return attempt()
            except _Retry as retry:
                failures += 1
                limit = attempts if retry.limit is None else min(attempts, retry.limit)
                err = retry.error
                if failures >= limit or not self._retry_budget.try_spend():
                    raise self._finish(err, call.host, trip) from None
                delay = self._policy.delay(failures - 1, self._rng, retry.retry_after)
                if err.reason is R.RATE_LIMITED:
                    ctl.on_rate_limited(delay)
                status = f", HTTP {err.status}" if err.status is not None else ""
                _log.debug(
                    redact(
                        f"Google Drive {call.host} request failed ({err.reason}{status}); "
                        f"retry {failures}/{limit - 1} in {delay:.1f}s"
                    )
                )
                self._wait(delay)
                call.attempt += 1
            except (DriveCancelled, DriveCircuitOpen):
                raise
            except DriveError as err:
                raise self._finish(err, call.host, trip) from None

    def _admit(self, call: _Call) -> Admission:
        return self._ctl[call.host].admit(self._cancel)

    def _complete(
        self,
        admission: Admission,
        call: _Call,
        *,
        status: int,
        n_bytes: int,
        t0: float,
        outcome: str,
        purpose: RequestPurpose | None = None,
    ) -> None:
        """Ledger record + controller outcome for one request. Nothing is recorded when no
        response was received because nothing was sent (request budget, a breaker check or a
        refused ``/sorry/`` hop, which ``_hop`` already recorded)."""
        ctl = self._ctl[call.host]
        if status == 0 and outcome in _NOT_SENT:
            # Nothing reached Google: a probe proves nothing (never resets its breaker).
            ok = outcome != "automated_traffic" and not admission.probe
            ctl.finish(admission, ok=ok)
            return
        healthy = outcome == "ok" or (
            200 <= status < 500 and status != 429 and outcome not in _UNHEALTHY
        )
        self._ledger.record(
            call.host,
            purpose or call.purpose,
            status=status,
            n_bytes=n_bytes,
            latency_s=time.monotonic() - t0,
            retry=call.attempt > 0,
            outcome=outcome,
        )
        if healthy:
            ctl.on_healthy()
        ctl.finish(admission, ok=healthy)

    def _attempt[T](
        self,
        path: str,
        params: Mapping[str, str],
        resource_keys: Mapping[str, str] | None,
        handler: Callable[[httpx.Response], T],
        media: bool,
        timeout: httpx.Timeout | None,
        call: _Call,
    ) -> T:
        admission = self._admit(call)
        t0 = time.monotonic()
        status = 0
        n_bytes = 0
        outcome = "ok"
        try:
            try:
                resp = self._open(
                    path, params, resource_keys, media, timeout, call, probe=admission.probe
                )
                status = resp.status_code
                try:
                    if 200 <= resp.status_code < 300:
                        if _is_html(resp):
                            body = self._read_limited(resp, MAX_ERROR_BODY_BYTES)
                            if is_block_page(body):
                                raise make_error(R.AUTOMATED_TRAFFIC, status=resp.status_code)
                            raise make_error(R.BAD_RESPONSE, status=resp.status_code)
                        result = handler(resp)
                        n_bytes = resp.num_bytes_downloaded
                        return result
                    body = self._read_limited(resp, MAX_ERROR_BODY_BYTES)
                    n_bytes = resp.num_bytes_downloaded
                    err = classify_http_error(resp.status_code, body)
                    if is_retryable(err):
                        raise _Retry(err, parse_retry_after(resp.headers.get("retry-after")))
                    raise err
                finally:
                    n_bytes = max(n_bytes, resp.num_bytes_downloaded)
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
        except _Retry as retry:
            outcome = str(retry.error.reason)
            raise
        except DriveError as err:
            outcome = str(err.reason)
            raise
        except BaseException:
            outcome = "cancelled"
            raise
        finally:
            self._complete(admission, call, status=status, n_bytes=n_bytes, t0=t0, outcome=outcome)

    def _thumb_attempt[T](
        self, url: httpx.URL, handler: Callable[[httpx.Response], T], call: _Call
    ) -> T:
        admission = self._admit(call)
        t0 = time.monotonic()
        status = 0
        n_bytes = 0
        outcome = "ok"
        try:
            try:
                resp = self._open_thumb(url, call, probe=admission.probe)
                status = resp.status_code
                try:
                    if 200 <= resp.status_code < 300:
                        result = handler(resp)
                        n_bytes = resp.num_bytes_downloaded
                        return result
                    body = self._read_limited(resp, MAX_ERROR_BODY_BYTES)
                    if is_block_page(body):
                        raise make_error(R.AUTOMATED_TRAFFIC, status=resp.status_code)
                    if resp.status_code == 429:
                        raise _Retry(
                            make_error(R.RATE_LIMITED, status=429),
                            parse_retry_after(resp.headers.get("retry-after")),
                        )
                    if resp.status_code in RETRY_STATUSES:
                        raise _Retry(make_error(R.SERVER_ERROR, status=resp.status_code))
                    if resp.status_code in _THUMB_UNAVAILABLE_STATUSES:
                        raise make_error(R.THUMBNAIL_UNAVAILABLE, status=resp.status_code)
                    raise make_error(R.BAD_THUMBNAIL, status=resp.status_code)
                finally:
                    n_bytes = max(n_bytes, resp.num_bytes_downloaded)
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
                raise make_error(R.BAD_THUMBNAIL) from None
        except _Retry as retry:
            outcome = str(retry.error.reason)
            raise
        except DriveError as err:
            outcome = str(err.reason)
            raise
        except BaseException:
            outcome = "cancelled"
            raise
        finally:
            self._complete(admission, call, status=status, n_bytes=n_bytes, t0=t0, outcome=outcome)

    def _hop(self, resp: httpx.Response, call: _Call, *, thumb: bool) -> httpx.URL:
        """Validate one redirect hop. A ``/sorry/`` target is a hard block (ADR-042)."""
        location = resp.headers.get("location")
        base_url = resp.url
        sorry = _is_sorry_location(location)
        self._ledger.record(
            call.host,
            RequestPurpose.HOP,
            status=resp.status_code,
            n_bytes=0,
            latency_s=0.0,
            retry=call.attempt > 0,
            outcome="automated_traffic" if sorry else "hop",
        )
        resp.close()
        if sorry:
            raise make_error(R.AUTOMATED_TRAFFIC, status=resp.status_code)
        if thumb:
            if not location or not location.strip():
                raise make_error(R.BAD_THUMBNAIL, "the thumbnail redirect has no Location")
            try:
                target = base_url.join(location.strip())
            except (httpx.InvalidURL, ValueError, TypeError):
                raise make_error(R.BAD_THUMBNAIL, "the thumbnail redirect was refused") from None
            try:
                return _check_thumb_url(target)
            except _ThumbRefused:
                host = target.host.lower().rstrip(".")
                if host == "google.com" or host.endswith(".google.com"):
                    # A Google page outside the thumbnail hosts (CR-3): treat as a block.
                    raise make_error(R.AUTOMATED_TRAFFIC, status=resp.status_code) from None
                raise make_error(R.BAD_THUMBNAIL, "the thumbnail redirect was refused") from None
        try:
            return next_hop_url(base_url, location)
        except RedirectRefused as exc:
            raise make_error(R.BAD_RESPONSE, f"{USER_MESSAGES[R.BAD_RESPONSE]} ({exc})") from None

    def _open(
        self,
        path: str,
        params: Mapping[str, str],
        resource_keys: Mapping[str, str] | None,
        media: bool,
        timeout: httpx.Timeout | None,
        call: _Call,
        *,
        probe: bool = False,
    ) -> httpx.Response:
        """Send the API request and follow at most ``MAX_REDIRECTS`` validated hops."""
        resp = self._api_get(path, params, resource_keys, media, timeout)
        hops = 0
        while resp.status_code in REDIRECT_STATUSES:
            hops += 1
            if hops > MAX_REDIRECTS:
                resp.close()
                raise make_error(R.BAD_RESPONSE, "Google Drive redirected too many times")
            url = self._hop(resp, call, thumb=False)
            self._breaker.check()
            if not probe:  # the wait-on-block probe runs while its breaker is still open
                self._class_breakers[call.host].check()
            self._check_cancel()
            resp = self._redirect_get(url, media, timeout)
        return resp

    def _open_thumb(self, url: httpx.URL, call: _Call, *, probe: bool = False) -> httpx.Response:
        resp = self._thumb_get(url)
        hops = 0
        while resp.status_code in REDIRECT_STATUSES:
            hops += 1
            if hops > MAX_REDIRECTS:
                resp.close()
                raise make_error(R.BAD_THUMBNAIL, "the thumbnail redirected too many times")
            nxt = self._hop(resp, call, thumb=True)
            self._breaker.check()
            if not probe:  # the wait-on-block probe runs while its breaker is still open
                self._class_breakers[call.host].check()
            self._check_cancel()
            resp = self._thumb_get(nxt)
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
        return self._send(request, legacy=not media)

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

    def _thumb_get(self, url: httpx.URL) -> httpx.Response:
        """A thumbnail request: allow-listed host (checked again here), never the API key or
        resource keys, never cookies (the client's jar stores nothing)."""
        _check_thumb_url(url)
        request = self._http.build_request("GET", url, headers=dict(_THUMB_HEADERS))
        if API_KEY_HEADER.lower() in {k.lower() for k in request.headers}:
            raise make_error(R.BAD_REQUEST, "refusing to send the API key to a thumbnail host")
        return self._send(request)

    def _send(self, request: httpx.Request, *, legacy: bool = False) -> httpx.Response:
        """The single sender: request budget, the legacy ``rate_per_s`` bucket (API requests
        only; media and thumbnails have their own class buckets), then httpx."""
        if request.method != "GET":
            raise make_error(R.BAD_REQUEST, "only GET requests are allowed")
        if not self._request_budget.try_take():
            raise make_error(R.REQUEST_BUDGET)
        if legacy:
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
        media_ctl = self._ctl[HostClass.MEDIA]
        for chunk in resp.iter_raw(CHUNK_BYTES):
            self._check_cancel()
            media_ctl.throttle_bytes(len(chunk), self._cancel)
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
