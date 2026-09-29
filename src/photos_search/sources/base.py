"""Frozen contracts for image sources (local folders and public Google Drive links).

Design: ``docs/drive/DESIGN.md``. Decisions: ADR-024 .. ADR-037 in ``docs/DECISIONS.md``.
Changing anything here requires an ADR.

Rules for this module:
- Imports only the stdlib and ``photos_search.types``. It never imports ``httpx`` or ``dotenv``.
- No implementations beyond trivial helpers (id and version-key helpers, ``SecretStr``,
  ``redact``, ``RedactingFilter``, ``FetchedBlob``, ``CircuitBreaker``, the ``DriveError``
  constructors and ``DriveSettings`` validation).

Ownership of the implementations (DESIGN §3):
- drive-engineer: ``sources/drive_url.py`` (``parse_drive_url``), ``sources/drive_names.py``
  (``sanitize_component``, ``collision_key``, ``assign_names``, ``assign_root_dirs``),
  ``sources/drive_client.py`` (``DriveClient``, ``load_api_key``, error mapping),
  ``sources/drive.py`` (``resolve_link``, ``DriveSource``, traversal), ``http_client.py`` (retry,
  rate limit, byte budget).
- pipeline-engineer: ``sources/local.py`` (``LocalSource``), ``index.py`` (migration and
  ``DriveIndexProtocol``), ``pipeline.py`` (``fetch`` hook), ``export.py`` (``write_reports``
  ``sources=`` kwarg), ``export_drive.py`` (``export_drive_results``), ``config.py``, ``cli.py``.
- vision-engineer: ``imageio.decode_bytes``.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import threading
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Final, NoReturn, Protocol, runtime_checkable

from photos_search.types import DecodeResult, ImageRecord, ImageResult

# --------------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------------

DRIVE_SOURCE_PREFIX: Final = "drive:"
"""``ImageRecord.path`` / cache ``abs_path`` for a Drive file is ``drive:<fileId>`` (ADR-024)."""

DRIVE_EXPORT_DIR: Final = "drive"
"""First component of every Drive ``rel_path``: ``drive/<root dir>/<sanitized path>``."""

DRIVE_MANIFEST_DIR: Final = ".drive"
"""Per-root Drive export manifests live at ``outputs/.drive/<rootId>.json`` (ADR-028)."""

DRIVE_MANIFEST_VERSION: Final = 1

SHORT_ID_LEN: Final = 8
"""Characters of a Drive id used in root dir names and duplicate-name suffixes."""

MAX_NAME_BYTES: Final = 200
"""UTF-8 byte cap for one sanitized path component, suffix and extension included (ADR-029)."""

MAX_EXTENSION_BYTES: Final = 16
"""A trailing ``.xxx`` longer than this (UTF-8 bytes, dot included) is not treated as an
extension by the sanitizer (it is truncated like the rest of the stem)."""

SOURCE_REPORT_COLUMNS: Final[tuple[str, ...]] = (
    "source_kind",
    "source_id",
    "web_link",
    "error_reason",
)
"""Appended after ``types.REPORT_COLUMNS`` ONLY when a run includes a Drive source (ADR-027)."""

TIER_REPORT_COLUMNS: Final[tuple[str, ...]] = ("analysis_tier", "deferred_reason")
"""Appended after ``SOURCE_REPORT_COLUMNS`` in the same reports (ADR-041; append-only)."""

DEFERRED_STATUS: Final = "deferred"
"""Report ``status`` of a Drive image that is not finished this run (ADR-041). Not a
``MatchStatus`` member, so local-only reports never change."""

THUMB_VERSION_SUFFIX: Final = "|tier:thumb"
"""Appended to a Drive ``version_key`` for a cached Tier 1 (thumbnail) analysis (ADR-040)."""

API_KEY_ENV: Final = "PHOTOS_SEARCH_DRIVE_API_KEY"
DOTENV_FILENAME: Final = ".env"
"""Looked up in the current working directory; read with ``dotenv_values`` (never exported)."""

DRIVE_API_BASE: Final = "https://www.googleapis.com/drive/v3"
DRIVE_API_HOST: Final = "www.googleapis.com"
API_KEY_HEADER: Final = "X-Goog-Api-Key"
RESOURCE_KEYS_HEADER: Final = "X-Goog-Drive-Resource-Keys"
USER_AGENT_TEMPLATE: Final = "photos-search/{version}"

FOLDER_MIME: Final = "application/vnd.google-apps.folder"
SHORTCUT_MIME: Final = "application/vnd.google-apps.shortcut"
GOOGLE_APPS_MIME_PREFIX: Final = "application/vnd.google-apps."

SUPPORTED_IMAGE_MIME_TYPES: Final[frozenset[str]] = frozenset(
    {
        "image/jpeg",
        "image/pjpeg",
        "image/png",
        "image/webp",
        "image/bmp",
        "image/x-ms-bmp",
        "image/heic",
        "image/heif",
        "image/heic-sequence",
        "image/heif-sequence",
        "image/avif",
        "image/avif-sequence",
        "image/tiff",
        "image/gif",
        "image/mpo",
    }
)
"""A Drive blob is an image candidate when its name passes ``imageio.is_image_file`` OR its
``mimeType`` is in this set (ADR-033). Other ``image/*`` types are skipped as ``not_image``."""

LIST_PAGE_SIZE: Final = 1000
"""Always sent explicitly: the server default differs between My Drive and shared drives."""

IMAGE_FIELDS: Final = "thumbnailLink,hasThumbnail,imageMediaMetadata(width,height,rotation)"
"""Per-file fields that Tier 1 needs (docs/tiered/DESIGN.md §3, API_NOTES §1)."""

LIST_FIELDS: Final = (
    "nextPageToken,incompleteSearch,files(id,name,mimeType,size,md5Checksum,modifiedTime,"
    f"resourceKey,webViewLink,shortcutDetails,capabilities/canDownload,{IMAGE_FIELDS})"
)
"""``fields`` for ``files.list`` (API_NOTES §2). A typo gives HTTP 400 on every call; tested."""

LIST_FIELDS_WITH_PARENTS: Final = LIST_FIELDS[:-1] + ",parents)"
"""``fields`` for an OR'ed-parents listing of several folders (ADR-043)."""

GET_FIELDS: Final = (
    "id,name,mimeType,size,md5Checksum,modifiedTime,resourceKey,webViewLink,"
    f"shortcutDetails,capabilities/canDownload,driveId,{IMAGE_FIELDS}"
)
"""``fields`` for ``files.get`` metadata calls (root resolution, file-shortcut targets, T8
thumbnail refreshes)."""

THUMB_HOST_RE: Final = re.compile(r"lh[0-9]{1,2}\.googleusercontent\.com")
"""A ``thumbnailLink`` (and every redirect hop of a thumbnail fetch) is fetched only when its
lower-cased host fully matches this pattern, over https on the default port, without userinfo.
Never with the API key or cookies. ``*.googleusercontent.com`` as a whole is NOT trusted for
thumbnails (it includes user-controlled hosts); widening this list needs an ADR (ADR-049)."""

THUMB_IMAGE_MAGIC: Final[tuple[bytes, ...]] = (
    b"\xff\xd8\xff",  # JPEG
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"GIF87a",
    b"GIF89a",
)
"""Accepted thumbnail body signatures (WebP is checked separately: ``RIFF....WEBP``)."""

LIST_BATCH_QUERY_MAX: Final = 30
"""Upper bound of folders in one OR'ed-parents query (API_NOTES §4)."""

DRIVE_TEMP_NAME_RE: Final = re.compile(r"^\..+\.tmp-\d+$")
"""Drive export temp files ``.<name>.tmp-<pid>``. Sanitized names never start with ``.``, so a
match under ``<bucket>/drive/<root dir>/`` is always an orphaned temp file (DESIGN §11.2)."""

MAX_BLOCKING_S: Final = 25.0
"""Upper bound of one blocking network step (connect <= 5 s plus one read <= 20 s), kept below
``pipeline.JOIN_TIMEOUT_S = 30`` (ADR-016). DNS resolution is not covered (DESIGN §7.6)."""

DOCTOR_PROBE_FILE_ID: Final = "0"
"""``doctor`` validates the key with ``files.get`` on this id: 404 ``notFound`` means the key
and the Drive API are fine (DESIGN §13.4; needs a live check)."""


# --------------------------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------------------------


class SourceKind(StrEnum):
    """Where an image came from. Written to the ``source_kind`` report column."""

    LOCAL = "local"
    DRIVE = "drive"


class LinkKind(StrEnum):
    """What a parsed Drive link points to. ``UNKNOWN`` (``/open?id=``, bare ids) is resolved by
    ``files.get``; a resolved ``DriveRoot`` is always FOLDER or FILE."""

    FOLDER = "folder"
    FILE = "file"
    UNKNOWN = "unknown"


class HostClass(StrEnum):
    """Pacing and breaker classes (docs/tiered/DESIGN.md §7-8, ADR-042, ADR-045)."""

    API = "api"
    """``www.googleapis.com`` metadata and listing calls."""
    MEDIA = "media"
    """``alt=media`` downloads and their ``googleusercontent`` redirect hops."""
    THUMB = "thumb"
    """``thumbnailLink`` fetches (``lh<N>.googleusercontent.com``; never the API key)."""


class RequestPurpose(StrEnum):
    """Why a request was sent (request ledger, ADR-048)."""

    LIST = "list"
    GET = "get"
    REFRESH = "refresh"
    PROBE = "probe"
    DOCTOR = "doctor"
    THUMBNAIL = "thumbnail"
    MEDIA_ANALYSIS = "media_analysis"
    MEDIA_EXPORT = "media_export"
    HOP = "hop"


class AnalysisTier(StrEnum):
    """Which bytes a cached Drive analysis came from (report column ``analysis_tier``)."""

    FULL = "full"
    THUMBNAIL = "thumbnail"


class DriveTier(StrEnum):
    """``--drive-tier`` (ADR-039)."""

    AUTO = "auto"
    THUMBNAIL_ONLY = "thumbnail-only"
    FULL = "full"


class ThumbOrientation(StrEnum):
    """How a thumbnail's orientation is treated (ADR-044)."""

    UPRIGHT = "upright"
    """Trust that ``thumbnailLink`` images are displayed upright (EXIF applied by Google)."""
    METADATA = "metadata"
    """Rotate clockwise by ``imageMediaMetadata.rotation`` x 90 degrees before analysis."""


class SkipReason(StrEnum):
    """Why a listed Drive entry is not indexed (``SkippedItem.reason``; ADR-033)."""

    GOOGLE_NATIVE = "google_native"
    """``application/vnd.google-apps.*`` other than folder and shortcut (Docs, Sheets, ...)."""
    NOT_IMAGE = "not_image"
    """Neither a supported extension nor a supported image MIME type."""
    HIDDEN = "hidden"
    """Name starts with ``.`` (parity with local discovery, which skips dot names)."""
    TOO_LARGE = "too_large"
    """``size`` above ``DriveSettings.max_file_mb``."""
    CANNOT_DOWNLOAD = "cannot_download"
    """``capabilities.canDownload == false`` (the owner disabled downloads)."""
    SHORTCUT_CYCLE = "shortcut_cycle"
    """Folder shortcut whose target is the current folder or one of its ancestors."""
    SHORTCUT_UNAVAILABLE = "shortcut_unavailable"
    """``files.get`` on a shortcut target failed (not public, deleted, or a transient error)."""
    DUPLICATE = "duplicate"
    """A file or folder id already reached in this root (through a shortcut or twice)."""
    DEPTH_LIMIT = "depth_limit"
    """A folder deeper than ``DriveSettings.max_depth``; its contents were not listed."""
    MAX_FILES = "max_files"
    """Listing stopped at ``DriveSettings.max_files`` image candidates."""
    FOLDER_ERROR = "folder_error"
    """A folder page failed (see ``ListingResult.errors``); its contents are partly unknown."""


INCOMPLETE_SKIP_REASONS: Final[frozenset[SkipReason]] = frozenset(
    {
        SkipReason.SHORTCUT_UNAVAILABLE,
        SkipReason.DEPTH_LIMIT,
        SkipReason.MAX_FILES,
        SkipReason.FOLDER_ERROR,
    }
)
"""Any skipped item with one of these reasons makes ``ListingResult.complete`` False."""

REPORTED_SKIP_REASONS: Final[frozenset[SkipReason]] = frozenset(
    {SkipReason.TOO_LARGE, SkipReason.CANNOT_DOWNLOAD}
)
"""Skipped image candidates that still get a report row (status ``error``, ADR-033)."""


class RowErrorReason(StrEnum):
    """``error_reason`` values that are not a ``DriveErrorReason`` or ``SkipReason``."""

    NONE = ""
    DECODE_FAILED = "decode_failed"
    """A cached ``status='error'`` row (decode or detect failure; same as local)."""
    NOT_INDEXED = "not_indexed"
    """No fresh cache row and no fetch failure recorded this run (``matcher.NOT_INDEXED_ERROR``)."""


class DriveErrorReason(StrEnum):
    """Classified Drive failures (DESIGN §7.3 table: retry policy, scope, user message)."""

    MISSING_KEY = "missing_key"
    INVALID_KEY = "invalid_key"
    API_NOT_ENABLED = "api_not_enabled"
    KEY_RESTRICTED = "key_restricted"
    DAILY_LIMIT = "daily_limit"
    NOT_FOUND = "not_found"
    FORBIDDEN = "forbidden"
    DOWNLOAD_DISABLED = "download_disabled"
    DOWNLOAD_QUOTA_EXCEEDED = "download_quota_exceeded"
    RATE_LIMITED = "rate_limited"
    AUTOMATED_TRAFFIC = "automated_traffic"
    SERVER_ERROR = "server_error"
    NETWORK = "network"
    TIMEOUT = "timeout"
    TOO_LARGE = "too_large"
    TRUNCATED = "truncated"
    MD5_MISMATCH = "md5_mismatch"
    BAD_REQUEST = "bad_request"
    BAD_RESPONSE = "bad_response"
    CANCELLED = "cancelled"
    THUMBNAIL_UNAVAILABLE = "thumbnail_unavailable"
    """The thumbnail host answered 403/404/410 (expired or missing link): escalate, or refresh."""
    BAD_THUMBNAIL = "bad_thumbnail"
    """The thumbnail response was not an accepted image (type, signature, size)."""
    REQUEST_BUDGET = "request_budget"
    """``--drive-max-requests`` is used up: nothing more is sent this command."""
    NO_THUMBNAIL = "no_thumbnail"
    """``--drive-tier thumbnail-only`` and the file has no usable thumbnail (never downloaded)."""


class ErrorScope(StrEnum):
    """How far a ``DriveError`` reaches."""

    ITEM = "item"
    """One file fails; the run continues (the file stays todo and is reported as ``error``)."""
    ROOT = "root"
    """One ``--drive`` root is unusable (root not found or not public): fatal before indexing."""
    RUN = "run"
    """Key, project, quota or connectivity problem. Before indexing: fatal (exit 1, nothing
    written). During indexing or export: trips the client's ``CircuitBreaker`` (ADR-036)."""


CLIENT_RETRIED: Final[frozenset[DriveErrorReason]] = frozenset(
    {
        DriveErrorReason.RATE_LIMITED,
        DriveErrorReason.SERVER_ERROR,
        DriveErrorReason.NETWORK,
        DriveErrorReason.TIMEOUT,
        DriveErrorReason.TRUNCATED,
        DriveErrorReason.MD5_MISMATCH,
    }
)
"""Reasons the client retries (with backoff) before raising. A raised error with one of these
reasons means the retries were exhausted (ADR-031)."""

DEFAULT_SCOPES: Final[Mapping[DriveErrorReason, ErrorScope]] = {
    DriveErrorReason.MISSING_KEY: ErrorScope.RUN,
    DriveErrorReason.INVALID_KEY: ErrorScope.RUN,
    DriveErrorReason.API_NOT_ENABLED: ErrorScope.RUN,
    DriveErrorReason.KEY_RESTRICTED: ErrorScope.RUN,
    DriveErrorReason.DAILY_LIMIT: ErrorScope.RUN,
    DriveErrorReason.RATE_LIMITED: ErrorScope.RUN,
    DriveErrorReason.AUTOMATED_TRAFFIC: ErrorScope.RUN,
    DriveErrorReason.NETWORK: ErrorScope.RUN,
    DriveErrorReason.DOWNLOAD_QUOTA_EXCEEDED: ErrorScope.RUN,
    DriveErrorReason.REQUEST_BUDGET: ErrorScope.RUN,
}
"""Reasons not listed default to ``ErrorScope.ITEM`` (one file). ``rate_limited`` and ``network``
are raised only after all retries, which signals a systemic problem, so they are RUN scope and
trip the breaker. A NOT_FOUND / FORBIDDEN on a root is raised with ``scope=ErrorScope.ROOT``
explicitly by ``resolve_link``. ``download_quota_exceeded`` is RUN scope since ADR-042 (it opens
the MEDIA class breaker instead of letting every file try)."""

CLASS_BREAKER_REASONS: Final[frozenset[DriveErrorReason]] = frozenset(
    {
        DriveErrorReason.AUTOMATED_TRAFFIC,
        DriveErrorReason.DOWNLOAD_QUOTA_EXCEEDED,
        DriveErrorReason.RATE_LIMITED,
    }
)
"""RUN-scope reasons that open only the breaker of the host class that answered them
(ADR-042). Every other RUN-scope reason (key, project, daily limit, network, request budget)
opens the global breaker, which blocks every class."""

HARD_BLOCK_REASONS: Final[frozenset[DriveErrorReason]] = frozenset(
    {DriveErrorReason.AUTOMATED_TRAFFIC, DriveErrorReason.DOWNLOAD_QUOTA_EXCEEDED}
)
"""Never retried; open their class breaker on the first response (ADR-042)."""

DEFERRED_REASONS: Final[frozenset[str]] = frozenset(
    {
        DriveErrorReason.AUTOMATED_TRAFFIC,
        DriveErrorReason.DOWNLOAD_QUOTA_EXCEEDED,
        DriveErrorReason.RATE_LIMITED,
        DriveErrorReason.SERVER_ERROR,
        DriveErrorReason.NETWORK,
        DriveErrorReason.TIMEOUT,
        DriveErrorReason.TRUNCATED,
        DriveErrorReason.MD5_MISMATCH,
        DriveErrorReason.CANCELLED,
        DriveErrorReason.REQUEST_BUDGET,
        DriveErrorReason.DAILY_LIMIT,
        "needs_full_check",
    }
)
"""Fetch-failure reasons that make a Drive row ``deferred`` (retried first next run) instead of a
final ``error`` (ADR-041, DESIGN §9 T7)."""

USER_MESSAGES: Final[Mapping[DriveErrorReason, str]] = {
    DriveErrorReason.MISSING_KEY: (
        f"no Google Drive API key configured; set {API_KEY_ENV} in the environment or in a "
        f"{DOTENV_FILENAME} file (see README, 'Google Drive')"
    ),
    DriveErrorReason.INVALID_KEY: (
        "the Google Drive API key is not valid; check for typos or create a new key"
    ),
    DriveErrorReason.API_NOT_ENABLED: (
        "the Google Drive API is not enabled for the key's Cloud project; enable 'Google Drive "
        "API' in the Google Cloud console and retry in a few minutes"
    ),
    DriveErrorReason.KEY_RESTRICTED: (
        "the API key is restricted and does not allow the Google Drive API (or this machine); "
        "edit the key's API restrictions to include the Google Drive API"
    ),
    DriveErrorReason.DAILY_LIMIT: (
        "the daily Google API quota for this key's project is used up; try again tomorrow"
    ),
    DriveErrorReason.NOT_FOUND: (
        "not found: check that the link is correct and shared as 'Anyone with the link'"
    ),
    DriveErrorReason.FORBIDDEN: "access denied: the item is not shared as 'Anyone with the link'",
    DriveErrorReason.DOWNLOAD_DISABLED: "the owner has disabled downloads for this file",
    DriveErrorReason.DOWNLOAD_QUOTA_EXCEEDED: (
        "Google's download quota for this file is exceeded; try again in a few hours"
    ),
    DriveErrorReason.AUTOMATED_TRAFFIC: (
        "Google is temporarily blocking downloads from this network as automated traffic; wait "
        "(often an hour or more) and run again; files already analysed stay cached and are not "
        "downloaded again"
    ),
    DriveErrorReason.RATE_LIMITED: (
        "Google Drive kept rate-limiting requests after several retries; try again later or "
        "lower --drive-concurrency"
    ),
    DriveErrorReason.SERVER_ERROR: "Google Drive returned server errors after several retries",
    DriveErrorReason.NETWORK: "cannot reach Google Drive (offline or DNS/connection failure)",
    DriveErrorReason.TIMEOUT: "Google Drive did not respond in time (raise --drive-timeout)",
    DriveErrorReason.TOO_LARGE: "the file is larger than the per-file download limit",
    DriveErrorReason.TRUNCATED: "the download ended early (fewer bytes than the file size)",
    DriveErrorReason.MD5_MISMATCH: "the downloaded bytes do not match Drive's md5Checksum",
    DriveErrorReason.BAD_REQUEST: "Google Drive rejected the request (HTTP 400)",
    DriveErrorReason.BAD_RESPONSE: "Google Drive sent a response that could not be understood",
    DriveErrorReason.CANCELLED: "cancelled",
    DriveErrorReason.THUMBNAIL_UNAVAILABLE: (
        "the Google Drive thumbnail is not available (expired or missing link)"
    ),
    DriveErrorReason.BAD_THUMBNAIL: "the Google Drive thumbnail is not a usable image",
    DriveErrorReason.REQUEST_BUDGET: (
        "the request budget (--drive-max-requests) is used up; the rest is deferred to the next run"
    ),
    DriveErrorReason.NO_THUMBNAIL: (
        "no usable Google Drive thumbnail (--drive-tier thumbnail-only never downloads originals "
        "for analysis)"
    ),
}
"""Plain-language messages (DESIGN §7.3). Messages never contain the API key or a URL with it."""


# --------------------------------------------------------------------------------------------
# Secrets and redaction
# --------------------------------------------------------------------------------------------

REDACTED: Final = "[REDACTED]"

_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_\-]{35}")
_KEY_PARAM_RE = re.compile(r"([?&;]\$?key=)[^&#\s\"']+", re.IGNORECASE)
_KEY_HEADER_RE = re.compile(
    r"(x-goog-api-key[\"']?\s*[:=]\s*[\"']?)[^\s\"',}\]]+",
    re.IGNORECASE,
)

_SECRETS_LOCK = threading.Lock()
_SECRETS: set[str] = set()


class SecretStr:
    """A string whose ``repr``/``str``/``format`` are redacted. Use ``get_secret_value()`` only at
    the single place that sets the ``X-Goog-Api-Key`` header. Cannot be pickled."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        if not value or not value.strip():
            raise ValueError("secret must be a non-empty string")
        self._value = value.strip()

    def get_secret_value(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "SecretStr('**********')"

    def __str__(self) -> str:
        return "**********"

    def __format__(self, format_spec: str) -> str:
        return str(self)

    def __reduce__(self) -> NoReturn:
        raise TypeError("SecretStr cannot be pickled")

    def __copy__(self) -> SecretStr:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> SecretStr:
        return self


MIN_SECRET_LEN: Final = 8
"""Shorter values are never registered or replaced (replacing a short string would mangle
unrelated text); real Google API keys are 39 characters."""


def register_secret(secret: SecretStr | str) -> None:
    """Remember a secret so every later ``redact()`` call removes it (done by ``load_api_key``).
    Values shorter than ``MIN_SECRET_LEN`` are ignored."""
    value = secret.get_secret_value() if isinstance(secret, SecretStr) else secret.strip()
    if len(value) >= MIN_SECRET_LEN:
        with _SECRETS_LOCK:
            _SECRETS.add(value)


def redact(text: str, secrets: Iterable[SecretStr | str] = ()) -> str:
    """Remove API keys from ``text``: registered and given secrets, anything shaped like a Google
    API key (``AIza...``), ``key=`` URL parameters and ``X-Goog-Api-Key`` header values.

    Used on every message that can reach a log, an exception, a report, or the console.
    """
    with _SECRETS_LOCK:
        values = set(_SECRETS)
    for s in secrets:
        v = s.get_secret_value() if isinstance(s, SecretStr) else s
        if len(v) >= MIN_SECRET_LEN:
            values.add(v)
    # Longest first, so a secret that contains another is removed whole.
    for v in sorted(values, key=len, reverse=True):
        text = text.replace(v, REDACTED)
    text = _GOOGLE_KEY_RE.sub(REDACTED, text)
    text = _KEY_PARAM_RE.sub(lambda m: m.group(1) + REDACTED, text)
    return _KEY_HEADER_RE.sub(lambda m: m.group(1) + REDACTED, text)


_THUMB_URL_RE = re.compile(
    r"https?://[A-Za-z0-9.-]*googleusercontent\.com(?:[/?#][^\s\"'<>]*)?"
    r"|[A-Za-z0-9.-]*googleusercontent\.com[/?#][^\s\"'<>]*",
    re.IGNORECASE,
)


def redact_urls(text: str) -> str:
    """``redact`` plus: any ``googleusercontent.com`` URL (thumbnail and media capability links)
    becomes ``[REDACTED-URL]``. Used on every Drive error and log text."""
    return _THUMB_URL_RE.sub("[REDACTED-URL]", redact(text))


class CapabilityUrl:
    """A short-lived URL that grants access by itself (``thumbnailLink``). Like ``SecretStr``:
    ``repr``/``str``/``format`` are masked, it cannot be pickled, and ``get_url()`` is used only by
    the thumbnail fetcher. Never persisted, logged, reported or put in an exception."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        if not value or not value.strip():
            raise ValueError("capability URL must be a non-empty string")
        self._value = value.strip()

    def get_url(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "CapabilityUrl('**********')"

    def __str__(self) -> str:
        return "**********"

    def __format__(self, format_spec: str) -> str:
        return str(self)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, CapabilityUrl) and other._value == self._value

    def __hash__(self) -> int:
        return hash(self._value)

    def __reduce__(self) -> NoReturn:
        raise TypeError("CapabilityUrl cannot be pickled")

    def __copy__(self) -> CapabilityUrl:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> CapabilityUrl:
        return self


class RedactingFilter(logging.Filter):
    """Handler filter that redacts the final message, the traceback and the stack text.

    Installed by ``cli`` on every handler of the root logger when a command uses Drive
    (``--drive``, ``drive ls``, or ``doctor`` with a key configured); local-only runs do not
    install it, so their log output is untouched (DESIGN §14). The record is rewritten in place:
    ``msg`` becomes the redacted ``getMessage()``, ``args`` is cleared, ``exc_info`` is rendered
    into a redacted ``exc_text`` (and cleared), and ``stack_info`` is redacted.
    """

    _formatter = logging.Formatter()

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_urls(record.getMessage())
        record.args = None
        if record.exc_info:
            if not record.exc_text:
                record.exc_text = self._formatter.formatException(record.exc_info)
            record.exc_info = None
        if record.exc_text:
            record.exc_text = redact_urls(record.exc_text)
        if record.stack_info:
            record.stack_info = redact_urls(record.stack_info)
        return True


@dataclass(frozen=True, slots=True)
class ApiKeyLookup:
    """Result of ``load_api_key``. ``source`` is ``"env"``, ``".env"`` or ``""`` (not found)."""

    key: SecretStr | None
    source: str

    @property
    def configured(self) -> bool:
        return self.key is not None


# --------------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------------


class DriveUrlError(ValueError):
    """The ``--drive`` argument is not a supported Google Drive link or id (plain message)."""


class DriveError(Exception):
    """A classified Drive failure. ``message`` is plain language and always redacted."""

    def __init__(
        self,
        reason: DriveErrorReason,
        message: str | None = None,
        *,
        status: int | None = None,
        scope: ErrorScope | None = None,
    ) -> None:
        self.reason = reason
        self.status = status
        self.scope = scope if scope is not None else DEFAULT_SCOPES.get(reason, ErrorScope.ITEM)
        self.message = redact_urls(message if message else USER_MESSAGES[reason])
        super().__init__(self.message)

    @property
    def retried(self) -> bool:
        """True when the client retries this reason before raising (``CLIENT_RETRIED``)."""
        return self.reason in CLIENT_RETRIED


class DriveConfigError(DriveError):
    """Key or project problem (missing/invalid key, API not enabled, key restricted, daily
    limit). Scope RUN: the command exits 1 before indexing."""


class DriveAccessError(DriveError):
    """``not_found`` / ``forbidden`` on an item, or (scope ROOT) on a ``--drive`` root."""


class DriveDownloadError(DriveError):
    """``download_disabled``, ``download_quota_exceeded``, ``too_large``, ``truncated``,
    ``md5_mismatch`` (the last two after retries)."""


class DriveRateLimitError(DriveError):
    """``rate_limited`` or ``server_error`` after all retries."""


class DriveNetworkError(DriveError):
    """``network`` (RUN scope, trips the breaker) / ``timeout`` (ITEM) after all retries."""


class DriveCancelled(DriveError):
    """The shared cancel event was set (Ctrl+C) while waiting or streaming."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(DriveErrorReason.CANCELLED, message)


class DriveCircuitOpen(DriveError):
    """Raised without any network call once the client's breaker is open. Carries the first
    RUN-scope error that opened it (``first``); ``reason``/``message`` are copied from it."""

    def __init__(self, first: DriveError) -> None:
        super().__init__(first.reason, first.message, status=first.status, scope=ErrorScope.RUN)
        self.first = first


class CircuitBreaker:
    """Shared by one ``DriveClient`` and everything using it (all roots, index and export).

    The first ``DriveError`` with ``scope is ErrorScope.RUN`` seen by the client after its
    retries (invalid key, API disabled, key restricted, daily limit, rate limited, offline)
    opens it. From then on every client call raises ``DriveCircuitOpen`` immediately. It never
    closes during a command (ADR-036).
    """

    __slots__ = ("_error", "_lock")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._error: DriveError | None = None

    @property
    def error(self) -> DriveError | None:
        """The error that opened the breaker, or None while closed."""
        with self._lock:
            return self._error

    @property
    def is_open(self) -> bool:
        return self.error is not None

    def trip(self, error: DriveError) -> bool:
        """Open the breaker with ``error`` if it is RUN scope. True only for the call that
        opened it (that caller reports it once); False if closed-and-ignored or already open."""
        if error.scope is not ErrorScope.RUN or isinstance(error, DriveCircuitOpen):
            return False
        with self._lock:
            if self._error is not None:
                return False
            self._error = error
            return True

    def check(self) -> None:
        """Raise ``DriveCircuitOpen`` when open; called before every request."""
        err = self.error
        if err is not None:
            raise DriveCircuitOpen(err)

    def reset(self) -> None:
        """Close the breaker again. Used ONLY by a class breaker after a successful
        ``--drive-wait-on-block`` probe (ADR-042); the global breaker never closes."""
        with self._lock:
            self._error = None


class CompositeBreaker(CircuitBreaker):
    """``DriveClient.breaker``: the GLOBAL breaker plus a read-only view of the class breakers.

    ``trip``/``check``/``reset`` act on the global breaker only (a key, project, daily-limit,
    network or request-budget problem stops every class). ``error`` and ``is_open`` also report
    an open class breaker (global first, then the class that opened first), so callers that ask
    "did Google stop us?" see a MEDIA or THUMB block too (ADR-042)."""

    __slots__ = ("_classes",)

    def __init__(self, classes: Mapping[HostClass, CircuitBreaker]) -> None:
        super().__init__()
        self._classes = dict(classes)

    @property
    def global_error(self) -> DriveError | None:
        with self._lock:
            return self._error

    @property
    def error(self) -> DriveError | None:
        err = self.global_error
        if err is not None:
            return err
        for host in (HostClass.MEDIA, HostClass.THUMB, HostClass.API):
            b = self._classes.get(host)
            if b is not None and b.error is not None:
                return b.error
        return None

    def check(self) -> None:
        err = self.global_error
        if err is not None:
            raise DriveCircuitOpen(err)

    def open_classes(self) -> tuple[HostClass, ...]:
        return tuple(h for h, b in self._classes.items() if b.is_open)


class FetchError(Exception):
    """Per-item content fetch failure raised by a ``FetchFn`` (ADR-026, ADR-036).

    The pipeline never caches it: the record stays todo, ``PipelineStats.n_fetch_failed`` is
    incremented, and a WARNING ``"<rel_path>: <message>"`` is logged, or DEBUG when
    ``suppressed`` (the breaker is open and the one-time report comes from the CLI). Any other
    exception raised by a ``FetchFn`` aborts the run as a ``PipelineError``.
    """

    def __init__(self, reason: str, message: str, *, suppressed: bool = False) -> None:
        self.reason = str(reason)
        self.message = redact_urls(message)
        self.suppressed = suppressed
        super().__init__(self.message)


# --------------------------------------------------------------------------------------------
# Trivial helpers
# --------------------------------------------------------------------------------------------

_DRIVE_ID_RE = re.compile(r"[A-Za-z0-9_-]{10,128}")
_RESOURCE_KEY_RE = re.compile(r"[A-Za-z0-9_-]{1,256}")


def is_valid_drive_id(value: str) -> bool:
    """Drive ids are validated before being put in a query (``q``) or a file name."""
    return _DRIVE_ID_RE.fullmatch(value) is not None


def is_valid_resource_key(value: str) -> bool:
    return _RESOURCE_KEY_RE.fullmatch(value) is not None


def drive_source_id(file_id: str) -> str:
    """``drive:<fileId>``: the cache ``abs_path`` and report ``source_id`` of a Drive file."""
    return DRIVE_SOURCE_PREFIX + file_id


def is_drive_source_id(source_id: str) -> bool:
    """True for ``drive:<id>``. Local ids are absolute paths (start with ``/``), never this."""
    return source_id.startswith(DRIVE_SOURCE_PREFIX)


def is_drive_record(record: ImageRecord) -> bool:
    return is_drive_source_id(str(record.path))


def file_id_of(source_id: str) -> str:
    """Inverse of ``drive_source_id``. Raises ValueError for a non-Drive id."""
    if not is_drive_source_id(source_id):
        raise ValueError(f"not a Drive source id: {source_id!r}")
    return source_id[len(DRIVE_SOURCE_PREFIX) :]


def short_id(file_id: str) -> str:
    return file_id[:SHORT_ID_LEN]


def drive_version_key(md5: str | None, size: int, modified_time: str) -> str:
    """``md5:<md5>`` when Drive has a checksum, else ``size:<n>|modified:<modifiedTime>``."""
    if md5:
        return f"md5:{md5.lower()}"
    return f"size:{size}|modified:{modified_time}"


def thumb_version_key(version_key: str) -> str:
    """The cache ``version_key`` of a Tier 1 (thumbnail) analysis of that version (ADR-040)."""
    return version_key + THUMB_VERSION_SUFFIX


def is_thumb_version_key(version_key: str) -> bool:
    return version_key.endswith(THUMB_VERSION_SUFFIX)


@dataclass(frozen=True, slots=True)
class ThumbHint:
    """Carried by a thumbnail ``FetchedBlob`` so the decoder can express faces in ORIGINAL
    pixels (DESIGN §5.2, ADR-040). Width/height are ``imageMediaMetadata`` values."""

    orig_width: int
    orig_height: int
    rotation: int = 0
    """``imageMediaMetadata.rotation`` (clockwise quarter turns), used only when
    ``thumb_orientation == "metadata"``."""
    requested_px: int = 0
    """The ``=s<N>`` size that was asked for (the too-small guard compares against it)."""
    orientation: str = "upright"
    """A ``ThumbOrientation`` value."""

    @property
    def orig_long(self) -> int:
        return max(self.orig_width, self.orig_height)

    @property
    def orig_short(self) -> int:
        return min(self.orig_width, self.orig_height)


class FetchedBlob:
    """Fetched file content plus its reservation in the in-flight byte budget.

    Use as a context manager; ``close()`` (idempotent) drops the bytes and releases the
    reservation, so the budget covers download AND decode (ADR-026).
    """

    __slots__ = ("_data", "_release", "_thumb")

    def __init__(
        self,
        data: bytes,
        release: Callable[[], None] | None = None,
        *,
        thumb: ThumbHint | None = None,
    ) -> None:
        self._data: bytes | None = data
        self._release = release
        self._thumb = thumb

    @property
    def thumb(self) -> ThumbHint | None:
        """Set for a Tier 1 thumbnail: ``pipeline`` decodes it with ``decode_thumbnail``."""
        return self._thumb

    @property
    def data(self) -> bytes:
        if self._data is None:
            raise ValueError("FetchedBlob is closed")
        return self._data

    @property
    def closed(self) -> bool:
        return self._data is None

    def close(self) -> None:
        self._data = None
        release, self._release = self._release, None
        if release is not None:
            release()

    def __enter__(self) -> FetchedBlob:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        n = -1 if self._data is None else len(self._data)
        return f"FetchedBlob({n} bytes)"


type FetchFn = Callable[[ImageRecord], FetchedBlob]
"""The pipeline's content hook: ``index_records(..., fetch=fn, decode_limit=n)``. Raises
``FetchError`` for a per-item failure (``suppressed=True`` once the breaker is open). Called from
decode pool threads, or the main thread when ``workers == 0`` (must be thread-safe)."""


# --------------------------------------------------------------------------------------------
# Settings (never contains the API key; ADR-030)
# --------------------------------------------------------------------------------------------

DRIVE_TOML_TABLE: Final = "drive"
"""``[drive]`` table in photos-search.toml; its keys are the ``DriveSettings`` field names."""

DRIVE_SETTING_RANGES: Final[Mapping[str, tuple[float, float]]] = {
    "concurrency": (1, 32),
    "max_files": (0, 10_000_000),
    "max_depth": (0, 1000),
    "timeout_s": (0.5, 20.0),
    "max_attempts": (1, 10),
    "max_backoff_s": (1.0, 64.0),
    "rate_per_s": (0.1, 100.0),
    "burst": (1, 100),
    "max_file_mb": (1, 2048),
    "inflight_mb": (1, 16384),
    "thumb_size": (320, 4096),
    "max_thumb_mb": (1, 64),
    "thumb_refresh_after_s": (0.0, 86400.0),
    "escalate_band": (0.0, 0.5),
    "escalate_band_tiny": (0.0, 0.5),
    "escalate_small_face_px": (0, 1000),
    "small_face_score_floor": (-1.0, 1.0),
    "escalate_near_min_face": (0.0, 1.0),
    "shadow_det_thresh": (0.0, 1.0),
    "recent_modified_s": (0.0, 86400.0),
    "escalate_face_roll_deg": (0.0, 180.0),
    "list_batch_folders": (1, 30),
    "api_rate": (0.1, 100.0),
    "api_burst": (1, 100),
    "api_start": (1, 32),
    "api_max": (1, 32),
    "thumb_rate": (0.1, 100.0),
    "thumb_burst": (1, 100),
    "thumb_start": (1, 32),
    "thumb_max": (1, 32),
    "media_rate": (0.01, 100.0),
    "media_burst": (1, 100),
    "media_start": (1, 32),
    "media_max": (1, 32),
    "jitter": (0.0, 1.0),
    "aimd_increase_after": (1, 100000),
    "media_mbps": (0.0, 10000.0),
    "retry_budget": (0, 100000),
    "max_requests": (0, 10_000_000),
    "wait_on_block_min": (0.0, 180.0),
    "spool_mb": (1, 1_000_000),
}
"""Inclusive bounds checked by ``DriveSettings.__post_init__``."""

DRIVE_SETTING_CHOICES: Final[Mapping[str, frozenset[str]]] = {
    "tier": frozenset(t.value for t in DriveTier),
    "thumb_orientation": frozenset(o.value for o in ThumbOrientation),
}
"""Allowed values of the string settings."""


@dataclass(frozen=True, slots=True)
class DriveSettings:
    """Drive tunables. Separate from ``config.Settings`` so local-only runs log and validate
    exactly as before. Precedence: defaults < ``[drive]`` toml table < ``--drive-*`` flags."""

    concurrency: int = 8
    """Download/decode threads for the Drive ``index_records`` call and HTTP concurrency cap."""
    max_files: int = 0
    """Stop listing after this many image candidates per root (0 = unlimited). Truncation makes
    the listing incomplete."""
    max_depth: int = 100
    """Folder levels below the root that are listed (root children are depth 1)."""
    timeout_s: float = 20.0
    """Read/write/pool timeout per HTTP operation (connect uses ``min(5, timeout_s)``), so one
    blocking step is at most ``MAX_BLOCKING_S`` and Ctrl+C finishes within the join deadline."""
    max_attempts: int = 5
    """Total tries per request for ``CLIENT_RETRIED`` reasons (1 = no retry)."""
    max_backoff_s: float = 32.0
    rate_per_s: float = 10.0
    """Token-bucket refill rate shared by all threads (requests per second)."""
    burst: int = 10
    max_file_mb: int = 200
    inflight_mb: int = 512

    # -- tiers (docs/tiered/DESIGN.md §5, ADR-039, ADR-047) ------------------------------------
    tier: str = "auto"
    """``auto`` | ``thumbnail-only`` | ``full`` (``DriveTier``)."""
    thumb_size: int = 1200
    """Requested thumbnail long side (``=s<N>``)."""
    thumb_orientation: str = "upright"
    """``ThumbOrientation`` value (ADR-044)."""
    max_thumb_mb: int = 8
    thumb_refresh_after_s: float = 1800.0
    """T8: refresh an expired ``thumbnailLink`` with ``files.get`` only when the listing is
    older than this."""
    escalate_band: float = 0.06
    """Score band around the thresholds, ``[review - band(px), match + band(px)]``, for faces of
    at least 112 px at thumbnail scale; smaller faces widen linearly to ``escalate_band_tiny``."""
    escalate_band_tiny: float = 0.10
    escalate_no_face: bool = False
    escalate_small_face_px: int = 48
    """Escalate when a face's min side at thumbnail scale is below this (0 = off) and its own
    score is at least ``small_face_score_floor``, without a confident match."""
    small_face_score_floor: float = 0.15
    escalate_near_min_face: float = 0.2
    """Escalate a face whose original-pixel size is within this fraction of ``min_face_px`` and
    whose unmasked score reaches the band (0 = off)."""
    shadow_det_thresh: float = 0.4
    """Tier 1 also detects faces down to this detector score ("shadow" faces, never used for the
    decision); a shadow face that reaches the band escalates (0 = off)."""
    escalate_face_roll_deg: float = 45.0
    """Escalate when a detected face's in-plane roll exceeds this (the thumbnail is probably not
    upright, whatever the metadata says; 0 = off)."""
    escalate_orientation_mismatch: bool = True
    """Escalate when the thumbnail's aspect disagrees with the metadata width/height."""
    recent_modified_s: float = 600.0
    """Escalate files modified this recently (the thumbnail may still be the old version)."""
    list_batch_folders: int = 1
    """Folders per OR'ed-parents ``files.list`` query (1 = off; ADR-043)."""

    # -- pacing per host class (DESIGN §7, ADR-045) --------------------------------------------
    api_rate: float = 5.0
    api_burst: int = 5
    api_start: int = 2
    api_max: int = 4
    thumb_rate: float = 8.0
    thumb_burst: int = 4
    thumb_start: int = 4
    thumb_max: int = 8
    media_rate: float = 1.0
    media_burst: int = 2
    media_start: int = 2
    media_max: int = 3
    jitter: float = 0.25
    """Extra random wait, as a fraction of one token interval, when a request has to wait."""
    aimd_increase_after: int = 20
    media_mbps: float = 0.0
    """MEDIA byte-rate cap in MB/s (0 = off)."""
    retry_budget: int = 50
    """Retries allowed per command across all requests (0 = no retries)."""
    max_requests: int = 0
    """Hard cap on HTTP requests per command (0 = unlimited)."""
    wait_on_block_min: float = 0.0
    """Minutes to wait after a class block before one probe (0 = stop at once)."""
    spool_mb: int = 2048
    """Download-once spool budget (T4)."""

    def __post_init__(self) -> None:
        """Raise ValueError on an out-of-range value (``config`` wraps it in ConfigError)."""
        for name, (lo, hi) in DRIVE_SETTING_RANGES.items():
            value: float = getattr(self, name)
            if isinstance(value, bool) or not lo <= value <= hi:
                raise ValueError(f"drive setting {name} must be in [{lo}, {hi}] (got {value})")
        for name, choices in DRIVE_SETTING_CHOICES.items():
            value_s = getattr(self, name)
            if value_s not in choices:
                raise ValueError(
                    f"drive setting {name} must be one of {', '.join(sorted(choices))} "
                    f"(got {value_s!r})"
                )
        if self.inflight_mb < self.max_file_mb:
            raise ValueError(
                f"drive setting inflight_mb ({self.inflight_mb}) must be >= "
                f"max_file_mb ({self.max_file_mb})"
            )
        for cls in ("api", "thumb", "media"):
            if getattr(self, f"{cls}_start") > getattr(self, f"{cls}_max"):
                raise ValueError(f"drive setting {cls}_start must be <= {cls}_max")
        if self.escalate_band_tiny < self.escalate_band:
            raise ValueError("drive setting escalate_band_tiny must be >= escalate_band")

    @property
    def drive_tier(self) -> DriveTier:
        return DriveTier(self.tier)

    @property
    def thumb_orientation_mode(self) -> ThumbOrientation:
        return ThumbOrientation(self.thumb_orientation)

    @property
    def max_thumb_bytes(self) -> int:
        return self.max_thumb_mb * 1024 * 1024

    @property
    def spool_bytes(self) -> int:
        return self.spool_mb * 1024 * 1024

    @property
    def max_file_bytes(self) -> int:
        return self.max_file_mb * 1024 * 1024

    @property
    def inflight_bytes(self) -> int:
        return self.inflight_mb * 1024 * 1024

    @property
    def connect_timeout_s(self) -> float:
        return min(5.0, self.timeout_s)


# --------------------------------------------------------------------------------------------
# Drive data
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DriveLink:
    """A parsed ``--drive`` argument (``parse_drive_url``)."""

    file_id: str
    """Validated with ``is_valid_drive_id``."""
    kind: LinkKind
    resource_key: str | None = None
    """From the ``resourcekey`` query parameter (case-insensitive), validated."""
    canonical_url: str = ""
    """``https://drive.google.com/drive/folders/<id>`` or ``.../file/d/<id>/view`` (or
    ``.../open?id=<id>`` when UNKNOWN), plus ``?resourcekey=<k>`` when present. No ``usp``."""

    @property
    def resource_keys(self) -> dict[str, str]:
        return {} if self.resource_key is None else {self.file_id: self.resource_key}


@dataclass(frozen=True, slots=True)
class DriveFileMeta:
    """One parsed File resource from ``files.list``/``files.get``. Every optional API field is
    optional here too (API_NOTES checklist 8). ``size`` is parsed with ``int()``."""

    id: str
    name: str
    mime_type: str
    size: int | None = None
    md5: str | None = None
    modified_time: str | None = None
    resource_key: str | None = None
    web_view_link: str | None = None
    can_download: bool | None = None
    shortcut_target_id: str | None = None
    shortcut_target_mime_type: str | None = None
    shortcut_target_resource_key: str | None = None
    drive_id: str | None = None
    thumbnail_link: CapabilityUrl | None = field(default=None, repr=False)
    """``thumbnailLink`` (short-lived capability URL; memory only, never logged or cached)."""
    has_thumbnail: bool | None = None
    width: int | None = None
    """``imageMediaMetadata.width`` (None when absent or not a positive integer)."""
    height: int | None = None
    rotation: int | None = None
    """``imageMediaMetadata.rotation``: clockwise quarter turns (0-3), None when absent."""
    parents: tuple[str, ...] = ()
    """Only requested by OR'ed-parents listings (ADR-043)."""

    @property
    def is_folder(self) -> bool:
        return self.mime_type == FOLDER_MIME

    @property
    def is_shortcut(self) -> bool:
        return self.mime_type == SHORTCUT_MIME

    @property
    def is_google_native(self) -> bool:
        """Any ``vnd.google-apps.*`` type other than folder and shortcut (never downloadable)."""
        return (
            self.mime_type.startswith(GOOGLE_APPS_MIME_PREFIX)
            and not self.is_folder
            and not self.is_shortcut
        )


@dataclass(frozen=True, slots=True)
class DrivePage:
    """One ``files.list`` page. The folder ends only when ``next_page_token`` is None."""

    files: tuple[DriveFileMeta, ...]
    next_page_token: str | None = None
    incomplete_search: bool = False


@dataclass(frozen=True, slots=True)
class DriveRoot:
    """A resolved ``--drive`` root. Stored in ``drive_roots`` (DESIGN §6)."""

    root_id: str
    kind: LinkKind
    """FOLDER or FILE (never UNKNOWN once resolved)."""
    name: str
    """Raw Drive name of the root folder or file."""
    dir_name: str
    """The directory under ``<bucket>/drive/``: ``assign_root_dirs`` output, normally
    ``<sanitized name>__<rootId[:8]>`` (full id on a cross-root collision; DESIGN §10.1)."""
    resource_key: str | None
    url: str
    """``DriveLink.canonical_url``."""
    drive_id: str | None = None
    """Shared-drive id when the root lives in a shared drive (diagnostics only)."""
    link_id: str | None = None
    """The id from the ``--drive`` link when it differs from ``root_id`` (a shortcut root);
    recorded in ``drive_roots.link_ids`` so ``match`` can find the root by the link id."""

    @property
    def rel_prefix(self) -> str:
        """``drive/<dir_name>``: every item ``rel_path`` of this root starts with it plus ``/``."""
        return f"{DRIVE_EXPORT_DIR}/{self.dir_name}"


@dataclass(frozen=True, slots=True)
class DriveItem:
    """An image candidate in one Drive root (including reported skips ``too_large`` and
    ``cannot_download``, which need a ``rel_path`` for their report row). Round-trips through
    ``drive_items`` except ``shortcut_id`` (None when loaded from the cache)."""

    file_id: str
    root_id: str
    name: str
    """Raw Drive name (display only)."""
    drive_path: str
    """Raw names from the root (exclusive) to the file (inclusive), joined by ``/``. Display
    only: raw names may contain ``/``, so this string is ambiguous by design."""
    rel_path: str
    """Sanitized, collision-free report/export key: ``drive/<root dir>/<a>/<b>/<file>``."""
    mime_type: str
    size: int
    """``files.size`` (0 when Drive reports none)."""
    md5: str | None
    modified_time: str
    """RFC 3339 ``modifiedTime`` ("" when absent)."""
    resource_key: str | None
    web_link: str
    """``webViewLink`` ("" when absent)."""
    shortcut_id: str | None = None
    """Id of the shortcut this file was reached through, if any (not cached)."""
    skip_reason: SkipReason | None = None
    """``TOO_LARGE`` or ``CANNOT_DOWNLOAD`` for a reported skip (never indexed, report row only);
    None for an indexable image. Cached in ``drive_items.skip_reason``."""
    width: int | None = None
    """``imageMediaMetadata`` width/height/rotation (cached in ``drive_items``, revision 2)."""
    height: int | None = None
    rotation: int | None = None
    thumbnail_link: CapabilityUrl | None = field(default=None, repr=False, compare=False)
    """Memory only (from this run's listing); never cached, logged or reported (ADR-039)."""

    @property
    def source_id(self) -> str:
        return drive_source_id(self.file_id)

    @property
    def version_key(self) -> str:
        return drive_version_key(self.md5, self.size, self.modified_time)

    @property
    def dims_known(self) -> bool:
        return bool(self.width and self.height and self.width > 0 and self.height > 0)

    @property
    def orig_long(self) -> int:
        """Long side of the original in pixels (0 when unknown)."""
        return max(self.width or 0, self.height or 0) if self.dims_known else 0

    def thumb_record(self) -> ImageRecord:
        """The record of a Tier 1 analysis of this item (``version_key`` variant, ADR-040)."""
        record = self.to_record()
        return dataclasses.replace(record, version_key=thumb_version_key(self.version_key))

    @property
    def resource_keys(self) -> dict[str, str]:
        return {} if self.resource_key is None else {self.file_id: self.resource_key}

    @property
    def expected_size(self) -> int | None:
        """What to pass as ``expected_size`` to the client: ``size or None`` (0 = unknown)."""
        return self.size or None

    def to_record(self) -> ImageRecord:
        """``ImageRecord(Path("drive:<id>"), rel_path, size, 0, version_key)`` (ADR-024)."""
        return ImageRecord(
            path=Path(self.source_id),
            rel_path=self.rel_path,
            size=self.size,
            mtime_ns=0,
            version_key=self.version_key,
        )


@dataclass(frozen=True, slots=True)
class SourceItem:
    """One discovered image, from any source. ``record`` is what the pipeline consumes; for a
    local file it is exactly the ``ImageRecord`` that ``imageio.scan_images`` returns."""

    kind: SourceKind
    record: ImageRecord
    drive: DriveItem | None = None
    """Set iff ``kind is SourceKind.DRIVE``."""

    @property
    def source_id(self) -> str:
        """Local: absolute path string. Drive: ``drive:<fileId>``."""
        return str(self.record.path)

    @property
    def display_path(self) -> str:
        """Report ``path`` and export key (``record.rel_path``)."""
        return self.record.rel_path

    @property
    def version_key(self) -> str:
        """Exactly the cache's ``record.version_key``: ``""`` for local files (their freshness is
        the size and mtime_ns columns), ``DriveItem.version_key`` for Drive."""
        return self.record.version_key

    @property
    def size(self) -> int:
        return self.record.size

    @property
    def web_link(self) -> str:
        return "" if self.drive is None else self.drive.web_link

    @property
    def mime_type(self) -> str | None:
        return None if self.drive is None else self.drive.mime_type

    @property
    def extension(self) -> str:
        """Lower-case suffix of the display name (what the decoder's MPO rule looks at)."""
        return Path(self.record.rel_path).suffix.lower()


@dataclass(frozen=True, slots=True)
class SkippedItem:
    """A listed entry that is not indexed, with its reason (``drive ls`` and report.json)."""

    reason: SkipReason
    file_id: str
    name: str
    drive_path: str
    """Raw display path inside the root (like ``DriveItem.drive_path``)."""
    mime_type: str = ""
    size: int | None = None
    detail: str = ""
    """Short redacted detail (for example the error message for ``shortcut_unavailable``)."""


@dataclass(frozen=True, slots=True)
class ListingError:
    """A failed request during traversal (after retries). Makes the listing incomplete."""

    folder_id: str
    drive_path: str
    reason: DriveErrorReason
    message: str
    """Redacted plain-language message."""
    status: int | None = None


@dataclass(frozen=True, slots=True)
class ListingResult:
    """Outcome of one ``discover()``. Available from ``Source.listing`` after the iterator is
    exhausted or closed.

    ``complete`` is True only when every page of every folder was fetched with no error, no page
    had ``incompleteSearch``, nothing was truncated (depth or max files), and the iteration was
    not interrupted (ADR-033). Local sources are always complete.
    """

    complete: bool
    listing_id: str
    """Random hex id of this listing (stored as ``drive_items.listing_id``)."""
    n_folders: int = 0
    n_entries: int = 0
    """Every listed entry (files, folders, shortcuts), before filtering."""
    n_images: int = 0
    """Image candidates yielded (after dedupe)."""
    total_image_bytes: int = 0
    skipped: tuple[SkippedItem, ...] = ()
    errors: tuple[ListingError, ...] = ()
    incomplete_reasons: tuple[str, ...] = ()
    """Plain-language reasons when not complete (``"interrupted"``, ``"max_files limit 500"``,
    ``"depth limit 3"``, ``"2 folder errors"``, ``"incompleteSearch"``, ...)."""

    def skipped_by_reason(self) -> dict[str, int]:
        """Counts per ``SkipReason`` value, keys sorted (deterministic report.json)."""
        counts: dict[str, int] = {}
        for s in self.skipped:
            counts[str(s.reason)] = counts.get(str(s.reason), 0) + 1
        return dict(sorted(counts.items()))


@dataclass(frozen=True, slots=True)
class CachedDriveRoot:
    """``drive_roots`` row: the root plus listing bookkeeping (``match`` works from this)."""

    root: DriveRoot
    last_listing_id: str | None
    """Id of the most recent listing (complete or not)."""
    last_listed_at: float | None
    last_complete_listing_id: str | None
    """Id of the most recent COMPLETE listing; never replaced by an incomplete one."""
    last_complete_listing_at: float | None


@dataclass(frozen=True, slots=True)
class KeyCheck:
    """``doctor`` result for the Drive key. Never contains the key."""

    configured: bool
    source: str
    """``"env"``, ``".env"`` or ``""``."""
    status: str
    """``"not_configured"``, ``"ok"``, ``"offline"``, ``"unknown"``, or a DriveErrorReason."""
    detail: str = ""


# --------------------------------------------------------------------------------------------
# Reports (ADR-027)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SourceRowInfo:
    """Extra report values for one ``source_id``. Rows without an entry are local rows:
    ``source_kind="local"``, ``source_id=str(abs_path)``, ``web_link=""``, and ``error_reason``
    derived from the row (``decode_failed`` / ``not_indexed`` / "")."""

    source_kind: SourceKind
    source_id: str
    web_link: str = ""
    error_reason: str = ""
    """``RowErrorReason``, ``DriveErrorReason`` or ``SkipReason`` value; "" when no error."""
    error: str | None = None
    """Replaces the row's ``error`` text when set (a fetch failure or a skip, redacted)."""
    analysis_tier: str = ""
    """``AnalysisTier`` value of the cached analysis the row comes from ("" when none)."""
    deferred_reason: str = ""
    """Why the row is ``deferred`` ("" when it is not)."""
    status: str | None = None
    """Replaces the row's ``status`` when set (``DEFERRED_STATUS``; ADR-041)."""


@dataclass(frozen=True, slots=True)
class ReportSourceSummary:
    """One entry of report.json ``"sources"`` (present only when a Drive source is in the run)."""

    kind: SourceKind
    label: str
    """Local: the inputs path. Drive: the raw root name."""
    root_id: str = ""
    url: str = ""
    complete: bool = True
    from_cache: bool = False
    """True for ``match`` (listing loaded from the cache, not fetched in this run)."""
    n_images: int = 0
    skipped: Mapping[str, int] = field(default_factory=dict)
    errors: tuple[str, ...] = ()
    tiers: Mapping[str, int] = field(default_factory=dict)
    """Drive: images per ``AnalysisTier`` value of their cached analysis (T7)."""
    n_analysed: int = 0
    """Drive: images with a final status (everything except ``deferred``) out of ``n_images``."""


@dataclass(frozen=True, slots=True, eq=False)
class ReportSources:
    """``write_reports(..., sources=...)``. ``None`` (the default) writes today's exact bytes."""

    summaries: tuple[ReportSourceSummary, ...]
    rows: Mapping[str, SourceRowInfo]
    """Keyed by ``source_id`` (``str(ImageResult.abs_path)``)."""


# --------------------------------------------------------------------------------------------
# Export (ADR-028)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DriveExportStats:
    """Per-root result of ``export_drive_results``."""

    created: int = 0
    skipped: int = 0
    """Already exported with the same version key and an untouched dest."""
    replaced: int = 0
    """Re-downloaded because the Drive version changed (dest still ours)."""
    moved: int = 0
    """Our own export renamed to its new key (rename/move on Drive, a new duplicate suffix, or a
    bucket change) with the same version key: no download (DESIGN §11.2)."""
    removed: int = 0
    failed: int = 0
    """Download failures, dests not ours (not in the manifest or user-modified), unsafe paths,
    ``ENAMETOOLONG`` and other per-file ``OSError``s (never raised)."""
    ignored_entries: int = 0
    """Manifest entries rejected by key validation (never acted on, dropped; DESIGN §11.1)."""
    temp_removed: int = 0
    """Orphaned ``.<name>.tmp-<pid>`` files removed by the start-of-export sweep."""
    kept_missing: int = 0
    """Stale entries kept because the file is no longer in the (complete) listing."""
    cleanup_skipped: int = 0
    """Removals withheld by the mass-removal guard."""
    cleanup_not_run: bool = False
    """True when cleanup was skipped because the listing was incomplete or from the cache."""
    report_only: int = 0
    """Wanted exports not created because no downloader was available (``match`` without a key)
    or the circuit breaker is open (offline, key or quota problem)."""
    downloaded_bytes: int = 0


# --------------------------------------------------------------------------------------------
# Protocols
# --------------------------------------------------------------------------------------------


@runtime_checkable
class Source(Protocol):
    """An image source. ``discover()`` yields items lazily; ``listing`` is valid afterwards."""

    @property
    def kind(self) -> SourceKind: ...

    @property
    def label(self) -> str:
        """Short, log-safe name (local root path, or the sanitized Drive root dir name)."""
        ...

    def discover(self) -> Iterator[SourceItem]:
        """Yield every image item. Deterministic order: local sorted by ``rel_path``; Drive in
        breadth-first order with each folder's children sorted by (NFC casefold name, id)."""
        ...

    @property
    def listing(self) -> ListingResult:
        """Raises RuntimeError before ``discover()`` has been exhausted or closed."""
        ...

    @property
    def fetch(self) -> FetchFn | None:
        """``None`` for local (path-based decode, today's code path); a ``FetchFn`` for Drive."""
        ...


@runtime_checkable
class DriveDownloader(Protocol):
    """What ``export_drive_results`` needs to fetch an original (``DriveSource`` provides it).

    Optional (duck-typed, not part of the protocol so existing fakes still satisfy it):
    ``has_local(item) -> bool``, True when ``download_to`` can serve the item without a request
    (the T4 spool); export then tries it even after the MEDIA breaker opened (review CR-8)."""

    def download_to(self, item: DriveItem, dest: Path) -> int:
        """Stream ``item`` into ``dest`` (a temp path chosen by the caller), verify size and
        md5, fsync, and return the byte count. ``dest`` is opened with
        ``O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW`` (mode 0o644), so an existing file or symlink
        is never written through (``FileExistsError``/``OSError`` propagate). Raises
        ``DriveError``; on failure ``dest`` may exist partially and the caller deletes it."""
        ...


@runtime_checkable
class DriveClientProtocol(Protocol):
    """Read-only Drive v3 client (``sources/drive_client.DriveClient``). Thread-safe."""

    @property
    def breaker(self) -> CircuitBreaker:
        """Checked before every request (``DriveCircuitOpen`` without network when open) and
        tripped by the client itself when it is about to raise a RUN-scope ``DriveError``."""
        ...

    def get_metadata(
        self,
        file_id: str,
        *,
        resource_keys: Mapping[str, str] | None = None,
        purpose: RequestPurpose = RequestPurpose.GET,
    ) -> DriveFileMeta: ...

    def list_children(
        self, folder_id: str, *, resource_keys: Mapping[str, str] | None = None
    ) -> Iterator[DrivePage]:
        """Yield every page of ``'<folder_id>' in parents and trashed = false`` (pageSize 1000,
        ``LIST_FIELDS``, ``supportsAllDrives`` and ``includeItemsFromAllDrives``). Raises
        ``DriveError`` on a failed page (after retries)."""
        ...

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
        """Stream to ``dest`` opened with ``O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW``; verify,
        fsync, return the byte count (no byte-budget reservation). ``purpose`` only labels the
        request in the ledger (``media_analysis`` for spooled Tier 2 downloads)."""
        ...

    def download_bytes(
        self,
        file_id: str,
        *,
        expected_size: int | None,
        md5: str | None,
        resource_keys: Mapping[str, str] | None = None,
        purpose: RequestPurpose = RequestPurpose.MEDIA_ANALYSIS,
    ) -> FetchedBlob:
        """Reserve ``expected_size`` (or ``max_file_bytes`` when None) in the byte budget,
        stream into memory with the per-file cap, verify, and return the blob holding the
        reservation until ``close()``. Callers pass ``DriveItem.expected_size`` (0 = unknown)."""
        ...

    def breaker_for(self, host: HostClass) -> CircuitBreaker:
        """The breaker of one host class (ADR-042). ``breaker`` (above) is the global one; a
        request of class ``host`` is refused when either is open."""
        ...

    def fetch_thumbnail(
        self,
        link: CapabilityUrl,
        *,
        hint: ThumbHint,
        validate: Callable[[bytes], None] | None = None,
    ) -> FetchedBlob:
        """GET a ``thumbnailLink`` at ``hint.requested_px`` through the THUMB controller: no API
        key, no cookies, host ``THUMB_HOST_RE`` only (also every hop), image signature checked,
        capped at ``max_thumb_bytes``. Returns a blob carrying ``hint`` (DESIGN §5.2)."""
        ...

    def validate_key(self) -> KeyCheck: ...

    def close(self) -> None: ...


@runtime_checkable
class DriveSourceProtocol(Source, DriveDownloader, Protocol):
    """``sources/drive.DriveSource``: one ``--drive`` root.

    Constructed as ``DriveSource(link, client, settings, *, root_meta, dir_name, cancel=None)``
    after the CLI has resolved every root (``resolve_link``) and chosen collision-free dir names
    for all of them (``assign_root_dirs``), so no path depends on flag order (DESIGN §5.1).
    """

    @property
    def root(self) -> DriveRoot:
        """Built from ``root_meta`` and ``dir_name`` at construction (no network)."""
        ...

    @property
    def items(self) -> Mapping[str, DriveItem]:
        """Items yielded so far (image candidates, excluding reported skips), by ``source_id``."""
        ...

    @property
    def reported_skips(self) -> Mapping[str, DriveItem]:
        """``too_large`` / ``cannot_download`` candidates (report rows only), by ``source_id``."""
        ...

    @property
    def fetch_failures(self) -> Mapping[str, FetchError]:
        """Per-item fetch failures of this run keyed by ``source_id`` (thread-safe snapshot).
        A file shared by several roots is fetched by one source only; the CLI merges these maps
        from all sources (disjoint by construction, ADR-035) before building report rows."""
        ...

    @property
    def fatal(self) -> DriveError | None:
        """The first RUN-scope error this source saw while listing or fetching, or None
        (DESIGN §19.1). The CLI uses it for the plain-language summary and exit code 1."""
        ...


@runtime_checkable
class DriveIndexProtocol(Protocol):
    """Drive metadata methods of ``index.FaceIndex`` (kept out of ``types.IndexProtocol`` so
    existing fakes still satisfy it). All run in one transaction each, main thread only."""

    def put_drive_items(
        self, root: DriveRoot, items: Sequence[DriveItem], listing: ListingResult
    ) -> None:
        """Upsert the root row and every item (``items`` = image candidates plus reported
        skips). Each item row gets ``listing_id = listing.listing_id`` and, only when
        ``listing.complete``, ``complete_listing_id = listing.listing_id``. The root row always
        gets ``last_listing_id``/``last_listed_at``; ``last_complete_listing_id``/``_at`` change
        only when complete. Never deletes."""
        ...

    def load_drive_root(self, root_id: str) -> CachedDriveRoot | None:
        """Look up by ``root_id``, else by a link id recorded in ``drive_roots.link_ids``."""
        ...

    def load_drive_items(self, root_id: str) -> list[DriveItem]:
        """The merged view for offline ``match`` (DESIGN §6), sorted by ``rel_path``: rows of
        the last listing (``listing_id = last_listing_id``) plus rows of the last complete
        listing (``complete_listing_id = last_complete_listing_id``), one row per file id; when
        two different files have casefold-equal ``rel_path``s, the last-listing row wins and the
        other is omitted. Returns [] for an unknown root."""
        ...

    def prune_drive_root(self, root_id: str, present_ids: Collection[str]) -> int:
        """Call ONLY after a complete listing. Deletes this root's ``drive_items`` rows whose
        ``file_id`` is not in ``present_ids`` and the ``images`` rows (all fingerprints) of those
        files unless another root still lists them. An empty ``present_ids`` logs a WARNING and
        deletes nothing (like ``prune_missing``). Returns image rows deleted."""
        ...


# --------------------------------------------------------------------------------------------
# Function signatures (callable Protocols; implementations are checked against these in tests)
# --------------------------------------------------------------------------------------------


class ParseDriveUrlFn(Protocol):
    """``sources.drive_url.parse_drive_url``. Raises ``DriveUrlError`` (DESIGN §8 table)."""

    def __call__(self, value: str, /) -> DriveLink: ...


class SanitizeComponentFn(Protocol):
    """``sources.drive_names.sanitize_component`` (DESIGN §10.2 steps 1-7)."""

    def __call__(self, name: str, /) -> str: ...


class AssignNamesFn(Protocol):
    """``sources.drive_names.assign_names``: final names for the children of ONE folder.

    ``entries`` are ``(file_id, raw_name)`` for the folder's enqueued subfolders and image
    candidates only (skipped children take no name). Returns ``{file_id: final_name}``, unique
    under ``collision_key``, deterministic and independent of input order (DESIGN §10.2 step 8:
    every member of a colliding group gets ``__<id[:8]>``, then re-checks escalate to the full id
    and then to ``__<id>_<n>`` until the whole folder is unique).
    """

    def __call__(self, entries: Sequence[tuple[str, str]], /) -> dict[str, str]: ...


class CollisionKeyFn(Protocol):
    """``sources.drive_names.collision_key``: ``NFC(casefold(NFC(name)))`` (APFS-safe)."""

    def __call__(self, name: str, /) -> str: ...


class ResolveLinkFn(Protocol):
    """``sources.drive.resolve_link``: ``files.get`` on the link id, resolving a shortcut root to
    its target once. Raises ``DriveAccessError(scope=ROOT)`` for 404/403, ``DriveConfigError``
    for key problems, and a ROOT-scope ``DriveError`` for a Google-native root."""

    def __call__(self, client: DriveClientProtocol, link: DriveLink, /) -> DriveFileMeta: ...


class AssignRootDirsFn(Protocol):
    """``sources.drive_names.assign_root_dirs``: ``[(root_id, raw_name)]`` for every root of the
    command → ``{root_id: dir_name}``. Normally ``<sanitized name>__<id[:8]>``; every member of a
    group whose names collide under ``collision_key`` uses ``__<full id>``. Order-independent."""

    def __call__(self, roots: Sequence[tuple[str, str]], /) -> dict[str, str]: ...


class LoadApiKeyFn(Protocol):
    """``sources.drive_client.load_api_key``: env var first, then ``.env`` via ``dotenv_values``
    (never modifies ``os.environ``). Registers the key with ``register_secret``."""

    def __call__(
        self, *, environ: Mapping[str, str] | None = None, dotenv_path: Path | None = None
    ) -> ApiKeyLookup: ...


class DecodeBytesFn(Protocol):
    """``imageio.decode_bytes``: exactly ``decode_image`` for in-memory bytes (ADR-026).

    ``suffix`` defaults to ``PurePosixPath(record.rel_path).suffix`` and drives the MPO draft
    rule; ``len(data) == 0`` gives ``DecodeFailure("ValueError: empty file")``. Never raises
    (except KeyboardInterrupt / SystemExit).
    """

    def __call__(
        self, record: ImageRecord, data: bytes, max_side: int, *, suffix: str | None = None
    ) -> DecodeResult: ...


class ExportDriveResultsFn(Protocol):
    """``export_drive.export_drive_results`` for ONE root (DESIGN §11, ADR-028).

    ``results`` are this root's results only; ``items`` maps ``source_id`` to the root's items.
    ``downloader=None`` means report-only (``match`` without a key). Order: sweep orphaned temp
    files, load and validate the manifest (keys must pass ``export._safe_rel`` and start with
    ``<bucket>/drive/<root.dir_name>/``; ``dir_name`` from ``root``, never from the manifest),
    place/move/download desired exports, then cleanup, which runs only when
    ``listing_complete`` and the old manifest was readable. Every write, unlink and rmdir is
    preceded by the no-symlink walk and a realpath-inside check. Per-file failures are counted,
    never raised; the manifest is saved on any ``BaseException`` and the exception re-raised.
    """

    def __call__(
        self,
        results: Sequence[ImageResult],
        items: Mapping[str, DriveItem],
        root: DriveRoot,
        outputs: Path,
        *,
        downloader: DriveDownloader | None,
        listing_complete: bool,
        mode: str,
        prune: bool = False,
    ) -> DriveExportStats: ...
