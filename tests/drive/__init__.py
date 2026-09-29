"""Shared helpers for the Drive tests: a respx-backed fake Drive v3 and client factories.

No real network is used anywhere: every request goes to respx routes. Test modules import these
helpers with ``from . import ...``.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import respx
from PIL import Image

from photos_search.sources.base import (
    FOLDER_MIME,
    SHORTCUT_MIME,
    DriveSettings,
    SecretStr,
)
from photos_search.sources.drive_client import DriveClient

API = "https://www.googleapis.com/drive/v3"
FAKE_KEY = "AIza" + "FakeKeyForTests_0123456789abcdefghi"  # 39 chars, Google key shape
assert len(FAKE_KEY) == 39
FIXTURES = Path(__file__).parent / "fixtures"

_Q_RE = re.compile(r"^'([A-Za-z0-9_-]+)' in parents and trashed = false$")
_QMULTI_RE = re.compile(
    r"^\(('[A-Za-z0-9_-]+' in parents(?: or '[A-Za-z0-9_-]+' in parents)*)\) and trashed = false$"
)
_QID_RE = re.compile(r"'([A-Za-z0-9_-]+)' in parents")

THUMB_HOST = "lh3.googleusercontent.com"
THUMB_BASE = f"https://{THUMB_HOST}/drive-storage/"
_THUMB_URL_RE = re.compile(
    r"^https://lh[0-9]{1,2}\.googleusercontent\.com/drive-storage/([A-Za-z0-9_-]+)=s([0-9]+)$"
)
BLOCK_HTML = (FIXTURES / "error_403_automated_traffic_live.html").read_bytes()
"""Google's live "Sorry..." anti-automation page (ADR-038)."""
SORRY_URL = "https://www.google.com/sorry/index?continue=https://lh3.googleusercontent.com/x"
THUMB_BEHAVIORS = frozenset(
    {
        "ok",
        "missing",
        "expired_403",
        "html_block_200",
        "html_block_403",
        "sorry_redirect",
        "not_image",
        "too_small",
        "slow",
        "timeout",
        "redirect_ok",
        "server_error",
    }
)


def jpeg_bytes(img: Image.Image, *, quality: int = 92, orientation: int | None = None) -> bytes:
    """``img`` as JPEG bytes (optionally with an EXIF orientation tag)."""
    buf = io.BytesIO()
    kwargs: dict[str, Any] = {"quality": quality}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        kwargs["exif"] = exif
    img.convert("RGB").save(buf, format="JPEG", **kwargs)
    return buf.getvalue()


def render_thumbnail(img: Image.Image, requested: int, orig_long: int | None) -> Image.Image:
    """What Google serves for ``=s<requested>``: long side ``min(requested, original long)``.
    NEAREST keeps the FakeEngine's solid colors crisp."""
    long_side = min(requested, orig_long or max(img.size))
    w, h = img.size
    f = long_side / max(w, h)
    return img.resize((max(1, round(w * f)), max(1, round(h * f))), Image.Resampling.NEAREST)


def fixture_json(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def error_response(
    status: int, fixture: str | None = None, headers: dict[str, str] | None = None
) -> httpx.Response:
    body = fixture_json(fixture) if fixture else {"error": {"code": status, "message": "x"}}
    return httpx.Response(status, json=body, headers=headers)


def fid(tag: str) -> str:
    """A valid, readable Drive id from a short tag (padded to 28 characters)."""
    return (tag + "_" * 28)[:28] if len(tag) < 28 else tag


FAST_PACING: dict[str, Any] = {
    "api_rate": 100.0,
    "api_burst": 100,
    "api_start": 4,
    "api_max": 8,
    "thumb_rate": 100.0,
    "thumb_burst": 100,
    "thumb_start": 4,
    "thumb_max": 8,
    "media_rate": 100.0,
    "media_burst": 100,
    "media_start": 4,
    "media_max": 8,
    "jitter": 0.0,
}
"""Per-class pacing that never makes a test wait (ADR-050); tests of pacing set their own."""


LEGACY_RULES: dict[str, Any] = {
    "escalate_band": 0.05,
    "escalate_no_face": True,
    "escalate_small_face_px": 0,
    "small_face_score_floor": 0.20,
    "shadow_det_thresh": 0.3,
}
"""Escalation-rule values the tiered mechanics tests were written for (the defaults are tuned
from the parity sweeps, ADR-047); tests of the defaults themselves do not use this."""


def drive_settings(**overrides: Any) -> DriveSettings:
    base: dict[str, Any] = {
        **FAST_PACING,
        "rate_per_s": 100.0,
        "burst": 100,
        "max_attempts": 3,
        "max_backoff_s": 2.0,
        "timeout_s": 5.0,
        "concurrency": 4,
        "max_file_mb": 1,
        "inflight_mb": 4,
    }
    base.update(overrides)
    return DriveSettings(**base)


@dataclass
class Clock:
    sleeps: list[float] = field(default_factory=list)

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)


def make_client(
    settings: DriveSettings | None = None, clock: Clock | None = None, **kw: Any
) -> tuple[DriveClient, Clock]:
    clock = clock or Clock()
    client = DriveClient(
        SecretStr(FAKE_KEY),
        settings or drive_settings(),
        version="0.0-test",
        sleep=clock.sleep,
        rng=random.Random(1),
        **kw,
    )
    return client, clock


@dataclass
class Node:
    id: str
    name: str
    mime: str
    parent: str | None
    content: bytes | None = None
    size: int | None = None
    md5: str | None = None
    omit_md5: bool = False
    resource_key: str | None = None
    can_download: bool | None = True
    target_id: str | None = None
    target_mime: str | None = None
    target_rk: str | None = None
    modified: str = "2025-07-14T09:21:33.000Z"
    drive_id: str | None = None
    # -- thumbnails and image metadata (tiered analysis) -------------------------------------
    width: int | None = None
    height: int | None = None
    rotation: int | None = None
    thumb_image: Image.Image | None = field(default=None, repr=False)
    """What Google renders for the thumbnail (resized per ``=sN`` request)."""
    thumbnail: bytes | None = field(default=None, repr=False)
    """Explicit thumbnail bytes served as-is (overrides ``thumb_image``)."""
    thumb_behavior: str = "ok"
    has_thumbnail: bool | None = None
    """``hasThumbnail`` (None: True when the node has a thumbnail)."""
    thumb_link: str | None = None
    """Custom ``thumbnailLink`` value (e.g. a non-allowed host)."""
    thumb_gen: int = 0
    """Bumped by ``FakeDrive.expire_thumb``: older links answer 403."""

    @property
    def has_thumb(self) -> bool:
        return (
            self.thumb_image is not None
            or self.thumbnail is not None
            or self.thumb_link is not None
        )

    @property
    def thumb_token(self) -> str:
        return f"{self.id}-g{self.thumb_gen}"

    def to_json(self, *, parents: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "mimeType": self.mime,
            "modifiedTime": self.modified,
            "webViewLink": f"https://drive.google.com/file/d/{self.id}/view?usp=drivesdk",
        }
        if self.content is not None or self.size is not None:
            size = self.size if self.size is not None else len(self.content or b"")
            out["size"] = str(size)
        if self.content is not None and not self.omit_md5:
            out["md5Checksum"] = self.md5 or hashlib.md5(self.content).hexdigest()
        if self.resource_key:
            out["resourceKey"] = self.resource_key
        if self.can_download is not None:
            out["capabilities"] = {"canDownload": self.can_download}
        if self.target_id:
            sc: dict[str, str] = {"targetId": self.target_id}
            if self.target_mime:
                sc["targetMimeType"] = self.target_mime
            if self.target_rk:
                sc["targetResourceKey"] = self.target_rk
            out["shortcutDetails"] = sc
        if self.drive_id:
            out["driveId"] = self.drive_id
        if self.has_thumb:
            out["thumbnailLink"] = self.thumb_link or f"{THUMB_BASE}{self.thumb_token}=s220"
        has = self.has_thumbnail if self.has_thumbnail is not None else self.has_thumb
        if self.has_thumb or self.has_thumbnail is not None:
            out["hasThumbnail"] = has
        if self.width is not None or self.height is not None or self.rotation is not None:
            imm: dict[str, int] = {}
            if self.width is not None:
                imm["width"] = self.width
            if self.height is not None:
                imm["height"] = self.height
            if self.rotation is not None:
                imm["rotation"] = self.rotation
            out["imageMediaMetadata"] = imm
        if parents and self.parent is not None:
            out["parents"] = [self.parent]
        return out


type Injected = httpx.Response | BaseException | Callable[[httpx.Request], httpx.Response]


class FakeDrive:
    """A tiny in-memory Drive: folders, files with bytes, shortcuts and Google-native files.

    ``fail(kind, id, *items)`` queues responses or exceptions for the next requests of that kind
    (``"list"``, ``"get"``, ``"media"``, ``"thumb"``) on that id; after the queue is empty the
    normal answer is served. ``page_size`` paginates listings regardless of the requested
    ``pageSize``.

    Thumbnails: nodes with ``thumb_image``/``thumbnail`` get a ``thumbnailLink`` on
    ``lh3.googleusercontent.com``; ``install`` also routes that host (``=sN`` is parsed and the
    image is served with long side ``min(N, original long)``, per ``Node.thumb_behavior``).
    ``requests`` holds the ``www.googleapis.com`` requests (list, get, media, as before);
    ``thumb_requests`` the thumbnail host ones; ``all_requests`` every request in order.

    ``or_parents``: ``"off"`` (an OR'ed-parents query is an assertion error), ``"ok"``
    (``parents`` returned when ``fields`` asks for it) or ``"missing"`` (never returned).
    """

    def __init__(self, page_size: int = 1000, *, or_parents: str = "off") -> None:
        self.nodes: dict[str, Node] = {}
        self.page_size = page_size
        self.or_parents = or_parents
        self.injected: defaultdict[tuple[str, str], list[Injected]] = defaultdict(list)
        self.media_override: dict[str, Callable[[httpx.Request], httpx.Response]] = {}
        self.incomplete_search: set[str] = set()
        self.requests: list[httpx.Request] = []
        self.thumb_requests: list[httpx.Request] = []
        self.all_requests: list[httpx.Request] = []
        self.multi_queries: list[list[str]] = []
        self.slow_s = 0.02
        self.token_map: dict[str, str] = {}
        """Custom thumbnail tokens (``canary_link``) → node id."""
        self._lock = threading.Lock()
        self._thumb_cache: dict[tuple[str, int, int], bytes] = {}

    # -- building ----------------------------------------------------------------------------

    def add(self, node: Node) -> Node:
        self.nodes[node.id] = node
        return node

    def folder(self, id: str, name: str, parent: str | None = None, **kw: Any) -> Node:
        return self.add(Node(id, name, FOLDER_MIME, parent, **kw))

    def file(
        self,
        id: str,
        name: str,
        parent: str | None,
        content: bytes = b"\xff\xd8\xff-jpeg-bytes",
        mime: str = "image/jpeg",
        **kw: Any,
    ) -> Node:
        return self.add(Node(id, name, mime, parent, content=content, **kw))

    def shortcut(
        self, id: str, name: str, parent: str, target: str, target_mime: str, **kw: Any
    ) -> Node:
        return self.add(
            Node(id, name, SHORTCUT_MIME, parent, target_id=target, target_mime=target_mime, **kw)
        )

    def doc(self, id: str, name: str, parent: str, **kw: Any) -> Node:
        return self.add(
            Node(id, name, "application/vnd.google-apps.document", parent, size=1024, **kw)
        )

    def image(
        self,
        id: str,
        name: str,
        parent: str | None,
        img: Image.Image,
        *,
        content: bytes | None = None,
        thumb: bool = True,
        thumb_image: Image.Image | None = None,
        rotation: int | None = 0,
        **kw: Any,
    ) -> Node:
        """A JPEG original drawn from ``img`` (``content`` overrides the bytes) with its
        ``imageMediaMetadata`` size and, by default, a thumbnail rendered from ``img``."""
        data = content if content is not None else jpeg_bytes(img)
        w, h = img.size
        kw.setdefault("width", w)
        kw.setdefault("height", h)
        return self.file(
            id,
            name,
            parent,
            content=data,
            rotation=rotation,
            thumb_image=(thumb_image or img) if thumb else None,
            **kw,
        )

    def fail(self, kind: str, node_id: str, *items: Injected) -> None:
        self.injected[(kind, node_id)].extend(items)

    def canary_link(self, node_id: str, token: str) -> str:
        """Give ``node_id`` a thumbnail link whose token is ``token`` (served like any other),
        so tests can grep every output for a unique string."""
        node = self.nodes[node_id]
        node.thumb_link = f"{THUMB_BASE}{token}=s220"
        self.token_map[token] = node_id
        return node.thumb_link

    def expire_thumb(self, node_id: str) -> None:
        """Every link handed out so far for ``node_id`` answers 403 from now on."""
        self.nodes[node_id].thumb_gen += 1

    # -- counting ----------------------------------------------------------------------------

    def counts(self) -> dict[str, int]:
        """Requests per kind: ``list``, ``get`` (metadata), ``media`` (alt=media), ``thumb``."""
        out = {"list": 0, "get": 0, "media": 0, "thumb": len(self.thumb_requests)}
        for r in self.requests:
            if r.url.path.endswith("/files"):
                out["list"] += 1
            elif r.url.params.get("alt") == "media":
                out["media"] += 1
            else:
                out["get"] += 1
        return out

    def clear(self) -> None:
        self.requests.clear()
        self.thumb_requests.clear()
        self.all_requests.clear()
        self.multi_queries.clear()

    # -- serving -----------------------------------------------------------------------------

    def install(self, router: respx.MockRouter) -> FakeDrive:
        router.get(url__regex=rf"^{re.escape(API)}/files(\?.*)?$").mock(side_effect=self._list)
        router.get(url__regex=rf"^{re.escape(API)}/files/[^/?]+(\?.*)?$").mock(
            side_effect=self._get
        )
        router.get(url__regex=r"^https://lh[0-9]{1,2}\.googleusercontent\.com/").mock(
            side_effect=self._thumb
        )
        return self

    def _injected(self, kind: str, node_id: str, request: httpx.Request) -> httpx.Response | None:
        queue = self.injected.get((kind, node_id))
        if not queue:
            return None
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, httpx.Response):
            return item
        return item(request)

    def _record(self, request: httpx.Request, *, thumb: bool = False) -> None:
        with self._lock:
            (self.thumb_requests if thumb else self.requests).append(request)
            self.all_requests.append(request)

    def _list(self, request: httpx.Request) -> httpx.Response:
        self._record(request)
        params = request.url.params
        q = params.get("q", "")
        m = _Q_RE.match(q)
        if m is None:
            return self._list_multi(request, q)
        folder_id = m.group(1)
        injected = self._injected("list", folder_id, request)
        if injected is not None:
            return injected
        if folder_id not in self.nodes:
            return error_response(404, "error_404_not_found.json")
        children = sorted(
            (n for n in self.nodes.values() if n.parent == folder_id), key=lambda n: n.id
        )
        offset = int(params.get("pageToken", "p0")[1:])
        chunk = children[offset : offset + self.page_size]
        body: dict[str, Any] = {
            "incompleteSearch": folder_id in self.incomplete_search,
            "files": [n.to_json() for n in chunk],
        }
        if offset + self.page_size < len(children):
            body["nextPageToken"] = f"p{offset + self.page_size}"
        return httpx.Response(200, json=body)

    def _list_multi(self, request: httpx.Request, q: str) -> httpx.Response:
        mm = _QMULTI_RE.match(q)
        assert mm is not None, "unexpected q"
        assert self.or_parents != "off", "unexpected OR'ed-parents query"
        ids = _QID_RE.findall(mm.group(1))
        self.multi_queries.append(ids)
        injected = self._injected("multi", ids[0], request)
        if injected is not None:
            return injected
        params = request.url.params
        want_parents = self.or_parents == "ok" and "parents" in params.get("fields", "")
        children = sorted(
            (n for n in self.nodes.values() if n.parent in ids), key=lambda n: (n.parent, n.id)
        )
        offset = int(params.get("pageToken", "p0")[1:])
        chunk = children[offset : offset + self.page_size]
        body: dict[str, Any] = {
            "incompleteSearch": any(i in self.incomplete_search for i in ids),
            "files": [n.to_json(parents=want_parents) for n in chunk],
        }
        if offset + self.page_size < len(children):
            body["nextPageToken"] = f"p{offset + self.page_size}"
        return httpx.Response(200, json=body)

    def _thumb(self, request: httpx.Request) -> httpx.Response:
        self._record(request, thumb=True)
        m = _THUMB_URL_RE.match(str(request.url))
        if m is None:
            return httpx.Response(404, text="Not Found", headers={"content-type": "text/plain"})
        token, size = m.group(1), int(m.group(2))
        node_id, _, gen = token.rpartition("-g")
        if token in self.token_map:
            node_id = self.token_map[token]
            gen = str(self.nodes[node_id].thumb_gen)
        injected = self._injected("thumb", node_id, request)
        if injected is not None:
            return injected
        node = self.nodes.get(node_id)
        if node is None or not node.has_thumb:
            return httpx.Response(404, text="Not Found", headers={"content-type": "text/plain"})
        if gen != str(node.thumb_gen):
            return httpx.Response(403, text="Forbidden", headers={"content-type": "text/plain"})
        behavior = node.thumb_behavior
        assert behavior in THUMB_BEHAVIORS, behavior
        html = {"content-type": "text/html; charset=UTF-8"}
        if behavior == "missing":
            return httpx.Response(404, text="Not Found", headers={"content-type": "text/plain"})
        if behavior == "expired_403":
            return httpx.Response(403, text="Forbidden", headers={"content-type": "text/plain"})
        if behavior == "html_block_200":
            return httpx.Response(200, content=BLOCK_HTML, headers=html)
        if behavior == "html_block_403":
            return httpx.Response(403, content=BLOCK_HTML, headers=html)
        if behavior == "sorry_redirect":
            return httpx.Response(302, headers={"location": SORRY_URL})
        if behavior == "server_error":
            return httpx.Response(503, text="unavailable", headers={"content-type": "text/plain"})
        if behavior == "not_image":
            return httpx.Response(
                200, content=b"definitely not an image", headers={"content-type": "image/jpeg"}
            )
        if behavior == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        if behavior == "redirect_ok" and request.url.host == THUMB_HOST:
            target = str(request.url).replace(THUMB_HOST, "lh5.googleusercontent.com", 1)
            return httpx.Response(302, headers={"location": target})
        if behavior == "slow":
            time.sleep(self.slow_s)
        served = size // 4 if behavior == "too_small" else size
        return httpx.Response(
            200, content=self.thumb_bytes(node, served), headers={"content-type": "image/jpeg"}
        )

    def thumb_bytes(self, node: Node, size: int) -> bytes:
        if node.thumbnail is not None:
            return node.thumbnail
        assert node.thumb_image is not None
        key = (node.id, node.thumb_gen, size)
        with self._lock:
            cached = self._thumb_cache.get(key)
        if cached is None:
            orig_long = max(node.width or 0, node.height or 0) or None
            cached = jpeg_bytes(render_thumbnail(node.thumb_image, size, orig_long))
            with self._lock:
                self._thumb_cache[key] = cached
        return cached

    def _get(self, request: httpx.Request) -> httpx.Response:
        self._record(request)
        node_id = request.url.path.rsplit("/", 1)[-1]
        media = request.url.params.get("alt") == "media"
        injected = self._injected("media" if media else "get", node_id, request)
        if injected is not None:
            return injected
        node = self.nodes.get(node_id)
        if node is None:
            return error_response(404, "error_404_not_found.json")
        if not media:
            return httpx.Response(200, json=node.to_json())
        if node_id in self.media_override:
            return self.media_override[node_id](request)
        if node.content is None:
            return error_response(403, "error_403_forbidden.json")
        return httpx.Response(200, content=node.content)


def query_of(request: httpx.Request) -> dict[str, list[str]]:
    return parse_qs(urlsplit(str(request.url)).query)
