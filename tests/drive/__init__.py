"""Shared helpers for the Drive tests: a respx-backed fake Drive v3 and client factories.

No real network is used anywhere: every request goes to respx routes. Test modules import these
helpers with ``from . import ...``.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import respx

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

    def to_json(self) -> dict[str, Any]:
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
        return out


type Injected = httpx.Response | BaseException | Callable[[httpx.Request], httpx.Response]


class FakeDrive:
    """A tiny in-memory Drive: folders, files with bytes, shortcuts and Google-native files.

    ``fail(kind, id, *items)`` queues responses or exceptions for the next requests of that kind
    (``"list"``, ``"get"``, ``"media"``) on that id; after the queue is empty the normal answer
    is served. ``page_size`` paginates listings regardless of the requested ``pageSize``.
    """

    def __init__(self, page_size: int = 1000) -> None:
        self.nodes: dict[str, Node] = {}
        self.page_size = page_size
        self.injected: defaultdict[tuple[str, str], list[Injected]] = defaultdict(list)
        self.media_override: dict[str, Callable[[httpx.Request], httpx.Response]] = {}
        self.incomplete_search: set[str] = set()
        self.requests: list[httpx.Request] = []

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

    def fail(self, kind: str, node_id: str, *items: Injected) -> None:
        self.injected[(kind, node_id)].extend(items)

    # -- serving -----------------------------------------------------------------------------

    def install(self, router: respx.MockRouter) -> FakeDrive:
        router.get(url__regex=rf"^{re.escape(API)}/files(\?.*)?$").mock(side_effect=self._list)
        router.get(url__regex=rf"^{re.escape(API)}/files/[^/?]+(\?.*)?$").mock(
            side_effect=self._get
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

    def _list(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        params = request.url.params
        m = _Q_RE.match(params.get("q", ""))
        assert m is not None, "unexpected q"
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

    def _get(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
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
