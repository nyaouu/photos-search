"""Read-only and secret-handling guarantees across a full mocked Drive session (DESIGN §14)."""

from __future__ import annotations

import copy
import logging
import pickle
import traceback
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import respx

from photos_search.sources.base import (
    API_KEY_HEADER,
    FOLDER_MIME,
    RESOURCE_KEYS_HEADER,
    DriveError,
    DriveErrorReason,
    FetchError,
    RedactingFilter,
    SecretStr,
    redact,
)
from photos_search.sources.drive import DriveSource, resolve_link
from photos_search.sources.drive_client import make_error
from photos_search.sources.drive_names import assign_root_dirs
from photos_search.sources.drive_url import parse_drive_url

from . import FAKE_KEY, FakeDrive, drive_settings, error_response, make_client

ROOT = "1SecRootAAAAAAAAAAAAAAAAAAAA"
SUB = "1SecSubBBBBBBBBBBBBBBBBBBBBB"


def ident(tag: str) -> str:
    return ("1" + tag + "y" * 27)[:28]


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as r:
        yield r


def _session(router: respx.MockRouter, tmp_path: Path) -> list[BaseException]:
    """List a tree with every interesting shape, fetch everything, export one file, and hit
    most error paths. Returns every exception raised along the way."""
    fake = FakeDrive(page_size=2)
    fake.folder(ROOT, "Root", resource_key="0-rootkey")
    fake.folder(SUB, "Sub", ROOT, resource_key="0-subkey")
    ok = fake.file(ident("ok"), "ok.jpg", ROOT, resource_key="0-okkey")
    red = fake.file(ident("redir"), "redir.jpg", ROOT)
    evil = fake.file(ident("evil"), "evil.jpg", SUB)
    fake.file(ident("rate"), "rate.jpg", SUB)
    fake.file(ident("quota"), "quota.jpg", SUB)
    fake.file(ident("trunc"), "trunc.jpg", SUB)
    target = fake.file(ident("target"), "t.jpg", None, resource_key="0-tk")
    fake.shortcut(ident("sc"), "sc.jpg", SUB, target.id, "image/jpeg", target_rk="0-tk")
    fake.shortcut(ident("scd"), "Loop", SUB, ROOT, FOLDER_MIME)
    fake.doc(ident("doc"), "Doc", ROOT)

    hop = "https://doc-0s-docs.googleusercontent.com/docs/securesc/x/y?e=download"
    fake.media_override[red.id] = lambda req: httpx.Response(302, headers={"Location": hop})
    router.get(hop).mock(return_value=httpx.Response(200, content=red.content))
    fake.media_override[evil.id] = lambda req: httpx.Response(
        302, headers={"Location": f"https://evil.example.com/?key={FAKE_KEY}"}
    )
    evil_route = router.route(host="evil.example.com").mock(return_value=httpx.Response(200))
    fake.fail(
        "media",
        ident("rate"),
        error_response(429, "error_429_rate_limit.json", headers={"Retry-After": "1"}),
    )
    # A per-file error that is not a MEDIA hard block (download_quota_exceeded is one since
    # ADR-042/ADR-050 and would stop the rest of this session's downloads).
    fake.fail("media", ident("quota"), error_response(403, "error_403_forbidden.json"))
    fake.media_override[ident("trunc")] = lambda req: httpx.Response(200, content=b"x")
    fake.install(router)

    settings = drive_settings()
    client, _clock = make_client(settings)
    link = parse_drive_url(f"https://drive.google.com/drive/folders/{ROOT}?resourcekey=0-rootkey")
    meta = resolve_link(client, link)
    dirs = assign_root_dirs([(meta.id, meta.name)])
    source = DriveSource(link, client, settings, root_meta=meta, dir_name=dirs[meta.id])
    items = list(source.discover())
    assert len(items) == 7
    raised: list[BaseException] = []
    for item in items:
        try:
            with source.fetch(item.record):
                pass
        except FetchError as exc:
            raised.append(exc)
    assert source.items[f"drive:{ok.id}"].resource_key == "0-okkey"
    source.download_to(source.items[f"drive:{ok.id}"], tmp_path / "ok.part")
    try:
        client.get_metadata(ident("missing"))
    except DriveError as exc:
        raised.append(exc)
    fake.fail("get", ident("missing2"), error_response(400, "error_400_invalid_key.json"))
    try:
        client.get_metadata(ident("missing2"))
    except DriveError as exc:
        raised.append(exc)
    assert evil_route.call_count == 0
    assert {e.reason for e in raised if isinstance(e, FetchError)} == {
        "bad_response",
        "forbidden",
        "truncated",
    }
    client.close()
    return raised


def test_only_get_and_key_only_in_header_for_googleapis(
    router: respx.MockRouter, tmp_path: Path
) -> None:
    _session(router, tmp_path)
    assert len(router.calls) > 15
    hosts = set()
    for call in router.calls:
        req = call.request
        hosts.add(req.url.host)
        assert req.method == "GET"
        url = str(req.url)
        assert FAKE_KEY not in url
        assert not {k.lower() for k in req.url.params} & {"key", "$key"}
        assert "acknowledgeAbuse" not in url and "corpora" not in url
        if req.url.host == "www.googleapis.com":
            assert req.url.scheme == "https"
            assert req.headers[API_KEY_HEADER] == FAKE_KEY
            assert req.url.params["supportsAllDrives"] == "true"
        else:
            names = {k.lower() for k in req.headers}
            assert API_KEY_HEADER.lower() not in names
            assert RESOURCE_KEYS_HEADER.lower() not in names
            assert FAKE_KEY not in str(req.headers)
    assert hosts == {"www.googleapis.com", "doc-0s-docs.googleusercontent.com"}


def test_resource_keys_sent_per_item(router: respx.MockRouter, tmp_path: Path) -> None:
    _session(router, tmp_path)
    seen = {
        call.request.headers.get(RESOURCE_KEYS_HEADER)
        for call in router.calls
        if call.request.url.host == "www.googleapis.com"
    }
    assert f"{ROOT}/0-rootkey" in seen
    assert f"{SUB}/0-subkey" in seen
    assert f"{ident('ok')}/0-okkey" in seen
    assert f"{ident('target')}/0-tk" in seen


def test_no_key_in_exceptions_or_tracebacks(router: respx.MockRouter, tmp_path: Path) -> None:
    raised = _session(router, tmp_path)
    assert raised
    for exc in raised:
        text = "".join(traceback.format_exception(exc))
        assert FAKE_KEY not in text
        assert FAKE_KEY not in repr(exc) and FAKE_KEY not in str(exc)
        assert exc.__cause__ is None or FAKE_KEY not in repr(exc.__cause__)


def test_no_key_in_log_records(
    router: respx.MockRouter, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    _session(router, tmp_path)
    assert any("retry" in r.getMessage() for r in caplog.records)
    for record in caplog.records:
        assert FAKE_KEY not in record.getMessage()
        assert API_KEY_HEADER.lower() not in record.getMessage().lower()
    assert not [r for r in caplog.records if r.name.startswith(("httpx", "httpcore"))]


def test_redaction_of_messages_and_log_records(caplog: pytest.LogCaptureFixture) -> None:
    err = make_error(DriveErrorReason.BAD_REQUEST, f"bad key {FAKE_KEY} in ?key={FAKE_KEY}")
    assert FAKE_KEY not in str(err) and FAKE_KEY not in err.message
    fe = FetchError("x", f"{API_KEY_HEADER}: {FAKE_KEY}")
    assert FAKE_KEY not in str(fe)
    secret = "some-registered-secret-value"
    client, _ = make_client()  # registers FAKE_KEY
    assert redact(f"a {FAKE_KEY} b") == "a [REDACTED] b"
    assert redact(f"x {secret} y", [SecretStr(secret)]) == "x [REDACTED] y"
    logger = logging.getLogger("photos_search.test_redaction")
    handler = logging.Handler()
    records: list[logging.LogRecord] = []
    handler.emit = records.append  # type: ignore[method-assign]
    handler.addFilter(RedactingFilter())
    logger.addHandler(handler)
    try:
        logger.warning("key is %s", FAKE_KEY)
        try:
            raise RuntimeError(f"boom {FAKE_KEY}")
        except RuntimeError:
            logger.exception("failed")
    finally:
        logger.removeHandler(handler)
    assert records and all(FAKE_KEY not in r.getMessage() for r in records)
    assert all(FAKE_KEY not in (r.exc_text or "") for r in records)
    client.close()


def test_reprs_and_secretstr(router: respx.MockRouter) -> None:
    client, _ = make_client()
    key = SecretStr(FAKE_KEY)
    assert FAKE_KEY not in repr(key) and FAKE_KEY not in str(key) and FAKE_KEY not in f"{key}"
    assert copy.deepcopy(key) is key and copy.copy(key) is key
    with pytest.raises(TypeError):
        pickle.dumps(key)
    assert FAKE_KEY not in repr(client)
    assert FAKE_KEY not in repr(drive_settings())
    assert FAKE_KEY not in str(vars(client).get("_http", ""))
    assert API_KEY_HEADER not in client._http.headers  # never a default header
    client.close()
