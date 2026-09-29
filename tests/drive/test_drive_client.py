"""DriveClient: requests, error mapping, retries, circuit breaker, downloads, redirects, key."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import respx

from photos_search.sources.base import (
    API_KEY_ENV,
    API_KEY_HEADER,
    GET_FIELDS,
    LIST_FIELDS,
    RESOURCE_KEYS_HEADER,
    USER_MESSAGES,
    DriveAccessError,
    DriveCancelled,
    DriveCircuitOpen,
    DriveClientProtocol,
    DriveConfigError,
    DriveDownloadError,
    DriveError,
    DriveErrorReason,
    DriveNetworkError,
    DriveRateLimitError,
    ErrorScope,
    HostClass,
    LoadApiKeyFn,
    SecretStr,
    redact,
)
from photos_search.sources.drive_client import (
    DriveClient,
    classify_http_error,
    format_resource_keys,
    is_retryable,
    load_api_key,
    make_error,
    parse_error_body,
    parse_file_meta,
    parse_page,
)

from . import API, FAKE_KEY, drive_settings, error_response, fixture_json, make_client

R = DriveErrorReason
FILE_ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
FOLDER_ID = "1ZyXwVuTsRqPoNmLkJiHgFeDcBa987654"
META_URL = f"{API}/files/{FILE_ID}"
LIST_URL = f"{API}/files"
CONTENT = b"\xff\xd8\xff" + os.urandom(3000)
CONTENT_MD5 = hashlib.md5(CONTENT).hexdigest()

_: LoadApiKeyFn = load_api_key


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as r:
        yield r


@pytest.fixture
def client() -> Iterator[DriveClient]:
    c, _clock = make_client()
    with c:
        yield c


def _meta_json(**kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": FILE_ID,
        "name": "IMG_0001.JPG",
        "mimeType": "image/jpeg",
        "size": str(len(CONTENT)),
        "md5Checksum": CONTENT_MD5,
        "modifiedTime": "2025-07-14T09:21:33.000Z",
        "capabilities": {"canDownload": True},
    }
    base.update(kw)
    return base


def _media_route(router: respx.MockRouter) -> respx.Route:
    return router.get(META_URL, params={"alt": "media"})


def _assert_safe(router: respx.MockRouter) -> None:
    for call in router.calls:
        req = call.request
        assert req.method == "GET"
        assert FAKE_KEY not in str(req.url)
        assert not {k.lower() for k in req.url.params} & {"key", "$key"}
        if req.url.host == "www.googleapis.com":
            assert req.headers.get(API_KEY_HEADER) == FAKE_KEY
            assert req.url.params.get("supportsAllDrives") == "true"
        else:
            assert API_KEY_HEADER.lower() not in {k.lower() for k in req.headers}
            assert RESOURCE_KEYS_HEADER.lower() not in {k.lower() for k in req.headers}


# -- protocol and construction -----------------------------------------------------------------


def test_client_satisfies_protocol_and_hides_key(client: DriveClient) -> None:
    assert isinstance(client, DriveClientProtocol)
    assert FAKE_KEY not in repr(client)
    assert "open" in repr(client)
    client.close()
    client.close()
    assert "closed" in repr(client)
    assert client.settings.max_attempts == 3


def test_client_requires_secretstr() -> None:
    with pytest.raises(TypeError):
        DriveClient(FAKE_KEY, drive_settings(), version="1")  # type: ignore[arg-type]


# -- API key loading ---------------------------------------------------------------------------


def test_load_api_key_env_first(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"{API_KEY_ENV}=fromdotenv-0123456789\n")
    lookup = load_api_key(environ={API_KEY_ENV: f"  {FAKE_KEY}  "}, dotenv_path=env_file)
    assert lookup.configured and lookup.source == "env"
    assert lookup.key is not None and lookup.key.get_secret_value() == FAKE_KEY
    assert FAKE_KEY not in repr(lookup)


def test_load_api_key_dotenv_fallback_without_touching_environ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    secret = "dotenv-secret-value-XYZ-123456"
    env_file = tmp_path / ".env"
    env_file.write_text(f"# comment\n{API_KEY_ENV}='{secret}'\nOTHER=${{HOME}}\n")
    lookup = load_api_key(environ={API_KEY_ENV: "   "}, dotenv_path=env_file)
    assert lookup.source == ".env"
    assert lookup.key is not None and lookup.key.get_secret_value() == secret
    assert API_KEY_ENV not in os.environ
    assert "OTHER" not in os.environ
    assert redact(f"boom {secret} boom") == "boom [REDACTED] boom"  # registered


def test_load_api_key_default_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(API_KEY_ENV, "")
    assert load_api_key().configured is False
    (tmp_path / ".env").write_text(f"{API_KEY_ENV}=cwd-dotenv-secret-000\n")
    assert load_api_key().source == ".env"
    monkeypatch.setenv(API_KEY_ENV, "env-secret-value-0000")
    assert load_api_key().source == "env"


@pytest.mark.parametrize("content", [f"{API_KEY_ENV}=\n", f"{API_KEY_ENV}=   \n", "X=1\n", None])
def test_load_api_key_missing(tmp_path: Path, content: str | None) -> None:
    env_file = tmp_path / ".env"
    if content is not None:
        env_file.write_text(content)
    lookup = load_api_key(environ={}, dotenv_path=env_file)
    assert lookup.key is None and lookup.source == "" and not lookup.configured


def test_load_api_key_unreadable_dotenv(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_bytes(b"\xff\xfe\x00bad")
    assert load_api_key(environ={}, dotenv_path=env_file).configured is False
    assert load_api_key(environ={}, dotenv_path=tmp_path).configured is False  # a directory


# -- error parsing and classification ----------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "fixture", "reason", "cls", "scope"),
    [
        (400, "error_400_invalid_key.json", R.INVALID_KEY, DriveConfigError, ErrorScope.RUN),
        (
            403,
            "error_403_api_not_enabled.json",
            R.API_NOT_ENABLED,
            DriveConfigError,
            ErrorScope.RUN,
        ),
        (403, "error_403_key_restricted.json", R.KEY_RESTRICTED, DriveConfigError, ErrorScope.RUN),
        (403, "error_403_daily_limit.json", R.DAILY_LIMIT, DriveConfigError, ErrorScope.RUN),
        (403, "error_403_rate_limit.json", R.RATE_LIMITED, DriveRateLimitError, ErrorScope.RUN),
        (429, "error_429_rate_limit.json", R.RATE_LIMITED, DriveRateLimitError, ErrorScope.RUN),
        (
            403,
            "error_403_download_quota.json",
            R.DOWNLOAD_QUOTA_EXCEEDED,
            DriveDownloadError,
            ErrorScope.RUN,  # a MEDIA hard block since ADR-042 (ADR-050)
        ),
        (
            403,
            "error_403_cannot_download.json",
            R.DOWNLOAD_DISABLED,
            DriveDownloadError,
            ErrorScope.ITEM,
        ),
        (404, "error_404_not_found.json", R.NOT_FOUND, DriveAccessError, ErrorScope.ITEM),
        (403, "error_403_forbidden.json", R.FORBIDDEN, DriveAccessError, ErrorScope.ITEM),
        (500, "error_500_backend.json", R.SERVER_ERROR, DriveRateLimitError, ErrorScope.ITEM),
    ],
)
def test_classify_fixtures(
    status: int, fixture: str, reason: R, cls: type[DriveError], scope: ErrorScope
) -> None:
    import json

    err = classify_http_error(status, json.dumps(fixture_json(fixture)).encode())
    assert err.reason is reason
    assert type(err) is cls
    assert err.scope is scope
    assert err.status == status
    assert err.message == USER_MESSAGES[reason]


@pytest.mark.parametrize(
    ("status", "body", "reason"),
    [
        (401, b"", R.FORBIDDEN),
        (403, b"<html>nope</html>", R.FORBIDDEN),
        (400, b'{"error": {"code": 400, "message": "Invalid field selection"}}', R.BAD_REQUEST),
        (
            400,
            b'{"error": {"message": "API key not valid. Please pass a valid API key."}}',
            R.INVALID_KEY,
        ),
        (400, b'{"error": {"errors": [{"reason": "keyInvalid"}]}}', R.INVALID_KEY),
        (403, b'{"error": {"errors": [{"reason": "dailyLimitExceededUnreg"}]}}', R.DAILY_LIMIT),
        (
            403,
            b'{"error": {"details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo",'
            b' "reason": "RATE_LIMIT_EXCEEDED"}]}}',
            R.RATE_LIMITED,
        ),
        (
            403,
            b'{"error": {"details": [{"@type": "x.ErrorInfo", "reason": "API_KEY_INVALID"},'
            b' "junk", {"reason": 5}]}}',
            R.FORBIDDEN,
        ),
        (429, b"not json", R.RATE_LIMITED),
        (503, b"Service Unavailable", R.SERVER_ERROR),
        (501, b"", R.SERVER_ERROR),
        (418, b"", R.BAD_RESPONSE),
        (400, b'{"error": "invalid_request"}', R.BAD_REQUEST),
        (400, b"[1, 2]", R.BAD_REQUEST),
        (400, b'{"error": 7}', R.BAD_REQUEST),
        (400, b'{"error": {"code": true, "errors": "x", "details": "y"}}', R.BAD_REQUEST),
    ],
)
def test_classify_edge_bodies(status: int, body: bytes, reason: R) -> None:
    assert classify_http_error(status, body).reason is reason


def test_parse_error_body_both_shapes() -> None:
    import json

    d = parse_error_body(json.dumps(fixture_json("error_403_api_not_enabled.json")).encode())
    assert d.code == 403
    assert d.status == "PERMISSION_DENIED"
    assert d.reasons == {"accessNotConfigured"}
    assert d.info_reasons == {"SERVICE_DISABLED"}
    assert parse_error_body(b"\xff").code is None


def test_retryable_and_make_error() -> None:
    assert is_retryable(make_error(R.SERVER_ERROR, status=503))
    assert is_retryable(make_error(R.SERVER_ERROR))
    assert not is_retryable(make_error(R.SERVER_ERROR, status=501))
    assert is_retryable(make_error(R.TIMEOUT))
    assert not is_retryable(make_error(R.NOT_FOUND))
    assert isinstance(make_error(R.CANCELLED), DriveCancelled)
    assert type(make_error(R.BAD_RESPONSE)) is DriveError


def test_format_resource_keys() -> None:
    assert format_resource_keys(None) is None
    assert format_resource_keys({}) is None
    assert (
        format_resource_keys({FOLDER_ID: "0-b", FILE_ID: "0-a"}) == f"{FILE_ID}/0-a,{FOLDER_ID}/0-b"
    )
    assert format_resource_keys({FILE_ID: "bad,key", "short": "0-a"}) is None


def test_parse_file_meta_and_page() -> None:
    page = parse_page(fixture_json("list_page_sample.json"))
    assert page.next_page_token == "~!!~AI9FV7Q2exampleTokenPage2"
    assert not page.incomplete_search
    img, folder, prot, sc, doc = page.files
    assert img.size == 3481223 and img.md5 == "9e107d9d372bb6826bd81d3542a419d6"
    assert img.can_download is True and img.web_view_link
    assert (
        folder.is_folder and folder.resource_key == "0-AbCdEfGhIjKlMnOpQrSt" and folder.size is None
    )
    assert prot.can_download is False
    assert sc.is_shortcut and sc.shortcut_target_id == "1TargetFileIdExample000000000000"
    assert sc.shortcut_target_mime_type == "image/heic"
    assert sc.shortcut_target_resource_key == "0-TargetKeyExample12345"
    assert doc.is_google_native and doc.md5 is None
    odd = parse_file_meta(
        {
            "id": FILE_ID,
            "name": "a",
            "mimeType": "x",
            "size": "n/a",
            "capabilities": {"canDownload": "yes"},
        }
    )
    assert odd.size is None and odd.can_download is None
    assert parse_file_meta({"id": FILE_ID, "name": "a", "mimeType": "x", "size": 5}).size == 5
    assert parse_file_meta({"id": FILE_ID, "name": "a", "mimeType": "x", "size": "-1"}).size is None
    for bad in (None, [], {"id": "x"}, {"id": FILE_ID, "name": 1, "mimeType": "x"}):
        with pytest.raises(ValueError):
            parse_file_meta(bad)
    for bad_page in (None, {"files": {}}):
        with pytest.raises(ValueError):
            parse_page(bad_page)
    assert parse_page({"incompleteSearch": True}).incomplete_search
    assert parse_page({"nextPageToken": ""}).next_page_token is None


# -- metadata and listing ----------------------------------------------------------------------


def test_get_metadata_request_shape(router: respx.MockRouter, client: DriveClient) -> None:
    route = router.get(META_URL).mock(return_value=httpx.Response(200, json=_meta_json()))
    meta = client.get_metadata(FILE_ID, resource_keys={FILE_ID: "0-key"})
    assert meta.id == FILE_ID and meta.size == len(CONTENT)
    req = route.calls.last.request
    assert req.url.params["fields"] == GET_FIELDS
    assert req.url.params["supportsAllDrives"] == "true"
    assert "key" not in req.url.params
    assert req.headers[API_KEY_HEADER] == FAKE_KEY
    assert req.headers[RESOURCE_KEYS_HEADER] == f"{FILE_ID}/0-key"
    assert req.headers["user-agent"] == "photos-search/0.0-test"
    for forbidden in ("corpora", "driveId", "acknowledgeAbuse"):
        assert forbidden not in req.url.params
    _assert_safe(router)


def test_get_metadata_invalid_id_makes_no_request(
    router: respx.MockRouter, client: DriveClient
) -> None:
    with pytest.raises(DriveError) as info:
        client.get_metadata("bad id'")
    assert info.value.reason is R.BAD_REQUEST
    assert len(router.calls) == 0


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"<html>"),
        httpx.Response(200, json={"id": "x"}),
        httpx.Response(200, content=b"\xff\xfe"),
    ],
)
def test_get_metadata_bad_response(
    router: respx.MockRouter, client: DriveClient, response: httpx.Response
) -> None:
    router.get(META_URL).mock(return_value=response)
    with pytest.raises(DriveError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.BAD_RESPONSE
    assert len(router.calls) == 1  # never retried
    assert not client.breaker.is_open


def test_list_children_three_pages(router: respx.MockRouter, client: DriveClient) -> None:
    pages = {
        None: {"nextPageToken": "t2", "files": [_meta_json(id="1" + "a" * 20, name="a.jpg")]},
        "t2": {"nextPageToken": "t3", "files": []},  # short page is not the end
        "t3": {"files": [_meta_json(id="1" + "b" * 20, name="b.jpg")], "incompleteSearch": True},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=pages[request.url.params.get("pageToken")])

    route = router.get(LIST_URL).mock(side_effect=handler)
    got = list(client.list_children(FOLDER_ID, resource_keys={FOLDER_ID: "0-rk"}))
    assert [len(p.files) for p in got] == [1, 0, 1]
    assert got[-1].incomplete_search and got[-1].next_page_token is None
    assert route.call_count == 3
    for call in route.calls:
        p = call.request.url.params
        assert p["q"] == f"'{FOLDER_ID}' in parents and trashed = false"
        assert p["fields"] == LIST_FIELDS
        assert p["pageSize"] == "1000"
        assert p["includeItemsFromAllDrives"] == "true"
        assert call.request.headers[RESOURCE_KEYS_HEADER] == f"{FOLDER_ID}/0-rk"
    _assert_safe(router)


def test_list_children_repeated_token_is_bad_response(
    router: respx.MockRouter, client: DriveClient
) -> None:
    router.get(LIST_URL).mock(
        return_value=httpx.Response(200, json={"nextPageToken": "same", "files": []})
    )
    with pytest.raises(DriveError) as info:
        list(client.list_children(FOLDER_ID))
    assert info.value.reason is R.BAD_RESPONSE


def test_list_children_rejects_injection(router: respx.MockRouter, client: DriveClient) -> None:
    with pytest.raises(DriveError):
        list(client.list_children("abc' or 'x' in parents"))
    assert len(router.calls) == 0


# -- retries -----------------------------------------------------------------------------------


def test_403_rate_limit_then_success(router: respx.MockRouter) -> None:
    client, clock = make_client()
    route = router.get(META_URL).mock(
        side_effect=[
            error_response(403, "error_403_rate_limit.json"),
            httpx.Response(200, json=_meta_json()),
        ]
    )
    assert client.get_metadata(FILE_ID).id == FILE_ID
    assert route.call_count == 2
    assert len(clock.sleeps) == 1 and 1.0 <= clock.sleeps[0] <= 2.0
    assert not client.breaker.is_open


def test_429_honours_retry_after(router: respx.MockRouter) -> None:
    client, clock = make_client(drive_settings(max_backoff_s=30.0))
    router.get(META_URL).mock(
        side_effect=[
            error_response(429, "error_429_rate_limit.json", headers={"Retry-After": "7"}),
            error_response(429, "error_429_rate_limit.json", headers={"Retry-After": "600"}),
            httpx.Response(200, json=_meta_json()),
        ]
    )
    client.get_metadata(FILE_ID)
    assert clock.sleeps == [7.0, 30.0]


def test_5xx_then_success(router: respx.MockRouter) -> None:
    client, clock = make_client()
    route = router.get(META_URL).mock(
        side_effect=[
            httpx.Response(503, content=b"unavailable"),
            error_response(500, "error_500_backend.json"),
            httpx.Response(200, json=_meta_json()),
        ]
    )
    client.get_metadata(FILE_ID)
    assert route.call_count == 3
    assert len(clock.sleeps) == 2
    assert 1.0 <= clock.sleeps[0] <= 2.0 and 2.0 <= clock.sleeps[1] <= 2.0 + 1e-9


def test_5xx_exhausted_is_item_scope(router: respx.MockRouter, client: DriveClient) -> None:
    route = router.get(META_URL).mock(return_value=httpx.Response(502))
    with pytest.raises(DriveRateLimitError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.SERVER_ERROR and info.value.scope is ErrorScope.ITEM
    assert route.call_count == 3
    assert not client.breaker.is_open


def test_501_not_retried(router: respx.MockRouter, client: DriveClient) -> None:
    route = router.get(META_URL).mock(return_value=httpx.Response(501))
    with pytest.raises(DriveError):
        client.get_metadata(FILE_ID)
    assert route.call_count == 1


def test_timeouts_retried_then_item_error(router: respx.MockRouter, client: DriveClient) -> None:
    route = router.get(META_URL).mock(side_effect=httpx.ReadTimeout("timed out"))
    with pytest.raises(DriveNetworkError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.TIMEOUT and info.value.scope is ErrorScope.ITEM
    assert route.call_count == 3
    assert not client.breaker.is_open


def test_timeout_then_success(router: respx.MockRouter, client: DriveClient) -> None:
    router.get(META_URL).mock(
        side_effect=[httpx.ConnectTimeout("t"), httpx.Response(200, json=_meta_json())]
    )
    assert client.get_metadata(FILE_ID).name == "IMG_0001.JPG"


def test_decoding_error_is_bad_response(router: respx.MockRouter, client: DriveClient) -> None:
    route = router.get(META_URL).mock(side_effect=httpx.DecodingError("bad gzip"))
    with pytest.raises(DriveError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.BAD_RESPONSE and route.call_count == 1


def test_offline_trips_breaker_then_fails_fast(
    router: respx.MockRouter, client: DriveClient
) -> None:
    route = router.get(META_URL).mock(side_effect=httpx.ConnectError("nodename nor servname"))
    with pytest.raises(DriveNetworkError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.NETWORK and info.value.scope is ErrorScope.RUN
    assert route.call_count == 3
    assert client.breaker.is_open and client.breaker.error is info.value
    with pytest.raises(DriveCircuitOpen) as again:
        client.get_metadata(FILE_ID)
    assert again.value.first is info.value
    assert route.call_count == 3


def test_rate_limit_exhausted_opens_breaker_everything_fails_fast(
    router: respx.MockRouter, tmp_path: Path
) -> None:
    client, clock = make_client()
    route = router.get(META_URL).mock(return_value=error_response(403, "error_403_rate_limit.json"))
    list_route = router.get(LIST_URL).mock(return_value=httpx.Response(200, json={"files": []}))
    with pytest.raises(DriveRateLimitError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.scope is ErrorScope.RUN
    assert route.call_count == 3 and len(clock.sleeps) == 2
    calls = len(router.calls)
    for call in (
        lambda: client.get_metadata(FILE_ID),
        lambda: list(client.list_children(FOLDER_ID)),
        lambda: client.download_bytes(FILE_ID, expected_size=10, md5=None),
        lambda: client.download_to(FILE_ID, tmp_path / "x", expected_size=None, md5=None),
    ):
        with pytest.raises(DriveCircuitOpen) as exc:
            call()
        assert exc.value.reason is R.RATE_LIMITED
        assert exc.value.message == USER_MESSAGES[R.RATE_LIMITED]
    assert len(router.calls) == calls
    assert list_route.call_count == 0
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize(
    ("status", "fixture", "reason"),
    [
        (400, "error_400_invalid_key.json", R.INVALID_KEY),
        (403, "error_403_api_not_enabled.json", R.API_NOT_ENABLED),
        (403, "error_403_key_restricted.json", R.KEY_RESTRICTED),
        (403, "error_403_daily_limit.json", R.DAILY_LIMIT),
    ],
)
def test_config_errors_not_retried_and_trip(
    router: respx.MockRouter, status: int, fixture: str, reason: R
) -> None:
    client, clock = make_client()
    route = router.get(LIST_URL).mock(return_value=error_response(status, fixture))
    with pytest.raises(DriveConfigError) as info:
        list(client.list_children(FOLDER_ID))
    assert info.value.reason is reason
    assert route.call_count == 1 and clock.sleeps == []
    assert client.breaker.is_open
    with pytest.raises(DriveCircuitOpen):
        list(client.list_children(FOLDER_ID))
    assert route.call_count == 1


def test_404_is_not_public(router: respx.MockRouter, client: DriveClient) -> None:
    route = router.get(META_URL).mock(return_value=error_response(404, "error_404_not_found.json"))
    with pytest.raises(DriveAccessError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.NOT_FOUND
    assert "Anyone with the link" in info.value.message
    assert route.call_count == 1 and not client.breaker.is_open


def test_cancel_before_request(router: respx.MockRouter) -> None:
    cancel = threading.Event()
    cancel.set()
    client, _ = make_client(cancel=cancel)
    with pytest.raises(DriveCancelled):
        client.get_metadata(FILE_ID)
    assert len(router.calls) == 0


def test_cancel_interrupts_backoff_with_real_wait(router: respx.MockRouter) -> None:
    cancel = threading.Event()
    client = DriveClient(
        SecretStr(FAKE_KEY), drive_settings(max_backoff_s=30.0), version="1", cancel=cancel
    )
    router.get(META_URL).mock(return_value=httpx.Response(503))
    threading.Timer(0.05, cancel.set).start()
    start = time.monotonic()
    with pytest.raises(DriveCancelled):
        client.get_metadata(FILE_ID)
    assert time.monotonic() - start < 5


def test_cancel_after_injected_sleep(router: respx.MockRouter) -> None:
    cancel = threading.Event()
    client = DriveClient(
        SecretStr(FAKE_KEY),
        drive_settings(),
        version="1",
        cancel=cancel,
        sleep=lambda _s: cancel.set(),
    )
    route = router.get(META_URL).mock(return_value=httpx.Response(503))
    with pytest.raises(DriveCancelled):
        client.get_metadata(FILE_ID)
    assert route.call_count == 1


# -- downloads ---------------------------------------------------------------------------------


def test_download_bytes_verified_and_budgeted(
    router: respx.MockRouter, client: DriveClient
) -> None:
    route = _media_route(router).mock(return_value=httpx.Response(200, content=CONTENT))
    blob = client.download_bytes(
        FILE_ID, expected_size=len(CONTENT), md5=CONTENT_MD5.upper(), resource_keys={FILE_ID: "0-k"}
    )
    with blob:
        assert blob.data == CONTENT
        assert client.byte_budget.used == len(CONTENT)
    assert client.byte_budget.used == 0
    req = route.calls.last.request
    assert req.url.params["alt"] == "media"
    assert req.headers["accept-encoding"] == "identity"
    assert req.headers[RESOURCE_KEYS_HEADER] == f"{FILE_ID}/0-k"
    _assert_safe(router)


def test_download_bytes_unknown_size_reserves_cap_then_shrinks(
    router: respx.MockRouter, client: DriveClient
) -> None:
    _media_route(router).mock(return_value=httpx.Response(200, content=CONTENT))
    blob = client.download_bytes(FILE_ID, expected_size=None, md5=None)
    assert client.byte_budget.used == len(CONTENT)
    blob.close()
    assert client.byte_budget.used == 0


def test_download_no_md5_skips_verification(router: respx.MockRouter, client: DriveClient) -> None:
    _media_route(router).mock(return_value=httpx.Response(200, content=b"abc"))
    with client.download_bytes(FILE_ID, expected_size=3, md5=None) as blob:
        assert blob.data == b"abc"


def test_truncated_download_retried_then_fails(
    router: respx.MockRouter, client: DriveClient
) -> None:
    route = _media_route(router).mock(return_value=httpx.Response(200, content=CONTENT[:100]))
    with pytest.raises(DriveDownloadError) as info:
        client.download_bytes(FILE_ID, expected_size=len(CONTENT), md5=CONTENT_MD5)
    assert info.value.reason is R.TRUNCATED and info.value.scope is ErrorScope.ITEM
    assert route.call_count == 3
    assert client.byte_budget.used == 0
    assert not client.breaker.is_open


def test_truncated_once_then_success(router: respx.MockRouter, client: DriveClient) -> None:
    _media_route(router).mock(
        side_effect=[
            httpx.Response(200, content=CONTENT[:10]),
            httpx.Response(200, content=CONTENT),
        ]
    )
    with client.download_bytes(FILE_ID, expected_size=len(CONTENT), md5=CONTENT_MD5) as blob:
        assert blob.data == CONTENT


def test_md5_mismatch(router: respx.MockRouter, client: DriveClient) -> None:
    route = _media_route(router).mock(return_value=httpx.Response(200, content=CONTENT))
    with pytest.raises(DriveDownloadError) as info:
        client.download_bytes(FILE_ID, expected_size=len(CONTENT), md5="0" * 32)
    assert info.value.reason is R.MD5_MISMATCH
    assert route.call_count == 3


def test_oversized_expected_size_rejected_without_request(
    router: respx.MockRouter, client: DriveClient
) -> None:
    with pytest.raises(DriveDownloadError) as info:
        client.download_bytes(FILE_ID, expected_size=2 * 1024 * 1024, md5=None)
    assert info.value.reason is R.TOO_LARGE
    assert len(router.calls) == 0


def test_oversized_stream_with_lying_content_length(
    router: respx.MockRouter, client: DriveClient
) -> None:
    body = b"x" * (1024 * 1024 + 10)  # cap is 1 MiB in the test settings
    route = _media_route(router).mock(
        return_value=httpx.Response(200, headers={"Content-Length": "100"}, content=body)
    )
    with pytest.raises(DriveDownloadError) as info:
        client.download_bytes(FILE_ID, expected_size=None, md5=None)
    assert info.value.reason is R.TOO_LARGE
    assert route.call_count == 1
    assert client.byte_budget.used == 0


def test_body_larger_than_drive_size_retried_once(
    router: respx.MockRouter, client: DriveClient
) -> None:
    route = _media_route(router).mock(return_value=httpx.Response(200, content=CONTENT + b"extra"))
    with pytest.raises(DriveDownloadError) as info:
        client.download_bytes(FILE_ID, expected_size=len(CONTENT), md5=CONTENT_MD5)
    assert info.value.reason is R.TRUNCATED
    assert "larger than" in info.value.message
    assert route.call_count == 2


def test_download_quota_exceeded_not_retried(router: respx.MockRouter, client: DriveClient) -> None:
    route = _media_route(router).mock(
        return_value=error_response(403, "error_403_download_quota.json")
    )
    with pytest.raises(DriveDownloadError) as info:
        client.download_bytes(FILE_ID, expected_size=10, md5=None)
    assert info.value.reason is R.DOWNLOAD_QUOTA_EXCEEDED
    # ADR-042/ADR-050: a MEDIA hard block. The MEDIA breaker opens, the global one does not.
    assert route.call_count == 1 and client.breaker_for(HostClass.MEDIA).is_open
    assert client.breaker.global_error is None
    assert client.byte_budget.used == 0


def test_media_read_error_mid_stream_is_retried(
    router: respx.MockRouter, client: DriveClient
) -> None:
    def broken() -> Iterator[bytes]:
        yield CONTENT[:50]
        raise httpx.ReadError("connection reset")

    _media_route(router).mock(
        side_effect=[httpx.Response(200, content=broken()), httpx.Response(200, content=CONTENT)]
    )
    with client.download_bytes(FILE_ID, expected_size=len(CONTENT), md5=CONTENT_MD5) as blob:
        assert blob.data == CONTENT


def test_download_to_writes_file(
    router: respx.MockRouter, client: DriveClient, tmp_path: Path
) -> None:
    _media_route(router).mock(
        side_effect=[httpx.Response(200, content=CONTENT[:7]), httpx.Response(200, content=CONTENT)]
    )
    dest = tmp_path / ".IMG.jpg.tmp-1"
    n = client.download_to(FILE_ID, dest, expected_size=len(CONTENT), md5=CONTENT_MD5)
    assert n == len(CONTENT)
    assert dest.read_bytes() == CONTENT  # the failed first attempt was truncated away
    assert oct(dest.stat().st_mode & 0o777) in ("0o644", "0o600", "0o640", "0o604")
    assert client.byte_budget.used == 0


def test_download_to_refuses_existing_and_symlink(
    router: respx.MockRouter, client: DriveClient, tmp_path: Path
) -> None:
    route = _media_route(router).mock(return_value=httpx.Response(200, content=CONTENT))
    existing = tmp_path / "exists"
    existing.write_bytes(b"user data")
    with pytest.raises(FileExistsError):
        client.download_to(FILE_ID, existing, expected_size=None, md5=None)
    assert existing.read_bytes() == b"user data"
    target = tmp_path / "target"
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(OSError):
        client.download_to(FILE_ID, link, expected_size=None, md5=None)
    assert not target.exists()
    assert route.call_count == 0


def test_download_to_too_large_precheck(
    router: respx.MockRouter, client: DriveClient, tmp_path: Path
) -> None:
    with pytest.raises(DriveDownloadError):
        client.download_to(FILE_ID, tmp_path / "a", expected_size=10**9, md5=None)
    assert not (tmp_path / "a").exists()


# -- redirects ---------------------------------------------------------------------------------


def test_redirect_to_googleusercontent_without_key(
    router: respx.MockRouter, client: DriveClient
) -> None:
    hop = "https://doc-0c-3k-docs.googleusercontent.com/docs/securesc/abc/def?e=download"
    _media_route(router).mock(return_value=httpx.Response(302, headers={"Location": hop}))
    hop_route = router.get(hop).mock(return_value=httpx.Response(200, content=CONTENT))
    with client.download_bytes(
        FILE_ID, expected_size=len(CONTENT), md5=CONTENT_MD5, resource_keys={FILE_ID: "0-rk"}
    ) as blob:
        assert blob.data == CONTENT
    req = hop_route.calls.last.request
    lower = {k.lower() for k in req.headers}
    assert API_KEY_HEADER.lower() not in lower
    assert RESOURCE_KEYS_HEADER.lower() not in lower
    assert FAKE_KEY not in str(req.url) and FAKE_KEY not in str(req.headers)
    assert req.headers["user-agent"].startswith("photos-search/")
    _assert_safe(router)


def test_redirect_chain_and_relative_location(
    router: respx.MockRouter, client: DriveClient
) -> None:
    a = "https://a.googleusercontent.com/one/x"
    _media_route(router).mock(return_value=httpx.Response(307, headers={"Location": a}))
    router.get(a).mock(return_value=httpx.Response(301, headers={"Location": "../two/y"}))
    final = router.get("https://a.googleusercontent.com/two/y").mock(
        return_value=httpx.Response(200, content=b"ok")
    )
    with client.download_bytes(FILE_ID, expected_size=2, md5=None) as blob:
        assert blob.data == b"ok"
    assert final.call_count == 1
    _assert_safe(router)


@pytest.mark.parametrize(
    "location",
    [
        "https://evil.example.com/steal",
        "http://a.googleusercontent.com/x",
        "https://user:pw@a.googleusercontent.com/x",
        "https://a.googleusercontent.com:8443/x",
        "/drive/v3/files/other?alt=media",
        None,
    ],
)
def test_disallowed_redirect_refused(
    router: respx.MockRouter, client: DriveClient, location: str | None
) -> None:
    headers = {"Location": location} if location else {}
    route = _media_route(router).mock(return_value=httpx.Response(302, headers=headers))
    evil = router.route(host="evil.example.com").mock(return_value=httpx.Response(200))
    with pytest.raises(DriveError) as info:
        client.download_bytes(FILE_ID, expected_size=None, md5=None)
    assert info.value.reason is R.BAD_RESPONSE
    assert route.call_count == 1 and evil.call_count == 0
    assert len(router.calls) == 1
    assert client.byte_budget.used == 0


def test_too_many_redirects(router: respx.MockRouter, client: DriveClient) -> None:
    loop = "https://a.googleusercontent.com/loop"
    _media_route(router).mock(return_value=httpx.Response(302, headers={"Location": loop}))
    hop = router.get(loop).mock(return_value=httpx.Response(302, headers={"Location": loop}))
    with pytest.raises(DriveError, match="redirected too many times"):
        client.download_bytes(FILE_ID, expected_size=None, md5=None)
    assert hop.call_count == 5


# -- validate_key ------------------------------------------------------------------------------


def _probe(router: respx.MockRouter) -> respx.Route:
    return router.get(f"{API}/files/0")


def test_validate_key_ok_on_404(router: respx.MockRouter, client: DriveClient) -> None:
    route = _probe(router).mock(return_value=error_response(404, "error_404_not_found.json"))
    check = client.validate_key()
    assert check.status == "ok" and check.configured
    req = route.calls.last.request
    assert req.extensions["timeout"]["read"] == 5.0
    _assert_safe(router)


def test_validate_key_ok_on_200(router: respx.MockRouter, client: DriveClient) -> None:
    _probe(router).mock(return_value=httpx.Response(200, json={"id": "0"}))
    assert client.validate_key().status == "ok"


def test_validate_key_invalid_key_does_not_trip(
    router: respx.MockRouter, client: DriveClient
) -> None:
    _probe(router).mock(return_value=error_response(400, "error_400_invalid_key.json"))
    check = client.validate_key()
    assert check.status == "invalid_key"
    assert check.detail == USER_MESSAGES[R.INVALID_KEY]
    assert FAKE_KEY not in repr(check)
    assert not client.breaker.is_open


def test_validate_key_api_not_enabled(router: respx.MockRouter, client: DriveClient) -> None:
    _probe(router).mock(return_value=error_response(403, "error_403_api_not_enabled.json"))
    assert client.validate_key().status == "api_not_enabled"


@pytest.mark.parametrize("exc", [httpx.ConnectError("offline"), httpx.ConnectTimeout("slow")])
def test_validate_key_offline_never_raises(
    router: respx.MockRouter, client: DriveClient, exc: Exception
) -> None:
    route = _probe(router).mock(side_effect=exc)
    assert client.validate_key().status == "offline"
    assert route.call_count == 1
    assert not client.breaker.is_open


def test_validate_key_unknown_and_breaker(router: respx.MockRouter, client: DriveClient) -> None:
    _probe(router).mock(return_value=httpx.Response(500))
    assert client.validate_key().status == "unknown"
    client.breaker.trip(make_error(R.INVALID_KEY))
    assert client.validate_key().status == "invalid_key"


def test_validate_key_ok_on_403_forbidden(router: respx.MockRouter, client: DriveClient) -> None:
    """Live behaviour (2026-09-25): a valid key probing id "0" gets a plain 403 ``forbidden``."""
    _probe(router).mock(return_value=error_response(403, "error_403_forbidden_live.json"))
    assert client.validate_key().status == "ok"
    _assert_safe(router)


def test_validate_key_invalid_on_live_400_body(
    router: respx.MockRouter, client: DriveClient
) -> None:
    """The exact 400 body Google returned for an invalid key (reason only in ``details``)."""
    _probe(router).mock(return_value=error_response(400, "error_400_invalid_key_live.json"))
    check = client.validate_key()
    assert check.status == "invalid_key"
    _assert_safe(router)


_BLOCK_PAGE = (
    Path(__file__).parent / "fixtures" / "error_403_automated_traffic_live.html"
).read_bytes()


def test_automated_traffic_page_is_not_forbidden(
    router: respx.MockRouter, client: DriveClient
) -> None:
    """Live (2026-09-26): after a large download burst Google answered media GETs with a 403 HTML
    "Sorry..." page. It must not be reported as "not shared", must not be retried, and must open
    the breaker so later downloads fail fast without hitting Google again (ADR-038)."""
    route = _media_route(router).mock(
        return_value=httpx.Response(
            403, content=_BLOCK_PAGE, headers={"content-type": "text/html; charset=UTF-8"}
        )
    )
    with pytest.raises(DriveError) as info:
        client.download_bytes(FILE_ID, expected_size=10, md5=None)
    assert info.value.reason is R.AUTOMATED_TRAFFIC
    assert "automated traffic" in str(info.value)
    assert "Anyone with the link" not in str(info.value)
    assert route.call_count == 1 and client.breaker.is_open
    assert client.byte_budget.used == 0
    with pytest.raises(DriveError):
        client.download_bytes(FILE_ID, expected_size=10, md5=None)
    assert route.call_count == 1
    _assert_safe(router)


def test_plain_403_json_is_still_forbidden(router: respx.MockRouter, client: DriveClient) -> None:
    _media_route(router).mock(return_value=error_response(403, "error_403_forbidden_live.json"))
    with pytest.raises(DriveError) as info:
        client.download_bytes(FILE_ID, expected_size=10, md5=None)
    assert info.value.reason is R.FORBIDDEN
