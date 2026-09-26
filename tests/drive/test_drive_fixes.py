"""Regression tests for FIX iteration 1 (compression bombs, key characters, partial files,
ByteBudget fairness, Retry-After parsing, fetch adapter conversions, breaker logging once,
max_files completeness)."""

from __future__ import annotations

import gzip
import threading
import time
import tracemalloc
import zlib
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import respx

from photos_search.http_client import ByteBudget, parse_retry_after
from photos_search.sources import drive_client as drive_client_module
from photos_search.sources.base import (
    API_KEY_ENV,
    DriveCancelled,
    DriveConfigError,
    DriveDownloadError,
    DriveError,
    DriveErrorReason,
    FetchError,
    SecretStr,
)
from photos_search.sources.drive import UNEXPECTED_REASON, DriveSource, resolve_link
from photos_search.sources.drive_client import DriveClient, classify_http_error, load_api_key
from photos_search.sources.drive_names import assign_root_dirs
from photos_search.sources.drive_url import parse_drive_url

from . import API, FAKE_KEY, FakeDrive, drive_settings, error_response, fixture_json, make_client

R = DriveErrorReason
FILE_ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
META_URL = f"{API}/files/{FILE_ID}"
ROOT = "1FixRootAAAAAAAAAAAAAAAAAAAA"
MB = 1024 * 1024


def ident(tag: str) -> str:
    return ("1" + tag + "z" * 27)[:28]


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as r:
        yield r


class CountingBody:
    """A response body that records how many raw bytes were consumed."""

    def __init__(self, data: bytes, chunk: int = 4096) -> None:
        self.data = data
        self.chunk = chunk
        self.consumed = 0

    def __iter__(self) -> Iterator[bytes]:
        for i in range(0, len(self.data), self.chunk):
            piece = self.data[i : i + self.chunk]
            self.consumed += len(piece)
            yield piece


def raw(data: bytes | CountingBody) -> httpx.SyncByteStream:
    """An undecoded body: ``httpx.Response(content=bytes)`` would decode it eagerly."""

    class _Raw(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            if isinstance(data, CountingBody):
                yield from data
            else:
                for i in range(0, len(data), 65536):
                    yield data[i : i + 65536]

    return _Raw()


def _peak_during(fn: object) -> tuple[BaseException | None, int]:
    tracemalloc.start()
    try:
        try:
            fn()  # type: ignore[operator]
        except BaseException as exc:
            return exc, tracemalloc.get_traced_memory()[1]
        return None, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


# -- 1. compression bombs ----------------------------------------------------------------------

NESTED_BOMB = gzip.compress(gzip.compress(b"\0" * (64 * MB)))  # ~ a few KB, 64 MB inflated


def test_nested_gzip_bomb_on_media_is_refused_before_reading(router: respx.MockRouter) -> None:
    assert len(NESTED_BOMB) < 200_000
    client, _ = make_client()
    body = CountingBody(NESTED_BOMB)
    route = router.get(META_URL, params={"alt": "media"}).mock(
        return_value=httpx.Response(
            200, headers={"Content-Encoding": "gzip, gzip"}, stream=raw(body)
        )
    )
    exc, peak = _peak_during(lambda: client.download_bytes(FILE_ID, expected_size=None, md5=None))
    assert isinstance(exc, DriveError) and exc.reason is R.BAD_RESPONSE
    assert "content encoding" in exc.message
    assert body.consumed == 0  # never read, never inflated
    assert peak < 8 * MB
    assert route.call_count == 1  # not retried
    assert client.byte_budget.used == 0 and not client.breaker.is_open


@pytest.mark.parametrize("encoding", ["gzip", "deflate", "br", "identity, gzip"])
def test_any_encoded_media_is_refused(
    router: respx.MockRouter, tmp_path: Path, encoding: str
) -> None:
    client, _ = make_client()
    router.get(META_URL, params={"alt": "media"}).mock(
        return_value=httpx.Response(
            200, headers={"Content-Encoding": encoding}, stream=raw(gzip.compress(b"x" * 100))
        )
    )
    with pytest.raises(DriveError) as info:
        client.download_to(FILE_ID, tmp_path / "d", expected_size=None, md5=None)
    assert info.value.reason is R.BAD_RESPONSE
    assert not (tmp_path / "d").exists()


def test_identity_encoding_media_is_accepted(router: respx.MockRouter) -> None:
    client, _ = make_client()
    router.get(META_URL, params={"alt": "media"}).mock(
        return_value=httpx.Response(
            200, headers={"Content-Encoding": "identity"}, stream=raw(b"ok")
        )
    )
    with client.download_bytes(FILE_ID, expected_size=2, md5=None) as blob:
        assert blob.data == b"ok"


def test_json_gzip_bomb_is_capped(
    router: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(drive_client_module, "MAX_JSON_BYTES", 1 * MB)
    bomb = gzip.compress(b" " * (200 * MB))
    client, _ = make_client()
    route = router.get(META_URL).mock(
        return_value=httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=raw(bomb))
    )
    exc, peak = _peak_during(lambda: client.get_metadata(FILE_ID))
    assert isinstance(exc, DriveError) and exc.reason is R.BAD_RESPONSE
    assert peak < 16 * MB
    assert route.call_count == 1


@pytest.mark.parametrize(
    ("encoding", "compress"),
    [
        ("gzip", gzip.compress),
        ("x-gzip", gzip.compress),
        ("deflate", zlib.compress),
    ],
)
def test_json_single_layer_is_inflated(
    router: respx.MockRouter, encoding: str, compress: object
) -> None:
    import json

    payload = json.dumps({"id": FILE_ID, "name": "a.jpg", "mimeType": "image/jpeg"}).encode()
    client, _ = make_client()
    route = router.get(META_URL).mock(
        return_value=httpx.Response(
            200,
            headers={"Content-Encoding": encoding},
            stream=raw(compress(payload)),  # type: ignore[operator]
        )
    )
    assert client.get_metadata(FILE_ID).name == "a.jpg"
    assert route.calls.last.request.headers["accept-encoding"] == "gzip"


@pytest.mark.parametrize("encoding", ["gzip, gzip", "br", "zstd"])
def test_json_other_encodings_refused(router: respx.MockRouter, encoding: str) -> None:
    client, _ = make_client()
    router.get(META_URL).mock(
        return_value=httpx.Response(200, headers={"Content-Encoding": encoding}, stream=raw(b"x"))
    )
    with pytest.raises(DriveError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.BAD_RESPONSE


def test_json_corrupt_gzip_is_bad_response(router: respx.MockRouter) -> None:
    client, _ = make_client()
    router.get(META_URL).mock(
        return_value=httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=raw(b"notgz"))
    )
    with pytest.raises(DriveError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.BAD_RESPONSE


def test_gzipped_error_body_still_classified(router: respx.MockRouter) -> None:
    import json

    body = gzip.compress(json.dumps(fixture_json("error_403_rate_limit.json")).encode())
    client, clock = make_client()
    route = router.get(META_URL).mock(
        side_effect=[
            httpx.Response(403, headers={"Content-Encoding": "gzip"}, stream=raw(body)),
            httpx.Response(200, json={"id": FILE_ID, "name": "a", "mimeType": "image/jpeg"}),
        ]
    )
    client.get_metadata(FILE_ID)
    assert route.call_count == 2 and len(clock.sleeps) == 1  # rateLimitExceeded was retried


def test_error_body_bomb_and_unsupported_encoding(router: respx.MockRouter) -> None:
    client, _ = make_client()
    router.get(META_URL).mock(
        side_effect=[
            httpx.Response(404, headers={"Content-Encoding": "gzip"}, stream=raw(NESTED_BOMB)),
            httpx.Response(403, headers={"Content-Encoding": "br"}, stream=raw(b"\x00\x01")),
        ]
    )
    exc, peak = _peak_during(lambda: client.get_metadata(FILE_ID))
    assert isinstance(exc, DriveError) and exc.reason is R.NOT_FOUND
    assert peak < 8 * MB
    with pytest.raises(DriveError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.FORBIDDEN  # classified by status alone


# -- 2. key characters -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    ["AIzaSy" + "é" * 10, "AIzaSyABCDEF\r\nX-Evil: 1", "abc", "has space inside-key"],
)
def test_load_api_key_rejects_bad_characters(tmp_path: Path, value: str) -> None:
    with pytest.raises(DriveConfigError) as info:
        load_api_key(environ={API_KEY_ENV: value}, dotenv_path=tmp_path / "none")
    assert info.value.reason is R.INVALID_KEY
    assert value.strip() not in str(info.value)
    assert "é" not in str(info.value)
    env_file = tmp_path / ".env"
    env_file.write_text(f'{API_KEY_ENV}="{value}"\n', encoding="utf-8")
    with pytest.raises(DriveConfigError):
        load_api_key(environ={}, dotenv_path=env_file)


def test_client_rejects_bad_key_characters() -> None:
    with pytest.raises(DriveConfigError) as info:
        DriveClient(SecretStr("bad key with spaces"), drive_settings(), version="1")
    assert "bad key" not in str(info.value)


def test_valid_key_still_loads(tmp_path: Path) -> None:
    lookup = load_api_key(environ={API_KEY_ENV: f" {FAKE_KEY}\n"}, dotenv_path=tmp_path / "x")
    assert lookup.key is not None and lookup.key.get_secret_value() == FAKE_KEY


# -- 3. partial files --------------------------------------------------------------------------


def test_download_to_removes_partial_file(router: respx.MockRouter, tmp_path: Path) -> None:
    client, _ = make_client()
    router.get(META_URL, params={"alt": "media"}).mock(
        return_value=httpx.Response(200, content=b"short")
    )
    dest = tmp_path / ".x.jpg.tmp-9"
    with pytest.raises(DriveDownloadError) as info:
        client.download_to(FILE_ID, dest, expected_size=100, md5=None)
    assert info.value.reason is R.TRUNCATED
    assert not dest.exists()


def test_download_to_removes_file_on_cancel(router: respx.MockRouter, tmp_path: Path) -> None:
    cancel = threading.Event()
    client, _ = make_client(cancel=cancel)

    def body() -> Iterator[bytes]:
        yield b"a" * 10
        cancel.set()
        yield b"b" * 10

    router.get(META_URL, params={"alt": "media"}).mock(
        return_value=httpx.Response(200, content=body())
    )
    dest = tmp_path / "part"
    with pytest.raises(DriveError):
        client.download_to(FILE_ID, dest, expected_size=None, md5=None)
    assert not dest.exists()


# -- 4. ByteBudget FIFO ------------------------------------------------------------------------


def test_large_reservation_not_starved_by_small_ones() -> None:
    budget = ByteBudget(100)
    stop = threading.Event()

    def small_loop() -> None:
        while not stop.is_set():
            try:
                r = budget.reserve(40, stop)
            except DriveCancelled:
                return
            time.sleep(0.001)
            r.release()

    workers = [threading.Thread(target=small_loop, daemon=True) for _ in range(4)]
    for w in workers:
        w.start()
    time.sleep(0.05)
    start = time.monotonic()
    big = budget.reserve(100)
    waited = time.monotonic() - start
    assert big.size == 100 and budget.used == 100
    big.release()
    stop.set()
    for w in workers:
        w.join(2)
    assert waited < 2.0


def test_byte_budget_serves_in_arrival_order() -> None:
    budget = ByteBudget(10)
    first = budget.reserve(10)
    order: list[str] = []

    def take(name: str, n: int) -> None:
        r = budget.reserve(n)
        order.append(name)
        r.release()

    big = threading.Thread(target=take, args=("big", 10))
    big.start()
    time.sleep(0.05)
    small = threading.Thread(target=take, args=("small", 1))
    small.start()
    time.sleep(0.05)
    assert order == []  # small waits behind big although it would fit after a release
    first.release()
    big.join(2)
    small.join(2)
    assert order == ["big", "small"]


def test_cancelled_waiter_leaves_the_queue() -> None:
    budget = ByteBudget(10)
    held = budget.reserve(10)
    cancel = threading.Event()
    errors: list[BaseException] = []

    def waiter() -> None:
        try:
            budget.reserve(10, cancel)
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.05)
    cancel.set()
    t.join(2)
    assert errors and type(errors[0]).__name__ == "DriveCancelled"
    held.release()
    assert budget.reserve(10).size == 10  # the queue is not blocked by the cancelled ticket


# -- 5. Retry-After and unexpected exceptions --------------------------------------------------


@pytest.mark.parametrize(
    "value", ["²", "٣", "1.5", "-3", "Fri, 31 Dec 99999 23:59:59 GMT", "9e999"]
)
def test_parse_retry_after_never_raises(value: str) -> None:
    assert parse_retry_after(value) is None


def test_huge_retry_after_is_capped(router: respx.MockRouter) -> None:
    assert parse_retry_after("9" * 400) is not None
    client, clock = make_client(drive_settings(max_backoff_s=5.0))
    router.get(META_URL).mock(
        side_effect=[
            error_response(429, "error_429_rate_limit.json", headers={"Retry-After": "²".encode()}),
            error_response(429, "error_429_rate_limit.json", headers={"Retry-After": "9" * 400}),
            httpx.Response(200, json={"id": FILE_ID, "name": "a", "mimeType": "image/jpeg"}),
        ]
    )
    client.get_metadata(FILE_ID)
    assert 1.0 <= clock.sleeps[0] <= 2.0  # computed backoff
    assert clock.sleeps[1] == 5.0


@pytest.mark.parametrize(
    "exc", [httpx.StreamConsumed(), ValueError("h11 said no"), TypeError("bad")]
)
def test_non_request_errors_become_drive_errors(router: respx.MockRouter, exc: Exception) -> None:
    client, _ = make_client()
    router.get(META_URL).mock(side_effect=exc)
    with pytest.raises(DriveError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.BAD_RESPONSE


def _source(router: respx.MockRouter, fake: FakeDrive, **settings: object) -> DriveSource:
    fake.install(router)
    s = drive_settings(**settings)  # type: ignore[arg-type]
    client, _ = make_client(s)
    link = parse_drive_url(ROOT)
    meta = resolve_link(client, link)
    return DriveSource(
        link, client, s, root_meta=meta, dir_name=assign_root_dirs([(ROOT, meta.name)])[ROOT]
    )


@pytest.mark.parametrize(
    "exc",
    [ValueError(f"boom {FAKE_KEY}"), httpx.StreamClosed(), RuntimeError("x"), KeyError("k")],
)
def test_fetch_adapter_converts_any_exception(
    router: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "R")
    fake.file(ident("a"), "a.jpg", ROOT)
    source = _source(router, fake)
    (item,) = list(source.discover())

    def boom(*_a: object, **_k: object) -> object:
        raise exc

    monkeypatch.setattr(source._client, "download_bytes", boom)
    with pytest.raises(FetchError) as info:
        source.fetch(item.record)
    assert info.value.reason == UNEXPECTED_REASON
    assert type(exc).__name__ in info.value.message
    assert FAKE_KEY not in info.value.message
    assert info.value.__cause__ is None
    assert item.source_id in source.fetch_failures


# -- 6. breaker error reported once ------------------------------------------------------------


def test_breaker_opening_error_unsuppressed_exactly_once(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "R")
    for i in range(8):
        fid = ident(f"b{i}")
        fake.file(fid, f"{i}.jpg", ROOT)

        def slow_daily(request: httpx.Request) -> httpx.Response:
            time.sleep(0.05)  # overlap the in-flight requests
            return error_response(403, "error_403_daily_limit.json")

        fake.media_override[fid] = slow_daily
    source = _source(router, fake, concurrency=8)
    items = list(source.discover())
    errors: list[FetchError] = []
    lock = threading.Lock()

    def work(record: object) -> None:
        try:
            source.fetch(record)  # type: ignore[arg-type]
        except FetchError as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=work, args=(i.record,)) for i in items]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(errors) == 8
    assert sum(not e.suppressed for e in errors) == 1
    assert all(e.reason == "daily_limit" for e in errors)


# -- 7. max_files completeness -----------------------------------------------------------------


def test_max_files_followed_only_by_reported_skips_is_complete(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "R")
    fake.file(ident("m0"), "0.jpg", ROOT)
    fake.file(ident("m1"), "1.jpg", ROOT)
    fake.file(ident("nd"), "z_protected.png", ROOT, can_download=False)
    fake.file(ident("big"), "zz_big.jpg", ROOT, size=5 * MB)
    source = _source(router, fake, max_files=2)
    assert len(list(source.discover())) == 2
    assert source.listing.complete
    assert len(source.reported_skips) == 2


def test_max_files_followed_by_folder_is_incomplete(router: respx.MockRouter) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "R")
    fake.file(ident("m0"), "0.jpg", ROOT)
    fake.folder(ident("sub"), "z_sub", ROOT)
    source = _source(router, fake, max_files=1)
    assert len(list(source.discover())) == 1
    assert not source.listing.complete


# -- FIX 2: a stream that inflates to nothing cannot hang the read -----------------------------

EMPTY_STORED_BLOCK = b"\x00\x00\x00\xff\xff"  # non-final stored block of length 0
ZLIB_HEADER = b"\x78\x01"


def _empty_blocks(n_chunks: int | None, on_chunk: object = None) -> httpx.SyncByteStream:
    class _Endless(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield ZLIB_HEADER
            i = 0
            while n_chunks is None or i < n_chunks:
                i += 1
                if on_chunk is not None:
                    on_chunk(i)  # type: ignore[operator]
                yield EMPTY_STORED_BLOCK * 1000

    return _Endless()


def test_empty_deflate_blocks_respect_cancel(router: respx.MockRouter) -> None:
    cancel = threading.Event()
    client, _ = make_client(cancel=cancel)

    def on_chunk(i: int) -> None:
        if i == 50:
            cancel.set()
        assert i < 10_000, "cancel was never checked"

    router.get(META_URL).mock(
        return_value=httpx.Response(
            200, headers={"Content-Encoding": "deflate"}, stream=_empty_blocks(None, on_chunk)
        )
    )
    with pytest.raises(DriveCancelled):
        client.get_metadata(FILE_ID)


def test_empty_deflate_blocks_hit_compressed_cap(
    router: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(drive_client_module, "MAX_JSON_BYTES", 1 * MB)
    client, _ = make_client()
    route = router.get(META_URL).mock(
        side_effect=lambda req: httpx.Response(
            200, headers={"Content-Encoding": "deflate"}, stream=_empty_blocks(1000)
        )
    )
    with pytest.raises(DriveError) as info:
        client.get_metadata(FILE_ID)  # 5 MB of compressed bytes, 0 inflated
    assert info.value.reason is R.BAD_RESPONSE
    assert route.call_count == 1


def test_empty_deflate_blocks_hit_deadline(router: respx.MockRouter) -> None:
    client, _ = make_client(drive_settings(timeout_s=0.5, max_attempts=1))

    def slow(i: int) -> None:
        time.sleep(0.005)

    router.get(META_URL).mock(
        return_value=httpx.Response(
            200, headers={"Content-Encoding": "deflate"}, stream=_empty_blocks(None, slow)
        )
    )
    start = time.monotonic()
    with pytest.raises(DriveError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.TIMEOUT
    assert time.monotonic() - start < 5


def test_error_body_of_empty_blocks_is_bounded(router: respx.MockRouter) -> None:
    client, _ = make_client()
    router.get(META_URL).mock(
        return_value=httpx.Response(
            404, headers={"Content-Encoding": "deflate"}, stream=_empty_blocks(None)
        )
    )
    with pytest.raises(DriveError) as info:  # stops after 64 KB of compressed bytes
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.NOT_FOUND


# -- FIX 3: large identity error bodies keep their first 64 KB ---------------------------------


def test_large_json_error_body_is_truncated_not_dropped(router: respx.MockRouter) -> None:
    import json

    body = fixture_json("error_403_rate_limit.json")
    body["error"]["padding"] = "x" * (200 * 1024)  # after the reason: the body is ~200 KB
    raw_body = json.dumps(body).encode()
    assert len(raw_body) > 200 * 1024
    client, clock = make_client()
    route = router.get(META_URL).mock(
        side_effect=[
            httpx.Response(403, content=raw_body),
            httpx.Response(200, json={"id": FILE_ID, "name": "a", "mimeType": "image/jpeg"}),
        ]
    )
    client.get_metadata(FILE_ID)
    assert route.call_count == 2 and len(clock.sleeps) == 1  # classified RATE_LIMITED, retried
    assert classify_http_error(403, raw_body[: 64 * 1024]).reason is R.RATE_LIMITED


def test_large_html_automated_traffic_page(router: respx.MockRouter) -> None:
    page = (
        b"<html><body>Our systems have detected unusual traffic. This page checks to see if "
        b"it's really you sending the requests, and not a robot. automated queries</body>"
        + b"<!--"
        + b"p" * (200 * 1024)
        + b"--></html>"
    )
    client, _ = make_client()
    route = router.get(META_URL).mock(
        return_value=httpx.Response(403, headers={"Content-Type": "text/html"}, content=page)
    )
    with pytest.raises(DriveError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.AUTOMATED_TRAFFIC
    assert route.call_count >= 1


def test_large_identity_json_success_body_is_bad_response(
    router: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(drive_client_module, "MAX_JSON_BYTES", 1024)
    client, _ = make_client()
    router.get(META_URL).mock(
        return_value=httpx.Response(200, content=b'{"id": "' + b"a" * 5000 + b'"}')
    )
    with pytest.raises(DriveError) as info:
        client.get_metadata(FILE_ID)
    assert info.value.reason is R.BAD_RESPONSE
