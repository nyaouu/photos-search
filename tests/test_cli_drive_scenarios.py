"""DRIVE_PROMPT §8 Phase 4 scenarios, end to end through the CLI.

Every test drives ``photos-search run --drive`` (or ``match``/``drive ls``) with typer's CliRunner
against the respx ``FakeDrive`` and the FakeEngine, so the whole path is exercised: listing →
fetch → index → match → report → export. No real network, no real key; everything lives under
``tmp_path``. The scenario → test mapping is in ``tests/drive/COVERAGE.md``.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from conftest import OWNER, CliProject, assert_db_consistent, draw_faces, save_image
from drive import error_response, fid
from test_cli_drive import (
    DIR,
    F_OTHER,
    F_OWNER,
    F_REVIEW,
    F_TOP,
    ROOT,
    SUB,
    URL,
    Env,
    app,
    csv_rows,
    files_under,
    invoke,
    make_env,
    report_json,
    runner,
    temps,
)

from photos_search.sources.base import API_KEY_ENV, USER_MESSAGES, DriveErrorReason

MATCHED = Path("matched") / "drive" / DIR
REVIEW = Path("_review") / "drive" / DIR
ALL_EXPORTS = {
    f"matched/drive/{DIR}/IMG_top.jpg",
    f"matched/drive/{DIR}/ceremony/photo1.jpg",
    f"_review/drive/{DIR}/ceremony/maybe.png",
}
# Every cached result stops matching (faces are 160 px), with no download needed.
NO_MATCH = ("--min-face-px", "1000")


@pytest.fixture
def env(cli_project: CliProject, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Env:
    return make_env(cli_project, monkeypatch, tmp_path, max_attempts=2, max_backoff_s=32.0)


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def flat(text: str) -> str:
    return " ".join(text.split())


def media_ids(env: Env) -> list[str]:
    return [
        r.url.path.rsplit("/", 1)[-1]
        for r in env.fake.requests
        if r.url.params.get("alt") == "media"
    ]


def list_requests(env: Env) -> list[httpx.Request]:
    return [r for r in env.fake.requests if r.url.path.endswith("/files")]


def rows_by_path(env: Env) -> dict[str, dict[str, str]]:
    return {row["path"]: row for row in csv_rows(env.outputs)}


def exports(env: Env) -> set[str]:
    return {f"matched/{p}" for p in files_under(env.outputs / "matched")} | {
        f"_review/{p}" for p in files_under(env.outputs / "_review")
    }


def snapshot(base: Path) -> dict[str, bytes]:
    return {p.relative_to(base).as_posix(): p.read_bytes() for p in base.rglob("*") if p.is_file()}


def drive_source(env: Env) -> dict[str, Any]:
    return next(s for s in report_json(env.outputs)["sources"] if s["kind"] == "drive")


def cached_drive_ids(db: Path) -> set[str]:
    conn = sqlite3.connect(db)
    try:
        rows = conn.execute("SELECT abs_path FROM images WHERE abs_path LIKE 'drive:%'").fetchall()
    finally:
        conn.close()
    return {r[0].removeprefix("drive:") for r in rows}


def run_ok(env: Env, *args: str) -> str:
    r = invoke(env, "run", "--drive", URL, *args)
    assert r.exit_code == 0, r.output
    return r.output


def owner_jpeg(tmp: Path, name: str, size: tuple[int, int] = (320, 240)) -> bytes:
    path = save_image(draw_faces(size, [(OWNER, (40, 40, 200, 200))]), tmp / "extra" / name)
    return path.read_bytes()


# --------------------------------------------------------------------------------------------
# Folder shapes
# --------------------------------------------------------------------------------------------


def test_empty_folder_writes_nothing_and_keeps_previous_exports(env: Env) -> None:
    run_ok(env)
    before = snapshot(env.outputs)
    assert set(before) >= ALL_EXPORTS
    for node_id in [n.id for n in env.fake.nodes.values() if n.id != ROOT]:
        del env.fake.nodes[node_id]
    env.fake.requests.clear()
    out = run_ok(env)
    assert "nothing written" in flat(out)
    assert snapshot(env.outputs) == before  # reports and exports untouched
    assert media_ids(env) == []
    ls = invoke(env, "drive", "ls", URL)
    assert ls.exit_code == 0, ls.output
    assert "images:      0" in ls.output and "listing:     complete" in ls.output


def test_empty_folder_first_run_creates_no_outputs(env: Env) -> None:
    (env.project.root / "inputs").rmdir()
    for node_id in [n.id for n in env.fake.nodes.values() if n.id != ROOT]:
        del env.fake.nodes[node_id]
    run_ok(env)
    assert not (env.outputs / "report.csv").exists()
    assert exports(env) == set()


def test_folder_with_zero_images(env: Env) -> None:
    for node_id in (F_TOP, F_OWNER, F_REVIEW, F_OTHER):
        del env.fake.nodes[node_id]
    env.fake.file(fid("1Hidden"), ".secret.jpg", ROOT, content=env.images["owner"])
    env.fake.doc(fid("1Doc2"), "photo.jpg", SUB)  # a Google Doc named like a photo
    out = run_ok(env)
    assert "nothing written" in flat(out)
    assert media_ids(env) == []
    ls = invoke(env, "drive", "ls", URL, "--json")
    assert ls.exit_code == 0, ls.output
    doc = json.loads(ls.stdout[ls.stdout.index("{") :])
    assert doc["images"] == 0 and doc["complete"] is True
    assert doc["skipped"] == {"google_native": 2, "hidden": 1, "not_image": 1}


def test_pagination_every_page_is_indexed_and_exported(env: Env, tmp_path: Path) -> None:
    env.fake.page_size = 2
    extra = {fid(f"1Page{i}"): f"page_{i}.jpg" for i in range(5)}
    for i, (node_id, name) in enumerate(extra.items()):
        env.fake.file(node_id, name, ROOT, content=owner_jpeg(tmp_path, f"p{i}.jpg"))
    run_ok(env)
    root_pages = [r for r in list_requests(env) if f"'{ROOT}' in parents" in r.url.params["q"]]
    assert len(root_pages) == 5  # 9 children at 2 per page
    assert [r.url.params.get("pageToken") for r in root_pages] == [None, "p2", "p4", "p6", "p8"]
    got = exports(env)
    assert {f"matched/drive/{DIR}/{name}" for name in extra.values()} <= got
    assert drive_source(env)["n_images"] == 4 + len(extra)
    assert drive_source(env)["complete"] is True


def test_deeply_nested_folders_keep_their_structure(env: Env, tmp_path: Path) -> None:
    parent = SUB
    for level in ("a", "b", "c"):
        env.fake.folder(fid(f"1Lvl{level}"), level, parent)
        parent = fid(f"1Lvl{level}")
    data = owner_jpeg(tmp_path, "deep.jpg")
    env.fake.file(fid("1Deep"), "deep.jpg", parent, content=data)
    run_ok(env)
    dest = env.outputs / MATCHED / "ceremony" / "a" / "b" / "c" / "deep.jpg"
    assert dest.read_bytes() == data
    row = rows_by_path(env)[f"drive/{DIR}/ceremony/a/b/c/deep.jpg"]
    assert (row["status"], row["source_id"]) == ("match", f"drive:{fid('1Deep')}")


# --------------------------------------------------------------------------------------------
# Shortcuts
# --------------------------------------------------------------------------------------------


def test_shortcut_to_file_is_exported_under_the_shortcut_name(env: Env, tmp_path: Path) -> None:
    outside = fid("1Outside")
    target = fid("1Target")
    env.fake.folder(outside, "not shared as root")
    data = owner_jpeg(tmp_path, "t.jpg")
    env.fake.file(target, "original name.jpg", outside, content=data)
    env.fake.shortcut(fid("1ScFile"), "alias.jpg", ROOT, target, "image/jpeg")
    run_ok(env)
    assert (env.outputs / MATCHED / "alias.jpg").read_bytes() == data
    row = rows_by_path(env)[f"drive/{DIR}/alias.jpg"]
    assert (row["status"], row["source_id"]) == ("match", f"drive:{target}")
    assert media_ids(env).count(target) == 1  # analysis only: the export reuses it (T4)


def test_shortcut_to_folder_is_listed_under_the_shortcut_name(env: Env, tmp_path: Path) -> None:
    outside = fid("1OutFolder")
    env.fake.folder(outside, "Someone else's album")
    data = owner_jpeg(tmp_path, "o.jpg")
    env.fake.file(fid("1InOut"), "inside.jpg", outside, content=data)
    env.fake.shortcut(
        fid("1ScFold"), "linked album", ROOT, outside, "application/vnd.google-apps.folder"
    )
    run_ok(env)
    assert (env.outputs / MATCHED / "linked album" / "inside.jpg").read_bytes() == data
    assert drive_source(env)["complete"] is True


def test_shortcut_cycle_is_skipped_and_listing_still_complete(env: Env) -> None:
    folder = "application/vnd.google-apps.folder"
    env.fake.shortcut(fid("1ScCyc"), "back to root", SUB, ROOT, folder)
    env.fake.shortcut(fid("1ScDup"), "ceremony again", ROOT, SUB, folder)
    run_ok(env)
    src = drive_source(env)
    assert src["complete"] is True
    assert src["skipped"] == {
        "duplicate": 1,
        "google_native": 1,
        "not_image": 1,
        "shortcut_cycle": 1,
    }
    assert exports(env) == ALL_EXPORTS  # nothing listed twice
    assert len([r for r in list_requests(env) if f"'{SUB}' in parents" in r.url.params["q"]]) == 1


# --------------------------------------------------------------------------------------------
# Names
# --------------------------------------------------------------------------------------------


def test_duplicate_and_unusual_names_export_safely_and_idempotently(
    env: Env, tmp_path: Path
) -> None:
    trip = fid("1TripFol")
    env.fake.folder(trip, "trip. ", ROOT)
    named = {
        fid("1DupAAAA"): ("IMG_1.jpg", ROOT, "IMG_1__1DupAAAA.jpg"),
        fid("1DupBBBB"): ("IMG_1.jpg", ROOT, "IMG_1__1DupBBBB.jpg"),
        fid("1CaseAAA"): ("Beach.jpg", ROOT, "Beach__1CaseAAA.jpg"),
        fid("1CaseBBB"): ("beach.jpg", ROOT, "beach__1CaseBBB.jpg"),
        fid("1Slash"): ("a/b.jpg", ROOT, "a_b.jpg"),
        fid("1Thai"): ("ทะเล 2024.jpg", trip, "trip/ทะเล 2024.jpg"),
        fid("1Emoji"): ("🎉 party.JPG", trip, "trip/🎉 party.JPG"),
        fid("1Spaces"): ("  my  photo  .jpg", trip, "trip/  my  photo  .jpg"),
    }
    data: dict[str, bytes] = {}
    for i, (node_id, (name, parent, _want)) in enumerate(named.items()):
        data[node_id] = owner_jpeg(tmp_path, f"n{i}.jpg", (320 + i, 240))
        env.fake.file(node_id, name, parent, content=data[node_id])
    # A Google Doc with the same name as an image takes no name (no suffix on the image).
    env.fake.doc(fid("1DocSame"), "IMG_top.jpg", ROOT)
    run_ok(env)
    rows = rows_by_path(env)
    for node_id, (_name, _parent, want) in named.items():
        dest = env.outputs / MATCHED / want
        assert dest.read_bytes() == data[node_id], want
        assert rows[f"drive/{DIR}/{want}"]["source_id"] == f"drive:{node_id}"
    assert (env.outputs / MATCHED / "IMG_top.jpg").is_file()
    for p in (env.outputs / "matched").rglob("*"):
        assert not p.name.startswith("."), p
        assert p.resolve().is_relative_to(env.outputs.resolve())
    before = snapshot(env.outputs)
    env.fake.requests.clear()
    run_ok(env)
    assert media_ids(env) == []
    assert snapshot(env.outputs) == before


# --------------------------------------------------------------------------------------------
# Content
# --------------------------------------------------------------------------------------------


def test_file_without_md5_is_exported_and_versioned_by_size_and_time(
    env: Env, tmp_path: Path
) -> None:
    node = env.fake.nodes[F_TOP]
    node.omit_md5 = True
    run_ok(env)
    assert (env.outputs / MATCHED / "IMG_top.jpg").read_bytes() == node.content
    env.fake.requests.clear()
    run_ok(env)
    assert media_ids(env) == []  # unchanged size + modifiedTime: cached, not re-downloaded
    node.modified = "2025-08-01T00:00:00.000Z"
    node.content = owner_jpeg(tmp_path, "new.jpg", (330, 250))
    env.fake.requests.clear()
    out = run_ok(env)
    assert media_ids(env) == [F_TOP]  # re-analysed once; the export reuses the spool (T4)
    assert (env.outputs / MATCHED / "IMG_top.jpg").read_bytes() == node.content
    assert "1 replaced" in flat(out)


def test_can_download_false_is_a_reported_row_without_requests(env: Env) -> None:
    env.fake.nodes[F_TOP].can_download = False
    out = run_ok(env)
    assert F_TOP not in media_ids(env)
    row = rows_by_path(env)[f"drive/{DIR}/IMG_top.jpg"]
    assert (row["status"], row["error_reason"]) == ("error", "cannot_download")
    assert row["error"]
    assert not (env.outputs / MATCHED / "IMG_top.jpg").exists()
    src = drive_source(env)
    assert src["complete"] is True and src["skipped"]["cannot_download"] == 1
    assert "listing complete" in flat(out)
    # match (offline, from the cache) keeps the reported row.
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as router:
        r = runner.invoke(app, ["match", "--drive", URL])
        assert all(c.request.url.params.get("alt") == "media" for c in router.calls)
    assert r.exit_code == 0, r.output
    row = rows_by_path(env)[f"drive/{DIR}/IMG_top.jpg"]
    assert row["error_reason"] == "cannot_download"


def test_oversized_file_is_a_reported_row_without_requests(env: Env) -> None:
    (env.project.root / "photos-search.toml").write_text("[drive]\nmax_file_mb = 1\n")
    env.fake.nodes[F_TOP].size = 2 * 1024 * 1024
    run_ok(env)
    assert F_TOP not in media_ids(env)
    row = rows_by_path(env)[f"drive/{DIR}/IMG_top.jpg"]
    assert (row["status"], row["error_reason"]) == ("error", "too_large")
    assert not (env.outputs / MATCHED / "IMG_top.jpg").exists()
    assert drive_source(env)["complete"] is True


def test_body_larger_than_reported_size_fails_that_file_only(env: Env) -> None:
    data = env.fake.nodes[F_TOP].content
    assert data is not None
    env.fake.media_override[F_TOP] = lambda req: httpx.Response(200, content=data + b"\0" * 4096)
    run_ok(env)
    row = rows_by_path(env)[f"drive/{DIR}/IMG_top.jpg"]
    assert (row["status"], row["error_reason"]) == ("deferred", "truncated")  # ADR-050
    assert exports(env) == ALL_EXPORTS - {f"matched/drive/{DIR}/IMG_top.jpg"}
    assert temps(env.project.root) == []


# --------------------------------------------------------------------------------------------
# HTTP errors
# --------------------------------------------------------------------------------------------


def test_download_quota_exceeded_fails_one_file_and_is_retried_next_run(env: Env) -> None:
    """ADR-042/ADR-050: ``downloadQuotaExceeded`` is a MEDIA hard block. The run stops
    downloading (deferring the rest, exit 1), and the next run finishes everything."""
    env.fake.fail("media", F_TOP, error_response(403, "error_403_download_quota.json"))
    r = invoke(env, "run", "--drive", URL, "--workers", "0")
    assert r.exit_code == 1, r.output
    assert media_ids(env) == [F_TOP]  # no request after the block
    row = rows_by_path(env)[f"drive/{DIR}/IMG_top.jpg"]
    assert (row["status"], row["error_reason"]) == ("deferred", "download_quota_exceeded")
    assert all(
        row["status"] == "deferred"
        for p, row in rows_by_path(env).items()
        if p.startswith("drive/")
    )
    assert exports(env) == {"matched/local.jpg"} & exports(env)
    assert F_TOP not in cached_drive_ids(env.project.cache_db)  # a fetch failure is not cached
    env.fake.requests.clear()
    run_ok(env, "--workers", "0")
    assert rows_by_path(env)[f"drive/{DIR}/IMG_top.jpg"]["status"] == "match"
    assert exports(env) == ALL_EXPORTS
    assert media_ids(env)[0] == F_TOP  # the deferred file is taken first


@pytest.mark.parametrize(
    ("response", "expected_sleep"),
    [
        pytest.param(
            error_response(403, "error_403_rate_limit.json"), None, id="403-rateLimitExceeded"
        ),
        pytest.param(
            error_response(429, "error_429_rate_limit.json", {"Retry-After": "7"}),
            7.0,
            id="429-retry-after",
        ),
        pytest.param(error_response(503, "error_500_backend.json"), None, id="503"),
        pytest.param(error_response(500, "error_500_backend.json"), None, id="500"),
        pytest.param(httpx.ReadTimeout("slow"), None, id="read-timeout"),
        pytest.param(httpx.ConnectTimeout("slow"), None, id="connect-timeout"),
    ],
)
@pytest.mark.parametrize("stage", ["list", "media"])
def test_transient_error_then_success(
    env: Env, response: httpx.Response | Exception, expected_sleep: float | None, stage: str
) -> None:
    env.fake.fail(stage, ROOT if stage == "list" else F_TOP, response)
    out = run_ok(env)
    # ADR-050: the retrying request waits exactly once; on media the other workers of that
    # host class also wait out the class-wide pause (never longer than the retry wait).
    assert env.sleeps, env.sleeps
    retry_wait = max(env.sleeps)
    if stage == "list":
        assert len(env.sleeps) == 1, env.sleeps
    if expected_sleep is not None:
        assert retry_wait == expected_sleep  # Retry-After honoured exactly
    else:
        assert 1.0 <= retry_wait <= 2.0  # Google's 2^0 + U(0, 1)
    assert exports(env) == ALL_EXPORTS
    assert rows_by_path(env)[f"drive/{DIR}/IMG_top.jpg"]["status"] == "match"
    assert drive_source(env)["complete"] is True
    assert "listing complete" in flat(out)


def test_persistent_timeout_fails_one_file_exit_0(env: Env) -> None:
    env.fake.fail("media", F_OTHER, *[httpx.ReadTimeout("slow")] * 2)
    run_ok(env)
    row = rows_by_path(env)[f"drive/{DIR}/ceremony/other.jpg"]
    # ADR-050: retryable after its retries -> deferred (taken first by the next run).
    assert (row["status"], row["error_reason"]) == ("deferred", "timeout")
    assert exports(env) == ALL_EXPORTS


def test_persistent_rate_limit_opens_breaker_reports_written_exit_1(env: Env) -> None:
    env.fake.fail("media", F_TOP, *[error_response(429, "error_429_rate_limit.json")] * 2)
    r = invoke(env, "run", "--drive", URL, "--workers", "0")
    assert r.exit_code == 1, r.output
    reasons = {p: row["error_reason"] for p, row in rows_by_path(env).items()}
    assert reasons[f"drive/{DIR}/IMG_top.jpg"] == "rate_limited"
    # Everything after the breaker opened fails fast without a request.
    assert set(media_ids(env)) == {F_TOP}
    assert exports(env) == set()


def test_root_not_public_404_exits_1_and_writes_nothing(env: Env) -> None:
    env.fake.fail("get", ROOT, error_response(404, "error_404_not_found.json"))
    (env.project.root / "inputs").rmdir()
    r = invoke(env, "run", "--drive", URL)
    assert r.exit_code == 1, r.output
    assert "Traceback" not in r.output
    assert not (env.outputs / "report.csv").exists()
    assert list_requests(env) == [] and media_ids(env) == []


def test_file_removed_after_listing_404_fails_one_file(env: Env) -> None:
    env.fake.fail("media", F_OTHER, error_response(404, "error_404_not_found.json"))
    run_ok(env)
    row = rows_by_path(env)[f"drive/{DIR}/ceremony/other.jpg"]
    assert (row["status"], row["error_reason"]) == ("error", "not_found")


@pytest.mark.parametrize(
    ("status", "fixture", "reason"),
    [
        (400, "error_400_invalid_key.json", "invalid_key"),
        (403, "error_403_api_not_enabled.json", "api_not_enabled"),
        (403, "error_403_key_restricted.json", "key_restricted"),
    ],
)
def test_key_problem_at_root_exits_1_with_nothing_written(
    env: Env, status: int, fixture: str, reason: str
) -> None:
    env.fake.fail("get", ROOT, error_response(status, fixture))
    r = invoke(env, "run", "--drive", URL)
    assert r.exit_code == 1, r.output
    assert "error:" in r.output and "Traceback" not in r.output
    assert flat(USER_MESSAGES[DriveErrorReason(reason)]) in flat(r.output)
    assert not env.outputs.exists()
    assert len(env.fake.requests) == 1  # not retried, nothing else attempted


@pytest.mark.parametrize(
    ("status", "fixture", "reason"),
    [
        (400, "error_400_invalid_key.json", "invalid_key"),
        (403, "error_403_api_not_enabled.json", "api_not_enabled"),
    ],
)
def test_key_problem_mid_index_trips_breaker(
    env: Env, status: int, fixture: str, reason: str
) -> None:
    env.fake.fail("media", F_TOP, error_response(status, fixture))
    r = invoke(env, "run", "--drive", URL, "--workers", "0")
    assert r.exit_code == 1, r.output
    rows = rows_by_path(env)
    drive_rows = {p: row for p, row in rows.items() if p.startswith("drive/")}
    assert drive_rows[f"drive/{DIR}/IMG_top.jpg"]["error_reason"] == reason
    assert drive_rows[f"drive/{DIR}/IMG_top.jpg"]["status"] == "error"
    # ADR-050: the files never tried after the breaker opened are deferred, not errors.
    others = [row for p, row in drive_rows.items() if p != f"drive/{DIR}/IMG_top.jpg"]
    assert others and all(row["status"] == "deferred" for row in others)
    assert media_ids(env) == [F_TOP]  # zero further requests
    assert "deferred because of it" in flat(r.output)


# --------------------------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------------------------


def test_truncated_download_every_time_fails_that_file_and_is_not_cached(env: Env) -> None:
    data = env.fake.nodes[F_TOP].content
    assert data is not None
    env.fake.media_override[F_TOP] = lambda req: httpx.Response(200, content=data[: len(data) // 2])
    run_ok(env)
    assert media_ids(env).count(F_TOP) == 2  # retried once (max_attempts=2)
    row = rows_by_path(env)[f"drive/{DIR}/IMG_top.jpg"]
    assert (row["status"], row["error_reason"]) == ("deferred", "truncated")  # ADR-050
    assert F_TOP not in cached_drive_ids(env.project.cache_db)
    assert temps(env.project.root) == []
    del env.fake.media_override[F_TOP]
    run_ok(env)
    assert (env.outputs / MATCHED / "IMG_top.jpg").read_bytes() == data


def test_truncated_once_then_complete(env: Env) -> None:
    data = env.fake.nodes[F_TOP].content
    assert data is not None
    calls = {"n": 0}

    def media(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, content=data if calls["n"] > 1 else data[:100])

    env.fake.media_override[F_TOP] = media
    run_ok(env)
    assert rows_by_path(env)[f"drive/{DIR}/IMG_top.jpg"]["status"] == "match"
    assert (env.outputs / MATCHED / "IMG_top.jpg").read_bytes() == data


def test_md5_mismatch_fails_that_file(env: Env) -> None:
    env.fake.nodes[F_TOP].md5 = "0" * 32
    run_ok(env)
    row = rows_by_path(env)[f"drive/{DIR}/IMG_top.jpg"]
    assert (row["status"], row["error_reason"]) == ("deferred", "md5_mismatch")  # ADR-050
    assert not (env.outputs / MATCHED / "IMG_top.jpg").exists()
    assert F_TOP not in cached_drive_ids(env.project.cache_db)


def test_md5_mismatch_during_export_leaves_no_file_or_temp(env: Env) -> None:
    data = env.fake.nodes[F_TOP].content
    assert data is not None
    calls = {"n": 0}

    def media(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1  # analysis gets the real bytes; the export gets corrupted ones
        return httpx.Response(200, content=data if calls["n"] == 1 else b"X" + data[1:])

    env.fake.media_override[F_TOP] = media
    # Analyse first with ``scan`` (no export), so the ``run`` export has to download again
    # (a file analysed in the same run would be exported from the spool, T4).
    scan = invoke(env, "scan", "--drive", URL, "--workers", "0")
    assert scan.exit_code == 0, scan.output
    out = run_ok(env, "--workers", "0")
    assert rows_by_path(env)[f"drive/{DIR}/IMG_top.jpg"]["status"] == "match"
    assert not (env.outputs / MATCHED / "IMG_top.jpg").exists()
    assert temps(env.project.root) == []
    manifest = json.loads((env.outputs / ".drive" / f"{ROOT}.json").read_text(encoding="utf-8"))
    assert f"matched/drive/{DIR}/IMG_top.jpg" not in manifest["entries"]
    assert "1 failed" in flat(out)


def test_ctrl_c_mid_analysis_download_is_consistent_and_resumable(env: Env) -> None:
    data = env.fake.nodes[F_OWNER].content
    assert data is not None

    def interrupted() -> Iterator[bytes]:
        yield data[: len(data) // 2]
        raise KeyboardInterrupt

    env.fake.media_override[F_OWNER] = lambda req: httpx.Response(200, content=interrupted())
    r = invoke(env, "run", "--drive", URL, "--workers", "0")
    assert r.exit_code == 130, r.output
    assert temps(env.project.root) == []
    assert not env.outputs.exists() or exports(env) == set()
    assert not (env.outputs / "report.csv").exists()
    assert_db_consistent(env.project.cache_db)
    done = cached_drive_ids(env.project.cache_db)
    assert F_OWNER not in done
    del env.fake.media_override[F_OWNER]
    env.fake.requests.clear()
    run_ok(env)
    analysed = media_ids(env)
    # Resumed: files indexed before the interrupt are not downloaded again for analysis.
    expected = {F_TOP, F_OWNER, F_REVIEW, F_OTHER} - done
    exported = {F_TOP, F_OWNER, F_REVIEW}
    # Download once (T4): files analysed in this run are exported from the spool; only the
    # ones analysed before the interrupt are downloaded again, for their export.
    assert sorted(analysed) == sorted([*expected, *(exported - expected)])
    assert len(analysed) == len(set(analysed))
    assert exports(env) == ALL_EXPORTS
    assert_db_consistent(env.project.cache_db)


# --------------------------------------------------------------------------------------------
# Interrupted or incomplete listings never clean up
# --------------------------------------------------------------------------------------------


def _first_run_then_break(env: Env) -> dict[str, bytes]:
    run_ok(env)
    assert exports(env) == ALL_EXPORTS
    return snapshot(env.outputs)


def test_network_error_during_listing_skips_cleanup_exit_1(env: Env) -> None:
    before = _first_run_then_break(env)
    env.fake.fail("list", SUB, *[httpx.ConnectError("offline")] * 2)
    r = invoke(env, "run", "--drive", URL, *NO_MATCH)
    assert r.exit_code == 1, r.output
    assert exports(env) == ALL_EXPORTS  # every export kept although none match now
    for key in ALL_EXPORTS:
        assert (env.outputs / key).read_bytes() == before[key]
    src = drive_source(env)
    assert src["complete"] is False and src["errors"]
    status = {p: row["status"] for p, row in rows_by_path(env).items()}
    assert status[f"drive/{DIR}/IMG_top.jpg"] == "no_match"  # from the cache, no download
    # Control: the same thresholds with a complete listing do remove them.
    run_ok(env, *NO_MATCH)
    assert exports(env) == set()


def test_keyboard_interrupt_during_listing_changes_nothing(env: Env) -> None:
    before = _first_run_then_break(env)
    env.fake.fail("list", SUB, KeyboardInterrupt())
    r = invoke(env, "run", "--drive", URL, *NO_MATCH)
    assert r.exit_code == 130, r.output
    assert snapshot(env.outputs) == before
    assert_db_consistent(env.project.cache_db)


@pytest.mark.parametrize(
    "limit", [("--drive-max-files", "1"), ("--drive-max-depth", "0")], ids=["max-files", "depth"]
)
def test_truncated_listing_skips_cleanup(env: Env, limit: tuple[str, str]) -> None:
    _first_run_then_break(env)
    out = run_ok(env, *NO_MATCH, *limit)
    assert "listing incomplete" in flat(out)
    assert exports(env) == ALL_EXPORTS
    assert drive_source(env)["complete"] is False


def test_incomplete_search_skips_cleanup(env: Env) -> None:
    _first_run_then_break(env)
    env.fake.incomplete_search.add(ROOT)
    run_ok(env, *NO_MATCH)
    assert exports(env) == ALL_EXPORTS
    assert drive_source(env)["complete"] is False


# --------------------------------------------------------------------------------------------
# Fully offline during match
# --------------------------------------------------------------------------------------------


def test_match_fully_offline_never_lists_and_never_cleans_up(env: Env) -> None:
    run_ok(env)
    lost = env.outputs / MATCHED / "IMG_top.jpg"
    lost.unlink()
    manifest = env.outputs / ".drive" / f"{ROOT}.json"
    with respx.mock(assert_all_called=False) as offline:
        offline.route().mock(side_effect=httpx.ConnectError("offline"))
        r = runner.invoke(app, ["match", "--drive", URL, *NO_MATCH])
        calls = [c.request for c in offline.calls]
    assert r.exit_code == 0, r.output
    assert all(c.url.params.get("alt") == "media" for c in calls)  # never lists
    # A from-cache listing never allows cleanup, even though nothing matches any more.
    assert exports(env) == ALL_EXPORTS - {f"matched/drive/{DIR}/IMG_top.jpg"}
    assert drive_source(env)["from_cache"] is True
    # Default thresholds offline: the lost export cannot be restored (report-only), exit 0.
    with respx.mock(assert_all_called=False) as offline:
        offline.route().mock(side_effect=httpx.ConnectError("offline"))
        r2 = runner.invoke(app, ["match", "--drive", URL])
        calls = [c.request for c in offline.calls]
    assert r2.exit_code == 0, r2.output
    assert calls and all(c.url.params.get("alt") == "media" for c in calls)
    assert len(calls) == 2  # one export attempt with its retry, then the breaker is open
    assert "were not exported" in flat(r2.output)
    assert not lost.exists()
    assert json.loads(manifest.read_text(encoding="utf-8"))["root_id"] == ROOT
    assert temps(env.project.root) == []


def test_match_without_key_is_report_only_and_offline(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_ok(env)
    (env.outputs / MATCHED / "IMG_top.jpg").unlink()
    monkeypatch.delenv(API_KEY_ENV)
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as router:
        r = runner.invoke(app, ["match", "--drive", URL])
        assert router.calls.call_count == 0
    assert r.exit_code == 0, r.output
    assert rows_by_path(env)[f"drive/{DIR}/IMG_top.jpg"]["status"] == "match"
    assert not (env.outputs / MATCHED / "IMG_top.jpg").exists()


def test_exports_are_the_served_bytes(env: Env) -> None:
    run_ok(env)
    digest = {
        k: hashlib.md5((env.outputs / k).read_bytes()).hexdigest() for k in sorted(ALL_EXPORTS)
    }
    served = {
        f"matched/drive/{DIR}/IMG_top.jpg": env.fake.nodes[F_TOP].content,
        f"matched/drive/{DIR}/ceremony/photo1.jpg": env.fake.nodes[F_OWNER].content,
        f"_review/drive/{DIR}/ceremony/maybe.png": env.fake.nodes[F_REVIEW].content,
    }
    for key, data in served.items():
        assert data is not None
        assert digest[key] == hashlib.md5(data).hexdigest()  # exports are the served bytes
