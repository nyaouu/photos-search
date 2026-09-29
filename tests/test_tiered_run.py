"""``tiered.run_tiers`` (docs/tiered/DESIGN.md §4-§6, §8, §9 T7) with a real ``DriveSource`` on
the respx FakeDrive, a real ``FaceIndex`` and ``Spool`` under ``tmp_path``, and the FakeEngine.

``workers=0`` makes every fetch happen in order on the calling thread, so the request counts
per host class (and their order) are exact."""

from __future__ import annotations

import dataclasses
import io
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import respx
from conftest import (
    FAKE_FINGERPRINT,
    OTHER_B,
    OTHER_C,
    OWNER,
    FakeEngine,
    FakeIdentity,
    draw_faces,
    identity_for_seed,
    near,
    unit_vector,
)
from drive import LEGACY_RULES, FakeDrive, drive_settings, fid, jpeg_bytes, make_client
from PIL import Image, ImageOps

import photos_search.tiered as tiered_mod
from photos_search.index import FaceIndex
from photos_search.sources.base import (
    AnalysisTier,
    DriveSettings,
    HostClass,
)
from photos_search.sources.drive import DriveSource, resolve_link
from photos_search.sources.drive_client import DriveClient
from photos_search.sources.drive_names import assign_root_dirs
from photos_search.sources.drive_url import parse_drive_url
from photos_search.sources.spool import Spool
from photos_search.tiered import (
    DEFERRED_FULL_CHECK,
    TierOutcome,
    drive_results,
    empty_gallery,
    resolve_variants,
    run_tiers,
)
from photos_search.types import Gallery, MatchStatus

ROOT = fid("1TierRoot")
SHADOW = (200, 120, 40)
"""A face the normal detector misses (score 0.4) whose score reaches the band."""
LOWSHADOW = (40, 120, 200)
"""A shadow face far below the band."""
OWNER_ID = identity_for_seed(1)


def engine(**kw: Any) -> FakeEngine:
    borderline = FakeIdentity(near(OWNER_ID.embedding, 0.40, 55), unit_vector(56))
    shadow = FakeIdentity(near(OWNER_ID.embedding, 0.33, 57), unit_vector(58), det_score=0.4)
    low = FakeIdentity(unit_vector(59), unit_vector(60), det_score=0.4)
    return FakeEngine.with_colors(
        {OWNER: OWNER_ID, OTHER_B: 3, OTHER_C: borderline, SHADOW: shadow, LOWSHADOW: low}, **kw
    )


def gallery_of(*embeddings: np.ndarray) -> Gallery:
    embs = np.stack(list(embeddings) or [OWNER_ID.embedding]).astype(np.float32)
    return Gallery(
        refs=(),
        embeddings=embs,
        ref_index=np.zeros(len(embs), dtype=np.int32),
        pairwise=np.zeros((0, 0), dtype=np.float32),
        mean_sim=(),
        flip_augment=False,
    )


def picture(color: tuple[int, int, int] | None, size: tuple[int, int] = (800, 600)) -> Image.Image:
    w, h = size
    faces = (
        [] if color is None else [(color, (w // 10, h // 10, w // 10 + w // 3, h // 10 + w // 3))]
    )
    return draw_faces(size, faces)


@dataclasses.dataclass
class World:
    fake: FakeDrive
    src: DriveSource
    client: DriveClient
    index: FaceIndex
    spool: Spool
    engine: FakeEngine
    settings: DriveSettings
    stop: threading.Event

    def sid(self, name: str) -> str:
        return f"drive:{fid('1' + name)}"

    def run(self, gallery: Gallery | str | None = "owner", **kw: Any) -> TierOutcome:
        @contextmanager
        def progress(total: int, label: str) -> Iterator[Callable[[int], None]]:
            yield lambda n: None

        args: dict[str, Any] = {
            "index": self.index,
            "engine": self.engine,
            "gallery": gallery_of() if gallery == "owner" else gallery,
            "dsettings": self.settings,
            "client": self.client,
            "spool": self.spool,
            "stop": self.stop,
            "progress": progress,
            "max_side": 1920,
            "workers": 0,
            "decode_limit": 1,
            "batch_size": 8,
            "threshold": 0.45,
            "review_threshold": 0.35,
            "min_face_px": 40,
            "det_thresh": 0.5,
        }
        args.update(kw)
        items = list(self.src.items.values())
        return run_tiers(items, dict.fromkeys(self.src.items, self.src), **args)

    def media_order(self) -> list[str]:
        return [
            r.url.path.rsplit("/", 1)[-1] for r in self.fake.requests if r.url.params.get("alt")
        ]

    def thumb_order(self) -> list[str]:
        return [r.url.path.rsplit("/", 1)[-1].split("-g")[0] for r in self.fake.thumb_requests]

    def names(self, sids: Any) -> set[str]:
        by = {it.source_id: it.name.rsplit(".", 1)[0] for it in self.src.items.values()}
        return {by[s] for s in sids}

    def restart(self, **overrides: Any) -> World:
        """A new command on the same cache: new client, source, spool (same FakeDrive)."""
        self.spool.close()
        s = dataclasses.replace(self.settings, **overrides)
        return build(self.fake, self.index, s, self.engine, self.spool.path.parent.parent)


def build(
    fake: FakeDrive,
    index: FaceIndex,
    settings: DriveSettings,
    eng: FakeEngine,
    cache_dir: Path,
    stop: threading.Event | None = None,
) -> World:
    stop = stop or threading.Event()
    client, _ = make_client(settings, cancel=stop)
    link = parse_drive_url(ROOT)
    meta = resolve_link(client, link)
    dirs = assign_root_dirs([(meta.id, meta.name)])
    src = DriveSource(link, client, settings, root_meta=meta, dir_name=dirs[meta.id], cancel=stop)
    list(src.discover())
    spool = Spool(cache_dir, budget_bytes=settings.spool_bytes)
    src.attach_spool(spool)
    fake.clear()
    return World(fake, src, client, index, spool, eng, settings, stop)


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as r:
        yield r


@pytest.fixture
def make_world(router: respx.MockRouter, tmp_path: Path) -> Iterator[Callable[..., World]]:
    opened: list[World] = []
    indexes: list[FaceIndex] = []

    def make(fake: FakeDrive, eng: FakeEngine | None = None, **kw: Any) -> World:
        fake.install(router)
        kw.setdefault("thumb_size", 400)
        settings = drive_settings(**{**LEGACY_RULES, **kw})
        index = FaceIndex(tmp_path / f"cache{len(indexes)}" / "index.sqlite3", FAKE_FINGERPRINT)
        indexes.append(index)
        w = build(fake, index, settings, eng or engine(), tmp_path / f"cache{len(indexes) - 1}")
        opened.append(w)
        return w

    yield make
    for w in opened:
        w.spool.close()
    for ix in indexes:
        ix.close()


def standard_fake(**kw: Any) -> FakeDrive:
    """8 images: owner (match), maybe (review), other (no match), empty (no face), shadow
    (a band-reaching shadow face), lowshadow (a shadow face below the band), nothumb (owner, no
    thumbnail) and small (a 360 px original)."""
    fake = FakeDrive(**kw)
    fake.folder(ROOT, "tiers")
    for name, color in [
        ("owner", OWNER),
        ("maybe", OTHER_C),
        ("other", OTHER_B),
        ("empty", None),
        ("shadow", SHADOW),
        ("lowshadow", LOWSHADOW),
    ]:
        fake.image(fid("1" + name), f"{name}.jpg", ROOT, picture(color))
    fake.image(fid("1nothumb"), "nothumb.jpg", ROOT, picture(OWNER), thumb=False)
    fake.image(fid("1small"), "small.jpg", ROOT, picture(OTHER_B, (360, 240)))
    return fake


# --------------------------------------------------------------------------------------------
# auto mode: routes, rules, exact counts, spool
# --------------------------------------------------------------------------------------------


def test_auto_mode_routes_escalates_and_keeps_only_matches_in_the_spool(
    make_world: Callable[..., World],
) -> None:
    w = make_world(standard_fake())
    out = w.run()
    assert w.fake.counts() == {"list": 0, "get": 0, "media": 6, "thumb": 6}
    assert out.n_tier1 == 6 and out.n_tier2 == 6
    assert {w.names([s]).pop(): e.reason for s, e in out.escalated.items()} == {
        "owner": "match",
        "maybe": "band",
        "shadow": "shadow_face",
        "empty": "no_face",
        "nothumb": "no_thumbnail",
        "small": "small_original",
    }
    # Tier 2 order: match > risk > fallback, each in listing (name) order.
    assert w.media_order() == [
        fid("1owner"),
        fid("1maybe"),
        fid("1shadow"),
        fid("1empty"),
        fid("1nothumb"),
        fid("1small"),
    ]
    assert out.deferred == {} and out.failures == {} and not out.interrupted
    assert {k: str(v) for k, v in out.tiers.items() if v is AnalysisTier.THUMBNAIL} == {
        w.sid("other"): "thumbnail",
        w.sid("lowshadow"): "thumbnail",
    }
    assert len(out.tiers) == 8 and len(out.variants) == 8
    assert out.fresh_before == set()
    # Download once: match/review originals stay spooled for the export, the rest are gone.
    assert sorted(os.listdir(w.spool.path)) == sorted(
        [".lock", fid("1owner"), fid("1maybe"), fid("1nothumb")]
    )
    ledger = w.client.ledger.summary()
    # (plus the root get and the one listing call made while building the world)
    assert ledger.by_purpose == {"get": 1, "list": 1, "thumbnail": 6, "media_analysis": 6}


def test_final_statuses_come_from_the_highest_tier(make_world: Callable[..., World]) -> None:
    w = make_world(standard_fake())
    out = w.run()
    items = list(w.src.items.values())
    records = [out.variants[it.source_id] for it in items]
    results = drive_results(
        w.index,
        records,
        out.tiers,
        gallery_of(),
        threshold=0.45,
        review_threshold=0.35,
        min_face_px=40,
        det_thresh=0.5,
    )
    status = {w.names([str(r.abs_path)]).pop(): str(r.status) for r in results}
    assert status == {
        "owner": "match",
        "nothumb": "match",
        "maybe": "review",
        "other": "no_match",
        "empty": "no_face",
        "small": "no_match",
        "shadow": "no_match",  # full resolution keeps its 0.4-score face: 0.33 < review
        "lowshadow": "no_face",  # its only face is a shadow face: dropped from the decision
    }


def test_rerun_of_an_unchanged_folder_sends_nothing(make_world: Callable[..., World]) -> None:
    w = make_world(standard_fake())
    w.run()
    w2 = w.restart()
    out = w2.run()
    assert w2.fake.all_requests == []
    assert out.n_tier1 == 0 and out.n_tier2 == 0 and out.escalated == {}
    assert out.fresh_before == set(w2.src.items)
    assert out.deferred == {}


def test_changed_refs_escalate_a_cached_thumbnail_row(make_world: Callable[..., World]) -> None:
    w = make_world(standard_fake())
    w.run()
    w2 = w.restart()
    other = w2.engine.identities[OTHER_B].embedding
    out = w2.run(gallery=gallery_of(other))
    assert w2.fake.counts() == {"list": 0, "get": 0, "media": 1, "thumb": 0}
    assert w2.media_order() == [fid("1other")]
    assert out.escalated[w2.sid("other")].reason == "match"
    assert out.tiers[w2.sid("other")] is AnalysisTier.FULL


def test_full_mode_never_fetches_thumbnails_and_upgrades_thumbnail_rows(
    make_world: Callable[..., World],
) -> None:
    w = make_world(standard_fake())
    w.run()
    w2 = w.restart(tier="full")
    out = w2.run()
    assert w2.fake.counts() == {"list": 0, "get": 0, "media": 2, "thumb": 0}
    assert set(w2.media_order()) == {fid("1other"), fid("1lowshadow")}
    assert set(out.tiers.values()) == {AnalysisTier.FULL}
    assert {e.reason for e in out.escalated.values()} == {"full"}


def test_full_mode_from_scratch(make_world: Callable[..., World]) -> None:
    w = make_world(standard_fake(), tier="full")
    out = w.run()
    assert w.fake.counts() == {"list": 0, "get": 0, "media": 8, "thumb": 0}
    assert set(out.tiers.values()) == {AnalysisTier.FULL}
    w2 = w.restart(tier="auto")
    assert w2.run().n_tier1 == 0 and w2.fake.all_requests == []


def test_thumbnail_only_mode(make_world: Callable[..., World]) -> None:
    w = make_world(standard_fake(), tier="thumbnail-only")
    out = w.run()
    assert w.fake.counts() == {"list": 0, "get": 0, "media": 0, "thumb": 6}
    assert {w.names([s]).pop(): f.reason for s, f in out.failures.items()} == {
        "nothumb": "no_thumbnail",
        "small": "no_thumbnail",
    }
    assert out.escalated == {} and out.deferred == {}
    assert out.tiers[w.sid("owner")] is AnalysisTier.THUMBNAIL


def test_scan_without_a_gallery_runs_only_gallery_free_rules(
    make_world: Callable[..., World],
) -> None:
    w = make_world(standard_fake())
    out = w.run(gallery=None)
    reasons = {w.names([s]).pop(): e.reason for s, e in out.escalated.items()}
    assert reasons == {"empty": "no_face", "nothumb": "no_thumbnail", "small": "small_original"}
    assert w.fake.counts()["media"] == 3
    assert len(os.listdir(w.spool.path)) == 1  # nothing kept without a gallery
    # The next run with refs escalates the score-based rules from the cached thumbnail rows.
    w2 = w.restart()
    out2 = w2.run()
    assert {w2.names([s]).pop(): e.reason for s, e in out2.escalated.items()} == {
        "owner": "match",
        "maybe": "band",
        "shadow": "shadow_face",
    }
    assert w2.fake.counts() == {"list": 0, "get": 0, "media": 3, "thumb": 0}


# --------------------------------------------------------------------------------------------
# thumbnail failures
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("behavior", ["missing", "expired_403", "not_image", "too_small"])
def test_a_few_bad_thumbnails_escalate_to_the_original(
    make_world: Callable[..., World], behavior: str
) -> None:
    fake = standard_fake()
    fake.nodes[fid("1other")].thumb_behavior = behavior
    fake.nodes[fid("1lowshadow")].thumb_behavior = behavior
    w = make_world(fake)
    out = w.run()
    expected = (
        "thumbnail_unavailable" if behavior in ("missing", "expired_403") else "bad_thumbnail"
    )
    assert out.escalated[w.sid("other")].reason == expected
    assert out.escalated[w.sid("lowshadow")].reason == expected
    assert w.fake.counts() == {"list": 0, "get": 0, "media": 8, "thumb": 6}
    assert out.deferred == {} and set(out.tiers.values()) == {AnalysisTier.FULL}
    assert not w.client.breaker_for(HostClass.THUMB).is_open


@pytest.mark.parametrize("behavior", ["html_block_200", "html_block_403", "sorry_redirect"])
def test_thumb_block_defers_tier1_and_never_moves_load_to_media(
    make_world: Callable[..., World], behavior: str
) -> None:
    fake = standard_fake()
    fake.nodes[fid("1empty")].thumb_behavior = behavior  # the first thumbnail in listing order
    w = make_world(fake)
    out = w.run()
    assert w.thumb_order() == [fid("1empty")]
    # Only the items that never needed a thumbnail are downloaded.
    assert set(w.media_order()) == {fid("1nothumb"), fid("1small")}
    assert w.fake.counts()["media"] == 2
    tier1 = {"owner", "maybe", "other", "empty", "shadow", "lowshadow"}
    assert w.names(out.deferred) == tier1
    assert set(out.deferred.values()) == {"automated_traffic"}
    assert w.client.breaker_for(HostClass.THUMB).is_open
    assert not w.client.breaker_for(HostClass.MEDIA).is_open


def test_thumb_failure_breaker_defers_instead_of_escalating(
    make_world: Callable[..., World],
) -> None:
    fake = standard_fake()
    for node in fake.nodes.values():
        node.thumb_behavior = "missing"
    w = make_world(fake)
    out = w.run()
    assert w.fake.counts()["thumb"] == 5  # 5 in a row open the THUMB breaker
    assert set(w.media_order()) == {fid("1nothumb"), fid("1small")}
    assert w.names(out.deferred) == {"owner", "maybe", "other", "empty", "shadow", "lowshadow"}
    assert set(out.deferred.values()) == {"thumbnail_unavailable"}


def test_thumb_failure_ratio_breaker(make_world: Callable[..., World]) -> None:
    """> 20 % failures over at least 20 thumbnails (never 5 in a row) open the breaker too."""
    fake = FakeDrive()
    fake.folder(ROOT, "many")
    pic = picture(OTHER_B)
    for i in range(26):
        node = fake.image(fid(f"1m{i:02d}"), f"m{i:02d}.jpg", ROOT, pic)
        node.thumb_behavior = "missing" if i % 4 == 0 else "ok"
    w = make_world(fake)
    out = w.run()
    # Attempt 21 (m20) is the 6th failure: 6/21 > 20 %; m21..m25 are never requested.
    assert w.fake.counts()["thumb"] == 21
    assert w.fake.counts()["media"] == 0
    assert len(out.deferred) == 6 + 5
    assert set(out.deferred.values()) == {"thumbnail_unavailable"}
    finals = [s for s, t in out.tiers.items() if t is AnalysisTier.THUMBNAIL]
    assert len(finals) == 26 - 11


# --------------------------------------------------------------------------------------------
# MEDIA block, request budget, cancel, disk
# --------------------------------------------------------------------------------------------


def test_media_block_defers_the_rest_of_the_queue_never_with_a_tier1_decision(
    make_world: Callable[..., World],
) -> None:
    import httpx
    from drive import BLOCK_HTML

    fake = standard_fake()
    fake.fail(
        "media",
        fid("1owner"),
        httpx.Response(403, content=BLOCK_HTML, headers={"content-type": "text/html"}),
    )
    w = make_world(fake)
    out = w.run()
    assert w.media_order() == [fid("1owner")]  # nothing after the first hard block
    assert w.names(out.deferred) == {"owner", "maybe", "shadow", "empty", "nothumb", "small"}
    assert set(out.deferred.values()) == {"automated_traffic"}
    # The Tier 1 finals are unaffected.
    assert out.tiers[w.sid("other")] is AnalysisTier.THUMBNAIL
    assert w.sid("other") not in out.deferred
    # Deferred Tier 1 rows keep their cached thumbnail row, never promoted.
    assert out.tiers[w.sid("owner")] is AnalysisTier.THUMBNAIL


def test_request_budget_defers_everything_after_it(make_world: Callable[..., World]) -> None:
    fake = standard_fake()
    # 1 get + 1 list already spent by resolve_link + discover.
    w = make_world(fake, max_requests=2 + 4)
    out = w.run()
    assert len(w.fake.all_requests) == 4  # thumbnails of empty, lowshadow, maybe, other
    assert w.client.request_budget.used == 6
    assert w.names(out.deferred) == set({"owner", "maybe", "empty", "shadow", "nothumb", "small"})
    assert set(out.deferred.values()) == {"request_budget"}
    assert w.fake.counts()["media"] == 0


def test_cancel_during_tier1_defers_the_rest_as_cancelled(make_world: Callable[..., World]) -> None:
    stop_holder: list[threading.Event] = []
    eng = engine(on_detect=lambda n: stop_holder[0].set() if n == 2 else None)
    w = make_world(standard_fake(), eng)
    stop_holder.append(w.stop)
    out = w.run()
    assert out.interrupted
    assert out.deferred and set(out.deferred.values()) <= {"cancelled", DEFERRED_FULL_CHECK}
    assert w.fake.counts()["media"] == 0
    assert all(not n.endswith(".part") for n in os.listdir(w.spool.path))


def test_not_enough_disk_defers_tier2(
    make_world: Callable[..., World], monkeypatch: pytest.MonkeyPatch
) -> None:
    w = make_world(standard_fake())
    real = tiered_mod.shutil.disk_usage

    def tiny(path: str) -> Any:
        u = real(path)
        return type(u)(u.total, u.used, 1024)

    monkeypatch.setattr(tiered_mod.shutil, "disk_usage", tiny)
    out = w.run()
    assert w.fake.counts() == {"list": 0, "get": 0, "media": 0, "thumb": 6}
    assert set(out.deferred.values()) == {"disk_full"}
    assert len(out.deferred) == 6


def test_previously_deferred_files_go_first(make_world: Callable[..., World]) -> None:
    w = make_world(standard_fake())
    w.run(previously_deferred={w.sid("small"), w.sid("other")})
    # Tier 1: "other" first; Tier 2: fallbacks with "small" before "empty"/"nothumb".
    assert w.thumb_order()[0] == fid("1other")
    assert w.media_order() == [
        fid("1owner"),
        fid("1maybe"),
        fid("1shadow"),
        fid("1small"),
        fid("1empty"),
        fid("1nothumb"),
    ]


def test_spool_budget_chunks_tier2_and_stops_keeping_when_full(
    make_world: Callable[..., World],
) -> None:
    fake = FakeDrive()
    fake.folder(ROOT, "big")
    pad = b"\x00" * (400 * 1024)
    for i in range(4):
        pic = picture(OWNER)
        fake.image(fid(f"1b{i}"), f"b{i}.jpg", ROOT, pic, content=jpeg_bytes(pic) + pad)
    w = make_world(fake, spool_mb=1, max_file_mb=1, inflight_mb=4)
    out = w.run()
    assert w.fake.counts()["media"] == 4
    assert set(out.tiers.values()) == {AnalysisTier.FULL} and out.deferred == {}
    kept = [n for n in os.listdir(w.spool.path) if n != ".lock"]
    assert len(kept) == 2 and w.spool.kept_bytes <= w.spool.budget_bytes
    assert all(not n.endswith(".part") for n in kept)


def test_resolve_variants_prefers_the_full_row(make_world: Callable[..., World]) -> None:
    w = make_world(standard_fake())
    w.run()
    items = list(w.src.items.values())
    variants, tiers = resolve_variants(w.index, items)
    assert set(variants) == set(tiers) == {it.source_id for it in items}
    assert variants[w.sid("other")].version_key.endswith("|tier:thumb")
    assert not variants[w.sid("owner")].version_key.endswith("|tier:thumb")
    assert empty_gallery().embeddings.shape == (0, 512)


# --------------------------------------------------------------------------------------------
# Orientation and formats: Tier 1 faces are in the same frame and scale as Tier 2
# --------------------------------------------------------------------------------------------

EXIF_ROTATION = {1: 0, 2: 0, 3: 2, 4: 2, 5: 1, 6: 1, 7: 3, 8: 3}


@pytest.mark.parametrize("orientation", range(1, 9))
def test_upright_thumbnail_of_an_exif_rotated_original_matches_full_resolution(
    make_world: Callable[..., World], orientation: int
) -> None:
    raw = draw_faces((800, 600), [(OWNER, (80, 60, 320, 300))])  # off-centre: frame-sensitive
    content = jpeg_bytes(raw, orientation=orientation)
    upright = ImageOps.exif_transpose(Image.open(io.BytesIO(content)))
    boxes: dict[str, tuple[float, ...]] = {}
    for mode in ("thumbnail-only", "full"):
        fake = FakeDrive()
        fake.folder(ROOT, "exif")
        fake.image(
            fid("1exif"),
            "exif.jpg",
            ROOT,
            raw,
            content=content,
            rotation=EXIF_ROTATION[orientation],
            thumb_image=upright,
        )
        w = make_world(fake, tier=mode)
        out = w.run()
        assert out.failures == {} and out.deferred == {}
        (res,) = drive_results(
            w.index,
            [out.variants[w.sid("exif")]],
            out.tiers,
            gallery_of(),
            threshold=0.45,
            review_threshold=0.35,
            min_face_px=40,
            det_thresh=0.5,
        )
        assert res.status is MatchStatus.MATCH
        assert res.best_bbox is not None
        boxes[mode] = res.best_bbox
    thumb, full = np.array(boxes["thumbnail-only"]), np.array(boxes["full"])
    assert np.abs(thumb - full).max() <= 6.0, (boxes, orientation)


@pytest.mark.parametrize(
    ("suffix", "fmt", "mime"), [(".heic", "HEIF", "image/heic"), (".avif", "AVIF", "image/avif")]
)
def test_heic_and_avif_originals_with_jpeg_thumbnails(
    make_world: Callable[..., World], suffix: str, fmt: str, mime: str
) -> None:
    if fmt == "HEIF":
        pillow_heif = pytest.importorskip("pillow_heif")
        pillow_heif.register_heif_opener()
    fake = FakeDrive()
    fake.folder(ROOT, "formats")
    for name, color in (("me", OWNER), ("them", OTHER_B)):
        pic = picture(color)
        buf = io.BytesIO()
        pic.save(buf, format=fmt, quality=90)
        fake.image(fid("1" + name), f"{name}{suffix}", ROOT, pic, content=buf.getvalue(), mime=mime)
    w = make_world(fake)
    out = w.run()
    assert w.fake.counts() == {"list": 0, "get": 0, "media": 1, "thumb": 2}
    assert out.tiers[w.sid("me")] is AnalysisTier.FULL  # match confirmed from the HEIC/AVIF
    assert out.tiers[w.sid("them")] is AnalysisTier.THUMBNAIL
    assert out.failures == {} and out.deferred == {}
