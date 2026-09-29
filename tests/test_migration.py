"""index.py: the additive schema_revision migration and the Drive index methods.

docs/drive/DESIGN.md §6, ADR-025, ADR-035. The v1 DDL below is a frozen copy of the main-branch
``index._DDL``; it must never be edited (it stands for caches created by older releases).
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import assert_db_consistent, unit_vector

from photos_search import index as index_mod
from photos_search.index import SCHEMA_REVISION, SCHEMA_VERSION, CacheError, FaceIndex
from photos_search.sources.base import (
    DriveIndexProtocol,
    DriveItem,
    DriveRoot,
    LinkKind,
    ListingResult,
    SkipReason,
)
from photos_search.types import EMBEDDING_DIM, Face, ImageFaces, ImageRecord

FP = "aaaaaaaaaaaaaaaa"

# Frozen copy of `git show main:src/photos_search/index.py` _DDL (schema_version 1, revision 0).
V1_DDL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY,
    abs_path    TEXT    NOT NULL,
    rel_path    TEXT    NOT NULL,
    size        INTEGER NOT NULL,
    mtime_ns    INTEGER NOT NULL,
    fingerprint TEXT    NOT NULL,
    status      TEXT    NOT NULL CHECK (status IN ('ok', 'error')),
    width       INTEGER NOT NULL DEFAULT 0,
    height      INTEGER NOT NULL DEFAULT 0,
    n_faces     INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    scanned_at  REAL    NOT NULL,
    UNIQUE (abs_path, fingerprint)
);
CREATE INDEX IF NOT EXISTS images_fp ON images (fingerprint);
CREATE TABLE IF NOT EXISTS faces (
    image_id  INTEGER NOT NULL REFERENCES images (id) ON DELETE CASCADE,
    face_idx  INTEGER NOT NULL,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    det_score REAL NOT NULL,
    kps       BLOB NOT NULL,
    embedding BLOB NOT NULL,
    PRIMARY KEY (image_id, face_idx)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS refs (
    id             INTEGER PRIMARY KEY,
    abs_path       TEXT    NOT NULL,
    rel_path       TEXT    NOT NULL,
    size           INTEGER NOT NULL,
    mtime_ns       INTEGER NOT NULL,
    fingerprint    TEXT    NOT NULL,
    n_faces        INTEGER NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    det_score      REAL    NOT NULL,
    face_px        REAL    NOT NULL,
    embedding      BLOB,
    flip_embedding BLOB,
    quality_ok     INTEGER NOT NULL,
    warnings       TEXT    NOT NULL,
    error          TEXT,
    enrolled_at    REAL    NOT NULL,
    UNIQUE (abs_path, fingerprint)
);
"""

# The v1 freshness join (main-branch _JOIN_IMAGES), used as the "old reader".
V1_FRESH_SQL = (
    "SELECT i.abs_path FROM images i WHERE i.abs_path = ? AND i.fingerprint = ? "
    "AND i.size = ? AND i.mtime_ns = ?"
)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "cache" / "index.sqlite3"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "inputs"


def local_rec(root: Path, rel: str, size: int = 100, mtime_ns: int = 1_000) -> ImageRecord:
    return ImageRecord(path=root / rel, rel_path=rel, size=size, mtime_ns=mtime_ns)


def _emb(seed: int) -> bytes:
    return unit_vector(seed).astype("<f4").tobytes()


def make_v1_db(db_path: Path, records: list[ImageRecord], *, ref: ImageRecord) -> None:
    """A cache exactly as a main-branch binary writes it: v1 DDL, meta, and rows."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(V1_DDL)
        conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            [("schema_version", "1"), ("created_at", "2026-01-01T00:00:00+00:00")],
        )
        for i, r in enumerate(records):
            status, err, nf = ("error", "ValueError: empty file", 0) if i == 0 else ("ok", None, 1)
            cur = conn.execute(
                "INSERT INTO images (abs_path, rel_path, size, mtime_ns, fingerprint, status, "
                "width, height, n_faces, error, scanned_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (str(r.path), r.rel_path, r.size, r.mtime_ns, FP, status, 320, 240, nf, err, 1.0),
            )
            if status == "ok":
                conn.execute(
                    "INSERT INTO faces (image_id, face_idx, x1, y1, x2, y2, det_score, kps, "
                    "embedding) VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        cur.lastrowid,
                        0,
                        10.0,
                        20.0,
                        110.0,
                        140.0,
                        0.9,
                        np.zeros(10, "<f4").tobytes(),
                        _emb(i),
                    ),
                )
        conn.execute(
            "INSERT INTO refs (abs_path, rel_path, size, mtime_ns, fingerprint, n_faces, x1, y1, "
            "x2, y2, det_score, face_px, embedding, flip_embedding, quality_ok, warnings, error, "
            "enrolled_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                str(ref.path),
                ref.rel_path,
                ref.size,
                ref.mtime_ns,
                FP,
                1,
                1.0,
                2.0,
                101.0,
                102.0,
                0.95,
                100.0,
                _emb(99),
                _emb(98),
                1,
                "[]",
                None,
                1.0,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def columns(db_path: Path, table: str) -> list[str]:
    conn = sqlite3.connect(db_path)
    try:
        return [str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")]
    finally:
        conn.close()


def tables(db_path: Path) -> set[str]:
    conn = sqlite3.connect(db_path)
    try:
        return {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master")}
    finally:
        conn.close()


def schema_sql(db_path: Path) -> list[tuple[str, str]]:
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name"
        ).fetchall()
        return [(str(n), str(s)) for n, s in rows]
    finally:
        conn.close()


def raw_meta(db_path: Path, key: str) -> str | None:
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    finally:
        conn.close()
    return None if row is None else str(row[0])


@pytest.fixture
def old_db(db_path: Path, root: Path) -> tuple[list[ImageRecord], ImageRecord]:
    records = [local_rec(root, f"{c}.jpg", size=100 + i) for i, c in enumerate("abcd")]
    ref = ImageRecord(path=root.parent / "refs" / "me.jpg", rel_path="me.jpg", size=7, mtime_ns=9)
    make_v1_db(db_path, records, ref=ref)
    return records, ref


# --- migration --------------------------------------------------------------------------------


def test_constants() -> None:
    assert SCHEMA_VERSION == 1
    assert SCHEMA_REVISION == 2  # revision 2: drive_items image columns (tiered)


@pytest.mark.parametrize("create", [True, False])
def test_old_cache_is_migrated_and_stays_fresh(
    db_path: Path, old_db: tuple[list[ImageRecord], ImageRecord], create: bool
) -> None:
    records, ref = old_db
    assert "version_key" not in columns(db_path, "images")
    with FaceIndex(db_path, FP, create=create) as idx:
        fresh, todo = idx.split_fresh(records)
        assert (fresh, todo) == (records, [])
        fm = idx.load_face_matrix(records)
        assert fm.indexed.all()
        assert fm.errors[0] == "ValueError: empty file"
        assert fm.n_faces.tolist() == [0, 1, 1, 1]
        np.testing.assert_allclose(fm.embeddings[0], unit_vector(1), atol=1e-6)
        loaded = idx.load_refs([ref])[0]
        assert loaded is not None and loaded.quality_ok
        assert idx.get_meta("schema_version") == "1"
        assert idx.get_meta("schema_revision") == str(SCHEMA_REVISION)
        assert idx.get_meta("created_at") == "2026-01-01T00:00:00+00:00"
        stats = idx.stats()
        assert (stats.n_images, stats.n_faces, stats.n_errors, stats.n_refs) == (4, 3, 1, 1)
    assert columns(db_path, "images")[-1] == "version_key"
    assert {"drive_roots", "drive_items", "drive_items_source"} <= tables(db_path)
    assert raw_meta(db_path, "schema_version") == "1"
    assert_db_consistent(db_path)


def test_changed_local_file_is_still_todo_after_migration(
    db_path: Path, old_db: tuple[list[ImageRecord], ImageRecord], root: Path
) -> None:
    records, _ = old_db
    changed = local_rec(root, "b.jpg", size=101, mtime_ns=2_000)
    with FaceIndex(db_path, FP, create=False) as idx:
        fresh, todo = idx.split_fresh([records[0], changed])
        assert fresh == [records[0]]
        assert todo == [changed]


def test_migration_is_idempotent(
    db_path: Path, old_db: tuple[list[ImageRecord], ImageRecord]
) -> None:
    records, _ = old_db
    FaceIndex(db_path, FP).close()
    first = schema_sql(db_path)
    for create in (False, True, False):
        with FaceIndex(db_path, FP, create=create) as idx:
            assert idx.split_fresh(records)[1] == []
    assert schema_sql(db_path) == first
    assert columns(db_path, "images").count("version_key") == 1
    assert raw_meta(db_path, "schema_revision") == str(SCHEMA_REVISION)


def test_new_db_has_same_schema_as_migrated_db(
    tmp_path: Path, db_path: Path, old_db: tuple[list[ImageRecord], ImageRecord]
) -> None:
    FaceIndex(db_path, FP).close()
    new = tmp_path / "new.sqlite3"
    FaceIndex(new, FP).close()
    assert schema_sql(new) == schema_sql(db_path)
    assert raw_meta(new, "schema_revision") == str(SCHEMA_REVISION)


def test_memory_db_is_migrated() -> None:
    with FaceIndex(Path(":memory:"), FP) as idx:
        assert idx.get_meta("schema_revision") == str(SCHEMA_REVISION)
        r = ImageRecord(Path("drive:abcdefghij"), "drive/x/a.jpg", 5, 0, "md5:00")
        idx.put_many([ImageFaces(r, (), 10, 10)])
        assert idx.split_fresh([r]) == ([r], [])


def test_concurrent_openers_serialize(
    db_path: Path, old_db: tuple[list[ImageRecord], ImageRecord]
) -> None:
    records, _ = old_db
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []
    fresh_counts: list[int] = []

    def opener() -> None:
        try:
            barrier.wait(5)
            with FaceIndex(db_path, FP, create=True) as idx:
                fresh_counts.append(len(idx.split_fresh(records)[0]))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=opener) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert errors == []
    assert fresh_counts == [4, 4, 4, 4]
    assert columns(db_path, "images").count("version_key") == 1
    assert raw_meta(db_path, "schema_revision") == str(SCHEMA_REVISION)
    assert_db_consistent(db_path)


def test_newer_schema_version_is_refused_without_changes(
    db_path: Path, old_db: tuple[list[ImageRecord], ImageRecord]
) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()
    before = schema_sql(db_path)
    for create in (True, False):
        with pytest.raises(CacheError, match="newer than supported"):
            FaceIndex(db_path, FP, create=create)
    assert schema_sql(db_path) == before
    assert "version_key" not in columns(db_path, "images")
    assert "drive_items" not in tables(db_path)
    assert raw_meta(db_path, "schema_revision") is None
    assert raw_meta(db_path, "schema_version") == "99"


def test_newer_schema_revision_is_accepted(
    db_path: Path, old_db: tuple[list[ImageRecord], ImageRecord]
) -> None:
    records, _ = old_db
    FaceIndex(db_path, FP).close()
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE meta SET value = '7' WHERE key = 'schema_revision'")
    conn.commit()
    conn.close()
    with FaceIndex(db_path, FP, create=False) as idx:
        assert idx.split_fresh(records)[1] == []
        assert idx.get_meta("schema_revision") == "7"


def test_failed_migration_rolls_back(
    db_path: Path,
    old_db: tuple[list[ImageRecord], ImageRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records, _ = old_db
    broken = (*index_mod._REV1_DDL, "CREATE TABLE this is not sql")
    monkeypatch.setattr(index_mod, "_REV1_DDL", broken)
    with pytest.raises(CacheError, match="cannot migrate cache"):
        FaceIndex(db_path, FP, create=False)
    assert "version_key" not in columns(db_path, "images")
    assert "drive_roots" not in tables(db_path)
    assert raw_meta(db_path, "schema_revision") is None
    monkeypatch.undo()
    with FaceIndex(db_path, FP, create=False) as idx:  # a later open migrates normally
        assert idx.split_fresh(records)[1] == []
        assert idx.get_meta("schema_revision") == str(SCHEMA_REVISION)


def test_old_reader_still_reads_and_writes_a_migrated_cache(
    db_path: Path, old_db: tuple[list[ImageRecord], ImageRecord], root: Path
) -> None:
    records, _ = old_db
    FaceIndex(db_path, FP).close()
    conn = sqlite3.connect(db_path)
    try:
        r = records[1]
        assert conn.execute(V1_FRESH_SQL, (str(r.path), FP, r.size, r.mtime_ns)).fetchone()
        new = local_rec(root, "new.jpg", size=5, mtime_ns=6)
        conn.execute(  # v1 INSERT names its columns: version_key takes its default ''
            "INSERT INTO images (abs_path, rel_path, size, mtime_ns, fingerprint, status, "
            "width, height, n_faces, error, scanned_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (str(new.path), new.rel_path, 5, 6, FP, "ok", 1, 1, 0, None, 1.0),
        )
        conn.commit()
    finally:
        conn.close()
    with FaceIndex(db_path, FP, create=False) as idx:
        assert idx.split_fresh([new]) == ([new], [])


# --- version_key freshness --------------------------------------------------------------------


def drive_rec(fid: str, rel: str, vk: str = "md5:aa", size: int = 10) -> ImageRecord:
    return ImageRecord(Path(f"drive:{fid}"), rel, size, 0, vk)


def a_face(seed: int) -> Face:
    return Face(
        bbox=(1.0, 2.0, 50.0, 60.0),
        kps=np.zeros((5, 2), np.float32),
        det_score=0.9,
        embedding=unit_vector(seed),
    )


def test_version_key_is_part_of_freshness(db_path: Path, root: Path) -> None:
    r = drive_rec("1AAAAAAAAAAA", "drive/r/a.jpg", "md5:aa")
    with FaceIndex(db_path, FP) as idx:
        idx.put_many([ImageFaces(r, (a_face(1),), 100, 80)])
        assert idx.split_fresh([r]) == ([r], [])
        changed = drive_rec("1AAAAAAAAAAA", "drive/r/a.jpg", "md5:bb")
        assert idx.split_fresh([changed]) == ([], [changed])
        renamed = drive_rec("1AAAAAAAAAAA", "drive/r/moved/b.jpg", "md5:aa")
        assert idx.split_fresh([renamed]) == ([renamed], [])  # a rename re-uses the embeddings
        assert not idx.load_face_matrix([changed]).indexed[0]
        idx.put_many([ImageFaces(changed, (), 100, 80)])
        assert idx.split_fresh([r, changed]) == ([changed], [r])
        # A local record with the same size/mtime but a non-empty key is not fresh.
        loc = local_rec(root, "x.jpg")
        idx.put_many([ImageFaces(loc, (), 1, 1)])
        odd = ImageRecord(loc.path, loc.rel_path, loc.size, loc.mtime_ns, "md5:zz")
        assert idx.split_fresh([loc, odd]) == ([loc], [odd])
    assert_db_consistent(db_path)


def test_load_face_matrix_accepts_duplicate_abs_paths(db_path: Path) -> None:
    a = drive_rec("1SHAREDFILE0", "drive/r1__1R1/a.jpg")
    b = drive_rec("1SHAREDFILE0", "drive/r2__1R2/sub/a.jpg")
    with FaceIndex(db_path, FP) as idx:
        idx.put_many([ImageFaces(a, (a_face(1), a_face(2)), 100, 80)])
        fm = idx.load_face_matrix([a, b])
        assert fm.indexed.tolist() == [True, True]
        assert fm.n_faces.tolist() == [2, 2]
        assert fm.face_image.tolist() == [0, 0, 1, 1]
        assert fm.embeddings.shape == (4, EMBEDDING_DIM)
        assert fm.records == (a, b)


# --- Drive metadata ---------------------------------------------------------------------------

R1 = "1RootFolderAAAA"
R2 = "1RootFolderBBBB"


def a_root(root_id: str = R1, *, link_id: str | None = None, name: str = "Trip") -> DriveRoot:
    return DriveRoot(
        root_id=root_id,
        kind=LinkKind.FOLDER,
        name=name,
        dir_name=f"{name}__{root_id[:8]}",
        resource_key=None,
        url=f"https://drive.google.com/drive/folders/{root_id}",
        drive_id=None,
        link_id=link_id,
    )


def an_item(
    fid: str,
    rel: str,
    *,
    root_id: str = R1,
    md5: str | None = "ab",
    skip: SkipReason | None = None,
    name: str | None = None,
) -> DriveItem:
    leaf = rel.rsplit("/", 1)[-1]
    return DriveItem(
        file_id=fid,
        root_id=root_id,
        name=name or leaf,
        drive_path=leaf,
        rel_path=rel,
        mime_type="image/jpeg",
        size=123,
        md5=md5,
        modified_time="2026-01-01T00:00:00.000Z",
        resource_key=None,
        web_link=f"https://drive.google.com/file/d/{fid}/view",
        skip_reason=skip,
    )


def listing(lid: str, complete: bool = True) -> ListingResult:
    return ListingResult(complete=complete, listing_id=lid)


def test_face_index_satisfies_drive_protocol(db_path: Path) -> None:
    with FaceIndex(db_path, FP) as idx:
        assert isinstance(idx, DriveIndexProtocol)
        _: DriveIndexProtocol = idx


def test_drive_root_round_trip_and_link_lookup(db_path: Path) -> None:
    root = a_root(link_id="1ShortcutLinkId")
    with FaceIndex(db_path, FP) as idx:
        assert idx.load_drive_root(R1) is None
        assert idx.load_drive_items(R1) == []
        t0 = time.time()
        idx.put_drive_items(root, [an_item("1FileAAAAAAAA", "drive/Trip__1RootFol/a.jpg")],
                            listing("L1"))  # fmt: skip
        cached = idx.load_drive_root(R1)
        assert cached is not None
        assert cached.root == root
        assert cached.last_listing_id == "L1"
        assert cached.last_complete_listing_id == "L1"
        assert cached.last_listed_at is not None and cached.last_listed_at >= t0 - 1
        assert cached.last_complete_listing_at == cached.last_listed_at
        by_link = idx.load_drive_root("1ShortcutLinkId")
        assert by_link is not None and by_link.root.root_id == R1
        assert idx.load_drive_root("1Shortcut") is None  # no substring matches
        assert idx.load_drive_root("1ShortcutLinkI_") is None  # '_' is not a wildcard

        # An incomplete listing moves last_listing_id only; a second link id accumulates.
        idx.put_drive_items(a_root(link_id="1OtherLinkIdXX"), [], listing("L2", complete=False))
        cached = idx.load_drive_root(R1)
        assert cached is not None
        assert (cached.last_listing_id, cached.last_complete_listing_id) == ("L2", "L1")
        for link in ("1ShortcutLinkId", "1OtherLinkIdXX"):
            found = idx.load_drive_root(link)
            assert found is not None and found.root.link_id == link


def test_put_drive_items_rejects_foreign_items(db_path: Path) -> None:
    with FaceIndex(db_path, FP) as idx, pytest.raises(ValueError, match="another root"):
        idx.put_drive_items(a_root(), [an_item("1FileAAAAAAAA", "x", root_id=R2)], listing("L"))
    with FaceIndex(db_path, FP) as idx:
        assert idx.load_drive_root(R1) is None


def test_drive_items_round_trip(db_path: Path) -> None:
    p = "drive/Trip__1RootFol"
    items = [
        an_item("1FileBBBBBBBB", f"{p}/b.jpg", md5=None),
        an_item("1FileAAAAAAAA", f"{p}/a.jpg"),
        an_item("1FileCCCCCCCC", f"{p}/big.jpg", skip=SkipReason.TOO_LARGE),
        an_item("1FileDDDDDDDD", f"{p}/sub/no.jpg", skip=SkipReason.CANNOT_DOWNLOAD),
    ]
    with FaceIndex(db_path, FP) as idx:
        idx.put_drive_items(a_root(), items, listing("L1"))
        loaded = idx.load_drive_items(R1)
    assert loaded == sorted(items, key=lambda i: i.rel_path)
    assert [i.version_key for i in loaded][:2] == [
        "md5:ab",
        "size:123|modified:2026-01-01T00:00:00.000Z",
    ]


def test_load_drive_items_merges_complete_and_incomplete(db_path: Path) -> None:
    p = "drive/Trip__1RootFol"
    a, b, c = (an_item(f"1File{x * 8}", f"{p}/{x}.jpg") for x in "ABC")
    with FaceIndex(db_path, FP) as idx:
        idx.put_drive_items(a_root(), [a, b, c], listing("L1"))
        # Incomplete listing: A renamed, B not seen, C's name taken by a new file E (casefold),
        # D new.
        a2 = an_item(a.file_id, f"{p}/A-renamed.jpg")
        d = an_item("1FileDDDDDDDD", f"{p}/D.jpg")
        e = an_item("1FileEEEEEEEE", f"{p}/c.JPG")
        idx.put_drive_items(a_root(), [a2, d, e], listing("L2", complete=False))
        merged = idx.load_drive_items(R1)
        assert [i.file_id for i in merged] == [a2.file_id, b.file_id, d.file_id, e.file_id]
        assert merged[0] == a2  # newest metadata
        # A complete listing replaces the snapshot: only what it saw remains.
        idx.put_drive_items(a_root(), [a2], listing("L3"))
        assert idx.load_drive_items(R1) == [a2]
        # A later incomplete listing still shows the last complete one.
        idx.put_drive_items(a_root(), [d], listing("L4", complete=False))
        assert [i.file_id for i in idx.load_drive_items(R1)] == [a2.file_id, d.file_id]


def test_prune_drive_root_is_scoped_to_one_root(db_path: Path) -> None:
    p1, p2 = "drive/Trip__1RootFol", "drive/Other__1RootFol"
    a = an_item("1FileAAAAAAAA", f"{p1}/a.jpg")
    b = an_item("1FileBBBBBBBB", f"{p1}/b.jpg")
    shared1 = an_item("1FileSSSSSSSS", f"{p1}/s.jpg")
    shared2 = an_item("1FileSSSSSSSS", f"{p2}/s.jpg", root_id=R2)
    c = an_item("1FileCCCCCCCC", f"{p2}/c.jpg", root_id=R2)
    with FaceIndex(db_path, FP) as idx:
        idx.put_drive_items(a_root(R1), [a, b, shared1], listing("L1"))
        idx.put_drive_items(a_root(R2, name="Other"), [shared2, c], listing("L2"))
        recs = [i.to_record() for i in (a, b, shared1, c)]
        idx.put_many([ImageFaces(r, (a_face(n),), 10, 10) for n, r in enumerate(recs)])

        assert idx.prune_drive_root(R1, [a.file_id]) == 1  # b only; s is still listed by R2
        assert [i.file_id for i in idx.load_drive_items(R1)] == [a.file_id]
        assert [i.file_id for i in idx.load_drive_items(R2)] == [c.file_id, shared2.file_id]
        assert idx.split_fresh(recs)[1] == [recs[1]]
        # Source ids are accepted too; now s is gone from both roots.
        assert idx.prune_drive_root(R2, [c.source_id]) == 1
        assert idx.split_fresh(recs)[1] == [recs[1], recs[2]]
        assert idx.prune_drive_root(R2, [c.file_id]) == 0  # idempotent
    assert_db_consistent(db_path)


def test_prune_drive_root_with_nothing_present_is_noop(
    db_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    a = an_item("1FileAAAAAAAA", "drive/Trip__1RootFol/a.jpg")
    with FaceIndex(db_path, FP) as idx:
        idx.put_drive_items(a_root(), [a], listing("L1"))
        idx.put_many([ImageFaces(a.to_record(), (), 1, 1)])
        with caplog.at_level(logging.WARNING, logger="photos_search.index"):
            assert idx.prune_drive_root(R1, []) == 0
        assert "Drive cache prune skipped" in caplog.text
        assert idx.load_drive_items(R1) == [a]
        assert idx.split_fresh([a.to_record()])[1] == []


def test_prune_missing_never_matches_drive_rows(db_path: Path, root: Path) -> None:
    keep, gone = local_rec(root, "keep.jpg"), local_rec(root, "gone.jpg")
    d = drive_rec("1FileAAAAAAAA", "drive/r/a.jpg")
    with FaceIndex(db_path, FP) as idx:
        idx.put_many([ImageFaces(r, (), 1, 1) for r in (keep, gone, d)])
        assert idx.prune_missing(Path("/"), [keep]) == 1
        assert idx.split_fresh([keep, gone, d]) == ([keep, d], [gone])
        assert idx.prune_missing(root, [keep]) == 0


def test_clear_removes_drive_tables(db_path: Path) -> None:
    a = an_item("1FileAAAAAAAA", "drive/Trip__1RootFol/a.jpg")
    with FaceIndex(db_path, FP) as idx:
        idx.put_drive_items(a_root(), [a], listing("L1"))
        idx.put_many([ImageFaces(a.to_record(), (a_face(1),), 1, 1)])
        assert idx.stats().n_images == 1
        idx.clear()
        assert idx.load_drive_root(R1) is None
        assert idx.load_drive_items(R1) == []
        assert idx.stats().n_images == 0
        assert idx.get_meta("schema_revision") == str(SCHEMA_REVISION)
    conn = sqlite3.connect(db_path)
    try:
        for t in ("drive_items", "drive_roots"):
            assert conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == 0
    finally:
        conn.close()
