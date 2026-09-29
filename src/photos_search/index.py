"""SQLite (WAL) face cache keyed by (abs_path, size, mtime_ns, version_key, model_fingerprint).

DESIGN §3; the additive Drive migration (``schema_revision``) is docs/drive/DESIGN.md §6.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import unicodedata
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from photos_search.sources.base import (
    CachedDriveRoot,
    DriveItem,
    DriveRoot,
    LinkKind,
    ListingResult,
    SkipReason,
    drive_source_id,
    file_id_of,
    is_drive_source_id,
)
from photos_search.types import (
    EMBEDDING_DIM,
    CacheStats,
    FaceMatrix,
    FloatArray,
    ImageFaces,
    ImageRecord,
    RefFace,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
SCHEMA_REVISION = 2
"""Additive, backward-compatible migrations applied on every open (ADR-025). A stored revision
greater than this is accepted: revisions only ever add columns and tables."""

_DDL = """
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

# Revision 1 (docs/drive/DESIGN.md §6). Run one statement at a time inside one transaction
# (``executescript`` would commit implicitly). The ALTER is guarded by PRAGMA table_info.
_REV1_ADD_VERSION_KEY = "ALTER TABLE images ADD COLUMN version_key TEXT NOT NULL DEFAULT ''"
_REV1_DDL: tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS drive_roots (
    root_id                  TEXT PRIMARY KEY,
    kind                     TEXT NOT NULL CHECK (kind IN ('folder', 'file')),
    name                     TEXT NOT NULL,
    dir_name                 TEXT NOT NULL,
    resource_key             TEXT,
    url                      TEXT NOT NULL,
    link_ids                 TEXT NOT NULL DEFAULT '',
    drive_id                 TEXT,
    last_listing_id          TEXT,
    last_listed_at           REAL,
    last_complete_listing_id TEXT,
    last_complete_listing_at REAL
)""",
    """CREATE TABLE IF NOT EXISTS drive_items (
    root_id             TEXT    NOT NULL REFERENCES drive_roots (root_id) ON DELETE CASCADE,
    file_id             TEXT    NOT NULL,
    source_id           TEXT    NOT NULL,
    name                TEXT    NOT NULL,
    drive_path          TEXT    NOT NULL,
    rel_path            TEXT    NOT NULL,
    mime_type           TEXT    NOT NULL,
    size                INTEGER NOT NULL,
    md5                 TEXT,
    modified_time       TEXT    NOT NULL,
    version_key         TEXT    NOT NULL,
    resource_key        TEXT,
    web_link            TEXT    NOT NULL DEFAULT '',
    skip_reason         TEXT,
    listing_id          TEXT    NOT NULL,
    complete_listing_id TEXT,
    seen_at             REAL    NOT NULL,
    PRIMARY KEY (root_id, file_id)
) WITHOUT ROWID""",
    "CREATE INDEX IF NOT EXISTS drive_items_source ON drive_items (source_id)",
    "CREATE INDEX IF NOT EXISTS drive_items_listing ON drive_items (root_id, listing_id)",
    "CREATE INDEX IF NOT EXISTS drive_items_complete ON drive_items (root_id, complete_listing_id)",
)

# Revision 2 (docs/tiered/DESIGN.md §3): image metadata of Drive items, so offline ``match`` can
# evaluate the escalation rules. Each ALTER is guarded by PRAGMA table_info.
_REV2_DRIVE_ITEM_COLUMNS: tuple[tuple[str, str], ...] = (
    ("img_width", "ALTER TABLE drive_items ADD COLUMN img_width INTEGER"),
    ("img_height", "ALTER TABLE drive_items ADD COLUMN img_height INTEGER"),
    ("img_rotation", "ALTER TABLE drive_items ADD COLUMN img_rotation INTEGER"),
)

_WANT_DDL = (
    "CREATE TEMP TABLE IF NOT EXISTS want ("
    "pos INTEGER PRIMARY KEY, abs_path TEXT NOT NULL, size INTEGER NOT NULL, "
    "mtime_ns INTEGER NOT NULL, version_key TEXT NOT NULL DEFAULT '')"
)

# Join condition for a fresh row (§3.4); '?' is the current fingerprint. Local rows and local
# records both have version_key '' (ADR-025), so local freshness is unchanged.
_JOIN_IMAGES = (
    "JOIN images ON images.abs_path = want.abs_path AND images.fingerprint = ? "
    "AND images.size = want.size AND images.mtime_ns = want.mtime_ns "
    "AND images.version_key = want.version_key"
)
_JOIN_REFS = (
    "JOIN refs ON refs.abs_path = want.abs_path AND refs.fingerprint = ? "
    "AND refs.size = want.size AND refs.mtime_ns = want.mtime_ns"
)


class CacheError(RuntimeError):
    """The cache database is unusable (for example, a newer schema version)."""


def encode_array(arr: FloatArray) -> bytes:
    """Little-endian float32 bytes."""
    return np.asarray(arr).astype("<f4", copy=False).tobytes()


def decode_array(blob: bytes, shape: tuple[int, ...]) -> FloatArray:
    """Inverse of ``encode_array`` (returns a writable native float32 array)."""
    return np.frombuffer(blob, dtype="<f4").astype(np.float32).reshape(shape)


def read_meta(path: Path, key: str) -> str | None:
    """Read-only lookup (sqlite URI mode=ro). None if the file, table or key is missing."""
    if str(path) == ":memory:" or not path.is_file():
        return None
    try:
        conn = sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    return None if row is None else str(row[0])


def _rec_key(r: ImageRecord) -> str:
    return str(r.path)


def _casefold_key(name: str) -> str:
    """``NFC(casefold(NFC(name)))``: the APFS-safe collision key (same as
    ``drive_names.collision_key``, re-implemented so index.py imports only ``sources.base``)."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).casefold())


_DRIVE_ROOT_COLS = (
    "root_id, kind, name, dir_name, resource_key, url, link_ids, drive_id, last_listing_id, "
    "last_listed_at, last_complete_listing_id, last_complete_listing_at"
)
_DRIVE_ITEM_COLS = (
    "file_id, root_id, name, drive_path, rel_path, mime_type, size, md5, modified_time, "
    "resource_key, web_link, skip_reason, listing_id, img_width, img_height, img_rotation"
)


class FaceIndex:
    """The SQLite face cache (implements ``IndexProtocol``), bound to one model fingerprint."""

    def __init__(self, path: Path, model_fingerprint: str, *, create: bool = True) -> None:
        """With ``create=False`` (used by ``match``), raise CacheError if the file is missing and
        do not mkdir or create the schema."""
        self._path = path
        self._fp = model_fingerprint
        self._lock = threading.Lock()
        self._closed = False
        memory = str(path) == ":memory:"
        if not memory and not create and not path.is_file():
            raise CacheError(f"no cache at {path}; run 'photos-search run' or 'scan' first")
        if not memory and create:
            path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._conn = sqlite3.connect(
                ":memory:" if memory else str(path),
                check_same_thread=False,
                isolation_level=None,
            )
        except sqlite3.Error as exc:
            raise CacheError(f"cannot open cache {path}: {exc}") from exc
        try:
            if not memory:
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 5000")
            if create or memory:
                self._conn.executescript(_DDL)
            self._conn.execute(_WANT_DDL)
            with self._txn():
                row = self._conn.execute(
                    "SELECT value FROM meta WHERE key = 'schema_version'"
                ).fetchone()
                if row is None:
                    self._conn.executemany(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                        [
                            ("schema_version", str(SCHEMA_VERSION)),
                            ("created_at", datetime.now(UTC).isoformat(timespec="seconds")),
                        ],
                    )
                elif int(row[0]) > SCHEMA_VERSION:
                    raise CacheError(
                        f"cache schema version {row[0]} is newer than supported "
                        f"({SCHEMA_VERSION}); run 'photos-search cache clear' or delete {path}"
                    )
                self._migrate()
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_fingerprint', ?)",
                    (model_fingerprint,),
                )
        except sqlite3.Error as exc:
            self._conn.close()
            raise CacheError(f"cannot initialize cache {path}: {exc}") from exc
        except BaseException:
            self._conn.close()
            raise

    def _migrate(self) -> None:
        """Additive migrations up to ``SCHEMA_REVISION`` (ADR-025). Runs inside the open
        transaction (``BEGIN IMMEDIATE``, so concurrent openers serialize), after the
        ``schema_version`` refusal. Idempotent: revision check, column guard, IF NOT EXISTS."""
        c = self._conn
        try:
            row = c.execute("SELECT value FROM meta WHERE key = 'schema_revision'").fetchone()
            revision = 0 if row is None else int(row[0])
            if revision >= SCHEMA_REVISION:
                return
            cols = {str(r[1]) for r in c.execute("PRAGMA table_info(images)").fetchall()}
            if "version_key" not in cols:
                c.execute(_REV1_ADD_VERSION_KEY)
            for stmt in _REV1_DDL:
                c.execute(stmt)
            item_cols = {str(r[1]) for r in c.execute("PRAGMA table_info(drive_items)").fetchall()}
            for name, stmt in _REV2_DRIVE_ITEM_COLUMNS:
                if name not in item_cols:
                    c.execute(stmt)
            c.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_revision', ?)",
                (str(SCHEMA_REVISION),),
            )
        except (sqlite3.Error, ValueError) as exc:
            raise CacheError(f"cannot migrate cache {self._path}: {exc}") from exc

    # ----------------------------------------------------------------------------- basics

    def __enter__(self) -> FaceIndex:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def model_fingerprint(self) -> str:
        return self._fp

    @property
    def path(self) -> Path:
        return self._path

    @contextmanager
    def _txn(self, mode: str = "IMMEDIATE") -> Iterator[None]:
        """One explicit transaction; rolls back on any BaseException. Caller holds the lock."""
        self._conn.execute(f"BEGIN {mode}")
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise

    def _fill_want(self, records: Sequence[ImageRecord]) -> None:
        self._conn.execute("DELETE FROM want")
        self._conn.executemany(
            "INSERT INTO want (pos, abs_path, size, mtime_ns, version_key) VALUES (?, ?, ?, ?, ?)",
            [(i, _rec_key(r), r.size, r.mtime_ns, r.version_key) for i, r in enumerate(records)],
        )

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._txn():
            self._conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value)
            )

    # ----------------------------------------------------------------------------- images

    def split_fresh(
        self, records: Sequence[ImageRecord]
    ) -> tuple[list[ImageRecord], list[ImageRecord]]:
        if not records:
            return [], []
        with self._lock, self._txn("DEFERRED"):
            self._fill_want(records)
            rows = self._conn.execute(
                f"SELECT want.pos FROM want {_JOIN_IMAGES}", (self._fp,)
            ).fetchall()
            self._conn.execute("DELETE FROM want")
        fresh_pos = {int(r[0]) for r in rows}
        fresh = [r for i, r in enumerate(records) if i in fresh_pos]
        todo = [r for i, r in enumerate(records) if i not in fresh_pos]
        return fresh, todo

    def put_many(self, items: Sequence[ImageFaces]) -> None:
        if not items:
            return
        now = time.time()
        with self._lock, self._txn():
            face_rows: list[tuple[object, ...]] = []
            for item in items:
                rec = item.record
                key = _rec_key(rec)
                self._conn.execute(
                    "DELETE FROM images WHERE abs_path = ? AND fingerprint = ?", (key, self._fp)
                )
                cur = self._conn.execute(
                    "INSERT INTO images (abs_path, rel_path, size, mtime_ns, version_key, "
                    "fingerprint, status, width, height, n_faces, error, scanned_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        key,
                        rec.rel_path,
                        rec.size,
                        rec.mtime_ns,
                        rec.version_key,
                        self._fp,
                        "error" if item.error is not None else "ok",
                        int(item.width),
                        int(item.height),
                        0 if item.error is not None else len(item.faces),
                        item.error,
                        now,
                    ),
                )
                if item.error is not None:
                    continue
                image_id = cur.lastrowid
                for idx, face in enumerate(item.faces):
                    x1, y1, x2, y2 = face.bbox
                    face_rows.append(
                        (
                            image_id,
                            idx,
                            float(x1),
                            float(y1),
                            float(x2),
                            float(y2),
                            float(face.det_score),
                            encode_array(face.kps),
                            encode_array(face.embedding),
                        )
                    )
            if face_rows:
                self._conn.executemany(
                    "INSERT INTO faces (image_id, face_idx, x1, y1, x2, y2, det_score, kps, "
                    "embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    face_rows,
                )

    def load_face_matrix(self, records: Sequence[ImageRecord]) -> FaceMatrix:
        n = len(records)
        indexed = np.zeros(n, dtype=np.bool_)
        n_faces = np.zeros(n, dtype=np.int32)
        errors: list[str | None] = [None] * n
        if n == 0:
            return _empty_matrix((), indexed, n_faces, ())
        with self._lock, self._txn("DEFERRED"):
            self._fill_want(records)
            img_rows = self._conn.execute(
                f"SELECT want.pos, images.status, images.n_faces, images.error "
                f"FROM want {_JOIN_IMAGES}",
                (self._fp,),
            ).fetchall()
            face_rows = self._conn.execute(
                f"SELECT want.pos, faces.x1, faces.y1, faces.x2, faces.y2, faces.det_score, "
                f"faces.embedding FROM want {_JOIN_IMAGES} "
                f"JOIN faces ON faces.image_id = images.id "
                f"WHERE images.status = 'ok' "
                f"ORDER BY want.pos, faces.face_idx",
                (self._fp,),
            ).fetchall()
            self._conn.execute("DELETE FROM want")

        for pos, status, nf, err in img_rows:
            indexed[pos] = True
            if status == "error":
                errors[pos] = str(err) if err is not None else "error"
            else:
                n_faces[pos] = int(nf)

        f = len(face_rows)
        if f == 0:
            return _empty_matrix(tuple(records), indexed, n_faces, tuple(errors))
        face_image = np.fromiter((r[0] for r in face_rows), dtype=np.int32, count=f)
        geom = np.array([r[1:6] for r in face_rows], dtype=np.float32).reshape(f, 5)
        emb = np.frombuffer(bytearray().join(r[6] for r in face_rows), dtype="<f4")
        embeddings = emb.astype(np.float32, copy=False).reshape(f, EMBEDDING_DIM)
        bboxes = np.ascontiguousarray(geom[:, :4])
        min_side = np.minimum(bboxes[:, 2] - bboxes[:, 0], bboxes[:, 3] - bboxes[:, 1])
        return FaceMatrix(
            records=tuple(records),
            indexed=indexed,
            n_faces=n_faces,
            errors=tuple(errors),
            embeddings=embeddings,
            face_image=face_image,
            bboxes=bboxes,
            min_side=min_side.astype(np.float32),
            det_scores=np.ascontiguousarray(geom[:, 4]),
        )

    def load_face_rolls(self, records: Sequence[ImageRecord]) -> FloatArray:
        """(F,) in-plane roll in degrees of every cached face of ``records``, in exactly the
        face order of ``load_face_matrix``: the angle of the face's "down" vector (eye centre to
        mouth centre) from the image's vertical, so it is independent of the left/right labels
        (0 = upright, ±90 = sideways, ±180 = upside down). Used by the Tier 1 escalation rules
        (docs/tiered/DESIGN.md §5.3, ``rotated_face``); never by the matcher."""
        if not records:
            return np.zeros(0, dtype=np.float32)
        with self._lock, self._txn("DEFERRED"):
            self._fill_want(records)
            rows = self._conn.execute(
                f"SELECT faces.kps FROM want {_JOIN_IMAGES} "
                f"JOIN faces ON faces.image_id = images.id "
                f"WHERE images.status = 'ok' "
                f"ORDER BY want.pos, faces.face_idx",
                (self._fp,),
            ).fetchall()
            self._conn.execute("DELETE FROM want")
        out = np.zeros(len(rows), dtype=np.float32)
        for i, (blob,) in enumerate(rows):
            kps = decode_array(blob, (5, 2))
            eye = (kps[0] + kps[1]) / 2.0
            mouth = (kps[3] + kps[4]) / 2.0
            dx, dy = float(mouth[0] - eye[0]), float(mouth[1] - eye[1])
            angle = float(np.degrees(np.arctan2(dy, dx))) - 90.0  # image y points down
            out[i] = np.float32((angle + 180.0) % 360.0 - 180.0)
        return out

    # ----------------------------------------------------------------------------- refs

    def put_refs(self, refs: Sequence[RefFace]) -> None:
        if not refs:
            return
        now = time.time()
        rows: list[tuple[object, ...]] = []
        for ref in refs:
            rec = ref.record
            bbox = ref.bbox if ref.bbox is not None else (None, None, None, None)
            rows.append(
                (
                    _rec_key(rec),
                    rec.rel_path,
                    rec.size,
                    rec.mtime_ns,
                    self._fp,
                    int(ref.n_faces),
                    *(None if v is None else float(v) for v in bbox),
                    float(ref.det_score),
                    float(ref.face_px),
                    None if ref.embedding is None else encode_array(ref.embedding),
                    None if ref.flip_embedding is None else encode_array(ref.flip_embedding),
                    1 if ref.quality_ok else 0,
                    json.dumps(list(ref.warnings), ensure_ascii=False),
                    ref.error,
                    now,
                )
            )
        with self._lock, self._txn():
            self._conn.executemany(
                "DELETE FROM refs WHERE abs_path = ? AND fingerprint = ?",
                [(r[0], self._fp) for r in rows],
            )
            self._conn.executemany(
                "INSERT OR REPLACE INTO refs (abs_path, rel_path, size, mtime_ns, fingerprint, "
                "n_faces, x1, y1, x2, y2, det_score, face_px, embedding, flip_embedding, "
                "quality_ok, warnings, error, enrolled_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def load_refs(self, records: Sequence[ImageRecord]) -> list[RefFace | None]:
        out: list[RefFace | None] = [None] * len(records)
        if not records:
            return out
        with self._lock, self._txn("DEFERRED"):
            self._fill_want(records)
            rows = self._conn.execute(
                f"SELECT want.pos, refs.n_faces, refs.x1, refs.y1, refs.x2, refs.y2, "
                f"refs.det_score, refs.face_px, refs.embedding, refs.flip_embedding, "
                f"refs.quality_ok, refs.warnings, refs.error FROM want {_JOIN_REFS}",
                (self._fp,),
            ).fetchall()
            self._conn.execute("DELETE FROM want")
        for pos, nf, x1, y1, x2, y2, det, px, emb, femb, q, warns, err in rows:
            bbox = None if x1 is None else (float(x1), float(y1), float(x2), float(y2))
            out[pos] = RefFace(
                record=records[pos],
                n_faces=int(nf),
                bbox=bbox,
                det_score=float(det),
                face_px=float(px),
                embedding=None if emb is None else decode_array(emb, (EMBEDDING_DIM,)),
                flip_embedding=None if femb is None else decode_array(femb, (EMBEDDING_DIM,)),
                quality_ok=bool(q),
                warnings=tuple(str(w) for w in json.loads(warns)),
                error=err,
            )
        return out

    # ----------------------------------------------------------------------------- maintenance

    def prune_missing(self, root: Path, present: Sequence[ImageRecord]) -> int:
        """Delete rows under ``root`` whose path is not in ``present``. The prefix is an absolute
        path (it starts with ``/``), so ``drive:<id>`` rows can never match (ADR-024)."""
        if not present:
            # An empty scan usually means an unmounted drive or a wrong path, not deletions.
            logger.warning("no images found under %s; cache prune skipped", root)
            return 0
        prefix = str(root.absolute()).rstrip(os.sep) + os.sep
        keep = {_rec_key(r) for r in present}
        deleted = 0
        with self._lock, self._txn():
            for table in ("images", "refs"):
                rows = self._conn.execute(
                    f"SELECT id, abs_path FROM {table} WHERE substr(abs_path, 1, length(?)) = ?",
                    (prefix, prefix),
                ).fetchall()
                gone = [(int(i),) for i, p in rows if p not in keep]
                if gone:
                    self._conn.executemany(f"DELETE FROM {table} WHERE id = ?", gone)
                    deleted += len(gone)
        if deleted:
            logger.info("pruned %d cache rows for files missing under %s", deleted, root)
        return deleted

    def stats(self) -> CacheStats:
        with self._lock:
            c = self._conn
            n_images = c.execute(
                "SELECT COUNT(*) FROM images WHERE fingerprint = ?", (self._fp,)
            ).fetchone()[0]
            n_errors = c.execute(
                "SELECT COUNT(*) FROM images WHERE fingerprint = ? AND status = 'error'",
                (self._fp,),
            ).fetchone()[0]
            n_faces = c.execute(
                "SELECT COUNT(*) FROM faces JOIN images ON images.id = faces.image_id "
                "WHERE images.fingerprint = ?",
                (self._fp,),
            ).fetchone()[0]
            n_refs = c.execute(
                "SELECT COUNT(*) FROM refs WHERE fingerprint = ?", (self._fp,)
            ).fetchone()[0]
            n_stale = (
                c.execute(
                    "SELECT COUNT(*) FROM images WHERE fingerprint != ?", (self._fp,)
                ).fetchone()[0]
                + c.execute(
                    "SELECT COUNT(*) FROM refs WHERE fingerprint != ?", (self._fp,)
                ).fetchone()[0]
            )
        size = 0
        if str(self._path) != ":memory:":
            for suffix in ("", "-wal", "-shm"):
                p = Path(str(self._path) + suffix)
                if p.exists():
                    size += p.stat().st_size
        return CacheStats(
            path=self._path,
            size_bytes=size,
            model_fingerprint=self._fp,
            n_images=int(n_images),
            n_faces=int(n_faces),
            n_errors=int(n_errors),
            n_refs=int(n_refs),
            n_stale_rows=int(n_stale),
        )

    def clear(self) -> None:
        with self._lock:
            with self._txn():
                self._conn.execute("DELETE FROM faces")
                self._conn.execute("DELETE FROM images")
                self._conn.execute("DELETE FROM refs")
                # Other people's Drive file names are personal data too (ADR-025).
                self._conn.execute("DELETE FROM drive_items")
                self._conn.execute("DELETE FROM drive_roots")
            self._conn.execute("VACUUM")

    # ----------------------------------------------------------------------------- drive

    def put_drive_items(
        self, root: DriveRoot, items: Sequence[DriveItem], listing: ListingResult
    ) -> None:
        """Upsert the root row and every item (DriveIndexProtocol, DESIGN §6). Never deletes."""
        if root.kind not in (LinkKind.FOLDER, LinkKind.FILE):
            raise ValueError(f"a resolved Drive root must be a folder or a file, not {root.kind}")
        for item in items:
            if item.root_id != root.root_id:
                raise ValueError(f"Drive item {item.file_id} belongs to another root")
        now = time.time()
        lid = listing.listing_id
        complete_lid = lid if listing.complete else None
        complete_at = now if listing.complete else None
        with self._lock, self._txn():
            c = self._conn
            row = c.execute(
                "SELECT link_ids FROM drive_roots WHERE root_id = ?", (root.root_id,)
            ).fetchone()
            link_ids = set(str(row[0]).split()) if row is not None else set()
            if root.link_id and root.link_id != root.root_id:
                link_ids.add(root.link_id)
            c.execute(
                f"INSERT INTO drive_roots ({_DRIVE_ROOT_COLS}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (root_id) DO UPDATE SET kind = excluded.kind, "
                "name = excluded.name, dir_name = excluded.dir_name, "
                "resource_key = excluded.resource_key, url = excluded.url, "
                "link_ids = excluded.link_ids, drive_id = excluded.drive_id, "
                "last_listing_id = excluded.last_listing_id, "
                "last_listed_at = excluded.last_listed_at, "
                "last_complete_listing_id = "
                "COALESCE(excluded.last_complete_listing_id, last_complete_listing_id), "
                "last_complete_listing_at = "
                "COALESCE(excluded.last_complete_listing_at, last_complete_listing_at)",
                (
                    root.root_id,
                    str(root.kind),
                    root.name,
                    root.dir_name,
                    root.resource_key,
                    root.url,
                    " ".join(sorted(link_ids)),
                    root.drive_id,
                    lid,
                    now,
                    complete_lid,
                    complete_at,
                ),
            )
            c.executemany(
                "INSERT INTO drive_items (root_id, file_id, source_id, name, drive_path, "
                "rel_path, mime_type, size, md5, modified_time, version_key, resource_key, "
                "web_link, skip_reason, listing_id, complete_listing_id, seen_at, "
                "img_width, img_height, img_rotation) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (root_id, file_id) DO UPDATE SET "
                "source_id = excluded.source_id, name = excluded.name, "
                "drive_path = excluded.drive_path, rel_path = excluded.rel_path, "
                "mime_type = excluded.mime_type, size = excluded.size, md5 = excluded.md5, "
                "modified_time = excluded.modified_time, version_key = excluded.version_key, "
                "resource_key = excluded.resource_key, web_link = excluded.web_link, "
                "skip_reason = excluded.skip_reason, listing_id = excluded.listing_id, "
                "complete_listing_id = "
                "COALESCE(excluded.complete_listing_id, complete_listing_id), "
                "seen_at = excluded.seen_at, img_width = excluded.img_width, "
                "img_height = excluded.img_height, img_rotation = excluded.img_rotation",
                [
                    (
                        root.root_id,
                        it.file_id,
                        it.source_id,
                        it.name,
                        it.drive_path,
                        it.rel_path,
                        it.mime_type,
                        int(it.size),
                        it.md5,
                        it.modified_time,
                        it.version_key,
                        it.resource_key,
                        it.web_link,
                        None if it.skip_reason is None else str(it.skip_reason),
                        lid,
                        complete_lid,
                        now,
                        it.width,
                        it.height,
                        it.rotation,
                    )
                    for it in items
                ],
            )

    def load_drive_root(self, root_id: str) -> CachedDriveRoot | None:
        """By ``root_id``, else by a link id recorded in ``link_ids`` (lowest root_id wins)."""
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_DRIVE_ROOT_COLS} FROM drive_roots WHERE root_id = ?", (root_id,)
            ).fetchone()
            by_link = row is None
            if by_link:
                row = self._conn.execute(
                    f"SELECT {_DRIVE_ROOT_COLS} FROM drive_roots "
                    "WHERE instr(' ' || link_ids || ' ', ' ' || ? || ' ') > 0 "
                    "ORDER BY root_id LIMIT 1",
                    (root_id,),
                ).fetchone()
        if row is None:
            return None
        (rid, kind, name, dir_name, rkey, url, link_ids, drive_id, lid, lat, clid, clat) = row
        links = sorted(str(link_ids).split())
        link_id = root_id if by_link else (links[0] if links else None)
        return CachedDriveRoot(
            root=DriveRoot(
                root_id=str(rid),
                kind=LinkKind(kind),
                name=str(name),
                dir_name=str(dir_name),
                resource_key=rkey,
                url=str(url),
                drive_id=drive_id,
                link_id=link_id,
            ),
            last_listing_id=lid,
            last_listed_at=None if lat is None else float(lat),
            last_complete_listing_id=clid,
            last_complete_listing_at=None if clat is None else float(clat),
        )

    def load_drive_items(self, root_id: str) -> list[DriveItem]:
        """Merged offline view (DESIGN §6): rows of the last listing plus rows of the last
        complete listing, one per file id; on a casefold ``rel_path`` collision between two
        files the last-listing row wins. Sorted by ``rel_path``. [] for an unknown root."""
        with self._lock, self._txn("DEFERRED"):
            root = self._conn.execute(
                "SELECT last_listing_id, last_complete_listing_id FROM drive_roots "
                "WHERE root_id = ?",
                (root_id,),
            ).fetchone()
            if root is None:
                return []
            last_lid, complete_lid = root
            rows = self._conn.execute(
                f"SELECT {_DRIVE_ITEM_COLS} FROM drive_items WHERE root_id = ? "
                "AND (listing_id = ? OR complete_listing_id = ?)",
                (root_id, last_lid, complete_lid),
            ).fetchall()
        # Last-listing rows first, so they claim their rel_path before older-only rows.
        rows.sort(key=lambda r: (r[12] != last_lid, str(r[4]), str(r[0])))
        taken: set[str] = set()
        out: list[DriveItem] = []
        for row in rows:
            fid, rid, name, dpath, rel, mime, size, md5, mtime, rkey, link, skip, _lid = row[:13]
            width, height, rotation = row[13:16]
            key = _casefold_key(str(rel))
            if key in taken:
                continue
            taken.add(key)
            out.append(
                DriveItem(
                    file_id=str(fid),
                    root_id=str(rid),
                    name=str(name),
                    drive_path=str(dpath),
                    rel_path=str(rel),
                    mime_type=str(mime),
                    size=int(size),
                    md5=md5,
                    modified_time=str(mtime),
                    resource_key=rkey,
                    web_link=str(link),
                    skip_reason=None if skip is None else SkipReason(skip),
                    width=None if width is None else int(width),
                    height=None if height is None else int(height),
                    rotation=None if rotation is None else int(rotation),
                )
            )
        out.sort(key=lambda it: (it.rel_path, it.file_id))
        return out

    def prune_drive_root(self, root_id: str, present_ids: Collection[str]) -> int:
        """Call only after a complete listing (DriveIndexProtocol). ``present_ids`` are file ids
        (``drive:<id>`` source ids are accepted too). Returns image rows deleted."""
        if not present_ids:
            logger.warning("no Drive items listed for root %s; Drive cache prune skipped", root_id)
            return 0
        keep = {file_id_of(i) if is_drive_source_id(i) else i for i in present_ids}
        deleted = 0
        with self._lock, self._txn():
            c = self._conn
            listed = c.execute(
                "SELECT file_id FROM drive_items WHERE root_id = ?", (root_id,)
            ).fetchall()
            gone = [str(r[0]) for r in listed if str(r[0]) not in keep]
            if gone:
                c.executemany(
                    "DELETE FROM drive_items WHERE root_id = ? AND file_id = ?",
                    [(root_id, f) for f in gone],
                )
            for fid in gone:
                sid = drive_source_id(fid)
                still = c.execute(
                    "SELECT 1 FROM drive_items WHERE source_id = ? LIMIT 1", (sid,)
                ).fetchone()
                if still is None:
                    cur = c.execute("DELETE FROM images WHERE abs_path = ?", (sid,))
                    deleted += max(0, cur.rowcount)
        if deleted:
            logger.info("pruned %d cache rows for Drive files no longer listed", deleted)
        return deleted

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error as exc:  # pragma: no cover - best effort
                logger.debug("wal_checkpoint failed: %s", exc)
            self._conn.close()


def _empty_matrix(
    records: tuple[ImageRecord, ...],
    indexed: np.ndarray,
    n_faces: np.ndarray,
    errors: tuple[str | None, ...],
) -> FaceMatrix:
    return FaceMatrix(
        records=records,
        indexed=indexed,
        n_faces=n_faces,
        errors=errors if errors else tuple(None for _ in records),
        embeddings=np.zeros((0, EMBEDDING_DIM), dtype=np.float32),
        face_image=np.zeros(0, dtype=np.int32),
        bboxes=np.zeros((0, 4), dtype=np.float32),
        min_side=np.zeros(0, dtype=np.float32),
        det_scores=np.zeros(0, dtype=np.float32),
    )
