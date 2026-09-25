"""SQLite (WAL) face cache keyed by (abs_path, size, mtime_ns, model_fingerprint). DESIGN §3."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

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

_WANT_DDL = (
    "CREATE TEMP TABLE IF NOT EXISTS want ("
    "pos INTEGER PRIMARY KEY, abs_path TEXT NOT NULL, size INTEGER NOT NULL, "
    "mtime_ns INTEGER NOT NULL)"
)

# Join condition for a fresh row (§3.4); '?' is the current fingerprint.
_JOIN_IMAGES = (
    "JOIN images ON images.abs_path = want.abs_path AND images.fingerprint = ? "
    "AND images.size = want.size AND images.mtime_ns = want.mtime_ns"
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
            "INSERT INTO want (pos, abs_path, size, mtime_ns) VALUES (?, ?, ?, ?)",
            [(i, _rec_key(r), r.size, r.mtime_ns) for i, r in enumerate(records)],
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
                    "INSERT INTO images (abs_path, rel_path, size, mtime_ns, fingerprint, status, "
                    "width, height, n_faces, error, scanned_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        key,
                        rec.rel_path,
                        rec.size,
                        rec.mtime_ns,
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
            self._conn.execute("VACUUM")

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
