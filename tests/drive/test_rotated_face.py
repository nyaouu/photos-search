"""Rule ``rotated_face`` and ``FaceIndex.load_face_rolls`` (docs/tiered/PARITY.md: a thumbnail
served without EXIF rotation hid a match until this rule existed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from photos_search.index import FaceIndex
from photos_search.sources.base import DriveSettings
from photos_search.sources.tiers import escalations
from photos_search.types import Face, ImageFaces, ImageRecord

from .test_tiers import DET, MIN_PX, RV, SETTINGS, TH, F, gallery, item, matrix


def _esc(rows: list[list[F]], rolls: list[float] | None, settings: DriveSettings = SETTINGS):
    its = [item(f"r{i}") for i in range(len(rows))]
    out = escalations(
        its,
        matrix(rows),
        gallery(),
        settings,
        threshold=TH,
        review_threshold=RV,
        min_face_px=MIN_PX,
        det_thresh=DET,
        max_side=1920,
        rolls=None if rolls is None else np.array(rolls, dtype=np.float32),
    )
    return [None if it.source_id not in out else out[it.source_id].reason for it in its]


def test_upside_down_decision_face_escalates() -> None:
    assert _esc([[F(0.01)]], [177.0]) == ["rotated_face"]


@pytest.mark.parametrize("roll", [0.0, 33.0, -44.9])
def test_upright_faces_do_not(roll: float) -> None:
    assert _esc([[F(0.01)]], [roll]) == [None]


def test_sideways_face_escalates_and_off_switch() -> None:
    assert _esc([[F(0.01)]], [-90.0]) == ["rotated_face"]
    off = DriveSettings(thumb_size=1600, escalate_face_roll_deg=0.0)
    assert _esc([[F(0.01)]], [-90.0], off) == [None]


def test_shadow_faces_are_ignored_and_rolls_optional() -> None:
    assert _esc([[F(0.01, det=0.35)]], [177.0]) == [None]
    assert _esc([[F(0.01)]], None) == [None]


def test_match_still_wins_first() -> None:
    assert _esc([[F(0.9)]], [177.0]) == ["match"]


def test_rolls_length_must_match_faces() -> None:
    with pytest.raises(ValueError, match="rolls"):
        _esc([[F(0.01), F(0.02)]], [0.0])


def _face(kps: list[list[float]]) -> Face:
    emb = np.zeros(512, dtype=np.float32)
    emb[0] = 1.0
    return Face((0, 0, 100, 100), np.array(kps, dtype=np.float32), 0.9, emb)


def test_load_face_rolls_matches_face_order(tmp_path: Path) -> None:
    upright = [[30, 40], [70, 40], [50, 60], [35, 80], [65, 80]]
    upside = [[70, 60], [30, 60], [50, 40], [65, 20], [35, 20]]
    upside_swapped = [[30, 60], [70, 60], [50, 40], [35, 20], [65, 20]]  # labels mirrored
    sideways = [[40, 70], [40, 30], [60, 50], [80, 65], [80, 35]]
    rec_a = ImageRecord(Path("drive:1aaaaaaaaaaa"), "drive/r/a.jpg", 1, 0, "k")
    rec_b = ImageRecord(Path("drive:1bbbbbbbbbbb"), "drive/r/b.jpg", 1, 0, "k")
    with FaceIndex(tmp_path / "c.sqlite3", "fp") as idx:
        idx.put_many(
            [
                ImageFaces(rec_b, (_face(sideways),), 100, 100),
                ImageFaces(rec_a, (_face(upright), _face(upside), _face(upside_swapped)), 1, 1),
            ]
        )
        rolls = idx.load_face_rolls([rec_a, rec_b])
        assert len(rolls) == idx.load_face_matrix([rec_a, rec_b]).embeddings.shape[0] == 4
        assert abs(rolls[0]) < 1
        assert abs(abs(rolls[1]) - 180) < 1 and abs(abs(rolls[2]) - 180) < 1
        assert abs(abs(rolls[3]) - 90) < 1
        assert len(idx.load_face_rolls([])) == 0
