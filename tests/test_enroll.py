"""enroll.py with FakeEngine: face choice, quality rules, flip rows, consistency (DESIGN §7)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    OTHER_A,
    OWNER,
    FakeEngine,
    FakeIdentity,
    identity_for_seed,
    near,
    record_for,
    unit_vector,
)

from photos_search import enroll
from photos_search.enroll import EnrollmentError, build_gallery, enroll_ref, enroll_refs
from photos_search.imageio import decode_image
from photos_search.types import (
    DecodedImage,
    DecodeFailure,
    Gallery,
    ImageRecord,
    RefFace,
)


def test_constants() -> None:
    assert enroll.REF_MIN_DET_SCORE == 0.6
    assert enroll.REF_MIN_FACE_PX == 80.0
    assert enroll.CONSISTENCY_MIN_SIM == 0.30
    assert enroll.AMBIGUOUS_AREA_RATIO == 0.5
    assert issubclass(EnrollmentError, ValueError)


def decoded_from_array(
    faces, size=(400, 300), scale: float = 1.0, rel: str = "r.png"
) -> DecodedImage:
    """A DecodedImage built directly (``size`` is the decoded size; original = size / scale)."""
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for rgb, (x1, y1, x2, y2) in faces:
        img[y1:y2, x1:x2] = rgb[::-1]
    rec = ImageRecord(Path("/refs") / rel, rel, 1, 1)
    return DecodedImage(
        record=rec,
        image=img,
        scale=scale,
        orig_width=round(w / scale),
        orig_height=round(h / scale),
    )


# --- enroll_ref -------------------------------------------------------------------------------


def test_largest_face_chosen(fake_engine: FakeEngine) -> None:
    d = decoded_from_array([(OTHER_A, (10, 10, 110, 110)), (OWNER, (200, 50, 350, 200))])
    ref = enroll_ref(fake_engine, d)
    assert isinstance(ref, RefFace)
    assert ref.n_faces == 2
    assert ref.error is None
    assert ref.bbox == pytest.approx((200, 50, 350, 200))
    assert ref.face_px == pytest.approx(150)
    assert ref.embedding is not None
    np.testing.assert_allclose(ref.embedding, fake_engine.identities[OWNER].embedding, atol=1e-6)
    assert ref.quality_ok
    assert ref.usable
    # 100^2 / 150^2 = 0.44 < 0.5 → not ambiguous.
    assert not any("ambiguous" in w for w in ref.warnings)


def test_largest_by_area_not_by_det_score() -> None:
    engine = FakeEngine.with_colors(
        {OWNER: identity_for_seed(1, det_score=0.7), OTHER_A: identity_for_seed(2, det_score=0.99)}
    )
    d = decoded_from_array([(OTHER_A, (10, 10, 100, 100)), (OWNER, (150, 10, 390, 250))])
    ref = enroll_ref(engine, d)
    assert ref.embedding is not None
    np.testing.assert_allclose(ref.embedding, engine.identities[OWNER].embedding, atol=1e-6)
    assert ref.det_score == pytest.approx(0.7)


def test_ambiguous_warning(fake_engine: FakeEngine) -> None:
    d = decoded_from_array([(OTHER_A, (10, 10, 130, 130)), (OWNER, (200, 50, 350, 200))])
    ref = enroll_ref(fake_engine, d)  # 120^2 / 150^2 = 0.64 >= 0.5
    assert "ambiguous: several large faces" in ref.warnings
    assert ref.quality_ok  # a warning only


def test_original_coordinates_with_scale(fake_engine: FakeEngine) -> None:
    d = decoded_from_array([(OWNER, (50, 50, 110, 110))], scale=0.5)
    ref = enroll_ref(fake_engine, d)
    assert ref.bbox == pytest.approx((100, 100, 220, 220))
    assert ref.face_px == pytest.approx(120)  # 60 decoded px → 120 original px ≥ 80
    assert ref.quality_ok


def test_low_det_score_excluded() -> None:
    engine = FakeEngine.with_colors({OWNER: identity_for_seed(1, det_score=0.5)})
    ref = enroll_ref(engine, decoded_from_array([(OWNER, (50, 50, 250, 250))]))
    assert ref.embedding is not None  # still embedded and stored
    assert not ref.quality_ok
    assert not ref.usable
    assert ref.warnings


def test_small_face_excluded(fake_engine: FakeEngine) -> None:
    ref = enroll_ref(fake_engine, decoded_from_array([(OWNER, (50, 50, 110, 250))]))  # 60 px
    assert ref.face_px == pytest.approx(60)
    assert not ref.quality_ok
    assert not ref.usable
    assert ref.warnings


def test_quality_boundaries_inclusive() -> None:
    engine = FakeEngine.with_colors({OWNER: identity_for_seed(1, det_score=0.6)})
    ref = enroll_ref(engine, decoded_from_array([(OWNER, (50, 50, 130, 130))]))  # 80 px
    assert ref.face_px == pytest.approx(80)
    assert ref.quality_ok
    assert ref.usable


def test_zero_faces(fake_engine: FakeEngine) -> None:
    ref = enroll_ref(fake_engine, decoded_from_array([]))
    assert ref.n_faces == 0
    assert ref.error == "no face detected"
    assert ref.embedding is None
    assert ref.flip_embedding is None
    assert ref.bbox is None
    assert ref.det_score == 0.0
    assert ref.face_px == 0.0
    assert not ref.usable


def test_decode_failure() -> None:
    engine = FakeEngine.with_colors()
    rec = ImageRecord(Path("/refs/x.jpg"), "x.jpg", 0, 0)
    ref = enroll_ref(engine, DecodeFailure(record=rec, error="UnidentifiedImageError: x"))
    assert ref.record == rec
    assert ref.error
    assert ref.n_faces == 0
    assert ref.embedding is None
    assert not ref.usable
    assert engine.detect_calls == 0


def test_flip_embedding_in_one_embed_call(fake_engine: FakeEngine) -> None:
    ref = enroll_ref(fake_engine, decoded_from_array([(OWNER, (50, 50, 250, 250))]))
    assert fake_engine.embed_calls == [2]
    ident = fake_engine.identities[OWNER]
    assert ref.flip_embedding is not None
    np.testing.assert_allclose(ref.flip_embedding, ident.flip_embedding, atol=1e-6)
    np.testing.assert_allclose(ref.embedding, ident.embedding, atol=1e-6)  # type: ignore[arg-type]


def test_enroll_refs_from_files(
    tmp_path: Path, image_factory: Callable[..., Path], fake_engine: FakeEngine
) -> None:
    refs_root = tmp_path / "refs"
    paths = [
        image_factory("b.png", [(OWNER, (40, 40, 200, 200))], root=refs_root),
        image_factory("a.png", [], root=refs_root),
        image_factory("c.jpg", [(OWNER, (20, 20, 180, 180))], root=refs_root),
    ]
    records = [record_for(p, refs_root) for p in paths]
    refs = enroll_refs(fake_engine, records, max_side=1920)
    assert [r.record for r in refs] == records  # input order
    assert refs[0].usable and refs[2].usable
    assert refs[1].error == "no face detected"
    assert isinstance(decode_image(records[0], 1920), DecodedImage)


# --- build_gallery ----------------------------------------------------------------------------


def make_ref(rel: str, emb: np.ndarray | None, *, usable: bool = True, flip=None) -> RefFace:
    return RefFace(
        record=ImageRecord(Path("/refs") / rel, rel, 1, 1),
        n_faces=1 if emb is not None else 0,
        bbox=(0.0, 0.0, 100.0, 100.0) if emb is not None else None,
        det_score=0.9 if usable else 0.3,
        face_px=100.0 if emb is not None else 0.0,
        embedding=emb,
        flip_embedding=(flip if flip is not None else (None if emb is None else near(emb, 0.9, 7))),
        quality_ok=usable and emb is not None,
        error=None if emb is not None else "no face detected",
    )


def test_gallery_sorted_and_rows() -> None:
    base = unit_vector(1)
    refs = [
        make_ref("c.jpg", near(base, 0.7, 3)),
        make_ref("b.jpg", near(base, 0.7, 2), usable=False),
        make_ref("a.jpg", near(base, 0.7, 1)),
        make_ref("d.jpg", None),
    ]
    g = build_gallery(refs, flip_augment=False)
    assert isinstance(g, Gallery)
    assert [r.record.rel_path for r in g.refs] == ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    assert g.n_usable == 2
    assert g.embeddings.shape == (2, 512)
    assert g.embeddings.dtype == np.float32
    assert g.ref_index.tolist() == [0, 2]
    np.testing.assert_allclose(g.embeddings[0], g.refs[0].embedding, atol=1e-6)  # type: ignore[arg-type]
    np.testing.assert_allclose(g.embeddings[1], g.refs[2].embedding, atol=1e-6)  # type: ignore[arg-type]
    assert g.flip_augment is False


def test_flip_augment_doubles_rows() -> None:
    base = unit_vector(1)
    refs = [make_ref(f"{c}.jpg", near(base, 0.7, i)) for i, c in enumerate("abc")]
    plain = build_gallery(refs, flip_augment=False)
    flipped = build_gallery(refs, flip_augment=True)
    assert plain.embeddings.shape == (3, 512)
    assert flipped.embeddings.shape == (6, 512)
    assert flipped.flip_augment is True
    assert flipped.ref_index.tolist() == [0, 1, 2, 0, 1, 2]
    np.testing.assert_allclose(flipped.embeddings[:3], plain.embeddings, atol=1e-6)
    for k in range(3):
        np.testing.assert_allclose(
            flipped.embeddings[3 + k],
            flipped.refs[k].flip_embedding,  # type: ignore[arg-type]
            atol=1e-6,
        )
    # pairwise is over non-flipped usable refs only.
    assert flipped.pairwise.shape == (3, 3)


def test_pairwise_and_mean_sim() -> None:
    e = [unit_vector(1)]
    e.append(near(e[0], 0.8, 2))
    e.append(near(e[0], 0.6, 3))
    refs = [make_ref(f"{c}.jpg", v) for c, v in zip("abc", e, strict=True)]
    refs.append(make_ref("z.jpg", None))
    g = build_gallery(refs, flip_augment=False)
    E = np.stack(e).astype(np.float64)
    P = E @ E.T
    np.testing.assert_allclose(g.pairwise, P, atol=1e-5)
    assert len(g.mean_sim) == 4
    for k in range(3):
        exp = (P[k].sum() - P[k, k]) / 2
        assert g.mean_sim[k] == pytest.approx(exp, abs=1e-5)
    assert g.mean_sim[3] is None


def test_consistency_warning_for_outlier() -> None:
    base = unit_vector(1)
    refs = [
        make_ref("a.jpg", near(base, 0.9, 2)),
        make_ref("b.jpg", near(base, 0.9, 3)),
        make_ref("stranger.jpg", unit_vector(999)),
    ]
    g = build_gallery(refs, flip_augment=False)
    assert g.n_usable == 3  # the outlier stays in the gallery
    assert g.embeddings.shape[0] == 3
    warns = [w for w in g.warnings if "stranger.jpg" in w]
    assert len(warns) == 1
    assert "may be a different person" in warns[0]
    assert not any("a.jpg" in w and "different person" in w for w in g.warnings)


def test_no_consistency_check_with_one_usable() -> None:
    refs = [make_ref("a.jpg", unit_vector(1)), make_ref("b.jpg", unit_vector(2), usable=False)]
    g = build_gallery(refs, flip_augment=False)
    assert g.n_usable == 1
    assert any("only 1 usable ref" in w for w in g.warnings)
    assert not any("different person" in w for w in g.warnings)


def test_zero_usable_raises() -> None:
    with pytest.raises(EnrollmentError):
        build_gallery(
            [make_ref("a.jpg", None), make_ref("b.jpg", unit_vector(1), usable=False)],
            flip_augment=False,
        )
    with pytest.raises(EnrollmentError):
        build_gallery([], flip_augment=True)


def test_enroll_then_gallery_end_to_end(fake_engine: FakeEngine) -> None:
    other = FakeIdentity(near(fake_engine.identities[OWNER].embedding, 0.7, 5), unit_vector(6))
    engine = FakeEngine.with_colors({OWNER: fake_engine.identities[OWNER], OTHER_A: other})
    r1 = enroll_ref(engine, decoded_from_array([(OWNER, (50, 50, 250, 250))], rel="1.png"))
    r2 = enroll_ref(engine, decoded_from_array([(OTHER_A, (50, 50, 250, 250))], rel="2.png"))
    g = build_gallery([r1, r2], flip_augment=True)
    assert g.embeddings.shape == (4, 512)
    assert g.pairwise[0, 1] == pytest.approx(0.7, abs=1e-4)
    assert not any("different person" in w for w in g.warnings)
