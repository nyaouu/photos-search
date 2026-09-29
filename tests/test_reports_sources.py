"""export.write_reports(sources=...): local reports stay byte-identical; Drive adds columns.

docs/drive/DESIGN.md §12, ADR-027. The golden bytes were produced by the main-branch
``export.write_reports`` (before the ``sources`` keyword existed) for ``RESULTS`` below.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from photos_search.export import write_reports
from photos_search.matcher import NOT_INDEXED_ERROR
from photos_search.sources.base import (
    SOURCE_REPORT_COLUMNS,
    TIER_REPORT_COLUMNS,
    ReportSources,
    ReportSourceSummary,
    SourceKind,
    SourceRowInfo,
)
from photos_search.types import REPORT_COLUMNS, ImageResult, MatchStatus

S = MatchStatus
R = Path("/abs/inputs")
FP = "0123456789abcdef"
SETTINGS = {"threshold": 0.42, "review_threshold": 0.35, "min_face_px": 40, "flip_augment": True}

RESULTS = [
    ImageResult("z/last.jpg", R / "z/last.jpg", S.NO_FACE, None, 0, None),
    ImageResult(
        'a/b, "q".png', R / 'a/b, "q".png', S.MATCH, 0.712345678, 3, (10.4, 20.5, 110.6, 140.49)
    ),
    ImageResult("ทริป/ภาพ.heic", R / "ทริป/ภาพ.heic", S.REVIEW, 0.3, 1, (1.0, 2.0, 3.0, 4.0)),
    ImageResult("m/no.webp", R / "m/no.webp", S.NO_MATCH, 0.1, 2, (0.0, 0.0, 50.0, 50.0)),
    ImageResult("broken.jpg", R / "broken.jpg", S.ERROR, None, 0, None, "ValueError: empty file"),
    ImageResult("new.jpg", R / "new.jpg", S.ERROR, None, 0, None, NOT_INDEXED_ERROR),
]

GOLDEN_CSV = (
    "path,status,best_score,n_faces,best_bbox,error\n"
    '"a/b, ""q"".png",match,0.7123,3,"10,20,111,140",\n'
    "broken.jpg,error,,0,,ValueError: empty file\n"
    'm/no.webp,no_match,0.1,2,"0,0,50,50",\n'
    "new.jpg,error,,0,,not indexed; run 'photos-search scan'\n"
    "z/last.jpg,no_face,,0,,\n"
    'ทริป/ภาพ.heic,review,0.3,1,"1,2,3,4",\n'
)
GOLDEN_CSV_SHA256 = "91d999a075b5d3fbe1bcdc08fd5555f06dccaac34cc3463cb3b323d6fae7548d"
GOLDEN_JSON_SHA256 = "01a6ea3501a28c9071414fe679ad7c6df46c777d33c0765b34f1c8212366adc1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("order", ["as_given", "reversed"])
def test_sources_none_is_byte_identical_to_main(tmp_path: Path, order: str) -> None:
    results = RESULTS if order == "as_given" else RESULTS[::-1]
    csv_path, json_path = write_reports(
        results, tmp_path, model_fingerprint=FP, settings_summary=SETTINGS
    )
    assert csv_path.read_text(encoding="utf-8") == GOLDEN_CSV
    assert sha256(csv_path) == GOLDEN_CSV_SHA256
    assert sha256(json_path) == GOLDEN_JSON_SHA256
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    assert list(doc) == ["version", "model_fingerprint", "settings", "summary", "results"]
    assert list(doc["results"][0]) == list(REPORT_COLUMNS)
    # The explicit default is the same call.
    write_reports(RESULTS, tmp_path, model_fingerprint=FP, settings_summary=SETTINGS, sources=None)
    assert sha256(csv_path) == GOLDEN_CSV_SHA256
    assert sha256(json_path) == GOLDEN_JSON_SHA256
    assert sorted(p.name for p in tmp_path.iterdir()) == ["report.csv", "report.json"]


# --- with sources -----------------------------------------------------------------------------

D1 = "1FileAAAAAAAA"
D2 = "1FileBBBBBBBB"
D3 = "1FileCCCCCCCC"
ROOT = "1RootFolderAAAA"
PFX = "drive/Trip__1RootFol"


def drive_result(fid: str, rel: str, status: MatchStatus, **kw: object) -> ImageResult:
    return ImageResult(
        rel_path=rel,
        abs_path=Path(f"drive:{fid}"),
        status=status,
        best_score=kw.get("score"),  # type: ignore[arg-type]
        n_faces=int(kw.get("n", 0)),  # type: ignore[arg-type]
        best_bbox=kw.get("bbox"),  # type: ignore[arg-type]
        error=kw.get("error"),  # type: ignore[arg-type]
    )


def mixed() -> tuple[list[ImageResult], ReportSources]:
    # A local folder literally named 'drive/' can share a rel_path with a Drive item.
    local = [
        *RESULTS[:3],
        ImageResult(f"{PFX}/a.jpg", R / f"{PFX}/a.jpg", S.NO_FACE, None, 0, None),
    ]
    drive = [
        drive_result(D1, f"{PFX}/a.jpg", S.MATCH, score=0.9, n=1, bbox=(1.0, 1.0, 9.0, 9.0)),
        drive_result(D2, f"{PFX}/sub/b.jpg", S.ERROR, error=NOT_INDEXED_ERROR),
        drive_result(D3, f"{PFX}/big.jpg", S.ERROR, error="too large"),
        drive_result("1FileDDDDDDDD", f"{PFX}/bad.png", S.ERROR, error="OSError: truncated"),
    ]
    rows = {
        f"drive:{D1}": SourceRowInfo(SourceKind.DRIVE, f"drive:{D1}", f"https://x/{D1}"),
        f"drive:{D2}": SourceRowInfo(
            SourceKind.DRIVE,
            f"drive:{D2}",
            f"https://x/{D2}",
            error_reason="download_quota_exceeded",
            error="Google's download quota for this file is exceeded",
        ),
        f"drive:{D3}": SourceRowInfo(
            SourceKind.DRIVE,
            f"drive:{D3}",
            "",
            error_reason="too_large",
            error="the file is larger than the per-file download limit",
        ),
        "drive:1FileDDDDDDDD": SourceRowInfo(SourceKind.DRIVE, "drive:1FileDDDDDDDD"),
    }
    summaries = (
        ReportSourceSummary(SourceKind.LOCAL, str(R), n_images=4),
        ReportSourceSummary(
            SourceKind.DRIVE,
            "Trip",
            root_id=ROOT,
            url=f"https://drive.google.com/drive/folders/{ROOT}",
            complete=False,
            n_images=4,
            skipped={"not_image": 7, "google_native": 3},
            errors=("1 folder error",),
        ),
    )
    return [*drive[::-1], *local], ReportSources(summaries=summaries, rows=rows)


def test_sources_add_columns_rows_and_json_keys(tmp_path: Path) -> None:
    results, sources = mixed()
    csv_path, json_path = write_reports(
        results, tmp_path, model_fingerprint=FP, settings_summary=SETTINGS, sources=sources
    )
    table = list(csv.reader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
    header, body = table[0], table[1:]
    assert tuple(header) == (*REPORT_COLUMNS, *SOURCE_REPORT_COLUMNS, *TIER_REPORT_COLUMNS)
    assert header[-6:] == [
        "source_kind",
        "source_id",
        "web_link",
        "error_reason",
        "analysis_tier",
        "deferred_reason",
    ]
    got = [(r[0], r[6], r[7]) for r in body]
    assert got == [
        ('a/b, "q".png', "local", str(R / 'a/b, "q".png')),
        (f"{PFX}/a.jpg", "local", str(R / f"{PFX}/a.jpg")),  # same rel_path: local first
        (f"{PFX}/a.jpg", "drive", f"drive:{D1}"),
        (f"{PFX}/bad.png", "drive", "drive:1FileDDDDDDDD"),
        (f"{PFX}/big.jpg", "drive", f"drive:{D3}"),
        (f"{PFX}/sub/b.jpg", "drive", f"drive:{D2}"),
        ("z/last.jpg", "local", str(R / "z/last.jpg")),
        ("ทริป/ภาพ.heic", "local", str(R / "ทริป/ภาพ.heic")),
    ]
    by_id = {r[7]: dict(zip(header, r, strict=True)) for r in body}
    assert by_id[f"drive:{D1}"]["web_link"] == f"https://x/{D1}"
    assert by_id[f"drive:{D1}"]["error_reason"] == ""
    assert by_id[f"drive:{D1}"]["best_bbox"] == "1,1,9,9"
    b = by_id[f"drive:{D2}"]
    assert (b["status"], b["error_reason"]) == ("error", "download_quota_exceeded")
    assert b["error"] == "Google's download quota for this file is exceeded"  # replaced
    assert by_id[f"drive:{D3}"]["error_reason"] == "too_large"
    assert by_id["drive:1FileDDDDDDDD"]["error_reason"] == "decode_failed"  # derived
    assert by_id["drive:1FileDDDDDDDD"]["error"] == "OSError: truncated"  # kept
    assert by_id[str(R / "z/last.jpg")]["error_reason"] == ""
    assert by_id[str(R / "z/last.jpg")]["web_link"] == ""

    doc = json.loads(json_path.read_text(encoding="utf-8"))
    assert list(doc) == [
        "version",
        "model_fingerprint",
        "settings",
        "summary",
        "sources",
        "results",
    ]
    assert doc["version"] == 1
    assert doc["summary"]["total"] == len(results) == 8
    assert doc["summary"]["error"] == 3
    assert doc["sources"] == [
        {"kind": "local", "label": str(R), "complete": True, "n_images": 4},
        {
            "kind": "drive",
            "label": "Trip",
            "root_id": ROOT,
            "url": f"https://drive.google.com/drive/folders/{ROOT}",
            "complete": False,
            "from_cache": False,
            "n_images": 4,
            "skipped": {"google_native": 3, "not_image": 7},
            "errors": ["1 folder error"],
            "tiers": {},  # appended by ADR-041
            "complete_analysis": {"analysed": 0, "listed": 4},
        },
    ]
    assert list(doc["sources"][1]["skipped"]) == ["google_native", "not_image"]
    assert list(doc["results"][0]) == [
        *REPORT_COLUMNS,
        *SOURCE_REPORT_COLUMNS,
        *TIER_REPORT_COLUMNS,
    ]
    assert [r["path"] for r in doc["results"]] == [r[0] for r in body]


def test_sources_reports_are_deterministic(tmp_path: Path) -> None:
    results, sources = mixed()
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    write_reports(results, a, model_fingerprint=FP, settings_summary=SETTINGS, sources=sources)
    write_reports(
        results[::-1], b, model_fingerprint=FP, settings_summary=SETTINGS, sources=sources
    )
    for name in ("report.csv", "report.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_local_rows_derive_error_reason(tmp_path: Path) -> None:
    sources = ReportSources(
        summaries=(ReportSourceSummary(SourceKind.LOCAL, str(R), n_images=len(RESULTS)),), rows={}
    )
    csv_path, _ = write_reports(
        RESULTS, tmp_path, model_fingerprint=FP, settings_summary=SETTINGS, sources=sources
    )
    rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
    reasons = {r["path"]: r["error_reason"] for r in rows}
    assert reasons["broken.jpg"] == "decode_failed"
    assert reasons["new.jpg"] == "not_indexed"
    assert reasons["z/last.jpg"] == ""
    assert {r["source_kind"] for r in rows} == {"local"}
    # The first six columns equal the local-only report.
    plain = tmp_path / "plain"
    plain.mkdir()
    write_reports(RESULTS, plain, model_fingerprint=FP, settings_summary=SETTINGS)
    plain_rows = list(csv.reader(io.StringIO((plain / "report.csv").read_text(encoding="utf-8"))))
    with_sources = csv.reader(io.StringIO(csv_path.read_text(encoding="utf-8")))
    assert [r[:6] for r in with_sources] == plain_rows
