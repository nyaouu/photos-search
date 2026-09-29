"""Typer CLI: run, enroll, scan, match, evaluate, bench, doctor, cache clear (DESIGN §8, §9.9).

Heavy modules (engine, enroll) are imported lazily inside the commands that need them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.metadata
import json
import logging
import os
import platform
import shutil
import sqlite3
import sys
import threading
import time
import traceback
import warnings
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np
import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    Task,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

from photos_search.config import (
    ConfigError,
    Settings,
    drive_settings_to_dict,
    load_drive_settings,
    load_settings,
    settings_to_dict,
    toml_keys,
)
from photos_search.export import (
    ExportStats,
    atomic_write_text,
    export_results,
    read_manifest_count,
    write_reports,
)
from photos_search.export_drive import safe_text
from photos_search.index import CacheError, FaceIndex, read_meta
from photos_search.matcher import (
    NOT_INDEXED_ERROR,
    match_images,
    recommend_thresholds,
    summarize,
    sweep_thresholds,
)
from photos_search.pipeline import STAGES, PipelineError, index_records
from photos_search.sources.base import (
    API_KEY_ENV,
    DEFERRED_STATUS,
    REPORTED_SKIP_REASONS,
    USER_MESSAGES,
    AnalysisTier,
    ApiKeyLookup,
    DriveConfigError,
    DriveDownloader,
    DriveError,
    DriveErrorReason,
    DriveExportStats,
    DriveItem,
    DriveLink,
    DriveRoot,
    DriveSettings,
    DriveUrlError,
    ErrorScope,
    FetchError,
    RedactingFilter,
    ReportSources,
    ReportSourceSummary,
    SkipReason,
    SourceKind,
    SourceRowInfo,
    is_drive_source_id,
    redact,
)
from photos_search.types import (
    EngineProtocol,
    Gallery,
    ImageRecord,
    ImageResult,
    IndexProtocol,
    MatchStatus,
    PipelineStats,
    RefFace,
)

if TYPE_CHECKING:
    from photos_search.engine import FaceEngine
    from photos_search.sources.drive import DriveSource
    from photos_search.sources.drive_client import DriveClient
    from photos_search.sources.ledger import RequestLedger
    from photos_search.sources.tiers import Escalation

logger = logging.getLogger(__name__)

# insightface's alignment calls the deprecated skimage ``tform.estimate``; harmless noise.
warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")

app = typer.Typer(
    name="photos-search",
    help="Local, offline, face-based photo finder.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
cache_app = typer.Typer(help="Manage the embedding cache.", no_args_is_help=True)
app.add_typer(cache_app, name="cache")
drive_app = typer.Typer(help="Inspect public Google Drive links (read-only).", no_args_is_help=True)
app.add_typer(drive_app, name="drive")

console = Console()
err_console = Console(stderr=True)

EXIT_FATAL = 1
EXIT_INTERRUPTED = 130
EXIT_INCOMPLETE = 2
"""``drive ls`` only: the listing is incomplete (DESIGN §5.4)."""

_redaction = {"active": False}
"""True once a command uses Google Drive: fatal messages and ``--verbose`` tracebacks printed
outside logging are passed through ``redact`` (DESIGN §14). Reset by ``_guard``."""


class RefsChangedError(RuntimeError):
    """Refs changed since enrollment and the command may not enroll (``match``)."""


# ------------------------------------------------------------------------------ shared options

RefsOpt = Annotated[Path | None, typer.Option("--refs", help="Reference photos folder.")]
InputsOpt = Annotated[Path | None, typer.Option("--inputs", help="Folder to search.")]
OutputsOpt = Annotated[Path | None, typer.Option("--outputs", help="Output folder.")]
ThresholdOpt = Annotated[
    float | None, typer.Option("--threshold", help="Match threshold (cosine).")
]
ReviewOpt = Annotated[
    float | None, typer.Option("--review-threshold", help="Review threshold (cosine).")
]
WorkersOpt = Annotated[
    int | None, typer.Option("--workers", min=0, help="Decode workers (0 = sequential).")
]
BatchOpt = Annotated[
    int | None, typer.Option("--batch-size", min=1, help="Fixed recognizer batch size.")
]
MaxSideOpt = Annotated[
    int | None, typer.Option("--max-side", min=320, help="Decode long side limit (px).")
]
ProviderOpt = Annotated[str | None, typer.Option("--provider", help="auto | coreml | cuda | cpu.")]
ExportModeOpt = Annotated[
    str | None, typer.Option("--export-mode", help="copy | hardlink | symlink.")
]
VerboseOpt = Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging and tracebacks.")]
CacheDirOpt = Annotated[Path | None, typer.Option("--cache-dir", help="Cache folder.")]
MinFaceOpt = Annotated[
    int | None, typer.Option("--min-face-px", min=0, help="Min face side (original px).")
]
DetSizeOpt = Annotated[int | None, typer.Option("--det-size", help="Detector input size.")]
DetThreshOpt = Annotated[float | None, typer.Option("--det-thresh", help="Detector threshold.")]
PruneOpt = Annotated[
    bool | None,
    typer.Option(
        "--prune-exports/--no-prune-exports",
        help="Allow stale cleanup to remove more than half of the previous exports.",
    ),
]
FlipOpt = Annotated[
    bool | None,
    typer.Option("--flip-augment/--no-flip-augment", help="Add flipped ref embeddings."),
]

# Google Drive options live in their own help panel, so the existing "Options" panel (and its
# column widths) renders exactly as before.
DRIVE_PANEL = "Google Drive"
DriveOpt = Annotated[
    list[str] | None,
    typer.Option(
        "--drive",
        metavar="URL",
        help="Public Google Drive folder or file link (repeatable).",
        rich_help_panel=DRIVE_PANEL,
        show_default=False,
    ),
]
DriveConcurrencyOpt = Annotated[
    int | None,
    typer.Option(
        "--drive-concurrency",
        min=1,
        max=32,
        help="Parallel Google Drive downloads (default 8).",
        rich_help_panel=DRIVE_PANEL,
    ),
]
DriveMaxFilesOpt = Annotated[
    int | None,
    typer.Option(
        "--drive-max-files",
        min=0,
        help="Stop listing a Drive root after N images (0 = unlimited).",
        rich_help_panel=DRIVE_PANEL,
    ),
]
DriveMaxDepthOpt = Annotated[
    int | None,
    typer.Option(
        "--drive-max-depth",
        min=0,
        max=1000,
        help="Folder levels listed below a Drive root (default 100).",
        rich_help_panel=DRIVE_PANEL,
    ),
]
DriveTimeoutOpt = Annotated[
    float | None,
    typer.Option(
        "--drive-timeout",
        min=0.5,
        max=20.0,
        help="Google Drive request timeout in seconds (default 20).",
        rich_help_panel=DRIVE_PANEL,
    ),
]
DriveTierOpt = Annotated[
    str | None,
    typer.Option(
        "--drive-tier",
        help="auto (thumbnails first, originals when needed) | thumbnail-only | full "
        "(default auto).",
        rich_help_panel=DRIVE_PANEL,
    ),
]
DriveThumbSizeOpt = Annotated[
    int | None,
    typer.Option(
        "--drive-thumb-size",
        min=320,
        max=4096,
        help="Thumbnail long side in pixels for tier 1 (default 1200).",
        rich_help_panel=DRIVE_PANEL,
    ),
]
DriveEscalateBandOpt = Annotated[
    float | None,
    typer.Option(
        "--drive-escalate-band",
        min=0.0,
        max=0.5,
        help="Score band around the thresholds that is checked on the original (default 0.06).",
        rich_help_panel=DRIVE_PANEL,
    ),
]
DriveWaitOnBlockOpt = Annotated[
    float | None,
    typer.Option(
        "--drive-wait-on-block",
        min=0.0,
        max=180.0,
        metavar="MINUTES",
        help="After Google blocks a host, wait this long, probe once, and resume slowly "
        "(default 0: stop and defer).",
        rich_help_panel=DRIVE_PANEL,
    ),
]
DriveMaxRequestsOpt = Annotated[
    int | None,
    typer.Option(
        "--drive-max-requests",
        min=0,
        help="Hard cap on Google requests per run; the rest is deferred (0 = no cap).",
        rich_help_panel=DRIVE_PANEL,
    ),
]
_DRIVE_PARAMS: tuple[str, ...] = (
    "drive",
    "drive_concurrency",
    "drive_max_files",
    "drive_max_depth",
    "drive_timeout",
    "drive_tier",
    "drive_thumb_size",
    "drive_escalate_band",
    "drive_wait_on_block",
    "drive_max_requests",
)


def _settings(**kw: Any) -> Settings:
    """Build Settings from CLI values; unset (None/False verbose) flags are not overrides."""
    if not kw.get("verbose"):
        kw.pop("verbose", None)
    return load_settings({k: v for k, v in kw.items() if v is not None})


# ------------------------------------------------------------------------------ infrastructure

_HANDLER_TAG = "_photos_search_handler"


def setup_logging(settings: Settings) -> Path:
    """Console (stderr, WARNING or DEBUG) + file log at INFO. Returns the log file path."""
    log_path = _configure_logging(settings, to_file=True)
    assert log_path is not None
    return log_path


def _configure_logging(settings: Settings, *, to_file: bool) -> Path | None:
    """Install our handlers (replacing earlier ones). The file log is optional (doctor)."""
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, _HANDLER_TAG, False):
            root.removeHandler(h)
            h.close()
    level = logging.DEBUG if settings.verbose else logging.INFO
    root.setLevel(level)

    handlers: list[logging.Handler] = []
    log_path: Path | None = None
    if to_file:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_path = settings.log_dir / f"run-{stamp}-{os.getpid()}.log"
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        handlers.append(file_handler)
    console_handler = RichHandler(
        console=err_console,
        show_time=False,
        show_path=False,
        rich_tracebacks=settings.verbose,
    )
    console_handler.setLevel(logging.DEBUG if settings.verbose else logging.WARNING)
    handlers.append(console_handler)
    for h in handlers:
        setattr(h, _HANDLER_TAG, True)
        root.addHandler(h)
    logger.info("settings: %s", json.dumps(settings_to_dict(settings)))
    return log_path


def _fatal_types() -> tuple[type[BaseException], ...]:
    types_: list[type[BaseException]] = [
        ConfigError,
        CacheError,
        PipelineError,
        RefsChangedError,
        OSError,
        sqlite3.Error,
        DriveError,
        DriveUrlError,
    ]
    with contextlib.suppress(ImportError):
        from photos_search.engine import EngineError

        types_.append(EngineError)
    with contextlib.suppress(ImportError):
        from photos_search.enroll import EnrollmentError

        types_.append(EnrollmentError)
    return tuple(types_)


@contextlib.contextmanager
def _guard(verbose: bool) -> Iterator[None]:
    """Map fatal errors to exit 1 with a one-line message and Ctrl+C to exit 130."""
    _redaction["active"] = False
    try:
        yield
    except typer.Exit:
        raise
    except KeyboardInterrupt:
        err_console.print("[yellow]interrupted[/yellow]")
        raise typer.Exit(EXIT_INTERRUPTED) from None
    except Exception as exc:
        redacting = _redaction["active"]
        if not isinstance(exc, _fatal_types()):
            if not redacting:
                raise
            # A Drive command: never let Python print an unredacted traceback (DESIGN §14).
            if verbose:
                err_console.print(Text(_safe_lines(redact(traceback.format_exc()))))
            one_line = safe_text(redact(f"unexpected error: {type(exc).__name__}: {exc}"))
            err_console.print(Text.assemble(("error:", "red"), " ", one_line))
            logger.info("fatal: %s", one_line, exc_info=True)  # the filter redacts exc_text
            raise typer.Exit(EXIT_FATAL) from None
        if verbose:
            if redacting:
                err_console.print(Text(_safe_lines(redact(traceback.format_exc()))))
            else:
                err_console.print_exception()
        msg = str(exc)
        if isinstance(exc, sqlite3.Error):
            msg = f"cache is busy/locked; is another photos-search running? ({exc})"
        if redacting:
            err_console.print(Text.assemble(("error:", "red"), " ", _safe_lines(redact(msg))))
        else:
            err_console.print(f"[red]error:[/red] {msg}")
        logger.info("fatal: %s", exc, exc_info=True)  # file log only
        raise typer.Exit(EXIT_FATAL) from None
    finally:
        _restore_excepthooks()


def _safe_lines(text: str) -> str:
    """``safe_text`` per line: control characters become ``?`` but line breaks are kept."""
    return "\n".join(safe_text(line) for line in text.split("\n"))


class _RateColumn(ProgressColumn):
    def render(self, task: Task) -> Text:
        speed = task.finished_speed or task.speed
        return Text("-- img/s" if speed is None else f"{speed:.1f} img/s", style="cyan")


@contextlib.contextmanager
def _progress(total: int, description: str) -> Iterator[Callable[[int], None]]:
    with Progress(
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        _RateColumn(),
        TimeElapsedColumn(),
        TextColumn("eta"),
        TimeRemainingColumn(),
        console=err_console,
    ) as prog:
        task = prog.add_task(description, total=total)
        yield lambda n: prog.advance(task, n)


def _make_engine(settings: Settings) -> FaceEngine:
    from photos_search.engine import FaceEngine, expected_provider_tag

    with err_console.status("Loading models..."):
        engine = FaceEngine.from_settings(settings)
        engine.warmup()
    expected = expected_provider_tag(settings.provider)
    if engine.provider_tag != expected:
        logger.warning(
            "effective providers %s differ from expected %s (fallback); cache fingerprint "
            "changes accordingly",
            engine.provider_tag,
            expected,
        )
    logger.info(
        "engine providers %s, fingerprint %s", engine.provider_tag, engine.model_fingerprint
    )
    return engine


def _open_index(settings: Settings, engine: FaceEngine) -> FaceIndex:
    index = FaceIndex(settings.cache_path, engine.model_fingerprint)
    index.set_meta(f"provider_tag:{settings.provider}", engine.provider_tag)
    return index


def resolve_fingerprint(settings: Settings) -> str:
    """No sessions: provider tag from the cache meta (or the expected tag), then fingerprint.

    Never downloads models: missing model files are a clean ``EngineError``.
    """
    from photos_search.engine import expected_provider_tag, fingerprint_from_settings

    tag = read_meta(settings.cache_path, f"provider_tag:{settings.provider}")
    if tag is None:
        tag = expected_provider_tag(settings.provider)
    return fingerprint_from_settings(settings, provider_tag=tag, download=False)


def _collect_refs(
    settings: Settings,
    index: IndexProtocol,
    *,
    engine: EngineProtocol | None,
    allow_enroll: bool,
) -> list[RefFace]:
    from photos_search.imageio import scan_images

    records = scan_images(settings.refs)
    if allow_enroll:
        index.prune_missing(settings.refs, records)
    cached = index.load_refs(records)
    todo = [r for r, c in zip(records, cached, strict=True) if c is None]
    if not todo:
        return [c for c in cached if c is not None]
    if not allow_enroll:
        raise RefsChangedError("refs changed; run 'photos-search enroll' or 'photos-search run'")
    if engine is None:
        raise ValueError("an engine is required to enroll refs")
    from photos_search.enroll import enroll_refs

    logger.info("enrolling %d refs", len(todo))
    new = enroll_refs(engine, todo, max_side=settings.max_side)
    index.put_refs(new)
    by_path = {r.record.path: r for r in new}
    return [
        c if c is not None else by_path[rec.path] for rec, c in zip(records, cached, strict=True)
    ]


def _ref_problem(ref: RefFace) -> str:
    if ref.error is not None:
        return ref.error
    if ref.embedding is None:
        return "no embedding"
    return "; ".join(ref.warnings) or "low quality"


def _require_usable_refs(settings: Settings, refs: Sequence[RefFace]) -> None:
    """Raise EnrollmentError with one line per ref when no ref is usable."""
    if any(r.usable for r in refs):
        return
    from photos_search.enroll import EnrollmentError

    if not refs:
        raise EnrollmentError(f"no usable reference faces: no photos found in {settings.refs}")
    lines = [f"no usable reference faces in {settings.refs}:"]
    lines += [
        f"  - {r.record.rel_path}: {_ref_problem(r)}"
        for r in sorted(refs, key=lambda r: r.record.rel_path)
    ]
    raise EnrollmentError("\n".join(lines))


def get_gallery(
    settings: Settings,
    index: IndexProtocol,
    *,
    engine: EngineProtocol | None,
    allow_enroll: bool,
) -> Gallery:
    """Scan refs, load cached enrollment, enroll non-fresh refs (or raise), build the gallery."""
    refs = _collect_refs(settings, index, engine=engine, allow_enroll=allow_enroll)
    return _gallery_from_refs(settings, refs)


def _gallery_from_refs(settings: Settings, refs: Sequence[RefFace]) -> Gallery:
    """Check usability, build the gallery, and log its warnings (once)."""
    from photos_search.enroll import build_gallery

    _require_usable_refs(settings, refs)
    gallery = build_gallery(refs, flip_augment=settings.flip_augment)
    for w in gallery.warnings:
        logger.warning("refs: %s", w)
    return gallery


def _settings_summary(settings: Settings) -> dict[str, Any]:
    return {
        "threshold": settings.threshold,
        "review_threshold": settings.review_threshold,
        "min_face_px": settings.min_face_px,
        "flip_augment": settings.flip_augment,
    }


@dataclasses.dataclass(frozen=True, slots=True)
class _MatchOutcome:
    results: list[ImageResult]
    export: ExportStats
    match_s: float
    export_s: float


def _match_and_export(
    settings: Settings, index: IndexProtocol, gallery: Gallery, records: Sequence[ImageRecord]
) -> _MatchOutcome:
    t0 = time.perf_counter()
    fm = index.load_face_matrix(records)
    results = match_images(
        fm,
        gallery,
        threshold=settings.threshold,
        review_threshold=settings.review_threshold,
        min_face_px=settings.min_face_px,
    )
    t1 = time.perf_counter()
    if not results:
        # Nothing scanned: write nothing, keep previous reports and exports (§6.3.1 (e)).
        logger.warning("no images to match; previous reports and exports kept")
        return _MatchOutcome(results, ExportStats(0, 0, 0, 0, 0), t1 - t0, 0.0)
    write_reports(
        results,
        settings.outputs,
        model_fingerprint=index.model_fingerprint,
        settings_summary=_settings_summary(settings),
    )
    stats = export_results(
        results, settings.outputs, mode=settings.export_mode, prune=settings.prune_exports
    )
    t2 = time.perf_counter()
    return _MatchOutcome(results, stats, t1 - t0, t2 - t1)


def match_and_export(
    settings: Settings, index: IndexProtocol, gallery: Gallery, records: Sequence[ImageRecord]
) -> list[ImageResult]:
    """THE single match path (§4.1): load_face_matrix -> match_images -> reports -> export."""
    return _match_and_export(settings, index, gallery, records).results


# ------------------------------------------------------------------------------ output helpers


def _print_summary(
    *,
    results: Sequence[ImageResult] | None,
    stats: PipelineStats | None,
    elapsed_s: float,
    export: ExportStats | None = None,
) -> None:
    table = Table(title="photos-search summary", show_header=True)
    table.add_column("metric")
    table.add_column("value", justify="right")
    if results is not None:
        for key, n in summarize(results).items():
            table.add_row(key, str(n))
    if stats is not None:
        hit = stats.n_cached / stats.n_total if stats.n_total else 0.0
        table.add_row("indexed this run", str(stats.n_processed))
        table.add_row("index errors", str(stats.n_errors))
        table.add_row("images/sec", _rate_text(stats))
        table.add_row("cache hit rate", f"{hit:.1%}" if stats.n_total else "n/a")
        if stats.interrupted:
            table.add_row("interrupted", "yes")
    if export is not None:
        table.add_row(
            "export",
            f"{export.created} new, {export.replaced} replaced, {export.skipped} unchanged, "
            f"{export.removed} removed, {export.failed} failed",
        )
        if export.kept_missing:
            table.add_row("kept (source missing)", str(export.kept_missing))
        if export.kept_unscanned:
            table.add_row("kept (source not scanned)", str(export.kept_unscanned))
        if export.cleanup_skipped:
            table.add_row("cleanup skipped (use --prune-exports)", str(export.cleanup_skipped))
    table.add_row("elapsed", f"{elapsed_s:.2f} s")
    console.print(table)
    summary: dict[str, Any] = dict(summarize(results)) if results is not None else {}
    if stats is not None:
        summary.update(
            n_total=stats.n_total,
            n_cached=stats.n_cached,
            n_processed=stats.n_processed,
            n_index_errors=stats.n_errors,
            n_faces_detected=stats.n_faces,
            index_s=round(stats.elapsed_s, 3),
            stage_s={k: round(v, 3) for k, v in stats.stage_s.items()},
            interrupted=stats.interrupted,
        )
    if export is not None:
        summary["export"] = dataclasses.asdict(export)
    summary["elapsed_s"] = round(elapsed_s, 3)
    logger.info("summary: %s", json.dumps(summary))


def _rate_text(stats: PipelineStats) -> str:
    """Images/sec over processed images and indexing wall time only."""
    if stats.n_processed == 0:
        return "n/a (all cached)" if stats.n_total else "n/a"
    return f"{stats.n_processed / stats.elapsed_s:.1f}" if stats.elapsed_s > 0 else "n/a"


def _keep_previous_outputs(settings: Settings, t0: float) -> None:
    """No images at all: touch neither exports, manifest nor reports (the inputs may be gone)."""
    n = read_manifest_count(settings.outputs)
    logger.warning(
        "no images found under %s; keeping %d previous exports (stale cleanup skipped)",
        settings.inputs,
        n,
    )
    err_console.print("[yellow]nothing written: previous reports and exports kept[/yellow]")
    logger.info("nothing written: previous reports and exports kept")
    _print_summary(results=[], stats=None, elapsed_s=time.perf_counter() - t0)


def _interrupted(stats: PipelineStats, t0: float) -> typer.Exit:
    _print_summary(results=None, stats=stats, elapsed_s=time.perf_counter() - t0)
    msg = f"interrupted; {stats.n_processed} images indexed, re-run to resume"
    err_console.print(f"[yellow]{msg}[/yellow]")
    logger.info(msg)
    return typer.Exit(EXIT_INTERRUPTED)


def _print_stage_times(stats: PipelineStats) -> None:
    table = Table(title="stage timings (busy seconds)")
    table.add_column("stage")
    table.add_column("seconds", justify="right")
    table.add_column("ms/image", justify="right")
    n = max(stats.n_processed, 1)
    for k, v in stats.stage_s.items():
        table.add_row(k, f"{v:.3f}", f"{1000 * v / n:.1f}")
    console.print(table)


def _index_with_progress(
    settings: Settings,
    records: Sequence[ImageRecord],
    engine: EngineProtocol,
    index: IndexProtocol,
    description: str,
) -> PipelineStats:
    with _progress(len(records), description) as advance:
        return index_records(
            records,
            engine,
            index,
            max_side=settings.max_side,
            workers=settings.workers,
            batch_size=settings.batch_size,
            progress=advance,
        )


def _require(engine: FaceEngine | None) -> FaceEngine:
    if engine is None:  # pragma: no cover - guarded by the caller
        raise RuntimeError("engine required")
    return engine


@dataclasses.dataclass(frozen=True, slots=True)
class _CachedRun:
    """Everything the engine-free ``run`` path needs, from ONE scan of refs."""

    index: FaceIndex
    ref_records: list[ImageRecord]
    refs: list[RefFace]


def _fully_cached_index(
    settings: Settings,
    records: Sequence[ImageRecord],
    *,
    drive_check: Callable[[FaceIndex, Sequence[RefFace]], bool] | None = None,
) -> _CachedRun | None:
    """Open the cache without model sessions when nothing needs the engine, else None.

    Returns the ref records and cached refs from the same scan, so the gallery is built from
    exactly what was checked (a ref added afterwards is picked up by the next run).

    True when the cache exists, every ref photo is enrolled and every input is fresh under the
    fingerprint that ``match`` would use (``resolve_fingerprint``). Then ``run`` skips the
    ~4-6 s CoreML load. Any doubt (missing cache or models, stale refs/inputs) returns None.
    """
    from photos_search.imageio import scan_images

    if not settings.cache_path.is_file():
        return None
    try:
        fingerprint = resolve_fingerprint(settings)
    except Exception as exc:  # e.g. models missing: take the normal path
        logger.debug("fully-cached check skipped: %s", exc)
        return None
    index = FaceIndex(settings.cache_path, fingerprint)
    try:
        ref_records = scan_images(settings.refs)
        cached_refs = index.load_refs(ref_records)
        loaded = [c for c in cached_refs if c is not None]
        if ref_records and len(loaded) == len(ref_records):
            _fresh, todo = index.split_fresh(records)
            if not todo and (drive_check is None or drive_check(index, loaded)):
                logger.info("all refs and %d inputs cached: skipping model load", len(records))
                return _CachedRun(index, ref_records, loaded)
    except BaseException:
        index.close()
        raise
    index.close()
    return None


def _scan_inputs(settings: Settings, root: Path | None = None) -> list[ImageRecord]:
    from photos_search.imageio import scan_images

    return scan_images(root if root is not None else settings.inputs)


# ------------------------------------------------------------------------------ Google Drive
#
# Everything below runs only when a command uses Google Drive (docs/drive/DESIGN.md §5). The
# ``sources.drive*`` modules (httpx, dotenv) are imported inside these functions only, so a
# local-only command never loads them.


def _drive_overrides(values: dict[str, Any]) -> dict[str, Any]:
    """``--drive-*`` flag values as ``load_drive_settings`` overrides (None = not given)."""
    return {
        "concurrency": values.get("drive_concurrency"),
        "max_files": values.get("drive_max_files"),
        "max_depth": values.get("drive_max_depth"),
        "timeout_s": values.get("drive_timeout"),
        "tier": values.get("drive_tier"),
        "thumb_size": values.get("drive_thumb_size"),
        "escalate_band": values.get("drive_escalate_band"),
        "wait_on_block_min": values.get("drive_wait_on_block"),
        "max_requests": values.get("drive_max_requests"),
    }


def _inputs_explicit(inputs_cli: Path | None) -> bool:
    """True when ``inputs`` was set on the command line or in the toml (ADR-032)."""
    return inputs_cli is not None or "inputs" in toml_keys()


def _parse_links(urls: Sequence[str]) -> list[DriveLink]:
    """The first step of every Drive command, so redaction is active from here on."""
    from photos_search.sources.drive_url import parse_drive_url

    _redaction["active"] = True

    return [parse_drive_url(u) for u in urls]


class _ControlCharFilter(logging.Filter):
    """Drive commands: control characters from Drive names (terminal escapes) never reach a
    log line or a logged traceback; line breaks are kept."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = _safe_lines(record.getMessage())
        record.args = None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
            record.exc_info = None
        if record.exc_text:
            record.exc_text = _safe_lines(record.exc_text)
        if record.stack_info:
            record.stack_info = _safe_lines(record.stack_info)
        return True


_saved_hooks: dict[str, Any] = {}


def _redacting_thread_excepthook(args: threading.ExceptHookArgs) -> None:
    if args.exc_type is SystemExit:
        return
    name = args.thread.name if args.thread is not None else "?"
    text = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
    sys.stderr.write(_safe_lines(redact(f"Exception in thread {name}:\n{text}")))


def _restore_excepthooks() -> None:
    if "threading" in _saved_hooks:
        threading.excepthook = _saved_hooks.pop("threading")


def _install_redaction() -> None:
    """``RedactingFilter`` on every root-logger handler, redacted fatal/traceback printing, and
    a redacting ``threading.excepthook`` (restored when the command ends). Main-thread errors
    never reach ``sys.excepthook``: ``_guard`` catches every Exception in Drive commands."""
    _redaction["active"] = True
    for h in logging.getLogger().handlers:
        if not any(isinstance(f, RedactingFilter) for f in h.filters):
            h.addFilter(RedactingFilter())
        if not any(isinstance(f, _ControlCharFilter) for f in h.filters):
            h.addFilter(_ControlCharFilter())  # after RedactingFilter: sees the final text
    if "threading" not in _saved_hooks:
        _saved_hooks["threading"] = threading.excepthook
        threading.excepthook = _redacting_thread_excepthook


def _load_key() -> ApiKeyLookup:
    from photos_search.sources.drive_client import load_api_key

    return load_api_key()


def _require_key() -> ApiKeyLookup:
    lookup = _load_key()
    if not lookup.configured:
        raise DriveConfigError(DriveErrorReason.MISSING_KEY)
    return lookup


def _make_drive_client(
    lookup: ApiKeyLookup, settings: DriveSettings, stop: threading.Event
) -> DriveClient:
    """One client (one circuit breaker) per command; ``stop`` is its cancel event and also the
    pipeline's ``stop_event``, so Ctrl+C or a pipeline failure aborts downloads promptly."""
    from photos_search import __version__
    from photos_search.sources.drive_client import DriveClient

    assert lookup.key is not None
    return DriveClient(lookup.key, settings, version=__version__, cancel=stop)


def _say(text: str, *, style: str | None = None, stderr: bool = False) -> None:
    """Print untrusted text (Drive names) without rich markup interpretation."""
    (err_console if stderr else console).print(Text(safe_text(redact(text)), style=style or ""))


@dataclasses.dataclass(slots=True)
class _RootView:
    """One Drive root as the match/report/export phase sees it (live listing or cache)."""

    root: DriveRoot
    items: dict[str, DriveItem]
    """Indexable items by ``source_id``."""
    skips: dict[str, DriveItem]
    """Reported skips (``too_large`` / ``cannot_download``) by ``source_id``."""
    complete: bool
    from_cache: bool
    n_images: int
    skipped: dict[str, int]
    errors: tuple[str, ...]
    incomplete_reasons: tuple[str, ...]
    source: DriveSource | None = None

    @property
    def listing_complete(self) -> bool:
        """Complete in THIS run (a cached listing never allows cleanup)."""
        return self.complete and not self.from_cache

    def records(self) -> list[ImageRecord]:
        return [it.to_record() for it in self.items.values()]


def _view_of(source: DriveSource) -> _RootView:
    lst = source.listing
    return _RootView(
        root=source.root,
        items=dict(source.items),
        skips=dict(source.reported_skips),
        complete=lst.complete,
        from_cache=False,
        n_images=lst.n_images,
        skipped=lst.skipped_by_reason(),
        errors=tuple(
            redact(f"{e.drive_path}: {e.message}" if e.drive_path else e.message)
            for e in lst.errors
        ),
        incomplete_reasons=lst.incomplete_reasons,
        source=source,
    )


def _resolve_sources(
    links: Sequence[DriveLink],
    client: DriveClient,
    dsettings: DriveSettings,
    stop: threading.Event,
) -> tuple[list[DriveSource], int]:
    """Resolve every root first, dedupe by resolved id, assign dirs as a set (ADR-037).

    A root that cannot be resolved (not found, not public, a Docs file) is reported and
    skipped; the others continue and the command exits 1 (DESIGN §19.2). RUN-scope errors
    (key, quota, offline) are fatal here: nothing has been written yet.
    """
    from photos_search.sources.base import DriveCancelled
    from photos_search.sources.drive import DriveSource, resolve_link
    from photos_search.sources.drive_names import assign_root_dirs

    resolved: dict[str, tuple[DriveLink, Any]] = {}
    n_failed = 0
    for link in links:
        try:
            meta = resolve_link(client, link)
        except DriveError as exc:
            if exc.scope is ErrorScope.RUN or isinstance(exc, DriveCancelled):
                raise
            logger.error("photos-search: %s: %s", link.canonical_url, exc.message)
            n_failed += 1
            continue
        if meta.id in resolved:
            logger.warning(
                "--drive %s is the same folder as %s; ignored",
                link.canonical_url,
                resolved[meta.id][0].canonical_url,
            )
            continue
        resolved[meta.id] = (link, meta)
    dirs = assign_root_dirs([(rid, meta.name) for rid, (_l, meta) in resolved.items()])
    sources = [
        DriveSource(
            resolved[rid][0],
            client,
            dsettings,
            root_meta=resolved[rid][1],
            dir_name=dirs[rid],
            cancel=stop,
        )
        for rid in sorted(resolved)
    ]
    return sources, n_failed


def _discover_all(sources: Sequence[DriveSource]) -> None:
    for src in sources:
        with err_console.status(Text(f"Listing Google Drive: {safe_text(src.label)}")):
            for _item in src.discover():
                pass
        lst = src.listing
        logger.info(
            "Drive %s: %d folders, %d entries, %d images, %d skipped, complete=%s",
            safe_text(src.label),
            lst.n_folders,
            lst.n_entries,
            lst.n_images,
            len(lst.skipped),
            lst.complete,
        )


def _drive_local_records(
    settings: Settings, *, inputs_explicit: bool
) -> tuple[list[ImageRecord], bool]:
    """Local records of a Drive command and whether local inputs were scanned (ADR-032)."""
    if not inputs_explicit and not settings.inputs.exists():
        logger.info("no local inputs folder (%s); scanning Google Drive only", settings.inputs)
        return [], False
    records = _scan_inputs(settings)
    if any(r.rel_path.casefold().startswith("drive/") for r in records):
        logger.warning(
            "local inputs contain a top-level 'drive' folder; its exports share "
            "outputs/matched/drive/ with Google Drive exports"
        )
    return records, True


def _persist_listings(index: FaceIndex, sources: Sequence[DriveSource]) -> None:
    """Cache every listing; prune a root's cache rows only after a complete listing."""
    for src in sources:
        lst = src.listing
        items = [*src.items.values(), *src.reported_skips.values()]
        index.put_drive_items(src.root, items, lst)
        ids = [*src.items, *src.reported_skips]
        if lst.complete and ids:
            index.prune_drive_root(src.root.root_id, ids)
        else:
            why = (
                f"listing incomplete ({', '.join(lst.incomplete_reasons)})"
                if not lst.complete
                else "listing empty"
            )
            logger.info(
                "Drive cache prune skipped for %s: %s", safe_text(src.label), safe_text(why)
            )


def _unique_drive_records(
    views: Sequence[_RootView],
) -> tuple[list[DriveItem], dict[str, DriveSource]]:
    """One item per file across roots; the first root in ``root_id`` order owns the fetch."""
    unique: list[DriveItem] = []
    owners: dict[str, DriveSource] = {}
    for v in views:
        assert v.source is not None
        for sid, item in v.items.items():
            if sid not in owners:
                owners[sid] = v.source
                unique.append(item)
    return unique, owners


def _all_cached_stats(n: int) -> PipelineStats:
    return PipelineStats(
        n_total=n,
        n_cached=n,
        n_processed=0,
        n_errors=0,
        n_faces=0,
        elapsed_s=0.0,
        stage_s=dict.fromkeys(STAGES, 0.0),
    )


def _merge_stats(a: PipelineStats | None, b: PipelineStats) -> PipelineStats:
    if a is None:
        return b
    stage = dict(a.stage_s)
    for k, v in b.stage_s.items():
        stage[k] = stage.get(k, 0.0) + v
    return PipelineStats(
        n_total=a.n_total + b.n_total,
        n_cached=a.n_cached + b.n_cached,
        n_processed=a.n_processed + b.n_processed,
        n_errors=a.n_errors + b.n_errors,
        n_faces=a.n_faces + b.n_faces,
        elapsed_s=a.elapsed_s + b.elapsed_s,
        stage_s=stage,
        interrupted=a.interrupted or b.interrupted,
        n_fetch_failed=a.n_fetch_failed + b.n_fetch_failed,
    )


_SKIP_MESSAGES: dict[SkipReason, str] = {
    SkipReason.TOO_LARGE: (
        "the file is larger than the per-file download limit ([drive] max_file_mb)"
    ),
    SkipReason.CANNOT_DOWNLOAD: USER_MESSAGES[DriveErrorReason.DOWNLOAD_DISABLED],
}


def _skip_results(views: Sequence[_RootView]) -> list[ImageResult]:
    out: list[ImageResult] = []
    for v in views:
        for sid, it in v.skips.items():
            reason = it.skip_reason
            if reason not in REPORTED_SKIP_REASONS:
                continue
            assert reason is not None
            out.append(
                ImageResult(
                    it.rel_path, Path(sid), MatchStatus.ERROR, None, 0, None, _SKIP_MESSAGES[reason]
                )
            )
    return out


@dataclasses.dataclass(slots=True)
class _TierView:
    """What reports, export and the summary need from the tiered pass (or the cache)."""

    variants: dict[str, ImageRecord]
    tiers: dict[str, AnalysisTier]
    deferred: dict[str, str]
    failures: dict[str, FetchError]
    escalated: dict[str, Escalation] = dataclasses.field(default_factory=dict)
    n_tier1: int = 0
    n_tier2: int = 0


_DEFERRED_MESSAGES: dict[str, str] = {
    "needs_full_check": "deferred: the full-resolution check has not run yet",
    "cancelled": "deferred: interrupted before this image was analysed",
    "disk_full": "deferred: not enough free disk space for the download spool",
    "not_analysed": "deferred: not analysed in this run",
}


def _deferred_message(reason: str) -> str:
    known = _DEFERRED_MESSAGES.get(reason)
    if known is not None:
        return known
    try:
        return f"deferred: {USER_MESSAGES[DriveErrorReason(reason)]}"
    except ValueError:
        return f"deferred: {reason}"


def _report_sources(
    settings: Settings,
    views: Sequence[_RootView],
    tv: _TierView,
    *,
    local_scanned: bool,
    n_local: int,
) -> ReportSources:
    summaries: list[ReportSourceSummary] = []
    if local_scanned:
        summaries.append(
            ReportSourceSummary(
                SourceKind.LOCAL, str(settings.inputs), complete=True, n_images=n_local
            )
        )
    rows: dict[str, SourceRowInfo] = {}
    for v in views:
        tier_counts: dict[str, int] = {}
        n_deferred = 0
        for sid in v.items:
            t = tv.tiers.get(sid)
            if sid in tv.deferred:
                n_deferred += 1
            elif t is not None:
                tier_counts[str(t)] = tier_counts.get(str(t), 0) + 1
        summaries.append(
            ReportSourceSummary(
                SourceKind.DRIVE,
                v.root.name,
                root_id=v.root.root_id,
                url=v.root.url,
                complete=v.complete,
                from_cache=v.from_cache,
                n_images=v.n_images,
                skipped=dict(v.skipped),
                errors=v.errors,
                tiers=tier_counts,
                n_analysed=len(v.items) - n_deferred,
            )
        )
        for sid, it in v.items.items():
            reason = tv.deferred.get(sid)
            fail = tv.failures.get(sid)
            tier = tv.tiers.get(sid)
            if reason is not None:
                rows[sid] = SourceRowInfo(
                    SourceKind.DRIVE,
                    sid,
                    it.web_link,
                    reason,
                    _deferred_message(reason),
                    analysis_tier="" if tier is None else str(tier),
                    deferred_reason=reason,
                    status=DEFERRED_STATUS,
                )
                continue
            rows[sid] = SourceRowInfo(
                SourceKind.DRIVE,
                sid,
                it.web_link,
                "" if fail is None else fail.reason,
                None if fail is None else fail.message,
                analysis_tier="" if tier is None else str(tier),
            )
        for sid, it in v.skips.items():
            skip = it.skip_reason
            rows.setdefault(
                sid,
                SourceRowInfo(
                    SourceKind.DRIVE,
                    sid,
                    it.web_link,
                    "" if skip is None else str(skip),
                    None if skip is None else _SKIP_MESSAGES.get(skip),
                ),
            )
    return ReportSources(tuple(summaries), rows)


class _ClientDownloader:
    """``DriveDownloader`` for ``match --drive`` (no live listing, so no ``DriveSource``)."""

    def __init__(self, client: DriveClient) -> None:
        self._client = client

    def download_to(self, item: DriveItem, dest: Path) -> int:
        from photos_search.sources.base import DriveDownloadError

        if item.skip_reason is SkipReason.CANNOT_DOWNLOAD:
            raise DriveDownloadError(DriveErrorReason.DOWNLOAD_DISABLED)
        return self._client.download_to(
            item.file_id,
            dest,
            expected_size=item.expected_size,
            md5=item.md5,
            resource_keys=item.resource_keys,
        )


@dataclasses.dataclass(slots=True)
class _DriveOutcome:
    results: list[ImageResult]
    local_export: ExportStats | None
    drive_exports: list[DriveExportStats]


def _drive_match_report_export(
    settings: Settings,
    dsettings: DriveSettings,
    index: IndexProtocol,
    gallery: Gallery,
    local: Sequence[ImageRecord],
    views: Sequence[_RootView],
    tv: _TierView,
    downloader: Callable[[_RootView], DriveDownloader | None],
    *,
    local_scanned: bool,
    not_exported_hint: Callable[[_RootView], str],
) -> _DriveOutcome:
    """One gallery over local + every root; reports with source columns; local export as
    today (skipped with 0 local records); then one Drive export per root (DESIGN §5.1).

    Drive records use the cached variant (full, else thumbnail; ADR-040), Tier 1 rows are
    matched without their shadow faces, and deferred rows reach reports and export as "not
    indexed" (review CR-1), so export never acts on an unfinished decision."""
    from photos_search.export_drive import export_drive_results
    from photos_search.sources.tiers import tier_results
    from photos_search.tiered import deferred_result

    drive_records: list[ImageRecord] = []
    for v in views:
        for sid, it in v.items.items():
            drive_records.append(tv.variants.get(sid, it.to_record()))
    records = [*local, *drive_records]
    fm = index.load_face_matrix(records)
    thumb_rows = np.array(
        [
            i >= len(local) and tv.tiers.get(str(r.path)) is AnalysisTier.THUMBNAIL
            for i, r in enumerate(records)
        ],
        dtype=np.bool_,
    )
    matched = tier_results(
        fm,
        thumb_rows,
        gallery,
        threshold=settings.threshold,
        review_threshold=settings.review_threshold,
        min_face_px=settings.min_face_px,
        det_thresh=settings.det_thresh,
    )
    for i in range(len(local), len(matched)):
        rec = records[i]
        sid = str(rec.path)
        # Deferred rows, and Tier 1 rows whose required Tier 2 failed for good (the original
        # could not be downloaded), never reach reports or export with a Tier 1 decision.
        if sid in tv.deferred or (
            sid in tv.failures and tv.tiers.get(sid) is AnalysisTier.THUMBNAIL
        ):
            matched[i] = deferred_result(rec)
    local_results = matched[: len(local)]
    results = [*matched, *_skip_results(views)]
    write_reports(
        results,
        settings.outputs,
        model_fingerprint=index.model_fingerprint,
        settings_summary=_settings_summary(settings),
        sources=_report_sources(
            settings, views, tv, local_scanned=local_scanned, n_local=len(local)
        ),
    )
    local_export: ExportStats | None = None
    if local:
        local_export = export_results(
            local_results, settings.outputs, mode=settings.export_mode, prune=settings.prune_exports
        )
    if views and settings.export_mode != "copy":
        logger.warning(
            "export mode %s is not available for Google Drive files; they are copied",
            settings.export_mode,
        )
    exports: list[DriveExportStats] = []
    pos = len(local)
    for v in views:
        n = len(v.items)
        root_results = matched[pos : pos + n]
        pos += n
        stats = export_drive_results(
            root_results,
            {**v.items, **v.skips},
            v.root,
            settings.outputs,
            downloader=downloader(v),
            listing_complete=v.listing_complete,
            mode=settings.export_mode,
            prune=settings.prune_exports,
        )
        if stats.report_only:
            logger.warning(
                "%d Drive results were not exported: %s", stats.report_only, not_exported_hint(v)
            )
        exports.append(stats)
    del dsettings
    return _DriveOutcome(results, local_export, exports)


def _status_counts(results: Sequence[ImageResult], tv: _TierView) -> dict[str, int]:
    out = {str(s): 0 for s in MatchStatus}
    out[DEFERRED_STATUS] = 0
    for r in results:
        if str(r.abs_path) in tv.deferred:
            out[DEFERRED_STATUS] += 1
        else:
            out[str(r.status)] += 1
    return out


def _mb(n: int) -> str:
    return f"{n / (1024 * 1024):.0f} MB" if n >= 1024 * 1024 else f"{n / 1024:.0f} KB"


def _print_drive_lines(
    views: Sequence[_RootView],
    exports: Sequence[DriveExportStats] | None,
    *,
    fresh_ids: set[str] | None,
    tv: _TierView,
    results: Sequence[ImageResult] | None,
    ledger: RequestLedger | None,
    elapsed_s: float,
) -> None:
    """DESIGN §13.5 summary lines plus the T7 completeness and request lines (Drive only)."""
    for i, v in enumerate(views):
        n = len(v.items)
        n_skipped = sum(v.skipped.values())
        state = (
            "listing complete"
            if v.complete
            else f"listing incomplete ({', '.join(v.incomplete_reasons) or 'unknown'})"
        )
        if v.from_cache:
            state += " (from cache)"
        n_deferred = sum(1 for sid in v.items if sid in tv.deferred)
        n_failed = sum(1 for sid in v.items if sid in tv.failures)
        if fresh_ids is None:
            detail = "from cache"
        else:
            n_cached = sum(
                1
                for sid in v.items
                if sid in fresh_ids and sid not in tv.deferred and sid not in tv.failures
            )
            detail = (
                f"{n_cached} cached, {max(0, n - n_cached - n_failed - n_deferred)} analysed, "
                f"{n_failed} failed, {n_deferred} deferred"
            )
        _say(f'Drive "{v.root.name}": {n} images ({detail}), {n_skipped} skipped, {state}')
        n_thumb = sum(
            1
            for sid in v.items
            if sid not in tv.deferred and tv.tiers.get(sid) is AnalysisTier.THUMBNAIL
        )
        n_full = sum(
            1
            for sid in v.items
            if sid not in tv.deferred and tv.tiers.get(sid) is AnalysisTier.FULL
        )
        word = "complete" if n_deferred == 0 and v.complete else "incomplete"
        _say(
            f"  {word}: {n - n_deferred}/{n} analysed ({n_thumb} thumbnail, {n_full} full), "
            f"{n_deferred} deferred" + ("" if v.complete else "; the listing itself is incomplete")
        )
        if exports is not None:
            e = exports[i]
            line = (
                f'Drive exports "{v.root.name}": {e.created} created, {e.moved} moved, '
                f"{e.replaced} replaced, {e.removed} removed, {e.failed} failed"
            )
            if e.report_only:
                line += f", {e.report_only} not exported"
            if e.cleanup_skipped:
                line += f", cleanup skipped for {e.cleanup_skipped} (use --prune-exports)"
            _say(line)
    if results is not None:
        drive_results = [r for r in results if is_drive_source_id(str(r.abs_path))]
        counts = _status_counts(drive_results, tv)
        _say("  " + " · ".join(f"{k} {v}" for k, v in counts.items()))
    summary = None if ledger is None else ledger.summary()
    total = sum(len(v.items) for v in views)
    if summary is not None:
        bp = summary.by_purpose
        api = summary.by_host.get("api", 0)
        n_media = summary.by_host.get("media", 0) - bp.get("hop", 0) * 0
        media_analysis = bp.get("media_analysis", 0)
        media_export = bp.get("media_export", 0)
        esc = len(tv.escalated)
        rate = f"{100.0 * media_analysis / total:.1f}%" if total else "n/a"
        n_bytes = sum(summary.bytes_by_host.values())
        _say(
            f"  requests: api {api} (list {bp.get('list', 0)}, get {bp.get('get', 0)}"
            f", refresh {bp.get('refresh', 0)}) · thumbnail {bp.get('thumbnail', 0)} · media "
            f"{media_analysis + media_export} (analysis {media_analysis}, export {media_export}) "
            f"· hops {bp.get('hop', 0)}"
        )
        imgs = f"{total / elapsed_s:.2f} img/s" if elapsed_s > 0 and total else "n/a"
        _say(
            f"  retries {summary.retries} · 429s {summary.n_429} · blocks {summary.blocks} · "
            f"breaker events {summary.breaker_events} · escalated {esc} · alt=media {rate} of "
            f"images · bytes {_mb(n_bytes)} · {elapsed_s:.1f} s · {imgs}"
        )
        del n_media
    logger.info(
        "drive summary: %s",
        json.dumps(
            [
                {
                    "root_id": v.root.root_id,
                    "n_images": len(v.items),
                    "complete": v.complete,
                    "from_cache": v.from_cache,
                    "n_deferred": sum(1 for sid in v.items if sid in tv.deferred),
                    "export": None if exports is None else dataclasses.asdict(exports[i]),
                }
                for i, v in enumerate(views)
            ]
        ),
    )
    if summary is not None:
        logger.info("drive requests: %s", json.dumps(summary.to_dict(), sort_keys=True))
        reasons: dict[str, int] = {}
        for esc in tv.escalated.values():
            reasons[esc.reason] = reasons.get(esc.reason, 0) + 1
        logger.info("drive escalations: %s", json.dumps(dict(sorted(reasons.items()))))


def _keep_previous_drive_outputs(t0: float) -> None:
    logger.warning(
        "no images found in the local inputs or on Google Drive; previous reports and exports kept"
    )
    err_console.print("[yellow]nothing written: previous reports and exports kept[/yellow]")
    _print_summary(results=[], stats=None, elapsed_s=time.perf_counter() - t0)


def _ledger_path(settings: Settings) -> Path:
    from photos_search.sources.ledger import LEDGER_FILENAME

    return settings.cache_path.parent / LEDGER_FILENAME


def _drive_run(
    settings: Settings,
    links: Sequence[DriveLink],
    overrides: dict[str, Any],
    *,
    inputs_explicit: bool,
    t0: float,
    with_match: bool,
) -> None:
    """``run --drive`` (``with_match``) and ``scan --drive`` (DESIGN §5.1, §5.2)."""
    import uuid

    dsettings = load_drive_settings(overrides)
    lookup = _require_key()  # exit 1 before anything is written
    setup_logging(settings)
    _install_redaction()
    logger.info("drive settings: %s", json.dumps(drive_settings_to_dict(dsettings)))
    stop = threading.Event()  # ONE event: client cancel + index_records stop_event
    client = _make_drive_client(lookup, dsettings, stop)
    record: dict[str, Any] = {}
    try:
        _drive_run_body(
            settings,
            dsettings,
            links,
            client,
            stop,
            inputs_explicit=inputs_explicit,
            t0=t0,
            with_match=with_match,
            record=record,
        )
    except BaseException:
        stop.set()  # Ctrl+C or any failure: abort downloads still in flight
        raise
    finally:
        client.close()
        ledger = getattr(client, "ledger", None)
        if ledger is not None:
            try:
                ledger.save(
                    _ledger_path(settings),
                    run_id=record.get("run_id") or uuid.uuid4().hex,
                    command="run" if with_match else "scan",
                    extra=record.get("summary"),
                    deferred=record.get("deferred"),
                )
            except (OSError, sqlite3.Error) as exc:
                logger.warning("could not write the Drive request ledger: %s", exc)


def _drive_check(
    settings: Settings, dsettings: DriveSettings, items: Sequence[DriveItem]
) -> Callable[[FaceIndex, Sequence[RefFace]], bool]:
    """``_fully_cached_index`` hook: every Drive item has a usable cached row and no Tier 1 row
    needs a full-resolution check (so no engine and no request are needed)."""
    from photos_search.enroll import build_gallery
    from photos_search.sources.base import DriveTier
    from photos_search.tiered import pending_escalations, resolve_variants

    def check(index: FaceIndex, refs: Sequence[RefFace]) -> bool:
        variants, tiers = resolve_variants(index, items)
        if len(variants) != len(items):
            return False
        if dsettings.drive_tier is DriveTier.FULL and any(
            t is AnalysisTier.THUMBNAIL for t in tiers.values()
        ):
            return False
        if not any(t is AnalysisTier.THUMBNAIL for t in tiers.values()):
            return True
        if not any(r.usable for r in refs):
            return False
        gallery = build_gallery(refs, flip_augment=settings.flip_augment)
        pending = pending_escalations(
            index,
            items,
            variants,
            tiers,
            gallery,
            dsettings,
            threshold=settings.threshold,
            review_threshold=settings.review_threshold,
            min_face_px=settings.min_face_px,
            det_thresh=settings.det_thresh,
            max_side=settings.max_side,
        )
        return not pending

    return check


def _drive_run_body(
    settings: Settings,
    dsettings: DriveSettings,
    links: Sequence[DriveLink],
    client: DriveClient,
    stop: threading.Event,
    *,
    inputs_explicit: bool,
    t0: float,
    with_match: bool,
    record: dict[str, Any],
) -> None:
    from photos_search.sources.base import HostClass
    from photos_search.sources.ledger import load_deferred
    from photos_search.sources.spool import Spool
    from photos_search.tiered import resolve_variants, run_tiers

    sources, n_root_failed = _resolve_sources(links, client, dsettings, stop)
    local, local_scanned = _drive_local_records(settings, inputs_explicit=inputs_explicit)
    _discover_all(sources)
    views = [_view_of(s) for s in sources]
    unique, owners = _unique_drive_records(views)
    has_skips = any(v.skips for v in views)
    tv = _TierView({}, {}, {}, {})

    def fatal_exit() -> None:
        errors = [s.fatal for s in sources if s.fatal is not None]
        breaker = client.breaker.error
        if breaker is not None:
            n = len(tv.deferred)
            logger.error(
                "Google Drive: %s; %d files were deferred because of it (see report.csv); "
                "re-run later to finish them",
                breaker.message,
                n,
            )
        elif errors:
            logger.error("Google Drive: %s", errors[0].message)
        if n_root_failed or errors or breaker is not None:
            raise typer.Exit(EXIT_FATAL)

    if not local and not unique and not (with_match and has_skips):
        if with_match:
            _keep_previous_drive_outputs(t0)
        else:
            logger.warning("no images found; keeping the cache (cache prune skipped)")
            _print_summary(results=None, stats=None, elapsed_s=time.perf_counter() - t0)
        fatal_exit()
        return

    previously_deferred = set(load_deferred(_ledger_path(settings)))
    spool = Spool(settings.cache_path.parent, budget_bytes=dsettings.spool_bytes)
    record["run_id"] = spool.run_id
    for src in sources:
        src.attach_spool(spool)
    try:
        engine: FaceEngine | None = None
        cached = (
            _fully_cached_index(
                settings, [*local], drive_check=_drive_check(settings, dsettings, unique)
            )
            if with_match
            else None
        )
        if cached is None:
            engine = _make_engine(settings)
        with cached.index if cached else _open_index(settings, _require(engine)) as index:
            if with_match:
                if cached is not None:
                    index.prune_missing(settings.refs, cached.ref_records)
                    gallery: Gallery | None = _gallery_from_refs(settings, cached.refs)
                else:
                    gallery = get_gallery(settings, index, engine=engine, allow_enroll=True)
            else:
                gallery = None
            _persist_listings(index, sources)
            if local:
                index.prune_missing(settings.inputs, local)
            before, _tiers_before = resolve_variants(index, unique)
            fresh_ids = set(before)
            stats: PipelineStats | None = None
            if engine is None:
                if local:
                    stats = _all_cached_stats(len(local))
                stats = _merge_stats(stats, _all_cached_stats(len(unique)))
                variants, tiers = resolve_variants(index, unique)
                tv = _TierView(variants, tiers, {}, {})
            else:
                if local:
                    stats = _index_with_progress(settings, local, engine, index, "indexing")
                    if stats.interrupted:
                        raise _interrupted(stats, t0)
                workers = 0 if settings.workers == 0 else dsettings.concurrency
                out = run_tiers(
                    unique,
                    owners,
                    index=index,
                    engine=engine,
                    gallery=gallery,
                    dsettings=dsettings,
                    client=client,
                    spool=spool,
                    stop=stop,
                    progress=_progress,
                    max_side=settings.max_side,
                    workers=workers,
                    decode_limit=max(1, settings.workers),
                    batch_size=settings.batch_size,
                    threshold=settings.threshold,
                    review_threshold=settings.review_threshold,
                    min_face_px=settings.min_face_px,
                    det_thresh=settings.det_thresh,
                    previously_deferred=previously_deferred,
                )
                tv = _TierView(
                    out.variants,
                    out.tiers,
                    out.deferred,
                    out.failures,
                    out.escalated,
                    out.n_tier1,
                    out.n_tier2,
                )
                record["deferred"] = dict(out.deferred)
                dstats = out.stats if out.stats is not None else _all_cached_stats(len(unique))
                if out.stats is not None:
                    dstats = dataclasses.replace(
                        dstats, n_total=len(unique), n_cached=len(fresh_ids)
                    )
                stats = _merge_stats(stats, dstats)
                if out.interrupted:
                    record["summary"] = {"interrupted": True}
                    raise _interrupted(stats, t0)
            outcome: _DriveOutcome | None = None
            if gallery is not None:
                by_root = {s.root.root_id: s for s in sources}

                def downloader(v: _RootView) -> DriveDownloader | None:
                    media_open = (
                        client.breaker.global_error is not None
                        or client.breaker_for(HostClass.MEDIA).is_open
                    )
                    if media_open and len(spool) == 0:
                        return None
                    return by_root[v.root.root_id]

                def run_hint(v: _RootView) -> str:
                    err = client.breaker.error
                    why = (
                        "Google Drive is unavailable"
                        if err is None
                        else f"Google Drive: {err.message}"
                    )
                    # Exports happen only in ``run`` (``scan`` never matches or exports).
                    return f"{why}; re-run 'photos-search run --drive {v.root.url}' later"

                t_match = time.perf_counter()
                outcome = _drive_match_report_export(
                    settings,
                    dsettings,
                    index,
                    gallery,
                    local,
                    views,
                    tv,
                    downloader,
                    local_scanned=local_scanned,
                    not_exported_hint=run_hint,
                )
                logger.info("match+export %.3f s", time.perf_counter() - t_match)
    finally:
        spool.close()
    elapsed = time.perf_counter() - t0
    visible = None
    if outcome is not None:
        visible = [
            deferred_placeholder
            for deferred_placeholder in outcome.results
            if str(deferred_placeholder.abs_path) not in tv.deferred
        ]
    _print_summary(
        results=None if visible is None else visible,
        stats=stats,
        elapsed_s=elapsed,
        export=None if outcome is None else outcome.local_export,
    )
    _print_drive_lines(
        views,
        None if outcome is None else outcome.drive_exports,
        fresh_ids=fresh_ids,
        tv=tv,
        results=None if outcome is None else outcome.results,
        ledger=client.ledger,
        elapsed_s=elapsed,
    )
    record["summary"] = {
        "images": len(unique),
        "deferred": len(tv.deferred),
        "tiers": {
            t: sum(1 for x in tv.tiers.values() if str(x) == t) for t in ("full", "thumbnail")
        },
        "tier1_attempted": tv.n_tier1,
        "tier2_attempted": tv.n_tier2,
        "escalated": len(tv.escalated),
        "elapsed_s": round(elapsed, 3),
        "spool_exports": spool.n_copies,
    }
    fatal_exit()


def _drive_match(
    settings: Settings,
    links: Sequence[DriveLink],
    overrides: dict[str, Any],
    *,
    inputs_explicit: bool,
    t0: float,
) -> None:
    """``match --drive``: offline from the cache (DESIGN §5.3). Never lists, decodes or
    prunes; exports that need a download use the key when configured (best-effort). Tier 1
    rows that still need a full-resolution check are reported ``deferred``."""
    from photos_search.tiered import DEFERRED_FULL_CHECK, pending_escalations, resolve_variants

    dsettings = load_drive_settings(overrides)
    if not settings.cache_path.is_file():
        raise CacheError(
            f"no cache at {settings.cache_path}; run 'photos-search run' or 'scan' first"
        )
    setup_logging(settings)
    _install_redaction()
    fingerprint = resolve_fingerprint(settings)
    stop = threading.Event()
    client: DriveClient | None = None
    try:
        with FaceIndex(settings.cache_path, fingerprint, create=False) as index:
            gallery = get_gallery(settings, index, engine=None, allow_enroll=False)
            roots: dict[str, Any] = {}
            for link in links:
                cached = index.load_drive_root(link.file_id)
                if cached is None:
                    raise CacheError(
                        f"no cached listing for {link.canonical_url}; run "
                        f"'photos-search scan --drive {link.canonical_url}' first"
                    )
                roots.setdefault(cached.root.root_id, cached)
            views: list[_RootView] = []
            for rid in sorted(roots):
                cached = roots[rid]
                items: dict[str, DriveItem] = {}
                skips: dict[str, DriveItem] = {}
                for it in index.load_drive_items(rid):
                    (items if it.skip_reason is None else skips)[it.source_id] = it
                counts: dict[str, int] = {}
                for it in skips.values():
                    counts[str(it.skip_reason)] = counts.get(str(it.skip_reason), 0) + 1
                complete = (
                    cached.last_complete_listing_id is not None
                    and cached.last_complete_listing_id == cached.last_listing_id
                )
                views.append(
                    _RootView(
                        root=cached.root,
                        items=items,
                        skips=skips,
                        complete=complete,
                        from_cache=True,
                        n_images=len(items),
                        skipped=dict(sorted(counts.items())),
                        errors=(),
                        incomplete_reasons=() if complete else ("last listing incomplete",),
                    )
                )
            local, local_scanned = _drive_local_records(settings, inputs_explicit=inputs_explicit)
            if not local and not any(v.items or v.skips for v in views):
                _keep_previous_drive_outputs(t0)
                return
            all_items: dict[str, DriveItem] = {}
            for v in views:
                for sid, it in v.items.items():
                    all_items.setdefault(sid, it)
            unique = list(all_items.values())
            variants, tiers = resolve_variants(index, unique)
            pending = pending_escalations(
                index,
                unique,
                variants,
                tiers,
                gallery,
                dsettings,
                threshold=settings.threshold,
                review_threshold=settings.review_threshold,
                min_face_px=settings.min_face_px,
                det_thresh=settings.det_thresh,
                max_side=settings.max_side,
            )
            tv = _TierView(variants, tiers, dict.fromkeys(pending, DEFERRED_FULL_CHECK), {})
            lookup = _load_key()
            downloader: DriveDownloader | None = None
            if lookup.configured:
                client = _make_drive_client(lookup, dsettings, stop)
                downloader = _ClientDownloader(client)
            else:
                logger.info("no Google Drive API key configured; Drive exports are report-only")
            active = client

            def pick(_v: _RootView) -> DriveDownloader | None:
                return None if active is None or active.breaker.is_open else downloader

            def match_hint(v: _RootView) -> str:
                again = f"'photos-search match --drive {v.root.url}'"
                if active is None:
                    return f"no Google Drive API key configured (set {API_KEY_ENV}); then {again}"
                err = active.breaker.error
                if err is None or err.reason in (
                    DriveErrorReason.NETWORK,
                    DriveErrorReason.TIMEOUT,
                ):
                    why = "Google Drive is unreachable" if err is None else err.message
                    return f"{why} (offline?); re-run {again} when online"
                return f"Google Drive: {err.message}; fix it, then re-run {again}"

            outcome = _drive_match_report_export(
                settings,
                dsettings,
                index,
                gallery,
                local,
                views,
                tv,
                pick,
                local_scanned=local_scanned,
                not_exported_hint=match_hint,
            )
    except BaseException:
        stop.set()
        raise
    finally:
        if client is not None:
            client.close()
    missing = {
        str(r.abs_path)
        for r in outcome.results
        if r.error == NOT_INDEXED_ERROR and str(r.abs_path) not in tv.deferred
    }
    n_local_missing = sum(1 for rec in local if str(rec.path) in missing)
    if n_local_missing:
        err_console.print(
            f"[yellow]warning:[/yellow] {n_local_missing} inputs are not indexed; "
            "run 'photos-search scan'"
        )
    for v in views:
        n_drive_missing = sum(1 for sid in v.items if sid in missing)
        if n_drive_missing:
            _say(
                f'warning: {n_drive_missing} Google Drive images of "{v.root.name}" are not '
                f"indexed; run 'photos-search scan --drive {v.root.url}'",
                style="yellow",
                stderr=True,
            )
        n_pending = sum(1 for sid in v.items if sid in tv.deferred)
        if n_pending:
            _say(
                f'note: {n_pending} Google Drive images of "{v.root.name}" still need a '
                f"full-resolution check (deferred); run 'photos-search run --drive {v.root.url}'",
                style="yellow",
                stderr=True,
            )
    _print_summary(
        results=[r for r in outcome.results if str(r.abs_path) not in tv.deferred],
        stats=None,
        elapsed_s=time.perf_counter() - t0,
        export=outcome.local_export,
    )
    _print_drive_lines(
        views,
        outcome.drive_exports,
        fresh_ids=None,
        tv=tv,
        results=outcome.results,
        ledger=None,
        elapsed_s=time.perf_counter() - t0,
    )


def _drive_doctor_rows() -> list[tuple[str, str]]:
    """The doctor ``Drive`` section (DESIGN §13.4). Never raises, never prints the key, and
    never changes doctor's exit code."""
    rows = [("httpx", _pkg_version("httpx"))]
    try:
        lookup = _load_key()
    except ImportError as exc:
        rows.append(("API key", f"unknown (Drive support unavailable: {exc})"))
        return rows
    except DriveError as exc:  # e.g. a malformed key: the message never contains the value
        _install_redaction()
        rows.append(("API key", redact(f"invalid: {exc.message}")))
        rows.append(("key check", "skipped (invalid key)"))
        return rows
    if not lookup.configured:
        rows.append(("API key", "not configured"))
        rows.append(("key check", "skipped (no key)"))
        return rows
    _install_redaction()
    rows.append(("API key", f"configured ({lookup.source})"))
    stop = threading.Event()
    try:
        client = _make_drive_client(lookup, DriveSettings(), stop)
        try:
            check = dataclasses.replace(client.validate_key(), source=lookup.source)
        finally:
            client.close()
    except Exception as exc:
        rows.append(("key check", redact(f"unknown ({type(exc).__name__}: {exc})")))
        return rows
    if check.status == "offline":
        text = "offline (skipped)"
    elif check.status == "ok":
        text = "ok"
    else:
        text = f"{check.status}: {check.detail}" if check.detail else check.status
    rows.append(("key check", redact(text)))
    return rows


# ------------------------------------------------------------------------------ drive ls


def _ls_document(src: DriveSource) -> dict[str, Any]:
    lst = src.listing
    root = src.root
    return {
        "name": root.name,
        "kind": str(root.kind),
        "root_id": root.root_id,
        "url": root.url,
        "dir_name": root.dir_name,
        "folders": lst.n_folders,
        "entries": lst.n_entries,
        "images": lst.n_images,
        "total_image_bytes": lst.total_image_bytes,
        "skipped": lst.skipped_by_reason(),
        "errors": [
            {"path": e.drive_path, "reason": str(e.reason), "message": e.message}
            for e in lst.errors
        ],
        "complete": lst.complete,
        "incomplete_reasons": list(lst.incomplete_reasons),
        "thumbnails": _thumbnail_availability(src),
    }


def _thumbnail_availability(src: DriveSource) -> dict[str, int]:
    """Counts only (the links themselves are capability URLs and are never shown)."""
    from photos_search.sources.drive_client import thumbnail_url

    items = list(src.items.values())
    usable = 0
    for it in items:
        if it.thumbnail_link is None:
            continue
        try:
            thumbnail_url(it.thumbnail_link.get_url(), 1600)
        except ValueError:
            continue
        usable += 1
    return {
        "images": len(items),
        "with_link": sum(1 for it in items if it.thumbnail_link is not None),
        "usable_link": usable,
        "with_size": sum(1 for it in items if it.dims_known),
        "with_rotation": sum(1 for it in items if (it.rotation or 0) != 0),
    }


def _terminal_json(text: str) -> str:
    """JSON with every non-printable character inside strings written as a ``\\uXXXX`` escape
    (still valid JSON, and the same data), so Drive names cannot inject terminal escapes."""
    return "".join(
        c
        if c.isprintable() or c == "\n"
        else f"\\u{ord(c):04x}"
        if 0xD800 <= ord(c) <= 0xDFFF  # a lone surrogate cannot be encoded: escape it as is
        else "".join(
            f"\\u{int.from_bytes(b[i : i + 2], 'big'):04x}"
            for b in (c.encode("utf-16-be"),)
            for i in range(0, len(b), 2)
        )
        for c in text
    )


def _human_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"  # pragma: no cover


@drive_app.command("ls")
def drive_ls(
    url: Annotated[str, typer.Argument(help="Public Google Drive folder or file link.")],
    drive_concurrency: DriveConcurrencyOpt = None,
    drive_max_files: DriveMaxFilesOpt = None,
    drive_max_depth: DriveMaxDepthOpt = None,
    drive_timeout: DriveTimeoutOpt = None,
    json_out: Annotated[bool, typer.Option("--json", help="Print the listing as JSON.")] = False,
    verbose: VerboseOpt = False,
) -> None:
    """List a public Drive folder or file (read-only: no cache, no outputs, no downloads)."""
    with _guard(verbose):
        links = _parse_links([url])
        settings = _settings(verbose=verbose)
        dsettings = load_drive_settings(_drive_overrides(locals()))
        lookup = _require_key()
        _configure_logging(settings, to_file=False)  # drive ls writes nothing
        _install_redaction()
        stop = threading.Event()
        client = _make_drive_client(lookup, dsettings, stop)
        try:
            sources, n_failed = _resolve_sources(links, client, dsettings, stop)
            if n_failed or not sources:
                raise typer.Exit(EXIT_FATAL)
            src = sources[0]
            with err_console.status("Listing Google Drive..."):
                for _item in src.discover():
                    pass
        except BaseException:
            stop.set()
            raise
        finally:
            client.close()
        doc = _ls_document(src)
        lst = src.listing
        if json_out:
            if verbose:
                doc["skipped_examples"] = [
                    {"reason": str(s.reason), "path": s.drive_path} for s in lst.skipped[:20]
                ]
            typer.echo(_terminal_json(redact(json.dumps(doc, indent=2, ensure_ascii=False))))
        else:
            lines = [
                f"name:        {doc['name']}",
                f"kind:        {doc['kind']}",
                f"url:         {doc['url']}",
                f"folders:     {doc['folders']}",
                f"entries:     {doc['entries']}",
                f"images:      {doc['images']}",
                f"image bytes: {doc['total_image_bytes']} ({_human_bytes(lst.total_image_bytes)})",
            ]
            skipped = doc["skipped"]
            lines.append(
                "skipped:     "
                + (", ".join(f"{k} {v}" for k, v in skipped.items()) if skipped else "none")
            )
            if verbose:
                lines.extend(f"  {s.reason}: {s.drive_path}" for s in lst.skipped[:20])
            th = doc["thumbnails"]
            lines.append(
                f"thumbnails:  {th['usable_link']}/{th['images']} usable links, "
                f"{th['with_size']} with image size, {th['with_rotation']} rotated"
            )
            lines.append(f"errors:      {len(lst.errors)}")
            lines.extend(f"  {e.drive_path or '/'}: {e.message}" for e in lst.errors)
            lines.append(
                "listing:     complete"
                if lst.complete
                else f"listing:     incomplete ({', '.join(lst.incomplete_reasons)})"
            )
            typer.echo("\n".join(safe_text(redact(line)) for line in lines))
        if src.fatal is not None:
            raise typer.Exit(EXIT_FATAL)
        if not lst.complete:
            raise typer.Exit(EXIT_INCOMPLETE)


@drive_app.command("stats")
def drive_stats(
    runs: Annotated[int, typer.Option("--runs", min=1, max=100, help="How many runs.")] = 5,
    cache_dir: CacheDirOpt = None,
    json_out: Annotated[bool, typer.Option("--json", help="Print as JSON.")] = False,
    verbose: VerboseOpt = False,
) -> None:
    """Request ledger of the last Drive runs (counts only; no network, no file names)."""
    from photos_search.sources.ledger import load_runs

    with _guard(verbose):
        settings = _settings(cache_dir=cache_dir, verbose=verbose)
        rows = load_runs(_ledger_path(settings), runs)
        if json_out:
            typer.echo(json.dumps(rows, indent=2, sort_keys=True))
            return
        if not rows:
            typer.echo("no Google Drive runs recorded yet")
            return
        table = Table(title="Google Drive requests (newest first)")
        for col in ("started", "command", "requests", "api", "thumb", "media", "429", "blocks"):
            table.add_column(col, justify="left" if col in ("started", "command") else "right")
        table.add_column("images / deferred / escalated", justify="right")
        for row in rows:
            doc = row["summary"]
            led = doc.get("ledger", {})
            hosts = led.get("by_host", {})
            started = datetime.fromtimestamp(row["started_at"]).strftime("%Y-%m-%d %H:%M")
            table.add_row(
                started,
                str(row["command"]),
                str(led.get("n_requests", 0)),
                str(hosts.get("api", 0)),
                str(hosts.get("thumb", 0)),
                str(hosts.get("media", 0)),
                str(led.get("n_429", 0)),
                str(led.get("blocks", 0)),
                f"{doc.get('images', '?')} / {doc.get('deferred', '?')} / "
                f"{doc.get('escalated', '?')}",
            )
        console.print(table)


# ------------------------------------------------------------------------------ commands


@app.command()
def run(
    refs: RefsOpt = None,
    inputs: InputsOpt = None,
    outputs: OutputsOpt = None,
    threshold: ThresholdOpt = None,
    review_threshold: ReviewOpt = None,
    workers: WorkersOpt = None,
    batch_size: BatchOpt = None,
    max_side: MaxSideOpt = None,
    provider: ProviderOpt = None,
    export_mode: ExportModeOpt = None,
    verbose: VerboseOpt = False,
    cache_dir: CacheDirOpt = None,
    min_face_px: MinFaceOpt = None,
    det_size: DetSizeOpt = None,
    det_thresh: DetThreshOpt = None,
    flip_augment: FlipOpt = None,
    prune_exports: PruneOpt = None,
    drive: DriveOpt = None,
    drive_concurrency: DriveConcurrencyOpt = None,
    drive_max_files: DriveMaxFilesOpt = None,
    drive_max_depth: DriveMaxDepthOpt = None,
    drive_timeout: DriveTimeoutOpt = None,
    drive_tier: DriveTierOpt = None,
    drive_thumb_size: DriveThumbSizeOpt = None,
    drive_escalate_band: DriveEscalateBandOpt = None,
    drive_wait_on_block: DriveWaitOnBlockOpt = None,
    drive_max_requests: DriveMaxRequestsOpt = None,
) -> None:
    """Enroll refs, index inputs incrementally, match, export, and write reports."""
    t0 = time.perf_counter()
    with _guard(verbose):
        if drive:
            links = _parse_links(drive)
            settings = _settings(**_locals_without(locals(), "t0", "links", *_DRIVE_PARAMS))
            _drive_run(
                settings,
                links,
                _drive_overrides(locals()),
                inputs_explicit=_inputs_explicit(inputs),
                t0=t0,
                with_match=True,
            )
            return
        settings = _settings(**_locals_without(locals(), "t0", *_DRIVE_PARAMS))
        setup_logging(settings)
        records = _scan_inputs(settings)
        if not records:
            _keep_previous_outputs(settings, t0)
            return
        engine: FaceEngine | None = None
        cached = _fully_cached_index(settings, records)
        if cached is None:
            engine = _make_engine(settings)
        with cached.index if cached else _open_index(settings, _require(engine)) as index:
            if cached is not None:  # refs from the same scan that proved them all cached
                index.prune_missing(settings.refs, cached.ref_records)
                gallery = _gallery_from_refs(settings, cached.refs)
            else:
                gallery = get_gallery(settings, index, engine=engine, allow_enroll=True)
            index.prune_missing(settings.inputs, records)
            if engine is None:
                stats = PipelineStats(
                    n_total=len(records),
                    n_cached=len(records),
                    n_processed=0,
                    n_errors=0,
                    n_faces=0,
                    elapsed_s=0.0,
                    stage_s=dict.fromkeys(STAGES, 0.0),
                )
            else:
                stats = _index_with_progress(settings, records, engine, index, "indexing")
            if stats.interrupted:  # skip match/export: never write partial reports
                raise _interrupted(stats, t0)
            outcome = _match_and_export(settings, index, gallery, records)
        _print_summary(
            results=outcome.results,
            stats=stats,
            elapsed_s=time.perf_counter() - t0,
            export=outcome.export,
        )


@app.command()
def enroll(
    refs: RefsOpt = None,
    batch_size: BatchOpt = None,
    max_side: MaxSideOpt = None,
    provider: ProviderOpt = None,
    verbose: VerboseOpt = False,
    cache_dir: CacheDirOpt = None,
    det_size: DetSizeOpt = None,
    det_thresh: DetThreshOpt = None,
    flip_augment: FlipOpt = None,
) -> None:
    """Enroll refs that are not fresh and print the quality table and pairwise similarity."""
    with _guard(verbose):
        settings = _settings(**locals())
        setup_logging(settings)
        engine = _make_engine(settings)
        from photos_search.enroll import build_gallery

        with _open_index(settings, engine) as index:
            refs_list = _collect_refs(settings, index, engine=engine, allow_enroll=True)
        if not any(r.usable for r in refs_list):
            if refs_list:
                _print_enroll_table(refs_list, None)
            _require_usable_refs(settings, refs_list)  # raises EnrollmentError (exit 1)
        gallery = build_gallery(refs_list, flip_augment=settings.flip_augment)
        _print_enroll_table(refs_list, gallery)
        for w in gallery.warnings:  # like run: logged once, the console handler renders it
            logger.warning("refs: %s", w)
        logger.info("enroll summary: %d refs, %d usable", len(refs_list), gallery.n_usable)


def _print_enroll_table(refs: Sequence[RefFace], gallery: Gallery | None) -> None:
    ordered = sorted(refs, key=lambda r: r.record.rel_path)
    mean_sim: dict[str, float | None] = {}
    if gallery is not None:
        mean_sim = {
            r.record.rel_path: m for r, m in zip(gallery.refs, gallery.mean_sim, strict=True)
        }
    table = Table(title="reference photos")
    for col in ("ref", "faces", "det_score", "face_px", "quality", "mean_sim", "notes"):
        table.add_column(col, justify="left" if col in ("ref", "notes") else "right")
    for r in ordered:
        ms = mean_sim.get(r.record.rel_path)
        notes = "; ".join([*([r.error] if r.error else []), *r.warnings])
        quality = "[green]ok[/green]" if r.usable else "[red]excluded[/red]"
        table.add_row(
            r.record.rel_path,
            str(r.n_faces),
            f"{r.det_score:.2f}",
            f"{r.face_px:.0f}",
            quality,
            "-" if ms is None else f"{ms:.2f}",
            notes,
        )
    console.print(table)
    if gallery is None or gallery.pairwise.shape[0] < 2:
        return
    usable = [r for r in gallery.refs if r.usable]
    pw = Table(title="pairwise cosine similarity (usable refs)")
    pw.add_column("")
    for i in range(len(usable)):
        pw.add_column(str(i), justify="right")
    for i, r in enumerate(usable):
        pw.add_row(f"{i}: {r.record.rel_path}", *(f"{float(v):.2f}" for v in gallery.pairwise[i]))
    console.print(pw)


@app.command()
def scan(
    inputs: InputsOpt = None,
    workers: WorkersOpt = None,
    batch_size: BatchOpt = None,
    max_side: MaxSideOpt = None,
    provider: ProviderOpt = None,
    verbose: VerboseOpt = False,
    cache_dir: CacheDirOpt = None,
    det_size: DetSizeOpt = None,
    det_thresh: DetThreshOpt = None,
    drive: DriveOpt = None,
    drive_concurrency: DriveConcurrencyOpt = None,
    drive_max_files: DriveMaxFilesOpt = None,
    drive_max_depth: DriveMaxDepthOpt = None,
    drive_timeout: DriveTimeoutOpt = None,
    drive_tier: DriveTierOpt = None,
    drive_thumb_size: DriveThumbSizeOpt = None,
    drive_escalate_band: DriveEscalateBandOpt = None,
    drive_wait_on_block: DriveWaitOnBlockOpt = None,
    drive_max_requests: DriveMaxRequestsOpt = None,
) -> None:
    """Scan and index inputs into the cache (no matching)."""
    t0 = time.perf_counter()
    with _guard(verbose):
        if drive:
            links = _parse_links(drive)
            settings = _settings(**_locals_without(locals(), "t0", "links", *_DRIVE_PARAMS))
            _drive_run(
                settings,
                links,
                _drive_overrides(locals()),
                inputs_explicit=_inputs_explicit(inputs),
                t0=t0,
                with_match=False,
            )
            return
        settings = _settings(**_locals_without(locals(), "t0", *_DRIVE_PARAMS))
        setup_logging(settings)
        records = _scan_inputs(settings)
        if not records:  # never prune the cache on an empty scan (unmounted drive, wrong path)
            logger.warning(
                "no images found under %s; keeping the cache (cache prune skipped)",
                settings.inputs,
            )
            _print_summary(results=None, stats=None, elapsed_s=time.perf_counter() - t0)
            return
        engine = _make_engine(settings)
        with _open_index(settings, engine) as index:
            index.prune_missing(settings.inputs, records)
            stats = _index_with_progress(settings, records, engine, index, "indexing")
        if stats.interrupted:
            raise _interrupted(stats, t0)
        _print_summary(results=None, stats=stats, elapsed_s=time.perf_counter() - t0)


@app.command()
def match(
    refs: RefsOpt = None,
    inputs: InputsOpt = None,
    outputs: OutputsOpt = None,
    threshold: ThresholdOpt = None,
    review_threshold: ReviewOpt = None,
    max_side: MaxSideOpt = None,
    provider: ProviderOpt = None,
    export_mode: ExportModeOpt = None,
    verbose: VerboseOpt = False,
    cache_dir: CacheDirOpt = None,
    min_face_px: MinFaceOpt = None,
    det_size: DetSizeOpt = None,
    det_thresh: DetThreshOpt = None,
    flip_augment: FlipOpt = None,
    prune_exports: PruneOpt = None,
    drive: DriveOpt = None,
    drive_concurrency: DriveConcurrencyOpt = None,
    drive_timeout: DriveTimeoutOpt = None,
) -> None:
    """Re-match from the cache only (never decodes images or creates model sessions)."""
    t0 = time.perf_counter()
    with _guard(verbose):
        if drive:
            links = _parse_links(drive)
            settings = _settings(**_locals_without(locals(), "t0", "links", *_DRIVE_PARAMS))
            _drive_match(
                settings,
                links,
                _drive_overrides(locals()),
                inputs_explicit=_inputs_explicit(inputs),
                t0=t0,
            )
            return
        settings = _settings(**_locals_without(locals(), "t0", *_DRIVE_PARAMS))
        # Never creates the cache (or its logs dir) or downloads models (§6.5).
        if not settings.cache_path.is_file():
            raise CacheError(
                f"no cache at {settings.cache_path}; run 'photos-search run' or 'scan' first"
            )
        setup_logging(settings)
        fingerprint = resolve_fingerprint(settings)
        with FaceIndex(settings.cache_path, fingerprint, create=False) as index:
            gallery = get_gallery(settings, index, engine=None, allow_enroll=False)
            records = _scan_inputs(settings)
            if not records:
                _keep_previous_outputs(settings, t0)
                return
            outcome = _match_and_export(settings, index, gallery, records)
        n_missing = sum(1 for r in outcome.results if r.error == NOT_INDEXED_ERROR)
        if n_missing:
            err_console.print(
                f"[yellow]warning:[/yellow] {n_missing} inputs are not indexed; "
                "run 'photos-search scan'"
            )
        _print_summary(
            results=outcome.results,
            stats=None,
            elapsed_s=time.perf_counter() - t0,
            export=outcome.export,
        )


@app.command()
def evaluate(
    positives: Annotated[
        Path, typer.Option("--positives", help="Folder of photos that contain the owner.")
    ] = Path("eval/positive"),
    negatives: Annotated[
        Path, typer.Option("--negatives", help="Folder of photos without the owner.")
    ] = Path("eval/negative"),
    json_path: Annotated[
        Path | None, typer.Option("--json", help="Write the sweep and recommendation as JSON.")
    ] = None,
    refs: RefsOpt = None,
    workers: WorkersOpt = None,
    batch_size: BatchOpt = None,
    max_side: MaxSideOpt = None,
    provider: ProviderOpt = None,
    verbose: VerboseOpt = False,
    cache_dir: CacheDirOpt = None,
    min_face_px: MinFaceOpt = None,
    det_size: DetSizeOpt = None,
    det_thresh: DetThreshOpt = None,
    flip_augment: FlipOpt = None,
) -> None:
    """Score labeled folders and sweep thresholds 0.20-0.70 (precision / recall / F1)."""
    with _guard(verbose):
        kw = _locals_without(locals(), "positives", "negatives", "json_path")
        settings = _settings(**kw)
        setup_logging(settings)
        pos_dir = positives.expanduser().resolve()
        neg_dir = negatives.expanduser().resolve()
        out_json = json_path.expanduser().resolve() if json_path is not None else None
        if out_json is not None and not (
            out_json.is_relative_to(settings.outputs) or out_json.is_relative_to(settings.cache_dir)
        ):
            raise ConfigError(
                f"--json path {out_json} must be inside outputs ({settings.outputs}) "
                f"or cache_dir ({settings.cache_dir})"
            )
        engine = _make_engine(settings)
        scores: dict[str, list[float | None]] = {}
        with _open_index(settings, engine) as index:
            gallery = get_gallery(settings, index, engine=engine, allow_enroll=True)
            for label, root in (("positive", pos_dir), ("negative", neg_dir)):
                records = _scan_inputs(settings, root)
                index.prune_missing(root, records)
                stats = _index_with_progress(settings, records, engine, index, label)
                if stats.interrupted:
                    raise typer.Exit(EXIT_INTERRUPTED)
                results = match_images(
                    index.load_face_matrix(records),
                    gallery,
                    threshold=settings.threshold,
                    review_threshold=settings.review_threshold,
                    min_face_px=settings.min_face_px,
                )
                scores[label] = [r.best_score for r in results]
        rows = sweep_thresholds(scores["positive"], scores["negative"])
        rec_match, rec_review = recommend_thresholds(rows)

        table = Table(
            title=f"threshold sweep ({len(scores['positive'])} positive, "
            f"{len(scores['negative'])} negative)"
        )
        for col in ("threshold", "tp", "fp", "tn", "fn", "precision", "recall", "f1"):
            table.add_column(col, justify="right")
        for r in rows:
            style = "bold green" if r.threshold in (rec_match, rec_review) else None
            table.add_row(
                f"{r.threshold:.2f}",
                str(r.tp),
                str(r.fp),
                str(r.tn),
                str(r.fn),
                f"{r.precision:.3f}",
                f"{r.recall:.3f}",
                f"{r.f1:.3f}",
                style=style,
            )
        console.print(table)
        console.print(
            f"recommended threshold (max recall at precision >= 0.98): "
            f"{'none' if rec_match is None else f'{rec_match:.2f}'}"
        )
        console.print(
            f"recommended review_threshold (lowest with precision >= 0.80): "
            f"{'none' if rec_review is None else f'{rec_review:.2f}'}"
        )
        if out_json is not None:
            doc = {
                "n_positive": len(scores["positive"]),
                "n_negative": len(scores["negative"]),
                "recommended": {"threshold": rec_match, "review_threshold": rec_review},
                "rows": [dataclasses.asdict(r) for r in rows],
            }
            atomic_write_text(out_json, json.dumps(doc, indent=2) + "\n")


@app.command()
def bench(
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Only the first N inputs.")
    ] = None,
    repeat: Annotated[int, typer.Option("--repeat", min=1, help="Cold runs to time.")] = 1,
    warm: Annotated[bool, typer.Option("--warm", help="Also time a cached match.")] = False,
    refs: RefsOpt = None,
    inputs: InputsOpt = None,
    workers: WorkersOpt = None,
    batch_size: BatchOpt = None,
    max_side: MaxSideOpt = None,
    provider: ProviderOpt = None,
    verbose: VerboseOpt = False,
    cache_dir: CacheDirOpt = None,
    min_face_px: MinFaceOpt = None,
    det_size: DetSizeOpt = None,
    det_thresh: DetThreshOpt = None,
) -> None:
    """Time the indexing pipeline on inputs with a temporary cold cache."""
    import resource

    with _guard(verbose):
        settings = _settings(**_locals_without(locals(), "limit", "repeat", "warm", "resource"))
        setup_logging(settings)
        records = _scan_inputs(settings)
        if limit is not None:
            records = records[:limit]
        engine = _make_engine(settings)  # includes warmup, before any timing
        bench_dir = settings.cache_dir / f"bench-{os.getpid()}"
        try:
            for k in range(repeat):
                shutil.rmtree(bench_dir, ignore_errors=True)
                with FaceIndex(bench_dir / "index.sqlite3", engine.model_fingerprint) as index:
                    stats = _index_with_progress(
                        settings, records, engine, index, f"bench {k + 1}/{repeat}"
                    )
                    if stats.interrupted:
                        raise typer.Exit(EXIT_INTERRUPTED)
                    console.print(
                        f"run {k + 1}: {stats.n_processed} images, {stats.n_faces} faces, "
                        f"{stats.elapsed_s:.2f} s, [bold]{_rate_text(stats)} images/sec[/bold]"
                    )
                    _print_stage_times(stats)
                    if warm and k == repeat - 1:
                        gallery = get_gallery(settings, index, engine=engine, allow_enroll=True)
                        t = time.perf_counter()
                        fm = index.load_face_matrix(records)
                        match_images(
                            fm,
                            gallery,
                            threshold=settings.threshold,
                            review_threshold=settings.review_threshold,
                            min_face_px=settings.min_face_px,
                        )
                        console.print(
                            f"warm match: {len(records)} images in "
                            f"{1000 * (time.perf_counter() - t):.1f} ms"
                        )
        finally:
            shutil.rmtree(bench_dir, ignore_errors=True)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_mb = rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
        console.print(
            f"peak RSS: {rss_mb:.0f} MB; settings: workers={settings.workers} "
            f"batch_size={settings.batch_size} max_side={settings.max_side}"
        )


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _ram_gb() -> str:
    try:
        return f"{os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024**3:.1f} GB"
    except (ValueError, OSError, AttributeError):
        return "unknown"


@app.command()
def doctor(
    provider: ProviderOpt = None,
    batch_size: BatchOpt = None,
    max_side: MaxSideOpt = None,
    verbose: VerboseOpt = False,
    cache_dir: CacheDirOpt = None,
    det_size: DetSizeOpt = None,
    det_thresh: DetThreshOpt = None,
) -> None:
    """Report the environment, providers, models, fingerprint and cache stats."""
    with _guard(verbose):
        settings = _settings(**locals())
        _configure_logging(settings, to_file=False)  # doctor writes no log file
        problems: list[str] = []
        table = Table(title="photos-search doctor", show_header=False)
        table.add_column("item", style="bold")
        table.add_column("value")
        table.add_row("OS", platform.platform())
        table.add_row("arch", platform.machine())
        table.add_row("CPUs", str(os.cpu_count()))
        table.add_row("RAM", _ram_gb())
        table.add_row("Python", platform.python_version())
        for pkg in ("onnxruntime", "insightface", "numpy", "opencv-python-headless", "pillow"):
            table.add_row(pkg, _pkg_version(pkg))

        try:
            from photos_search import engine as eng
        except ImportError as exc:
            eng = None
            problems.append(f"engine unavailable: {exc}")
        if eng is not None:
            table.add_row("available providers", ", ".join(eng.available_providers()))
            table.add_row("provider preference", settings.provider)
            try:
                table.add_row(
                    "selected providers", ", ".join(eng.select_providers(settings.provider))
                )
            except eng.EngineError as exc:
                problems.append(str(exc))
            table.add_row("PIPELINE_VERSION", str(eng.PIPELINE_VERSION))
            det = eng.DEFAULT_MODEL_DIR / eng.DET_MODEL_NAME
            rec = eng.DEFAULT_MODEL_DIR / eng.REC_MODEL_NAME
            for p in (det, rec):
                present = p.is_file()
                size = f"{p.stat().st_size / 1e6:.1f} MB" if present else "MISSING"
                table.add_row(f"model {p.name}", f"{p} ({size})")
                if not present:
                    problems.append(f"model missing: {p} (run 'photos-search enroll' to download)")
            fingerprint: str | None = None
            if not problems:
                try:
                    with err_console.status("Creating sessions..."):
                        engine = eng.FaceEngine.from_settings(settings)
                    table.add_row("effective det providers", ", ".join(engine.det_providers))
                    table.add_row("effective rec providers", ", ".join(engine.rec_providers))
                    table.add_row("provider tag", engine.provider_tag)
                    fingerprint = engine.model_fingerprint
                    table.add_row("model fingerprint", fingerprint)
                except eng.EngineError as exc:
                    problems.append(f"session creation failed: {exc}")
            if settings.cache_path.is_file() and fingerprint is not None:
                with FaceIndex(settings.cache_path, fingerprint) as index:
                    st = index.stats()
                table.add_row(
                    "cache",
                    f"{st.path} ({st.size_bytes / 1e6:.1f} MB): {st.n_images} images, "
                    f"{st.n_faces} faces, {st.n_errors} errors, {st.n_refs} refs, "
                    f"{st.n_stale_rows} stale rows",
                )
            else:
                table.add_row(
                    "cache",
                    f"{settings.cache_path} (not created yet)"
                    if not settings.cache_path.is_file()
                    else str(settings.cache_path),
                )
        console.print(table)
        drive_table = Table(title="Drive", show_header=False)
        drive_table.add_column("item", style="bold")
        drive_table.add_column("value")
        for item, value in _drive_doctor_rows():
            drive_table.add_row(item, Text(value))
        console.print(drive_table)
        for p in problems:
            err_console.print(f"[red]problem:[/red] {p}")
        if problems:
            raise typer.Exit(EXIT_FATAL)


@cache_app.command("clear")
def cache_clear(
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask for confirmation.")] = False,
    cache_dir: CacheDirOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Delete all cached images, faces and refs (all fingerprints) and VACUUM."""
    with _guard(verbose):
        settings = _settings(cache_dir=cache_dir, verbose=verbose)
        setup_logging(settings)
        path = settings.cache_path
        if not path.is_file():
            console.print(f"no cache at {path}; nothing to clear")
            return
        if not yes and not typer.confirm(f"Delete all cached rows in {path}?"):
            raise typer.Exit(0)
        fp = read_meta(path, "last_fingerprint") or "unknown"
        with FaceIndex(path, fp) as index:
            before = index.stats()
            index.clear()
        console.print(
            f"cleared {path}: {before.n_images + before.n_refs + before.n_stale_rows} "
            f"image/ref rows "
            f"({before.size_bytes / 1e6:.1f} MB before)"
        )


def _locals_without(values: dict[str, Any], *names: str) -> dict[str, Any]:
    """Command locals minus non-settings names."""
    return {k: v for k, v in values.items() if k not in names}


__all__ = [
    "RefsChangedError",
    "app",
    "cache_app",
    "get_gallery",
    "match_and_export",
    "resolve_fingerprint",
    "setup_logging",
]
