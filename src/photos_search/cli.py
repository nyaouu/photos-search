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
import time
import warnings
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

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

from photos_search.config import ConfigError, Settings, load_settings, settings_to_dict
from photos_search.export import (
    ExportStats,
    atomic_write_text,
    export_results,
    read_manifest_count,
    write_reports,
)
from photos_search.index import CacheError, FaceIndex, read_meta
from photos_search.matcher import (
    NOT_INDEXED_ERROR,
    match_images,
    recommend_thresholds,
    summarize,
    sweep_thresholds,
)
from photos_search.pipeline import STAGES, PipelineError, index_records
from photos_search.types import (
    EngineProtocol,
    Gallery,
    ImageRecord,
    ImageResult,
    IndexProtocol,
    PipelineStats,
    RefFace,
)

if TYPE_CHECKING:
    from photos_search.engine import FaceEngine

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

console = Console()
err_console = Console(stderr=True)

EXIT_FATAL = 1
EXIT_INTERRUPTED = 130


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
    try:
        yield
    except typer.Exit:
        raise
    except KeyboardInterrupt:
        err_console.print("[yellow]interrupted[/yellow]")
        raise typer.Exit(EXIT_INTERRUPTED) from None
    except Exception as exc:
        if not isinstance(exc, _fatal_types()):
            raise
        if verbose:
            err_console.print_exception()
        msg = str(exc)
        if isinstance(exc, sqlite3.Error):
            msg = f"cache is busy/locked; is another photos-search running? ({exc})"
        err_console.print(f"[red]error:[/red] {msg}")
        logger.info("fatal: %s", exc, exc_info=True)  # file log only
        raise typer.Exit(EXIT_FATAL) from None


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


def _fully_cached_index(settings: Settings, records: Sequence[ImageRecord]) -> _CachedRun | None:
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
            if not todo:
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
) -> None:
    """Enroll refs, index inputs incrementally, match, export, and write reports."""
    t0 = time.perf_counter()
    with _guard(verbose):
        settings = _settings(**_locals_without(locals(), "t0"))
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
) -> None:
    """Scan and index inputs into the cache (no matching)."""
    t0 = time.perf_counter()
    with _guard(verbose):
        settings = _settings(**_locals_without(locals(), "t0"))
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
) -> None:
    """Re-match from the cache only (never decodes images or creates model sessions)."""
    t0 = time.perf_counter()
    with _guard(verbose):
        settings = _settings(**_locals_without(locals(), "t0"))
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
