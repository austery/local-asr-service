"""ModelWorker subprocess entry point for memory-isolated audio inference jobs.

Runs inside a child process. Communicates with the parent via multiprocessing
Queues using a simple IPC protocol:

  ("READY", None)          — engine loaded, ready for jobs
  ("LOAD_ERROR", str)      — engine.load() failed; process exits with code 1
  ("METRICS", uid, values) — optional start marker or job measurements
  ("RESULT", uid, result)  — job succeeded
  ("ERROR", uid, kind, message) — job failed; kind is an ErrorKind string value
  ("IDLE_EXIT", None)      — idle timeout reached; process exits with code 0
"""
from __future__ import annotations

import logging
import queue
import resource
import signal
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from multiprocessing import Queue
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from src.config import LOG_FILE, LOG_LEVEL, open_log_file
from src.core import describe_exception, get_error_kind, model_registry
from src.core.model_registry import MOSS_MODEL_ID, moss_policy, moss_timeout

if TYPE_CHECKING:
    from src.core.alignment_port import AlignmentPort
    from src.core.base_engine import ASREngine
    from src.core.diarization_port import DiarizationPort

logger = logging.getLogger(__name__)
_LOG_FORMAT = "[worker] %(asctime)s %(levelname)s %(message)s"
_LOG_DATE_FORMAT = "%H:%M:%S"

# The last two fields carry the ErrorKind value and exception message as plain strings.
type _WorkerErrorMessage = tuple[Literal["ERROR"], str, str, str]
type _Metrics = dict[str, float | int | str]
_WorkerMessage = (
    tuple[Literal["READY", "IDLE_EXIT"], None]
    | tuple[Literal["LOAD_ERROR"], str]
    | tuple[Literal["RESULT"], str, object]
    | tuple[Literal["METRICS"], str, _Metrics]
    | _WorkerErrorMessage
)


class _MlxJobPeak(Protocol):
    job_peak_memory: int | None


def _moss_timeout(params: dict[str, object]) -> float:
    return moss_timeout(moss_policy(params.get("language")), params.get("duration_seconds"))


@contextmanager
def _inference_deadline(model_id: str, params: dict[str, object] | None = None) -> Iterator[None]:
    """Bound MOSS inference inside this isolated worker, including native calls."""
    if model_id != MOSS_MODEL_ID:
        yield
        return
    timeout = model_registry.MOSS_INFERENCE_TIMEOUT_SECONDS if params is None else _moss_timeout(params)
    # SIG_DFL lets the OS terminate even when a native inference call hangs.
    # This worker owns its alarm; the parent's existing liveness check handles exit.
    previous_handler = signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


@dataclass
class WorkerJob:
    """Picklable job descriptor passed from parent → worker via Queue."""

    uid: str
    temp_file_path: str
    params: dict[str, Any]
    job_kind: Literal["transcribe", "align", "diarize"] = field(default="transcribe")
    requested_model_spec_alias: str | None = field(default=None)
    requested_aligner_alias: str | None = field(default=None)
    requested_diarizer_alias: str | None = field(default=None)
    collect_metrics: bool = False


def create_engine(engine_type: str, model_id: str) -> ASREngine:
    """Thin wrapper around the factory; imported lazily to keep this module
    importable in the main process without triggering heavy ML framework loads."""
    from src.core.factory import _create_by_type  # noqa: PLC0415

    return _create_by_type(engine_type, model_id)


def create_diarizer(alias: str) -> DiarizationPort:
    """Construct a diarizer from the registry alias."""
    from src.core.diarization_registry import lookup_diarizer  # noqa: PLC0415
    from src.core.mlx_sortformer_diarizer import MlxSortformerDiarizer  # noqa: PLC0415

    spec = lookup_diarizer(alias)
    if spec.runtime == "mlx":
        return MlxSortformerDiarizer(model_id=spec.model_id)
    raise ValueError(f"Unsupported diarization runtime: {spec.runtime}")


def create_aligner(alias: str) -> AlignmentPort:
    """Construct an aligner from the registry alias."""
    from src.core.alignment_registry import lookup_aligner  # noqa: PLC0415
    from src.core.mlx_qwen_forced_aligner import MlxQwenForcedAligner  # noqa: PLC0415

    spec = lookup_aligner(alias)
    if spec.runtime == "mlx":
        return MlxQwenForcedAligner(model_id=spec.model_id)
    raise ValueError(f"Unsupported alignment runtime: {spec.runtime}")


def _put_result(q: Queue[_WorkerMessage], item: _WorkerMessage) -> None:
    """Send a worker IPC message using the public Queue API."""
    q.put(item)


def _release_diarizers(diarizers: dict[str, DiarizationPort]) -> None:
    for alias, diarizer in diarizers.items():
        try:
            diarizer.release()
        except Exception as exc:
            logger.warning(
                "diarizer.release() failed during worker cleanup for %s: %s",
                alias, describe_exception(exc),
            )


def _release_aligners(aligners: dict[str, AlignmentPort]) -> None:
    for alias, aligner in aligners.items():
        try:
            aligner.release()
        except Exception as exc:
            logger.warning(
                "aligner.release() failed during worker cleanup for %s: %s",
                alias, describe_exception(exc),
            )


def _get_or_create_diarizer(
    diarizers: dict[str, DiarizationPort],
    alias: str,
) -> DiarizationPort:
    diarizer = diarizers.get(alias)
    if diarizer is None:
        diarizer = create_diarizer(alias)
        diarizer.load()
        diarizers[alias] = diarizer
    return diarizer


def _get_or_create_aligner(
    aligners: dict[str, AlignmentPort],
    alias: str,
) -> AlignmentPort:
    aligner = aligners.get(alias)
    if aligner is None:
        aligner = create_aligner(alias)
        aligner.load()
        aligners[alias] = aligner
    return aligner


def _transcribe_with_deadline(
    engine: ASREngine, job: WorkerJob, model_id: str, metrics: _Metrics | None = None,
) -> object:
    with _inference_deadline(model_id, job.params):
        started = None
        if metrics is not None:
            with suppress(Exception):
                started = monotonic()
        try:
            return engine.transcribe_file(
                job.temp_file_path,
                language=job.params.get("language", "auto"),
                output_format=job.params.get("output_format", "txt"),
                with_timestamp=job.params.get("with_timestamp", False),
                use_itn=job.params.get("use_itn", True),
            )
        finally:
            if metrics is not None and started is not None:
                with suppress(Exception):
                    metrics["asr.inference_s"] = monotonic() - started


def _send_metrics(results: Queue[_WorkerMessage], uid: str, values: _Metrics) -> None:
    with suppress(Exception):
        _put_result(results, ("METRICS", uid, values))


def _memory_metrics(engine: ASREngine, engine_type: str, jobs: int, values: _Metrics) -> None:
    if engine_type == "mlx":
        peak = getattr(engine, "job_peak_memory", None)
        cast(_MlxJobPeak, engine).job_peak_memory = None
        method = "mlx_peak_per_job"
    elif engine_type == "funasr":
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        method = "process_peak_rss"
    else:
        return
    if type(peak) is int and peak > 0:
        values.update({"asr.memory.peak_bytes": peak, "asr.memory.method": method})
        if engine_type == "funasr":
            values["asr.memory.process_jobs"] = jobs


def _transcribe_recorded(
    engine: ASREngine, job: WorkerJob, config: tuple[str, str], jobs: int, results: Queue[_WorkerMessage],
) -> object:
    engine_type, model_id = config
    _send_metrics(results, job.uid, {})
    if engine_type == "mlx":
        with suppress(Exception):
            cast(_MlxJobPeak, engine).job_peak_memory = 0
    values: _Metrics = {}
    try:
        return _transcribe_with_deadline(engine, job, model_id, values)
    finally:
        with suppress(Exception):
            _memory_metrics(engine, engine_type, jobs, values)
        _send_metrics(results, job.uid, values)


def run_worker(
    job_queue: Queue[WorkerJob | None],
    result_queue: Queue[_WorkerMessage],
    engine_type: str,
    model_id: str,
    idle_timeout: float,
) -> None:
    """Main loop executed inside the worker subprocess.

    Args:
        job_queue:    Receives WorkerJob instances or None (shutdown sentinel).
        result_queue: Sends IPC tuples back to the parent process.
        engine_type:  Engine backend identifier ("mlx" | "funasr").
        model_id:     Model identifier string passed to the engine.
        idle_timeout: Seconds to wait for a job before triggering IDLE_EXIT.
                      0 means block indefinitely (no idle timeout).
    """
    # Importing src.main in the spawn child configures logging before this runs.
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format=_LOG_FORMAT,
        datefmt=_LOG_DATE_FORMAT,
        force=True,
    )
    root = logging.getLogger()
    file_handler = None
    if LOG_FILE is not None:
        path = LOG_FILE
        try:
            path = path.with_name(f"{path.stem}.worker{path.suffix}")
            file_handler = open_log_file(path)
        except (OSError, ValueError) as exc:
            sys.stderr.write(f"[worker] WARNING Cannot open worker log file {str(path)!r}: {exc}\n")
        else:
            file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, _LOG_DATE_FORMAT))
            root.addHandler(file_handler)

    try:
        _run_worker(job_queue, result_queue, engine_type, model_id, idle_timeout)
    finally:
        if file_handler is not None:
            root.removeHandler(file_handler)
            file_handler.close()


def _run_worker(
    job_queue: Queue[WorkerJob | None],
    result_queue: Queue[_WorkerMessage],
    engine_type: str,
    model_id: str,
    idle_timeout: float,
) -> None:
    try:
        engine = create_engine(engine_type, model_id)
        engine.load()
    except Exception as exc:
        # No job has been accepted yet, so the load error can include its message.
        logger.exception("Failed to load model")
        _put_result(result_queue, ("LOAD_ERROR", str(exc)))
        sys.exit(1)

    _put_result(result_queue, ("READY", None))

    get_timeout: float | None = idle_timeout if idle_timeout > 0 else None
    aligners: dict[str, AlignmentPort] = {}
    diarizers: dict[str, DiarizationPort] = {}
    config = (engine_type, model_id)
    jobs_taken = 0

    try:
        try:
            while True:
                try:
                    job: WorkerJob | None = job_queue.get(timeout=get_timeout)
                except queue.Empty:
                    try:
                        engine.release()
                    except Exception as exc:
                        logger.warning(
                            "engine.release() failed during idle timeout — proceeding with IDLE_EXIT: %s",
                            describe_exception(exc),
                        )
                    _put_result(result_queue, ("IDLE_EXIT", None))
                    sys.exit(0)

                if job is None:
                    logger.info("Received shutdown sentinel — releasing model and exiting")
                    try:
                        engine.release()
                    except Exception as exc:
                        logger.warning("engine.release() failed during shutdown: %s", describe_exception(exc))
                    sys.exit(0)

                jobs_taken += 1
                result: object
                try:
                    if job.job_kind == "diarize":
                        alias = job.requested_diarizer_alias
                        if not alias:
                            raise ValueError("Diarization job requires requested_diarizer_alias")
                        diarizer = _get_or_create_diarizer(diarizers, alias)
                        result = diarizer.diarize_file(job.temp_file_path)
                    elif job.job_kind == "align":
                        alias = job.requested_aligner_alias
                        if not alias:
                            raise ValueError("Alignment job requires requested_aligner_alias")
                        text = job.params.get("text")
                        if not isinstance(text, str) or not text.strip():
                            raise ValueError("Alignment job requires non-empty text")
                        language = job.params.get("language", "English")
                        if not isinstance(language, str):
                            raise ValueError("Alignment job language must be a string")
                        aligner = _get_or_create_aligner(aligners, alias)
                        result = aligner.align_file(
                            job.temp_file_path,
                            text=text,
                            language=language,
                        )
                    elif job.job_kind == "transcribe":
                        result = _dispatch_transcription(engine, job, config, jobs_taken, result_queue)
                    else:
                        raise ValueError(f"Unsupported job_kind: {job.job_kind}")
                    _put_result(result_queue, ("RESULT", job.uid, result))
                except Exception as exc:
                    logger.error("%s failed for job %s: %s", job.job_kind.title(), job.uid, describe_exception(exc))
                    _put_result(result_queue, ("ERROR", job.uid, get_error_kind(exc).value, str(exc)))
        finally:
            _release_aligners(aligners)
            _release_diarizers(diarizers)
    finally:
        aligners.clear()
        diarizers.clear()


def _dispatch_transcription(
    engine: ASREngine, job: WorkerJob, config: tuple[str, str], jobs: int, results: Queue[_WorkerMessage],
) -> object:
    if getattr(job, "collect_metrics", False):
        return _transcribe_recorded(engine, job, config, jobs, results)
    return _transcribe_with_deadline(engine, job, config[1])
