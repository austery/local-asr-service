import asyncio
import logging
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import cache
from time import monotonic
from typing import ClassVar

from fastapi import UploadFile

from src.adapters.media_probe import probe_audio_duration
from src.core.base_engine import EngineCapabilities, ErrorKind
from src.core.model_registry import ModelSpec
from src.services.execution import (
    ExecutionPlan,
    ExecutionResult,
    TranscriptionResult,
    TranscriptionResultDict,
)
from src.services.job_metrics import JobMetrics
from src.services.worker_session import WorkerSession, finish_cleanup
from src.workers.model_worker import WorkerJob
from src.workers.transport import WorkerConfig


@cache
def _duration_executor() -> ThreadPoolExecutor:
    # Keep optional probes from occupying the pool used for worker cleanup and MOSS checks.
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="asr-duration")


def _recordable_duration(path: str) -> float | None:
    # The exception can contain the upload path, even if nobody awaits the probe.
    with suppress(Exception):
        return probe_audio_duration(path)
    return None


class QueueFullError(RuntimeError):
    kind: ClassVar[ErrorKind] = ErrorKind.QUEUE_FULL

    def __init__(self, message: str = "Service busy: Queue is full.") -> None:
        super().__init__(message)


class TranscriptionService:
    """
    Selects a model and admits requests to the resident worker.

    The worker subprocess self-terminates on idle timeout, allowing the OS to
    reclaim ML framework memory (MPS/CUDA) that cannot be freed in-process.
    """

    def __init__(
        self,
        engine_type: str,
        model_id: str,
        max_queue_size: int = 50,
        initial_model_spec: ModelSpec | None = None,
        idle_timeout: int = 60,
        *,
        worker_session: WorkerSession | None = None,
    ) -> None:
        self._engine_type = engine_type
        self._model_id = model_id
        self._startup_model_spec = initial_model_spec
        self._current_model_spec = initial_model_spec
        self._idle_timeout = idle_timeout
        self._max_queue_size = max_queue_size

        self._admitted = 0
        self._session = worker_session or WorkerSession()
        self._spawn_lock = asyncio.Lock()
        self._stopping = False
        self.is_running = False

        self.logger = logging.getLogger(__name__)

    @property
    def current_model_spec(self) -> ModelSpec | None:
        return self._current_model_spec

    @property
    def model_loaded(self) -> bool:
        """True if worker subprocess is alive."""
        return self._session.alive


    @property
    def capabilities(self) -> EngineCapabilities:
        """Return capabilities from current model spec — no live engine needed."""
        if self._current_model_spec is not None:
            return self._current_model_spec.capabilities
        return EngineCapabilities()

    @property
    def queue_size(self) -> int:
        """Number of requests in flight, including those waiting for startup."""
        return self._resident_job_count()

    @property
    def max_queue_size(self) -> int:
        """Maximum allowed concurrent in-flight jobs."""
        return self._max_queue_size

    async def start_worker(self) -> None:
        """Mark service as running. Worker spawns lazily on first request."""
        self.is_running = True
        self._stopping = False
        self.logger.info("🚦 Service initialized (worker spawns on first request).")

    async def stop_worker(self) -> None:
        """Gracefully stop worker subprocess and result reader."""
        self.is_running = False
        self._stopping = True
        await finish_cleanup(self._stop_resident_session())

    async def _stop_resident_session(self) -> None:
        # Admission owns the entire close/start switch, not only either session call.
        async with self._spawn_lock:
            await self._session.close()

    async def submit(
        self,
        file: UploadFile,
        params: dict[str, object],
        request_id: str = "unknown",
        model_spec: ModelSpec | None = None,
        *,
        metrics: JobMetrics | None = None,
    ) -> ExecutionResult:
        if self._stopping:
            raise RuntimeError("Service is stopping")
        params = dict(params)
        explicit_plan = ExecutionPlan.select(model_spec, self._model_id) if model_spec is not None else None
        if explicit_plan is not None:
            explicit_plan.validate(params)
        if self._resident_job_count() >= self._max_queue_size:
            self.logger.warning(f"[{request_id}] Queue full, rejecting request")
            raise QueueFullError()

        # No await between shutdown/capacity checks and reservation. Requests that wait
        # for worker startup or the duration check count too.
        self._admitted += 1
        temp_dir: str | None = None
        probe: asyncio.Future[float | None] | None = None
        try:
            temp_dir = tempfile.mkdtemp(prefix="asr_task_")
            file_ext = os.path.splitext(file.filename or "upload.wav")[1] or ".wav"
            temp_path = os.path.join(temp_dir, f"original{file_ext}")
            with open(temp_path, "wb") as buf:
                shutil.copyfileobj(file.file, buf)

            if explicit_plan is not None and explicit_plan.is_moss:
                # Let the bounded probe exit before deleting the upload on cancellation.
                await finish_cleanup(self._probe_moss_upload(explicit_plan, temp_path, params))
                if metrics is not None and isinstance(duration := params.get("duration_seconds"), float):
                    metrics.values["input.duration_s"] = duration
            elif metrics is not None:
                with suppress(RuntimeError):
                    probe = asyncio.get_running_loop().run_in_executor(
                        _duration_executor(), _recordable_duration, temp_path,
                    )

            return await self._submit_resident_job(
                temp_file_path=temp_path,
                params=params,
                request_id=request_id,
                plan=explicit_plan,
                admitted=True,
                metrics=metrics,
            )
        finally:
            if probe is not None:
                if not probe.done():
                    probe.cancel()
                elif not probe.cancelled() and (duration := probe.result()) is not None and metrics is not None:
                    metrics.values["input.duration_s"] = duration
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            self._admitted -= 1

    @staticmethod
    async def _probe_moss_upload(plan: ExecutionPlan, path: str, params: dict[str, object]) -> None:
        """Record the checked duration in the job, because the worker scales its alarm from it."""
        params["duration_seconds"] = await asyncio.to_thread(
            plan.validate_audio, path, params.get("language")
        )

    async def _submit_resident_job(
        self,
        temp_file_path: str,
        params: dict[str, object],
        request_id: str,
        plan: ExecutionPlan | None,
        admitted: bool = False,
        metrics: JobMetrics | None = None,
    ) -> ExecutionResult:
        if metrics is not None:
            metrics.queued_at = monotonic()
        if not admitted and self._resident_job_count() >= self._max_queue_size:
            raise QueueFullError()
        # Select passthrough under the same lock that protects model switches.
        # Release it after enqueue, so waiting for inference never serializes
        # admission of other requests or hides them from queue_size.
        async with self._spawn_lock:
            if self._stopping:
                raise RuntimeError("Service is stopping")
            selected = plan or ExecutionPlan.select(self._current_model_spec, self._model_id)
            if plan is None:
                if selected.is_explicit_only and not self.model_loaded:
                    selected = ExecutionPlan.select(self._startup_model_spec, self._model_id)
                selected.validate(params, explicit=False)
            future = await self._enqueue_worker_job(
                temp_file_path=temp_file_path,
                params=params,
                request_id=request_id,
                plan=selected,
                explicit=plan is not None,
                metrics=metrics,
            )
        result = await future
        return ExecutionResult(self._coerce_transcription_result(result), selected.model)

    def _resident_job_count(self) -> int:
        """Count admitted requests and account for jobs submitted directly to the session."""
        return max(self._admitted, self._session.pending_count)

    async def _enqueue_worker_job(
        self,
        temp_file_path: str,
        params: dict[str, object],
        request_id: str,
        plan: ExecutionPlan,
        *,
        explicit: bool,
        metrics: JobMetrics | None,
    ) -> asyncio.Future[object]:
        """Enqueue a transcription while the caller holds _spawn_lock."""
        model_spec = plan.spec
        switching = model_spec != self._current_model_spec
        if switching or not self.model_loaded:
            started = monotonic() if metrics is not None else None
            try:
                if switching:
                    await self._switch_worker(model_spec)
                else:
                    await self._spawn_worker(model_spec)
            finally:
                if metrics is not None and started is not None:
                    metrics.values["asr.load_s"] = monotonic() - started

        # Registration belongs to the ready session, after any old worker exits.
        return self._session.enqueue(WorkerJob(
            uid=request_id,
            temp_file_path=temp_file_path,
            params=params,
            job_kind="transcribe",
            requested_model_spec_alias=model_spec.alias if explicit and model_spec is not None else None,
            collect_metrics=metrics is not None,
        ), metrics=metrics)

    @staticmethod
    def _coerce_transcription_result(result: object) -> TranscriptionResult:
        if isinstance(result, str):
            return result
        if not isinstance(result, dict):
            raise TypeError(f"Expected transcription result as str or dict, got {type(result).__name__}")

        coerced: TranscriptionResultDict = {}
        text = result.get("text", "")
        coerced["text"] = text if isinstance(text, str) else ""

        segments = result.get("segments")
        if segments is None or isinstance(segments, list):
            coerced["segments"] = segments
        else:
            raise TypeError("Expected transcription result 'segments' to be a list or None")

        duration = result.get("duration")
        if isinstance(duration, int | float) and not isinstance(duration, bool):
            coerced["duration"] = float(duration)

        language = result.get("language")
        if isinstance(language, str):
            coerced["language"] = language

        if "unlinked_speakers" in result:
            unlinked = result["unlinked_speakers"]
            if not isinstance(unlinked, list) or not all(isinstance(label, str) for label in unlinked):
                raise TypeError("Expected transcription result 'unlinked_speakers' to be a list of strings")
            coerced["unlinked_speakers"] = unlinked

        return coerced


    async def _spawn_worker(self, model_spec: ModelSpec | None) -> None:
        if self._stopping:
            raise RuntimeError("Service is stopping")
        config = WorkerConfig(
            model_spec.engine_type if model_spec else self._engine_type,
            model_spec.model_id if model_spec else self._model_id,
            self._idle_timeout,
        )
        await self._session.start(config)
        self._current_model_spec = model_spec

    async def _switch_worker(self, new_spec: ModelSpec | None) -> None:
        # Preserve explicit ModelSpec switching even when aliases share a model ID.
        await self._session.close(model_switch=True)
        await self._spawn_worker(new_spec)
