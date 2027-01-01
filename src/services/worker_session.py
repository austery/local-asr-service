"""One resident worker lifetime, including its IPC reader and completion waiters."""

import asyncio
import logging
import queue
from collections.abc import Callable, Coroutine
from contextlib import suppress
from typing import ClassVar, Literal

from src.core.base_engine import ErrorKind, describe_exception
from src.services.job_metrics import JobMetrics
from src.workers.model_worker import WorkerJob
from src.workers.transport import ProcessTransport, WorkerAlarmError, WorkerConfig, WorkerTransport

_POLL_SECONDS = 0.01
_EXIT_REASON_TIMEOUT_SECONDS = 2.0
_STARTUP_MESSAGE_SIZE = 2
_RESULT_MESSAGE_SIZE = 3
_TYPED_ERROR_SIZE = 4


class WorkerUnavailableError(RuntimeError):
    """Pending work was interrupted by a switch or a recoverable worker exit."""

    kind: ClassVar[ErrorKind] = ErrorKind.WORKER_UNAVAILABLE


class WorkerRemoteError(RuntimeError):
    """Exception raised in the worker, reconstructed without importing its class."""

    def __init__(self, kind: ErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class WorkerSession:
    """Ensure a worker, enqueue jobs, and close it without exposing process state.

    start/close serialize lifetime changes. enqueue is synchronous and must follow
    start under the caller's admission lock. Cancelling a waiter releases its slot,
    not native inference. A replacement never starts before disposal completes.
    """

    def __init__(
        self, transport_factory: Callable[[WorkerConfig], WorkerTransport] = ProcessTransport,
        *, startup_timeout: float = 120.0,
    ) -> None:
        self._factory = transport_factory
        self._startup_timeout = startup_timeout
        self._transport: WorkerTransport | None = None
        self._config: WorkerConfig | None = None
        self._reader: asyncio.Task[None] | None = None
        self._pending: dict[str, asyncio.Future[object]] = {}
        self._metrics: dict[str, tuple[JobMetrics, asyncio.Future[object]]] = {}
        # Insertion order follows the serial queue even after a waiter cancels.
        self._sent: dict[str, None] = {}
        self._lifetime_lock = asyncio.Lock()

    @property
    def alive(self) -> bool:
        return self._config is not None and self._transport is not None and self._transport.is_alive()

    @property
    def pending_count(self) -> int:
        return sum(not future.done() for future in self._pending.values())

    async def start(self, config: WorkerConfig) -> None:
        async with self._lifetime_lock:
            alive = self.alive
            if self._config == config and alive:
                return
            await finish_cleanup(self._dispose("switch" if alive else "restart"))
            transport = self._factory(config)
            self._transport = transport
            try:
                transport.start()
                await self._wait_ready(transport)
            except BaseException:
                await finish_cleanup(self._dispose("failed_start"))
                raise
            self._config = config
            self._reader = asyncio.create_task(self._read_results(transport))

    def enqueue(self, job: WorkerJob, metrics: JobMetrics | None = None) -> asyncio.Future[object]:
        if not self.alive or self._transport is None:
            raise RuntimeError("Worker is not ready")
        if job.uid in self._sent:
            raise RuntimeError(f"Duplicate in-flight request ID: {job.uid}")
        future: asyncio.Future[object] = asyncio.get_running_loop().create_future()
        self._pending[job.uid] = future
        if metrics is not None:
            self._metrics[job.uid] = metrics, future
        future.add_done_callback(lambda done: self._forget(job.uid, done))
        try:
            self._transport.send(job)
        except BaseException:
            future.cancel()
            self._forget(job.uid, future)
            raise
        self._sent[job.uid] = None
        return future

    async def close(self, *, model_switch: bool = False) -> None:
        await finish_cleanup(self._locked_close(model_switch=model_switch))

    async def _locked_close(self, *, model_switch: bool) -> None:
        async with self._lifetime_lock:
            await self._dispose("switch" if model_switch else "shutdown")

    async def _dispose(self, reason: Literal["switch", "restart", "shutdown", "failed_start"]) -> None:
        if reason in ("switch", "restart") and self._reader is not None and self._config is not None and not self.alive:
            # Death can precede delivery of IDLE_EXIT, and EOF can precede the
            # exit code. Give the reader time to classify the exit before disposal.
            await asyncio.wait({self._reader}, timeout=_EXIT_REASON_TIMEOUT_SECONDS)
        self._config = None
        error_type = WorkerUnavailableError if reason == "switch" else RuntimeError
        self._fail_pending(error_type("Worker terminated (model switch or shutdown)"))
        if self._reader is not None:
            self._reader.cancel()
            with suppress(asyncio.CancelledError):
                await self._reader
            self._reader = None
        if self._transport is not None:
            await asyncio.to_thread(self._transport.close)
            self._transport = None

    async def _wait_ready(self, transport: WorkerTransport) -> None:
        deadline = asyncio.get_running_loop().time() + self._startup_timeout
        while True:
            try:
                message = transport.receive()
            except queue.Empty:
                if asyncio.get_running_loop().time() >= deadline:
                    raise RuntimeError("Worker failed to start within startup timeout") from None
                await asyncio.sleep(_POLL_SECONDS)
                continue
            if message == ("READY", None):
                return
            if isinstance(message, tuple) and len(message) == _STARTUP_MESSAGE_SIZE and message[0] == "LOAD_ERROR":
                raise RuntimeError(f"Worker failed to load model: {message[1]}")
            raise RuntimeError(f"Worker sent unexpected startup message: {message!r}")

    async def _read_results(self, transport: WorkerTransport) -> None:
        try:
            while True:
                try:
                    message = transport.receive()
                except queue.Empty:
                    await asyncio.sleep(_POLL_SECONDS)
                    continue
                if message == ("IDLE_EXIT", None):
                    raise WorkerUnavailableError("Worker exited while idle")
                self._deliver(message)
        except Exception as exc:
            self._config = None
            self._fail_pending(exc)
            # Dispose even with no subsequent request. start/close join this task
            # before reusing the slot; cleanup failure keeps the transport owned.
            try:
                await finish_cleanup(asyncio.to_thread(transport.close))
            except Exception as disposal_error:
                # The next start/close retries disposal and exposes any failure.
                logging.getLogger(__name__).error(
                    "Worker disposal failed; retaining transport: %s", describe_exception(disposal_error),
                )

    def _deliver(self, message: object) -> None:
        if isinstance(message, tuple | list) and message and message[0] == "METRICS":
            self._deliver_metrics(message)
            return
        if not isinstance(message, tuple) or len(message) < _RESULT_MESSAGE_SIZE:
            raise RuntimeError(f"Invalid worker result message: {message!r}")
        tag, uid = message[:2]
        if not isinstance(uid, str):
            raise RuntimeError("Worker result has no request ID")
        error: RuntimeError | None
        if tag == "RESULT" and len(message) == _RESULT_MESSAGE_SIZE:
            error = None
        elif tag == "ERROR" and len(message) == _TYPED_ERROR_SIZE:
            kind = ErrorKind.INTERNAL
            with suppress(ValueError):
                kind = ErrorKind(message[2])
            error = WorkerRemoteError(kind, str(message[3]))
        elif tag == "ERROR" and len(message) == _RESULT_MESSAGE_SIZE:
            error = RuntimeError(str(message[2]))
        else:
            raise RuntimeError(f"Invalid worker result message: {message!r}")
        self._sent.pop(uid, None)
        self._metrics.pop(uid, None)
        future = self._pending.pop(uid, None)
        if future is not None and not future.done():
            if error is None:
                future.set_result(message[2])
            else:
                future.set_exception(error)

    def _deliver_metrics(self, message: tuple[object, ...] | list[object]) -> None:
        if not isinstance(message, tuple) or len(message) != _RESULT_MESSAGE_SIZE:
            return
        _, uid, payload = message
        if type(uid) is not str or type(payload) is not dict:
            return
        registration = self._metrics.get(uid)
        if registration is not None and not registration[1].done():
            with suppress(Exception):
                registration[0].receive(payload)

    def _forget(self, uid: str, future: asyncio.Future[object]) -> None:
        if self._pending.get(uid) is future:
            self._pending.pop(uid)
            self._metrics.pop(uid, None)

    def _fail_pending(self, error: Exception) -> None:
        if isinstance(error, WorkerAlarmError):
            self._fail_timed_out_job(error)
            error = WorkerUnavailableError("Worker exited after an inference deadline")
        for future in self._pending.values():
            if not future.done():
                future.set_exception(error)
        self._pending.clear()
        self._sent.clear()
        self._metrics.clear()

    def _fail_timed_out_job(self, error: WorkerAlarmError) -> None:
        uid = next(iter(self._sent), None)
        if uid is None:
            return
        logging.getLogger(__name__).error("[%s] %s", uid, error)
        future = self._pending.pop(uid, None)
        if future is not None and not future.done():
            future.set_exception(WorkerRemoteError(ErrorKind.DEADLINE_EXCEEDED, str(error)))


async def finish_cleanup(operation: Coroutine[object, object, None]) -> None:
    """Delay caller cancellation until owned cleanup has finished, including retries."""
    cleanup = asyncio.create_task(operation)
    cancelled = False
    while not cleanup.done():
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            cancelled = True
    cleanup.result()
    if cancelled:
        raise asyncio.CancelledError
