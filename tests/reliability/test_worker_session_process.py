"""Real subprocess lifetime tests, each protected by an outer process watchdog."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
from functools import partial
from multiprocessing import Queue
from multiprocessing.synchronize import Event
from unittest.mock import Mock, patch

import pytest

from src.core.base_engine import get_error_kind
from src.services.job_metrics import JobMetrics
from src.services.worker_session import WorkerSession
from src.workers import model_worker
from src.workers.model_worker import WorkerJob
from src.workers.transport import ProcessTransport, WorkerConfig


@pytest.mark.parametrize("mode", [
    "normal", "idle", "crash", "load_error", "invalid", "timeout", "kill", "large_queue", "stopped",
    "partial_start_exit", "partial_start_wait", "partial_result_exit", "partial_result_wait",
    "partial_start_control", "partial_result_control",
])
def test_real_process_and_feeder_reclamation(mode: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "tests.helpers.worker_session_probe", mode],
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "three lifetimes reclaimed" in result.stdout
    assert "resource_tracker" not in result.stderr
    assert "never retrieved" not in result.stderr


@pytest.mark.parametrize("outcome", ["alarm", "kill", "alarm_metrics"])
def test_real_process_deadline_and_replacement(outcome: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "tests.reliability.test_worker_session_process", outcome],
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "replacement reclaimed" in result.stdout
    assert "resource_tracker" not in result.stderr
    assert "never retrieved" not in result.stderr


def _run_probe_engine(
    queued: Event, outcome: str, jobs: Queue[WorkerJob | None],
    results: Queue[model_worker._WorkerMessage], engine_type: str, model_id: str, idle_timeout: float,
) -> None:
    engine = Mock()

    def transcribe_file(path: str, **options: object) -> str:
        if outcome == "replacement":
            return "fresh result"
        if outcome == "kill":
            os.kill(os.getpid(), signal.SIGKILL)
        signal.pause()
        raise AssertionError("the hanging engine survived")

    moss_timeout = model_worker._moss_timeout

    def wait_for_queued_job(params: dict[str, object]) -> float:
        assert queued.wait(5), "parent did not enqueue both jobs"
        return moss_timeout(params)

    engine.transcribe_file.side_effect = transcribe_file
    with (
        patch.object(model_worker, "create_engine", return_value=engine),
        patch.object(model_worker, "LOG_FILE", None),
        patch.object(model_worker, "_moss_timeout", side_effect=wait_for_queued_job),
        patch.object(model_worker.model_registry, "MOSS_INFERENCE_TIMEOUT_SECONDS", 0.05 if outcome == "alarm" else 900),
    ):
        model_worker.run_worker(jobs, results, engine_type, model_id, idle_timeout)


class _ExitRecordingTransport(ProcessTransport):
    exit_code: int | None = None

    def _reap(self) -> None:
        super()._reap()
        self.exit_code = self._process.exitcode


async def _probe_deadline(outcome: str) -> None:
    collect_metrics = outcome == "alarm_metrics"
    if collect_metrics:
        outcome = "alarm"
    config = WorkerConfig("mlx", model_worker.MOSS_MODEL_ID, 0)
    queued = multiprocessing.Event()
    transports: list[_ExitRecordingTransport] = []

    def factory(config: WorkerConfig) -> ProcessTransport:
        target = partial(_run_probe_engine, queued, "replacement" if transports else outcome)
        with patch("src.workers.transport.run_worker", target):
            transport = _ExitRecordingTransport(config)
        transports.append(transport)
        return transport

    session = WorkerSession(factory, startup_timeout=5)
    try:
        await session.start(config)
        if collect_metrics:
            running_metrics, waiting_metrics = JobMetrics(queued_at=1.0), JobMetrics(queued_at=1.0)
            running = session.enqueue(
                WorkerJob("running", "probe.wav", {"language": "en"}, collect_metrics=True), running_metrics,
            )
            waiting = session.enqueue(
                WorkerJob("queued", "probe.wav", {"language": "en"}, collect_metrics=True), waiting_metrics,
            )
        else:
            running = session.enqueue(WorkerJob("running", "probe.wav", {"language": "en"}))
            waiting = session.enqueue(WorkerJob("queued", "probe.wav", {"language": "en"}))
        queued.set()
        failures = await asyncio.wait_for(asyncio.gather(running, waiting, return_exceptions=True), 5)
        await session.start(config)
        original, replacement = transports
        expected_signal = signal.SIGALRM if outcome == "alarm" else signal.SIGKILL
        assert original.exit_code == -expected_signal
        assert isinstance(failures[0], RuntimeError) and isinstance(failures[1], RuntimeError)
        expected_kinds = ["deadline_exceeded", "worker_unavailable"] if outcome == "alarm" else ["internal", "internal"]
        assert [get_error_kind(error).value for error in failures] == expected_kinds, failures
        assert session.pending_count == 0
        if collect_metrics:
            assert running_metrics.values == {"asr.queue_s": 1.0}
            assert waiting_metrics.values == {} and session._metrics == {}
            fresh_metrics = JobMetrics(queued_at=1.0)
            fresh = session.enqueue(
                WorkerJob("fresh", "probe.wav", {"language": "en"}, collect_metrics=True), fresh_metrics,
            )
        else:
            fresh = session.enqueue(WorkerJob("fresh", "probe.wav", {"language": "en"}))
        assert await asyncio.wait_for(fresh, 5) == "fresh result"
        if collect_metrics:
            assert fresh_metrics.values.keys() == {"asr.queue_s", "asr.inference_s"}
            assert fresh_metrics.values["asr.queue_s"] == 1.0 and session._metrics == {}
    finally:
        await session.close()
    assert replacement.exit_code == 0
    assert not multiprocessing.active_children()
    assert not any(t.name in {"ASRResultReader", "QueueFeederThread"} for t in threading.enumerate())
    print("replacement reclaimed")


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    if sys.argv[1] == "alarm_metrics":
        with patch("src.services.job_metrics.monotonic", return_value=2.0):
            asyncio.run(_probe_deadline(sys.argv[1]))
    else:
        asyncio.run(_probe_deadline(sys.argv[1]))
