"""Installed as sitecustomize in the logging tests to exercise python -m src.main."""

from __future__ import annotations

import logging
import multiprocessing
import os
import queue
import sys
from logging.handlers import RotatingFileHandler
from multiprocessing.queues import Queue
from pathlib import Path
from unittest.mock import patch

import uvicorn

from src.workers.model_worker import WorkerJob, _WorkerMessage, run_worker


class FakeEngine:
    log_handler: logging.FileHandler | None = None

    def load(self) -> None:
        for handler in logging.getLogger().handlers:
            if isinstance(handler, logging.FileHandler):
                self.log_handler = handler

    def release(self) -> None:
        pass

    def transcribe_file(self, path: str, **params: object) -> dict[str, str]:
        logger = logging.getLogger("probe.engine")
        logger.info("fake engine info")
        logger.warning("fake engine warning")
        return {"text": "fake transcript"}


def _run_fake_worker(jobs: Queue[WorkerJob | None], results: Queue[_WorkerMessage]) -> None:
    # spawn must re-import the real service entry point before running this target.
    assert hasattr(sys.modules["__mp_main__"], "app")
    engine = FakeEngine()
    with patch("src.workers.model_worker.create_engine", return_value=engine):
        try:
            run_worker(jobs, results, "mlx", "fake-model", 0)
        finally:
            if engine.log_handler is not None:
                assert engine.log_handler.stream is None


def _probe_worker() -> None:
    ctx = multiprocessing.get_context("spawn")
    jobs = ctx.Queue()
    results = ctx.Queue()
    worker = ctx.Process(target=_run_fake_worker, args=(jobs, results))
    worker.start()
    try:
        assert results.get(timeout=5) == ("READY", None)
        jobs.put(WorkerJob("job", "fake.wav", {}))
        assert results.get(timeout=5) == ("RESULT", "job", {"text": "fake transcript"})
        jobs.put(None)
        worker.join(timeout=5)
        assert worker.exitcode == 0
        try:
            extra = results.get_nowait()
        except queue.Empty:
            pass
        else:
            raise AssertionError(f"Unexpected worker IPC message: {extra!r}")
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=2)
        worker.close()
        jobs.close()
        results.close()
        jobs.join_thread()
        results.join_thread()


def run_without_listening(server: uvicorn.Server) -> None:
    """Replace only the network loop, after Uvicorn has configured logging."""
    server.started = True
    logging.getLogger("local_asr.main").warning("parent app café")
    try:
        raise RuntimeError("probe traceback marker")
    except RuntimeError:
        logging.getLogger("uvicorn.error").exception("probe ASGI failure")
    logging.getLogger("uvicorn.access").info(
        '%s - "%s %s HTTP/%s" %d', "127.0.0.1:1", "GET", "/probe-access-line", "1.1", 200,
    )

    mode = os.environ["LOG_PROBE"]
    if mode == "worker":
        parent_log = Path(os.environ["LOG_FILE"])
        # Keep the parent's open descriptor but make any child open visible on disk.
        parent_log.rename(parent_log.with_suffix(".saved"))
        _probe_worker()
        assert not parent_log.exists()
    elif mode == "rotate":
        for handler in logging.getLogger().handlers:
            if isinstance(handler, RotatingFileHandler):
                handler.maxBytes = 256
        for index in range(16):
            logging.getLogger("local_asr.main").warning("rotation record %s %s", index, "x" * 180)


os.umask(0)
uvicorn.Server.run = run_without_listening  # type: ignore[method-assign]
