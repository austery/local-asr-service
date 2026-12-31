"""Unit tests for model_worker subprocess entry point."""
import logging
import multiprocessing
import queue
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.base_engine import TranscriptionInputError, describe_exception
from src.workers.model_worker import WorkerJob, run_worker


class DecoderInputError(TranscriptionInputError):
    pass


def test_describe_exception_handles_cycle_and_missing_tracebacks() -> None:
    error = RuntimeError("unraised-error-marker")
    error.add_note("unraised-note-marker")
    cause = ValueError("unraised-cause-marker")
    error.__cause__ = cause
    error.__context__ = TypeError("unused context")
    cause.__context__ = error

    output = describe_exception(error)

    assert output.count("builtins.RuntimeError [no traceback]") == 1
    assert "builtins.ValueError [no traceback]" in output
    assert "exception chain cycle" in output
    assert "TypeError" not in output
    assert "marker" not in output


def _get_result(result_q):
    return result_q.get(timeout=1.0)


def _make_job(uid="job-1", path="/tmp/test.wav", params=None):
    return WorkerJob(
        uid=uid,
        temp_file_path=path,
        params=params or {"language": "auto", "output_format": "txt", "with_timestamp": False},
    )


def _make_diarize_job(
    uid="diarize-1",
    path="/tmp/test.wav",
    requested_diarizer_alias="sortformer-diar",
):
    return WorkerJob(
        uid=uid,
        temp_file_path=path,
        params={},
        job_kind="diarize",
        requested_diarizer_alias=requested_diarizer_alias,
    )


def _make_align_job(
    uid="align-1",
    path="/tmp/test.wav",
    requested_aligner_alias="qwen3-forced-aligner",
):
    return WorkerJob(
        uid=uid,
        temp_file_path=path,
        params={"text": "hello world", "language": "English"},
        job_kind="align",
        requested_aligner_alias=requested_aligner_alias,
    )


def _make_custom_kind_job(
    uid="custom-kind-1",
    path="/tmp/test.wav",
    job_kind="summarize",
):
    return WorkerJob(
        uid=uid,
        temp_file_path=path,
        params={},
        job_kind=job_kind,  # type: ignore[arg-type]
    )


class TestRunWorker:
    @pytest.fixture(autouse=True)
    def isolate_worker_logging(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        monkeypatch.setattr("src.workers.model_worker.LOG_FILE", None)
        monkeypatch.setattr("src.workers.model_worker.LOG_LEVEL", "INFO")
        root = logging.getLogger()
        level = root.level
        # Keep basicConfig(force=True) from closing the parent's handlers.
        with patch.object(root, "handlers", []):
            try:
                yield
            finally:
                for handler in root.handlers:
                    handler.close()
                root.setLevel(level)

    def test_sends_ready_after_load(self):
        """Worker must put READY on result_queue after engine.load() succeeds."""
        job_q = multiprocessing.Queue()
        result_q = multiprocessing.Queue()
        job_q.put(None)  # immediate shutdown after READY

        mock_engine = MagicMock()

        with (
            patch("src.workers.model_worker.create_engine", return_value=mock_engine),
            pytest.raises(SystemExit),
        ):
            run_worker(job_q, result_q, engine_type="mlx", model_id="test-model", idle_timeout=0)

        msg = _get_result(result_q)
        assert msg == ("READY", None)
        mock_engine.load.assert_called_once()

    def test_sends_load_error_if_load_fails(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str],
    ) -> None:
        """Worker must put LOAD_ERROR and exit if model load raises."""
        monkeypatch.setattr("src.workers.model_worker.LOG_FILE", tmp_path / "service.log")
        job_q = queue.Queue()
        result_q = queue.Queue()

        mock_engine = MagicMock()
        mock_engine.load.side_effect = RuntimeError("out of memory")

        with (
            patch("src.workers.model_worker.create_engine", return_value=mock_engine),
            pytest.raises(SystemExit) as exit_info,
        ):
            run_worker(job_q, result_q, engine_type="mlx", model_id="test-model", idle_timeout=0)

        assert exit_info.value.code == 1
        assert _get_result(result_q) == ("LOAD_ERROR", "out of memory")
        assert "RuntimeError: out of memory" in capfd.readouterr().err
        assert "RuntimeError: out of memory" in (tmp_path / "service.worker.log").read_text(encoding="utf-8")

    def test_transcribes_job_and_puts_result(self):
        """Worker processes a job and puts (RESULT, uid, output) on result_queue."""
        job_q = multiprocessing.Queue()
        result_q = multiprocessing.Queue()

        job = _make_job(uid="abc-123")
        job_q.put(job)
        job_q.put(None)  # shutdown

        mock_engine = MagicMock()
        mock_engine.transcribe_file.return_value = {"text": "hello world", "segments": None}

        with (
            patch("src.workers.model_worker.create_engine", return_value=mock_engine),
            pytest.raises(SystemExit),
        ):
            run_worker(job_q, result_q, engine_type="funasr", model_id="para", idle_timeout=0)

        ready = _get_result(result_q)
        assert ready == ("READY", None)
        result_msg = _get_result(result_q)
        assert result_msg[0] == "RESULT"
        assert result_msg[1] == "abc-123"

    @pytest.mark.parametrize(("error_type", "wire_kind"), [
        (TranscriptionInputError, "invalid_input"),
        (DecoderInputError, "invalid_input"),
        (ValueError, "internal"),
        (RuntimeError, "internal"),
    ])
    def test_puts_error_on_transcription_failure(
        self, error_type: type[Exception], wire_kind: str, monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path, capfd: pytest.CaptureFixture[str],
    ) -> None:
        """Keep the original IPC message and emit only safe diagnostics."""
        monkeypatch.setattr("src.workers.model_worker.LOG_FILE", tmp_path / "service.log")
        job_q = queue.Queue()
        result_q = queue.Queue()

        job = _make_job(uid="fail-1")
        job_q.put(job)
        job_q.put(None)

        mock_engine = MagicMock()
        marker = "worker-transcript-marker"
        cause_marker = "worker-cause-marker"

        def fail_transcription(*args: object, **kwargs: object) -> None:
            try:
                raise ValueError(cause_marker)
            except ValueError as cause:
                raise error_type(marker) from cause

        mock_engine.transcribe_file.side_effect = fail_transcription

        with (
            patch("src.workers.model_worker.create_engine", return_value=mock_engine),
            pytest.raises(SystemExit),
        ):
            run_worker(job_q, result_q, engine_type="funasr", model_id="para", idle_timeout=0)

        assert _get_result(result_q) == ("READY", None)
        err_msg = _get_result(result_q)
        assert err_msg == ("ERROR", "fail-1", wire_kind, marker)
        assert type(err_msg[2]) is str

        stdout, stderr = capfd.readouterr()
        for output in (stdout + stderr, (tmp_path / "service.worker.log").read_text(encoding="utf-8")):
            assert "Transcribe failed for job fail-1" in output
            assert f"{error_type.__module__}.{error_type.__qualname__}" in output
            assert "builtins.ValueError" in output
            assert "in _run_worker" in output
            assert "in _transcribe_with_deadline" in output
            assert "test_worker.py:" in output
            assert "in fail_transcription (innermost)" in output
            assert "raise error_type(marker)" not in output
            assert marker not in output
            assert cause_marker not in output

    @pytest.mark.parametrize("cleanup", ["idle timeout", "shutdown", "aligner", "diarizer"])
    def test_release_warnings_omit_exception_messages(
        self, cleanup: str, capfd: pytest.CaptureFixture[str],
    ) -> None:
        job_q = queue.Queue()
        result_q = queue.Queue()
        mock_engine = MagicMock()
        mock_adapter = MagicMock()
        marker = "release-transcript-marker"
        cause_marker = "release-cause-marker"

        def fail_release() -> None:
            try:
                raise ValueError(cause_marker)
            except ValueError as cause:
                raise RuntimeError(marker) from cause

        if cleanup in {"aligner", "diarizer"}:
            mock_adapter.release.side_effect = fail_release
            job_q.put(_make_align_job() if cleanup == "aligner" else _make_diarize_job())
            warning = f"{cleanup}.release() failed during worker cleanup"
        else:
            mock_engine.release.side_effect = fail_release
            warning = f"engine.release() failed during {cleanup}"
        if cleanup != "idle timeout":
            job_q.put(None)

        with (
            patch("src.workers.model_worker.create_engine", return_value=mock_engine),
            patch("src.workers.model_worker.create_aligner", return_value=mock_adapter),
            patch("src.workers.model_worker.create_diarizer", return_value=mock_adapter),
            pytest.raises(SystemExit) as exit_info,
        ):
            run_worker(job_q, result_q, engine_type="mlx", model_id="test-model", idle_timeout=0.01)

        assert exit_info.value.code == 0
        stdout, stderr = capfd.readouterr()
        output = stdout + stderr
        assert f"WARNING {warning}" in output
        assert "builtins.RuntimeError" in output
        assert "builtins.ValueError" in output
        assert "test_worker.py:" in output
        assert "in fail_release" in output
        assert marker not in output
        assert cause_marker not in output

    def test_idle_exit_when_timeout_reached(self):
        """Worker puts IDLE_EXIT and releases engine when queue.get() times out."""
        job_q = multiprocessing.Queue()
        result_q = multiprocessing.Queue()
        # No jobs — let idle timeout fire immediately (timeout=0.01s)

        mock_engine = MagicMock()

        with (
            patch("src.workers.model_worker.create_engine", return_value=mock_engine),
            pytest.raises(SystemExit),
        ):
            run_worker(job_q, result_q, engine_type="mlx", model_id="test", idle_timeout=0.01)

        ready = _get_result(result_q)
        assert ready == ("READY", None)
        idle_exit = _get_result(result_q)
        assert idle_exit == ("IDLE_EXIT", None)
        mock_engine.release.assert_called_once()

    def test_diarizes_job_and_puts_result(self):
        """Worker dispatches diarize jobs through the dedicated diarizer runtime."""
        job_q = multiprocessing.Queue()
        result_q = multiprocessing.Queue()

        job = _make_diarize_job(uid="diarize-ok")
        job_q.put(job)
        job_q.put(None)

        mock_engine = MagicMock()
        mock_diarizer = MagicMock()
        mock_diarizer.diarize_file.return_value = [
            {"speaker": "Speaker 1", "start": 0.0, "end": 1.0},
        ]

        with (
            patch("src.workers.model_worker.create_engine", return_value=mock_engine),
            patch("src.workers.model_worker.create_diarizer", return_value=mock_diarizer),
            pytest.raises(SystemExit),
        ):
            run_worker(job_q, result_q, engine_type="mlx", model_id="test-model", idle_timeout=0)

        ready = _get_result(result_q)
        assert ready == ("READY", None)
        result_msg = _get_result(result_q)
        assert result_msg == (
            "RESULT",
            "diarize-ok",
            [{"speaker": "Speaker 1", "start": 0.0, "end": 1.0}],
        )
        mock_diarizer.diarize_file.assert_called_once_with("/tmp/test.wav")
        mock_diarizer.release.assert_called_once()

    def test_aligns_job_and_puts_result(self):
        """Worker dispatches align jobs through the dedicated forced aligner runtime."""
        job_q = multiprocessing.Queue()
        result_q = multiprocessing.Queue()

        job = _make_align_job(uid="align-ok")
        job_q.put(job)
        job_q.put(None)

        mock_engine = MagicMock()
        mock_aligner = MagicMock()
        mock_aligner.align_file.return_value = [
            {"text": "hello", "start": 0.0, "end": 0.5},
            {"text": "world", "start": 0.5, "end": 1.0},
        ]

        with (
            patch("src.workers.model_worker.create_engine", return_value=mock_engine),
            patch("src.workers.model_worker.create_aligner", return_value=mock_aligner),
            pytest.raises(SystemExit),
        ):
            run_worker(job_q, result_q, engine_type="mlx", model_id="test-model", idle_timeout=0)

        ready = _get_result(result_q)
        assert ready == ("READY", None)
        result_msg = _get_result(result_q)
        assert result_msg == (
            "RESULT",
            "align-ok",
            [
                {"text": "hello", "start": 0.0, "end": 0.5},
                {"text": "world", "start": 0.5, "end": 1.0},
            ],
        )
        mock_aligner.align_file.assert_called_once_with(
            "/tmp/test.wav",
            text="hello world",
            language="English",
        )
        mock_aligner.release.assert_called_once()

    def test_puts_error_on_diarization_failure(self):
        """Worker puts ERROR when the dedicated diarizer raises."""
        job_q = multiprocessing.Queue()
        result_q = multiprocessing.Queue()

        job = _make_diarize_job(uid="diarize-fail")
        job_q.put(job)
        job_q.put(None)

        mock_engine = MagicMock()
        mock_diarizer = MagicMock()
        mock_diarizer.diarize_file.side_effect = RuntimeError("diarizer crashed")

        with (
            patch("src.workers.model_worker.create_engine", return_value=mock_engine),
            patch("src.workers.model_worker.create_diarizer", return_value=mock_diarizer),
            pytest.raises(SystemExit),
        ):
            run_worker(job_q, result_q, engine_type="mlx", model_id="test-model", idle_timeout=0)

        _get_result(result_q)  # READY
        err_msg = _get_result(result_q)
        assert err_msg[0] == "ERROR"
        assert err_msg[1] == "diarize-fail"
        assert err_msg[2] == "internal"
        assert "diarizer crashed" in err_msg[3]

    def test_puts_error_on_unsupported_job_kind(self):
        """Worker rejects unknown job kinds instead of falling through to transcription."""
        job_q = multiprocessing.Queue()
        result_q = multiprocessing.Queue()

        job = _make_custom_kind_job(uid="bad-kind")
        job_q.put(job)
        job_q.put(None)

        mock_engine = MagicMock()

        with (
            patch("src.workers.model_worker.create_engine", return_value=mock_engine),
            pytest.raises(SystemExit),
        ):
            run_worker(job_q, result_q, engine_type="mlx", model_id="test-model", idle_timeout=0)

        _get_result(result_q)  # READY
        err_msg = _get_result(result_q)
        assert err_msg[0] == "ERROR"
        assert err_msg[1] == "bad-kind"
        assert err_msg[2] == "internal"
        assert "Unsupported job_kind" in err_msg[3]
        mock_engine.transcribe_file.assert_not_called()

    def test_puts_error_when_diarize_job_is_missing_alias(self):
        """Worker rejects diarize jobs without a requested diarizer alias."""
        job_q = multiprocessing.Queue()
        result_q = multiprocessing.Queue()

        job = _make_diarize_job(uid="missing-alias", requested_diarizer_alias=None)
        job_q.put(job)
        job_q.put(None)

        mock_engine = MagicMock()

        with (
            patch("src.workers.model_worker.create_engine", return_value=mock_engine),
            pytest.raises(SystemExit),
        ):
            run_worker(job_q, result_q, engine_type="mlx", model_id="test-model", idle_timeout=0)

        _get_result(result_q)  # READY
        err_msg = _get_result(result_q)
        assert err_msg[0] == "ERROR"
        assert err_msg[1] == "missing-alias"
        assert err_msg[2] == "internal"
        assert "requested_diarizer_alias" in err_msg[3]
