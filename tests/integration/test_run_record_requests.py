"""Exercise run records through the production ASGI stack with synthetic results."""

import asyncio
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import uuid
from functools import partial
from pathlib import Path
from threading import Event, get_ident
from typing import BinaryIO
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from src import main
from src.api import routes
from src.core.base_engine import ErrorKind
from src.core.model_registry import MOSS_MODEL_ID, MOSS_MODEL_REVISION, lookup
from src.services import job_metrics, transcription
from src.services.execution import ExecutionResult
from src.services.job_metrics import JobMetrics
from src.services.run_records import RunRecorder
from src.services.transcription import TranscriptionService
from src.services.worker_session import WorkerSession
from src.workers.model_worker import WorkerJob
from src.workers.transport import WorkerAlarmError, WorkerConfig
from tests.helpers.worker_transport import FakeTransport, WorkerHarness

_ROOT = Path(__file__).resolve().parents[2]
_URL = "/v1/audio/transcriptions"
_AUDIO = b"synthetic audio bytes"
_FILENAME = "PRIVATE_TITLE_J5.wav"
_TRANSCRIPT_MARKER = "PRIVATE_TRANSCRIPT_H2"
_TEXT = f"{_TRANSCRIPT_MARKER} 你好"
_ERROR = "PRIVATE_ERROR_K3"
_LANGUAGE = "PRIVATE_LANGUAGE_M4"
_CUSTOM = "mlx-community/PRIVATE_PATH_U9"
_UNKNOWN = "PRIVATE_UNKNOWN_B7"
_INVALID_ID = "PRIVATE_HEADER_Q8!"
_COMPONENTS = (
    "speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    "speech_fsmn_vad_zh-cn-16k-common-pytorch",
    "punc_ct-transformer_cn-en-common-vocab471067-large",
    "speech_campplus_sv_zh-cn_16k-common",
)


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch) -> Mock:
    async def submit(file, params, *, request_id, model_spec, metrics: JobMetrics | None = None):
        assert await file.read() == _AUDIO
        return ExecutionResult({"text": _TEXT}, model_spec.alias if model_spec else "paraformer")

    fake = Mock(start_worker=AsyncMock(), stop_worker=AsyncMock(), submit=AsyncMock(side_effect=submit))
    monkeypatch.setattr(main, "TranscriptionService", Mock(return_value=fake))
    monkeypatch.setattr(main, "get_model_id", lambda: "paraformer")
    return fake


@pytest.fixture
def records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "records.noindex"
    monkeypatch.setattr(main.app.state, "run_records", RunRecorder(directory, 12), raising=False)
    return directory


def _one(directory: Path) -> dict:
    files = list(directory.glob("runs-*.jsonl"))
    assert len(files) == 1
    lines = files[0].read_text().splitlines()
    assert len(lines) == 1
    for marker in (_TRANSCRIPT_MARKER, _FILENAME, _ERROR, _CUSTOM, _UNKNOWN, _LANGUAGE, "PRIVATE_HEADER_Q8"):
        assert marker.lower() not in lines[0].lower()
    return json.loads(lines[0])


def _paraformer_weights(directory: Path) -> None:
    # Pretend the fake worker populated the cache on its first request.
    for component in _COMPONENTS:
        folder = directory / "models/iic" / component
        folder.mkdir(parents=True)
        (folder / ".msc").write_bytes(b"synthetic index bytes, not a pickle")
        filename = "campplus_cn_common.bin" if "campplus" in component else "model.pt"
        (folder / filename).write_bytes(b"synthetic weights")


@pytest.mark.parametrize(
    ("model", "language", "output_format", "expected_model"),
    [
        (lookup("paraformer").model_id, "AUTO", "verbose_json", "paraformer"),
        (MOSS_MODEL_ID, "EN-US", "json", "moss-transcribe-diarize"),
        ("paraformer", "auto", "txt", "paraformer"),
        ("whisper-1", "auto", "srt", "paraformer"),
        ("paraformer", "auto", "vtt", "paraformer"),
    ],
)
def test_success_records_the_response(
    records: Path, service: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    model: str, language: str, output_format: str, expected_model: str,
) -> None:
    cache = tmp_path / "cache"
    monkeypatch.setenv("MODELSCOPE_CACHE", str(cache))

    async def submit(file, params, *, request_id, model_spec, metrics: JobMetrics):
        assert await file.read() == _AUDIO
        _paraformer_weights(cache)
        if output_format == "vtt":
            return ExecutionResult("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n" + _TEXT + "\n", expected_model)
        if output_format == "srt":
            return ExecutionResult({"text": "1\n00:00:00,000 --> 00:00:01,000\n" + _TEXT + "\n"}, expected_model)
        payload = {"text": _TEXT, "segments": [
            {"text": _TEXT, "speaker": "S01", "end": 2.5},
            {"text": _TEXT, "speaker": "S02", "end": 5.0},
            {"text": _TEXT, "speaker": "S01", "end": 4.0},
        ]}
        if model == MOSS_MODEL_ID:
            payload["duration"] = 7.5
            metrics.values["input.duration_s"] = 6.2
        return ExecutionResult(payload, expected_model)

    service.submit.side_effect = submit
    with TestClient(main.app, root_path="/gateway") as client:
        response = client.post(
            "/gateway" + _URL, files={"file": (_FILENAME, _AUDIO, "audio/wav")},
            data={"model": model, "language": language, "response_format": output_format},
            headers={"X-Client-Request-ID": "bench.20261231T201500Z-ab1234.1.2"},
        )
        run = _one(records)

    assert response.status_code == 200
    assert "X-Client-Request-ID" not in response.headers
    text = response.text if output_format in ("srt", "vtt") else response.json()["text"]
    assert _TEXT in text
    assert run["timestamp"].endswith("+00:00")
    assert run["event_name"] == "asr.job"
    assert run["schema_version"] == 1
    assert run["resource"]["service.name"] == "local-asr-service"
    assert re.fullmatch(r"[a-f0-9]{40}(?:-dirty)?", run["resource"]["service.version"])
    attrs = run["attributes"]
    assert attrs["request.id"] == response.headers["X-Request-ID"]
    assert attrs["request.client_id"] == "bench.20261231T201500Z-ab1234.1.2"
    assert (attrs["run.kind"], attrs["run.id"], attrs["run.repeat"]) == ("benchmark", "20261231T201500Z-ab1234", 2)
    assert attrs["http.response.status_code"] == 200
    assert attrs["input.sha256"] == hashlib.sha256(_AUDIO).hexdigest()
    assert attrs["output.sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert attrs["asr.output.chars"] == len(text)
    assert attrs["asr.language"] == language.lower()
    assert attrs["asr.output.format"] == ("json" if output_format == "verbose_json" else output_format)
    assert attrs["asr.output.with_timestamp"] is False
    assert attrs["gen_ai.request.model"] == ("whisper-1" if model == "whisper-1" else expected_model)
    assert attrs["gen_ai.response.model"] == expected_model
    assert attrs["run.duration_s"] >= 0
    assert "asr.runtime.python" in attrs
    assert "error.type" not in attrs
    for key in ("run.config_id", *(f"run.config.{part}" for part in ("model", "prompt", "runtime", "design"))):
        assert re.fullmatch("[a-f0-9]{64}", attrs[key])
    if output_format in ("json", "verbose_json"):
        assert attrs["asr.output.last_end_s"] == 5.0
        assert attrs["asr.output.speakers"] == 2
    else:
        assert "asr.output.last_end_s" not in attrs
        assert "asr.output.speakers" not in attrs
    if model == MOSS_MODEL_ID:
        assert attrs["input.duration_s"] == 6.2
        assert attrs["asr.model.revision"] == MOSS_MODEL_REVISION
    else:
        assert "input.duration_s" not in attrs
        assert "asr.model.revision" not in attrs
        index_sha = hashlib.sha256(b"synthetic index bytes, not a pickle").hexdigest()
        identity = [lookup("paraformer").model_id, {name: [index_sha, 17] for name in _COMPONENTS}]
        expected = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode())
        assert attrs["run.config.model"] == expected.hexdigest()


@pytest.mark.parametrize("field", ["model", "language", "client_id"])
def test_private_fields_never_enter_records(
    records: Path, service: Mock, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, field: str,
) -> None:
    monkeypatch.setattr(routes, "ALLOW_CUSTOM_MODELS", True)
    with TestClient(main.app) as client, caplog.at_level(logging.INFO):
        response = client.post(
            _URL, files={"file": (_FILENAME, _AUDIO, "audio/wav")},
            data={"model": _CUSTOM} if field == "model" else {"language": _LANGUAGE} if field == "language" else {},
            headers={"X-Client-Request-ID": _INVALID_ID} if field == "client_id" else {},
        )
    assert response.status_code == 200
    attrs = _one(records)["attributes"]
    assert attrs["run.kind"] == "production"
    assert "PRIVATE_HEADER_Q8" not in caplog.text
    assert "X-Client-Request-ID" not in response.headers
    if field == "model":
        assert "gen_ai.request.model" not in attrs and "gen_ai.response.model" not in attrs
        assert "run.config_id" not in attrs
    if field == "language":
        assert "asr.language" not in attrs
    if field == "client_id":
        assert "request.client_id" not in attrs


@pytest.mark.parametrize(("kind", "status"), [
    (ErrorKind.INVALID_INPUT, 400), (ErrorKind.UNSUPPORTED_DURATION, 422), (ErrorKind.INVALID_OUTPUT, 422),
    (ErrorKind.QUEUE_FULL, 503), (ErrorKind.WORKER_UNAVAILABLE, 503),
    (ErrorKind.DEADLINE_EXCEEDED, 504), (ErrorKind.INTERNAL, 500),
])
def test_service_errors_use_error_kind(records: Path, service: Mock, kind: ErrorKind, status: int) -> None:
    error = RuntimeError(_ERROR)
    error.kind = kind
    service.submit.side_effect = error
    with TestClient(main.app) as client:
        response = client.post(_URL, files={"file": (_FILENAME, _AUDIO, "audio/wav")}, data={"model": "qwen3-asr"})
    assert response.status_code == status
    attrs = _one(records)["attributes"]
    assert attrs["error.type"] == kind.value
    assert attrs["http.response.status_code"] == status
    assert attrs["gen_ai.request.model"] == "qwen3-asr"
    assert attrs["input.sha256"] == hashlib.sha256(_AUDIO).hexdigest()
    assert "run.config_id" in attrs
    assert "output.sha256" not in attrs and "gen_ai.response.model" not in attrs


@pytest.mark.parametrize(("case", "status"), [
    ("origin", 403), ("guard_size", 413), ("route_size", 413), ("mime", 415),
    ("empty", 400), ("retired", 400), ("unknown", 400), ("missing", 422),
    ("format", 400),
])
def test_presubmit_rejections_use_status(
    records: Path, service: Mock, monkeypatch: pytest.MonkeyPatch, case: str, status: int,
) -> None:
    monkeypatch.setattr(routes, "MAX_UPLOAD_SIZE_MB", 1)
    monkeypatch.setattr(routes, "ALLOW_CUSTOM_MODELS", False)
    parse_format = Mock(wraps=routes.parse_output_format)
    monkeypatch.setattr(routes, "parse_output_format", parse_format)
    data = {
        "retired": {"model": "apple-speech"},
        "unknown": {"model": _UNKNOWN},
        "format": {"response_format": "bad-format", "model": "qwen3-asr"},
    }.get(case, {})
    headers = {"origin": "not a valid origin"} if case == "origin" else {}
    if case == "guard_size":
        headers["content-length"] = "999999999"
    body = {"empty": b"", "route_size": b"x" * (1024 * 1024 + 1)}.get(case, _AUDIO)
    files = {} if case == "missing" else {"file": (_FILENAME, body, "text/plain" if case == "mime" else "audio/wav")}
    with TestClient(main.app) as client:
        response = client.post(_URL, files=files, data=data, headers=headers)
    assert response.status_code == status
    if case == "format":
        parse_format.assert_called_once_with("bad-format")
    else:
        parse_format.assert_not_called()
    service.submit.assert_not_awaited()
    attrs = _one(records)["attributes"]
    assert attrs["error.type"] == str(status)
    assert attrs["http.response.status_code"] == status
    assert ("input.sha256" in attrs) == (case == "format")
    assert "output.sha256" not in attrs
    assert "asr.output.format" not in attrs and "asr.output.with_timestamp" not in attrs


@pytest.mark.parametrize("hash_fails", [False, True])
def test_route_output_error_has_no_success_fields(
    records: Path, service: Mock, monkeypatch: pytest.MonkeyPatch, hash_fails: bool,
) -> None:
    hashing = Mock(side_effect=OSError(_ERROR) if hash_fails else routes.hash_upload)
    monkeypatch.setattr(routes, "hash_upload", hashing)
    service.submit.side_effect = None
    service.submit.return_value = ExecutionResult(_TEXT, "paraformer")
    with TestClient(main.app) as client:
        response = client.post(_URL, files={"file": (_FILENAME, _AUDIO, "audio/wav")}, data={"response_format": "vtt"})
    assert response.status_code == 422
    attrs = _one(records)["attributes"]
    assert attrs["error.type"] == ErrorKind.INVALID_OUTPUT
    assert "output.sha256" not in attrs and "gen_ai.response.model" not in attrs
    assert "run.config_id" not in attrs
    if hash_fails:
        assert "input.sha256" not in attrs
    else:
        assert attrs["input.sha256"] == hashlib.sha256(_AUDIO).hexdigest()
    hashing.assert_called_once()


async def test_recording_hash_cannot_delay_submission(
    records: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = WorkerHarness()
    submissions: list[str] = []

    def configure(transport: FakeTransport) -> None:
        def complete(job: WorkerJob) -> None:
            submissions.append(transport.config.model_id)
            transport.messages.put(("RESULT", job.uid, {"text": _TEXT}))

        transport.on_send = complete

    harness.configure = configure
    monkeypatch.setattr(main, "TranscriptionService", partial(
        TranscriptionService, worker_session=WorkerSession(harness.factory),
    ))
    monkeypatch.setattr(main, "get_model_id", lambda: "paraformer")
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "missing-model-cache"))

    loop = asyncio.get_running_loop()
    loop_thread = get_ident()
    hash_started = asyncio.Event()
    release_hash = Event()
    hash_threads: list[int] = []
    hash_upload = routes.hash_upload

    def gated_hash(file: BinaryIO) -> str:
        hash_threads.append(get_ident())
        if len(hash_threads) == 1:
            loop.call_soon_threadsafe(hash_started.set)
            if not release_hash.wait(timeout=5):
                raise TimeoutError("First upload hash was not released")
        return hash_upload(file)

    monkeypatch.setattr(routes, "hash_upload", gated_hash)
    files = {"file": (_FILENAME, _AUDIO, "audio/wav")}
    async with main.app.router.lifespan_context(main.app):
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            async with asyncio.TaskGroup() as requests:
                first = requests.create_task(client.post(_URL, files=files, data={"model": "whisper-1"}))
                try:
                    await asyncio.wait_for(hash_started.wait(), timeout=3)
                    second = await asyncio.wait_for(
                        client.post(_URL, files=files, data={"model": "qwen3-asr"}), timeout=3,
                    )
                finally:
                    release_hash.set()

    assert len(hash_threads) == 2 and loop_thread not in hash_threads
    assert first.result().status_code == second.status_code == 200
    assert (first.result().json()["model"], second.json()["model"]) == ("paraformer", "qwen3-asr")
    assert submissions == [lookup("paraformer").model_id, lookup("qwen3-asr").model_id]
    lines = next(records.glob("runs-*.jsonl")).read_text().splitlines()
    assert len(lines) == 2
    assert all(json.loads(line)["attributes"]["input.sha256"] == hashlib.sha256(_AUDIO).hexdigest() for line in lines)


@pytest.mark.parametrize(("outcome", "expected_status"), [("success", 200), ("error", 500), ("alarm", 504)])
async def test_admitted_metrics_reach_the_run_record(
    records: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, expected_status: int,
) -> None:
    now = 100.0

    class AlarmTransport(FakeTransport):
        def start(self) -> None:
            nonlocal now
            now = 104.0
            super().start()

        def receive(self) -> object:
            message = super().receive()
            if isinstance(message, WorkerAlarmError):
                raise message
            return message

    transports: asyncio.Queue[FakeTransport] = asyncio.Queue()

    def factory(config: WorkerConfig) -> FakeTransport:
        transport = AlarmTransport(config)
        transports.put_nowait(transport)
        return transport

    session = WorkerSession(factory)
    monkeypatch.setattr(main, "TranscriptionService", partial(TranscriptionService, worker_session=session))
    monkeypatch.setattr(main, "get_model_id", lambda: "paraformer")
    monkeypatch.setattr(job_metrics, "monotonic", lambda: now)
    monkeypatch.setattr(transcription, "monotonic", lambda: now)
    validated_duration = Mock(return_value=3.5)
    extra_probe = Mock(side_effect=AssertionError("MOSS duration was already checked"))
    monkeypatch.setattr("src.services.execution.probe_audio_duration", validated_duration)
    monkeypatch.setattr(transcription, "probe_audio_duration", extra_probe)

    async with main.app.router.lifespan_context(main.app):
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            data = {"model": MOSS_MODEL_ID, "language": "en", "with_timestamp": "true"}
            files = {"file": (_FILENAME, _AUDIO, "audio/wav")}
            waiting = None
            async with asyncio.TaskGroup() as requests:
                running = requests.create_task(client.post(_URL, files=files, data=data))
                transport = await asyncio.wait_for(transports.get(), 1)
                job = await transport.next_job()
                assert job.collect_metrics and job.params["duration_seconds"] == 3.5
                if outcome == "alarm":
                    waiting = requests.create_task(client.post(_URL, files=files, data=data))
                    assert (await transport.next_job()).collect_metrics
                now = 108.0
                transport.messages.put(("METRICS", job.uid, {}))
                if outcome == "alarm":
                    transport.messages.put(WorkerAlarmError("worker alarm"))
                else:
                    transport.messages.put(("METRICS", job.uid, {
                        "asr.inference_s": 1.5, "asr.memory.method": "mlx_peak_per_job", "asr.memory.peak_bytes": 64,
                    }))
                    if outcome == "error":
                        transport.messages.put(("ERROR", job.uid, "internal", "engine failed"))
                    else:
                        transport.messages.put(("RESULT", job.uid, {"text": _TEXT, "duration": 1.0}))

    runs = [json.loads(line)["attributes"] for line in next(records.glob("runs-*.jsonl")).read_text().splitlines()]
    by_id = {attrs["request.id"]: attrs for attrs in runs}
    response = running.result()
    assert response.status_code == expected_status
    attrs = by_id[response.headers["X-Request-ID"]]
    assert attrs["http.response.status_code"] == expected_status
    assert attrs["asr.queue_s"] == attrs["asr.load_s"] == 4.0
    assert attrs["asr.output.with_timestamp"] is True
    assert attrs["input.duration_s"] == 3.5
    if waiting is None:
        validated_duration.assert_called_once()
        assert attrs["asr.inference_s"] == 1.5
        assert attrs["asr.memory.method"] == "mlx_peak_per_job" and attrs["asr.memory.peak_bytes"] == 64
    else:
        assert validated_duration.call_count == 2
        assert "asr.inference_s" not in attrs and not any(key.startswith("asr.memory.") for key in attrs)
        assert attrs["error.type"] == "deadline_exceeded"
        assert waiting.result().status_code == 503
        queued = by_id[waiting.result().headers["X-Request-ID"]]
        assert queued["http.response.status_code"] == 503 and queued["error.type"] == "worker_unavailable"
        assert not {"asr.queue_s", "asr.load_s", "asr.inference_s"} & queued.keys()
    extra_probe.assert_not_called()
    assert session._metrics == {}


async def test_cancelled_asgi_task_still_records(
    records: Path, service: Mock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    submitted = asyncio.Event()
    hashing = Mock(wraps=routes.hash_upload)
    monkeypatch.setattr(routes, "hash_upload", hashing)

    async def pending(*args, **kwargs):
        submitted.set()
        await asyncio.Future()

    service.submit.side_effect = pending
    async with main.app.router.lifespan_context(main.app):
        async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
            task = asyncio.create_task(client.post(_URL, files={"file": (_FILENAME, _AUDIO, "audio/wav")}))
            try:
                await asyncio.wait_for(submitted.wait(), 3)
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
    attrs = _one(records)["attributes"]
    assert attrs["error.type"] == "cancelled"
    assert "http.response.status_code" not in attrs
    assert "input.sha256" not in attrs
    hashing.assert_not_called()


def test_unexpected_exception_is_reraised(
    records: Path, service: Mock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(routes, "_resolve_model", Mock(side_effect=RuntimeError(_ERROR)))
    with TestClient(main.app) as client, pytest.raises(RuntimeError, match=_ERROR):
        client.post(_URL, files={"file": (_FILENAME, _AUDIO, "audio/wav")})
    attrs = _one(records)["attributes"]
    assert attrs["error.type"] == "internal"
    assert "http.response.status_code" not in attrs


def test_only_transcription_posts_with_a_recorder_write(
    records: Path, service: Mock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    hashing = Mock(side_effect=AssertionError("hashing should be disabled"))
    monkeypatch.setattr(routes, "hash_upload", hashing)
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
        assert client.get(_URL).status_code == 405
        assert client.post("/missing").status_code == 404
        monkeypatch.setattr(main.app.state, "run_records", None)
        assert client.post(_URL, files={"file": (_FILENAME, _AUDIO, "audio/wav")}).status_code == 200
    hashing.assert_not_called()
    assert list(records.iterdir()) == []


@pytest.mark.parametrize("failure", ["hash", "write", "both"])
def test_recording_failure_is_invisible(
    records: Path, service: Mock, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, failure: str,
) -> None:
    read = tempfile.SpooledTemporaryFile.read

    def fail_hash(file, size=-1):
        if size == 1024 * 1024:
            read(file, 2)
            raise OSError(_ERROR)
        return read(file, size)

    recorder = main.app.state.run_records
    monkeypatch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=1))
    if failure in ("hash", "both"):
        monkeypatch.setattr(tempfile.SpooledTemporaryFile, "read", fail_hash)
    if failure in ("write", "both"):
        monkeypatch.setattr(recorder, "write", Mock(side_effect=OSError(_ERROR)))
    with TestClient(main.app) as client:
        with monkeypatch.context() as disabled:
            disabled.setattr(main.app.state, "run_records", None)
            before = client.post(_URL, files={"file": (_FILENAME, _AUDIO, "audio/wav")})
        after = client.post(_URL, files={"file": (_FILENAME, _AUDIO, "audio/wav")})
    assert after.status_code == before.status_code == 200
    assert after.content == before.content
    assert after.headers == before.headers
    warnings = [item.getMessage() for item in caplog.records if item.name == "src.services.run_records"]
    assert warnings == ["Run record failed (OSError)"]
    if failure == "hash":
        assert "input.sha256" not in _one(records)["attributes"]
    else:
        assert list(records.iterdir()) == []


@pytest.mark.parametrize("mode", ["import", "start", "zero", "nonnumeric"])
def test_process_entry_point(tmp_path: Path, mode: str) -> None:
    directory = tmp_path / "records.noindex"
    log_file = tmp_path / "service.log"
    bad_retention = {"zero": "0", "nonnumeric": "bogus"}.get(mode)
    old_file = directory / "runs-2000-01.jsonl"
    if bad_retention:
        directory.mkdir()
        old_file.write_text("retention sentinel\n")
    env = {
        **os.environ, "HOME": str(tmp_path), "PYTHONPATH": os.pathsep.join((str(tmp_path), str(_ROOT))),
        "PYTHON_DOTENV_DISABLED": "1", "LOG_FILE": str(log_file), "PORT": "0", "LOG_LEVEL": "WARNING",
        "MODEL_ID": "paraformer", "RUN_RECORDS": "true", "RUN_RECORDS_DIR": str(directory),
        "RUN_RECORDS_RETENTION_MONTHS": bad_retention or "12",
    }
    if mode == "import":
        command = [sys.executable, "-c", """
from fastapi.testclient import TestClient
from src.main import app
assert not hasattr(app.state, "run_records")
with TestClient(app) as client:
    assert client.get('/health').status_code == 200
assert not hasattr(app.state, "run_records")
"""]
    else:
        (tmp_path / "sitecustomize.py").write_text("""
import asyncio
import uvicorn

def run(server):
    assert server.config.port == 0
    server.config.load()
    async def probe():
        lifespan = server.config.lifespan_class(server.config)
        await lifespan.startup()
        assert not lifespan.should_exit
        server.started = True
        print(f"recorder={hasattr(server.config.app.state, 'run_records')}")
        await lifespan.shutdown()
    asyncio.run(probe())

uvicorn.Server.run = run
""")
        command = [sys.executable, "-m", "src.main"]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "Library").exists()
    if mode == "import":
        assert not directory.exists()
        assert not log_file.exists()
    elif bad_retention:
        assert "recorder=False" in result.stdout
        assert result.stderr.count("Run recording disabled (ValueError)") == 1
        assert str(directory) not in result.stderr
        assert old_file.read_text() == "retention sentinel\n"
        content = log_file.read_text()
        assert content.count("Run recording disabled (ValueError)") == 1
        assert str(directory) not in content
    else:
        assert "recorder=True" in result.stdout
        assert directory.is_dir()
        assert list(directory.iterdir()) == []
