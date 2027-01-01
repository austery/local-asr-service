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
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from src import main
from src.api import routes
from src.core.base_engine import ErrorKind
from src.core.model_registry import MOSS_MODEL_ID, MOSS_MODEL_REVISION, lookup
from src.services.execution import ExecutionResult
from src.services.run_records import RunRecorder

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
    async def submit(file, params, *, request_id, model_spec):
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

    async def submit(file, params, *, request_id, model_spec):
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
            payload["duration"] = 6.2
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
    service.submit.assert_not_awaited()
    attrs = _one(records)["attributes"]
    assert attrs["error.type"] == str(status)
    assert attrs["http.response.status_code"] == status
    assert ("input.sha256" in attrs) == (case == "format")
    assert "output.sha256" not in attrs


def test_route_output_error_has_no_success_fields(records: Path, service: Mock) -> None:
    service.submit.side_effect = None
    service.submit.return_value = ExecutionResult(_TEXT, "paraformer")
    with TestClient(main.app) as client:
        response = client.post(_URL, files={"file": (_FILENAME, _AUDIO, "audio/wav")}, data={"response_format": "vtt"})
    assert response.status_code == 422
    attrs = _one(records)["attributes"]
    assert attrs["error.type"] == ErrorKind.INVALID_OUTPUT
    assert "output.sha256" not in attrs and "gen_ai.response.model" not in attrs
    assert "run.config_id" not in attrs


async def test_cancelled_asgi_task_still_records(records: Path, service: Mock) -> None:
    submitted = asyncio.Event()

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
    bad_retention = {"zero": "0", "nonnumeric": "bogus"}.get(mode)
    old_file = directory / "runs-2000-01.jsonl"
    if bad_retention:
        directory.mkdir()
        old_file.write_text("retention sentinel\n")
    env = {
        **os.environ, "HOME": str(tmp_path), "PYTHONPATH": os.pathsep.join((str(tmp_path), str(_ROOT))),
        "PYTHON_DOTENV_DISABLED": "1", "LOG_FILE": "", "PORT": "0", "LOG_LEVEL": "WARNING",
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
import uvicorn

def run(app, **kwargs):
    assert kwargs['port'] == 0
    print(f"recorder={hasattr(app.state, 'run_records')}")

uvicorn.run = run
""")
        command = [sys.executable, "-m", "src.main"]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "Library").exists()
    if mode == "import":
        assert not directory.exists()
    elif bad_retention:
        assert "recorder=False" in result.stdout
        assert result.stderr.count("Run recording disabled (ValueError)") == 1
        assert str(directory) not in result.stderr
        assert old_file.read_text() == "retention sentinel\n"
    else:
        assert "recorder=True" in result.stdout
        assert directory.is_dir()
        assert list(directory.iterdir()) == []
