"""
Integration tests for model listing and per-request model selection (SPEC-108, cases MA-1..MA-7).

Uses FastAPI TestClient with a patched TranscriptionService — no real model loading.
The API layer (routes.py) is tested in isolation; subprocess worker logic is covered
by unit tests.
"""

import pickle
import subprocess
import wave
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient
from httpx import Response

from src.api.routes import _ERROR_RESPONSES
from src.core import mlx_engine, model_registry
from src.core.base_engine import (
    EngineCapabilities,
    ErrorKind,
    TranscriptionDurationError,
    TranscriptionInputError,
    TranscriptionOutputError,
)
from src.core.mlx_engine import MlxAudioEngine
from src.core.model_registry import MOSS_MODEL_ID, ModelSpec
from src.core.model_registry import lookup as real_lookup
from src.main import app
from src.services.execution import ExecutionPlan, ExecutionResult, TranscriptionResult
from src.services.transcription import QueueFullError, TranscriptionService
from src.services.worker_session import WorkerRemoteError, WorkerUnavailableError
from src.workers.model_worker import WorkerJob, _transcribe_with_deadline
from tests.helpers.worker_transport import FakeTransport, WorkerHarness


def _make_mock_service(
    capabilities: EngineCapabilities,
    submit_result: object,
    current_model_spec: object = None,
) -> MagicMock:
    """Build a MagicMock that duck-types TranscriptionService for API-layer tests."""
    service = MagicMock(spec=TranscriptionService)
    type(service).capabilities = PropertyMock(return_value=capabilities)
    service.current_model_spec = current_model_spec
    async def submit(
        file: UploadFile, params: dict[str, object], request_id: str = "unknown",
        model_spec: ModelSpec | None = None,
    ) -> ExecutionResult:
        selected = model_spec or current_model_spec
        if not isinstance(selected, ModelSpec):
            selected = ModelSpec("test-model", "test-model", "funasr", "Test runtime", capabilities)
        plan = ExecutionPlan.select(selected, "test-model")
        plan.validate(params, explicit=model_spec is not None)
        return ExecutionResult(cast(TranscriptionResult, submit_result), plan.model)

    service.submit = AsyncMock(side_effect=submit)
    service.start_worker = AsyncMock()
    service.stop_worker = AsyncMock()
    type(service).queue_size = PropertyMock(return_value=0)
    type(service).max_queue_size = PropertyMock(return_value=50)
    return service


@pytest.fixture
def client():
    """TestClient with qwen3-asr as startup model (timestamp, no diarization)."""
    qwen_spec = real_lookup("qwen3-asr")
    mock_service = _make_mock_service(
        qwen_spec.capabilities,
        {"text": "test result", "segments": None, "duration": 1.0},
        current_model_spec=qwen_spec,
    )
    with (
        patch("src.main.TranscriptionService", return_value=mock_service),
        patch("src.main.lookup", return_value=qwen_spec),
        TestClient(app) as c,
    ):
        yield c


@pytest.fixture
def funasr_client():
    """TestClient where startup resolves to paraformer (diarization capable)."""
    paraformer_spec = real_lookup("paraformer")
    mock_service = _make_mock_service(
        paraformer_spec.capabilities,
        {"text": "funasr result", "segments": [], "duration": 1.0},
        current_model_spec=paraformer_spec,
    )
    with (
        patch("src.main.TranscriptionService", return_value=mock_service),
        patch("src.main.lookup", return_value=paraformer_spec),
        TestClient(app) as c,
    ):
        yield c


def _audio_file() -> tuple[str, BytesIO, str]:
    return ("file", BytesIO(b"RIFF\x00\x00\x00\x00WAVEfmt "), "audio/wav")


def test_openapi_transcription_docs_should_use_current_model_aliases() -> None:
    schema = app.openapi()
    operation = schema["paths"]["/v1/audio/transcriptions"]["post"]
    description = operation["description"]
    body_schema_ref = operation["requestBody"]["content"]["multipart/form-data"]["schema"]["$ref"]
    body_schema_name = body_schema_ref.rsplit("/", 1)[-1]
    model_description = schema["components"]["schemas"][body_schema_name]["properties"]["model"][
        "description"
    ]

    assert "model=qwen3-asr" in description
    assert "model=moss-transcribe-diarize" in description
    assert "qwen3-asr-mini" not in description
    assert "qwen3-asr-mini" not in model_description
    assert "'qwen3-asr'" in model_description
    assert "'moss-transcribe-diarize'" in model_description
    for retired in (
        "apple-speech", "qwen3-sortformer", "apple-dictation", "sensevoice-small",
        "deepgram-nova-3-diarize", "nova-3",
    ):
        assert retired not in description
        assert retired not in model_description
    language_description = schema["components"]["schemas"][body_schema_name]["properties"]["language"]["description"]
    assert "MOSS requires explicit 'en'" in language_description
    assert "GET /v1/models" in description
    assert "GET /v1/models" in model_description
    assert "whisper-1" in description
    assert "passthrough" in description
    assert "does not select Whisper" in description
    assert "fresh server starts with `paraformer`" in description
    assert "passthrough" in model_description
    assert "fresh server default is `paraformer`" in model_description


# MA-1
def test_should_return_model_list_on_get_models(client) -> None:
    response = client.get("/v1/models")

    assert response.status_code == 200
    body = response.json()
    assert "models" in body
    aliases = [m["alias"] for m in body["models"]]
    assert "paraformer" in aliases
    assert "qwen3-asr" in aliases


def test_models_endpoint_should_omit_retired_aliases(client: TestClient) -> None:
    response = client.get("/v1/models")

    assert response.status_code == 200
    models = {item["alias"]: item for item in response.json()["models"]}
    for retired in (
        "apple-speech", "qwen3-sortformer", "apple-dictation", "sensevoice-small",
        "deepgram-nova-3-diarize", "nova-3",
    ):
        assert retired not in models
    assert all(model["capabilities"]["emotion_tags"] is False for model in models.values())
    assert models["qwen3-asr"]["requestable"] is True
    moss = models["moss-transcribe-diarize"]
    assert moss["requestable"] is True
    assert moss["capabilities"]["diarization"] is True
    assert moss["capabilities"]["language_detect"] is False
    assert all(model["model_id"] != "nova-3" for model in models.values())


def test_models_endpoint_preserves_local_availability_fields(client: TestClient) -> None:
    response = client.get("/v1/models")

    assert response.status_code == 200
    models = response.json()["models"]
    assert models
    for model in models:
        assert model["requestable"] is True
        assert model["execution_location"] == "local"
        assert model["provider"] is None
        assert model["configured"] is True
        assert model["unavailable_reason"] is None


# MA-2
def test_should_include_current_model_in_get_models_response(client) -> None:
    response = client.get("/v1/models")

    body = response.json()
    # Client fixture resolves startup model to qwen3-asr
    assert body["current"] == "qwen3-asr"


# MA-3
def test_should_succeed_when_valid_alias_provided(client) -> None:
    # With the subprocess architecture, model switching is handled inside submit().
    # The API layer only needs to resolve the alias and pass the spec to submit().
    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "qwen3-asr", "language": "zh"},
        files={"file": _audio_file()},
    )

    assert response.status_code == 200


# MA-4
def test_should_return_400_when_unknown_model_provided(client) -> None:
    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "not-a-real-model", "language": "zh"},
        files={"file": _audio_file()},
    )

    assert response.status_code == 400
    assert "Unknown model" in response.json()["detail"]


def test_should_reject_retired_qwen3_sortformer_before_queuing() -> None:
    qwen_spec = real_lookup("qwen3-asr")
    mock_service = _make_mock_service(
        qwen_spec.capabilities,
        {
            "text": "pipeline result",
            "segments": [{"text": "hello", "start": 0.0, "end": 1.0, "speaker": "Speaker A"}],
            "duration": 1.0,
        },
        current_model_spec=qwen_spec,
    )

    with (
        patch("src.main.TranscriptionService", return_value=mock_service),
        patch("src.main.lookup", return_value=qwen_spec),
        TestClient(app) as c,
    ):
        response = c.post(
            "/v1/audio/transcriptions",
            data={"model": "qwen3-sortformer", "output_format": "json"},
            files={"file": _audio_file()},
        )

    assert response.status_code == 400
    assert "Unknown model" in response.json()["detail"]
    mock_service.submit.assert_not_called()


@pytest.mark.parametrize(("setting", "model"), [
    ("MODEL_ID", "apple-speech"),
    ("MODEL_ID", "apple-speech:speechTranscriber"),
    ("MODEL_ID", "sensevoice-small"),
    ("MODEL_ID", "iic/SenseVoiceSmall"),
    ("MODEL_ID", "deepgram-nova-3-diarize"),
    ("MODEL_ID", "nova-3"),
    ("FUNASR_MODEL_ID", "sensevoice-small"),
    ("FUNASR_MODEL_ID", "iic/SenseVoiceSmall"),
])
def test_retired_model_id_fails_startup_before_constructing_service(setting: str, model: str) -> None:
    with (
        patch.multiple("src.config", ENGINE_TYPE="funasr", MODEL_ID=None),
        patch(f"src.config.{setting}", model),
        patch("src.main.TranscriptionService", autospec=True) as service,
        pytest.raises(ValueError, match="Invalid startup MODEL_ID") as error,
        TestClient(app),
    ):
        pytest.fail("Startup accepted a retired model")
    assert model in str(error.value)
    assert "was retired" in str(error.value)
    service.assert_not_called()


@pytest.mark.parametrize("model", ["moss-transcribe-diarize", MOSS_MODEL_ID])
def test_moss_cannot_be_configured_as_startup_model(model: str) -> None:
    with (
        patch("src.config.MODEL_ID", model),
        patch("src.main.TranscriptionService", return_value=_make_mock_service(EngineCapabilities(), None)) as service,
        pytest.raises(ValueError, match="Invalid startup MODEL_ID: select MOSS explicitly per request"),
        TestClient(app),
    ):
        pytest.fail("Startup accepted MOSS")
    service.assert_not_called()


def test_should_preserve_empty_segments_for_json_response() -> None:
    paraformer_spec = real_lookup("paraformer")
    mock_service = _make_mock_service(
        paraformer_spec.capabilities,
        {"text": "local result", "segments": [], "duration": 1.0, "language": "en-US"},
        current_model_spec=paraformer_spec,
    )

    with (
        patch("src.main.TranscriptionService", return_value=mock_service),
        patch("src.main.lookup", return_value=paraformer_spec),
        TestClient(app) as c,
    ):
        response = c.post(
            "/v1/audio/transcriptions",
            data={"model": "paraformer", "language": "en", "output_format": "json"},
            files={"file": _audio_file()},
        )

    assert response.status_code == 200
    assert response.json()["segments"] == []


# MA-5
def test_should_use_current_model_when_model_field_omitted(client) -> None:
    response = client.post(
        "/v1/audio/transcriptions",
        data={"language": "zh"},
        files={"file": _audio_file()},
    )

    assert response.status_code == 200


def test_should_preserve_detected_language_when_request_uses_auto() -> None:
    qwen_spec = real_lookup("qwen3-asr")
    mock_service = _make_mock_service(
        qwen_spec.capabilities,
        {"text": "test result", "segments": None, "duration": 1.0, "language": "en"},
        current_model_spec=qwen_spec,
    )
    with (
        patch("src.main.TranscriptionService", return_value=mock_service),
        patch("src.main.lookup", return_value=qwen_spec),
        TestClient(app) as c,
    ):
        response = c.post(
            "/v1/audio/transcriptions",
            data={"language": "auto"},
            files={"file": _audio_file()},
        )

    assert response.status_code == 200
    assert response.json()["language"] == "en"


# MA-6
def test_should_return_400_when_srt_requested_with_no_timestamp_model(client) -> None:
    """Capability pre-validation: model with no timestamp support + SRT output → 400."""
    from src.core.base_engine import EngineCapabilities
    from src.core.model_registry import ModelSpec

    no_ts_spec = ModelSpec(
        alias="no-ts-model",
        model_id="mlx-community/no-ts-model",
        engine_type="mlx",
        description="Test model with no timestamp support.",
        capabilities=EngineCapabilities(timestamp=False, diarization=False),
    )

    with patch("src.api.routes.ALLOW_CUSTOM_MODELS", True), patch("src.api.routes.lookup", return_value=no_ts_spec):
        response = client.post(
            "/v1/audio/transcriptions",
            data={"model": "no-ts-model", "output_format": "srt"},
            files={"file": _audio_file()},
        )

    assert response.status_code == 400
    assert "timestamp" in response.json()["detail"].lower()


# MA-7
def test_should_use_current_model_when_whisper_1_provided(client) -> None:
    """whisper-1 is OpenAI's default placeholder — treated as 'use current model'."""
    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "whisper-1", "language": "zh"},
        files={"file": _audio_file()},
    )

    assert response.status_code == 200


# MA-8
def test_should_return_400_when_with_timestamp_requested_with_no_timestamp_model(client) -> None:
    """Capability pre-validation: resolved spec has no timestamp + with_timestamp=True → 400.
    Exercises the resolved_spec.capabilities branch (C3 fix), not the current engine branch."""
    from src.core.base_engine import EngineCapabilities
    from src.core.model_registry import ModelSpec

    no_ts_spec = ModelSpec(
        alias="no-ts-model",
        model_id="mlx-community/no-ts-model",
        engine_type="mlx",
        description="Test model with no timestamp support.",
        capabilities=EngineCapabilities(timestamp=False, diarization=False),
    )

    with patch("src.api.routes.ALLOW_CUSTOM_MODELS", True), patch("src.api.routes.lookup", return_value=no_ts_spec):
        response = client.post(
            "/v1/audio/transcriptions",
            data={"model": "no-ts-model", "with_timestamp": "true"},
            files={"file": _audio_file()},
        )

    assert response.status_code == 400
    assert "with_timestamp" in response.json()["detail"].lower()


# GET /v1/models/current — response includes model_alias field
def test_get_current_model_includes_alias(client) -> None:
    response = client.get("/v1/models/current")

    assert response.status_code == 200
    body = response.json()
    assert "model_alias" in body
    assert body["model_alias"] == "qwen3-asr"


@pytest.mark.parametrize("model", ["paraformer", real_lookup("paraformer").model_id, "whisper-1"])
def test_paraformer_api_preserves_speaker_segments(model: str) -> None:
    spec = real_lookup("paraformer")
    payload = {"text": "Hello.", "duration": 1.0, "language": "en", "segments": [
        {"start": 0.0, "end": 1.0, "text": "Hello.", "speaker": "Speaker 0"},
    ]}
    service = _make_mock_service(spec.capabilities, payload, spec)
    with patch("src.main.TranscriptionService", return_value=service), TestClient(app) as client:
        response = client.post("/v1/audio/transcriptions", files={"file": _audio_file()},
                               data={"model": model, "language": "en"})
        assert response.status_code == 200
        assert response.json()["segments"][0]["speaker"] == "Speaker 0"
        assert response.json()["model"] == "paraformer"
        models = {item["alias"]: item for item in client.get("/v1/models").json()["models"]}
        assert models["paraformer"]["capabilities"]["diarization"] is True


def _moss_audio(duration_ms: int) -> tuple[str, bytes, str]:
    audio = BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 1, 1000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x80" * duration_ms)
    return ("conversation.wav", audio.getvalue(), "audio/wav")


@pytest.mark.parametrize("model", ["moss-transcribe-diarize", MOSS_MODEL_ID])
def test_moss_api_preserves_speakers_and_rejects_passthrough_while_loaded(model: str) -> None:
    harness = WorkerHarness()
    service = harness.service()
    jobs: list[WorkerJob] = []
    payload = {"text": "Hello.", "duration": 1800.0, "language": "en", "segments": [
        {"start": 0.0, "end": 1.0, "text": "Hello.", "speaker": "S01"},
    ]}

    def configure(transport: FakeTransport) -> None:
        def send(job: WorkerJob) -> None:
            jobs.append(job)
            transport.messages.put(("RESULT", job.uid, payload))

        transport.on_send = send

    harness.configure = configure
    with patch("src.main.TranscriptionService", return_value=service), TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": _moss_audio(1_800_000)},
            data={"model": model, "language": "en", "response_format": "verbose_json"},
        )
        assert response.status_code == 200
        result = response.json()
        assert result["segments"][0]["speaker"] == "S01"
        assert result["model"] == "moss-transcribe-diarize"
        assert result["duration"] == 1800.0

        [transport] = harness.transports
        for model_field in ({}, {"model": ""}, {"model": "whisper-1"}):
            response = client.post(
                "/v1/audio/transcriptions", files={"file": _audio_file()},
                data={"language": "en", **model_field},
            )
            assert response.status_code == 400
            assert "explicitly" in response.json()["detail"]
        assert harness.transports == [transport]
        assert transport.running and not transport.closed

    assert len(jobs) == 1
    assert not Path(jobs[0].temp_file_path).parent.exists()
    assert transport.config.model_id == MOSS_MODEL_ID


@pytest.mark.parametrize(("duration_ms", "status"), [
    (1_200_000, 200), (3_100_000, 200), (3_100_001, 200), (18_000_000, 200), (18_000_001, 422),
])
def test_mandarin_moss_duration_sets_the_worker_alarm(duration_ms: int, status: int) -> None:
    """Carry the probed duration from the upload to the worker alarm."""
    harness = WorkerHarness()
    alarms: list[object] = []

    def configure(transport: FakeTransport) -> None:
        def send(job: WorkerJob) -> None:
            engine = MagicMock()
            engine.transcribe_file.return_value = {"text": "你好。", "language": "zh", "segments": []}
            # The test client is not on the main thread, where a real alarm would be allowed.
            with patch("src.workers.model_worker.signal") as signals:
                received = pickle.loads(pickle.dumps(job))
                result = _transcribe_with_deadline(engine, received, MOSS_MODEL_ID)
            alarms.append(signals.setitimer.call_args_list[0].args[1])
            transport.messages.put(("RESULT", job.uid, result))

        transport.on_send = send

    harness.configure = configure
    service = harness.service()
    probe_result = SimpleNamespace(stdout=str(duration_ms / 1000))
    with (
        patch("src.adapters.media_probe._run_media_tool", return_value=probe_result) as probe,
        patch("src.main.TranscriptionService", return_value=service),
        TestClient(app) as client,
    ):
        response = client.post(
            "/v1/audio/transcriptions", files={"file": _moss_audio(1_000)},
            data={"model": "moss-transcribe-diarize", "language": "zh", "response_format": "verbose_json"},
        )
    probe.assert_called_once()
    assert response.status_code == status
    if status == 422:
        assert "18000 seconds" in response.json()["detail"]
        assert harness.transports == [] and service.queue_size == 0
        return
    assert response.json()["language"] == "zh"
    assert alarms == [min(5700, duration_ms / 1000)]


@pytest.mark.parametrize(("language", "seconds", "fmt", "new_label"), [
    ("zh", 3600, "json", True),
    ("zh", 3600, "verbose_json", False),
    ("zh", 3600, "text", True),
    ("zh", 3600, "srt", True),
    ("zh", 3600, "vtt", True),
    ("en", 18000, "verbose_json", True),
])
def test_moss_split_http_result(
    language: str, seconds: int, fmt: str, new_label: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if language == "en":
        en = model_registry.moss_policy("en")
        monkeypatch.setitem(model_registry._MOSS_LANGUAGES, "en", replace(en, total_seconds=18000))
    harness = WorkerHarness()
    alarms: list[object] = []
    bounds: list[tuple[float, float]] = []
    jobs: list[WorkerJob] = []

    def decode(audio: str, output: str, duration: float) -> float:
        Path(output).write_bytes(b"decoded")
        return duration

    def cut(source: str, output: str, start: float, end: float) -> float:
        assert Path(source).read_bytes() == b"decoded"
        Path(output).write_bytes(b"part")
        bounds.append((start, end))
        return end - start

    def infer(**options: object) -> SimpleNamespace:
        start, end = bounds[-1]
        duration = end - start
        turns = [(0.0, duration, "S01", "Hello.")]
        if new_label and end == seconds:
            turns = [(0.0, duration - 10, "S01", "Hello."), (duration - 10, duration, "S02", "Goodbye.")]
        return SimpleNamespace(
            generation_tokens=20,
            text=" ".join(f"[{a:.6f}][{label}]{text}[{b:.6f}]" for a, b, label, text in turns),
            segments=[
                {"start": round(a, 6), "end": round(b, 6), "speaker_id": label, "text": f"[{label}] {text}"}
                for a, b, label, text in turns
            ],
        )

    def configure(transport: FakeTransport) -> None:
        def send(job: WorkerJob) -> None:
            jobs.append(job)
            engine = MlxAudioEngine(MOSS_MODEL_ID)
            engine.model = object()
            with (
                patch("src.workers.model_worker.signal") as signals,
                patch.object(engine, "transcribe_file", wraps=engine.transcribe_file) as transcribe,
            ):
                result = _transcribe_with_deadline(engine, job, MOSS_MODEL_ID)
            assert transcribe.call_args.kwargs["duration_seconds"] == seconds
            alarms.append(signals.setitimer.call_args_list[0].args[1])
            transport.messages.put(("RESULT", job.uid, result))

        transport.on_send = send

    harness.configure = configure
    with (
        patch("src.core.mlx_engine.generate_transcription", side_effect=infer) as generate,
        patch("src.core.mlx_engine.decode_audio_pcm", side_effect=decode) as decode_call,
        patch("src.core.mlx_engine.cut_pcm_wav", side_effect=cut),
        patch("src.core.mlx_engine.mx") as mlx,
        patch("src.main.TranscriptionService", return_value=harness.service()),
        TestClient(app) as client,
    ):
        # Use a tiny request and stub the two probes at their normal call sites.
        with (
            patch("src.services.execution.probe_audio_duration", return_value=float(seconds)),
            patch("src.adapters.audio_chunking.probe_audio_duration", return_value=float(seconds)),
        ):
            response = client.post(
                "/v1/audio/transcriptions", files={"file": _moss_audio(1_000)},
                data={"model": "moss-transcribe-diarize", "language": language, "response_format": fmt},
            )
    assert response.status_code == 200, response.text
    assert alarms == [min(seconds, 5700)]
    assert jobs[0].params["duration_seconds"] == seconds
    assert bounds[0][0] == 0 and bounds[-1][1] == seconds and len(bounds) > 1
    assert not Path(jobs[0].temp_file_path).parent.exists()
    decode_call.assert_called_once()
    assert generate.call_count == len(bounds)
    mlx.set_cache_limit.assert_any_call(1 << 30)
    assert generate.call_args.kwargs["prompt"] == mlx_engine._MOSS_PROMPTS[language]
    if fmt in ("srt", "vtt"):
        assert "unlinked_speakers" not in response.text
        assert "[S02]: Goodbye." in response.text
        assert response.text.startswith("WEBVTT" if fmt == "vtt" else "1\n")
    elif fmt == "text":
        assert "unlinked_speakers" not in response.json()
        assert "[S02]: Goodbye." in response.json()["text"]
    else:
        result = response.json()
        assert result["unlinked_speakers"] == (["S02"] if new_label else [])
        assert result["duration"] == seconds
        assert result["language"] == language
        assert result["segments"][-1]["speaker"] == ("S02" if new_label else "S01")


@pytest.mark.parametrize("value", [None, "S02", {"S02"}, ["S02", 3]])
def test_worker_unlinked_speakers_must_be_a_list_of_strings(value: object) -> None:
    with pytest.raises(TypeError, match="unlinked_speakers"):
        TranscriptionService._coerce_transcription_result({"unlinked_speakers": value})


def test_non_moss_response_omits_unlinked_speakers() -> None:
    spec = real_lookup("paraformer")
    fake = _make_mock_service(spec.capabilities, {"text": "Hi.", "unlinked_speakers": ["S02"]}, spec)
    with patch("src.main.TranscriptionService", return_value=fake), TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions", files={"file": _moss_audio(1_000)},
            data={"model": "paraformer", "response_format": "json"},
        )
    assert response.status_code == 200
    assert "unlinked_speakers" not in response.json()


@pytest.mark.parametrize("language", ["en", "en-US", "en_US", "eng", "English"])
@pytest.mark.parametrize("response_format", ["json", "verbose_json", "text", "srt", "vtt"])
def test_english_moss_bodies_for_every_alias_and_format(language: str, response_format: str) -> None:
    """The real engine and routes with stubbed inference. Text keeps the caller's own language value."""
    upstream = SimpleNamespace(
        text="[0.00][S01]Hello.[1.00]", generation_tokens=9,
        segments=[{"start": 0.0, "end": 1.0, "speaker_id": "S01", "text": "[S01] Hello."}],
    )
    harness = WorkerHarness()

    def configure(transport: FakeTransport) -> None:
        def send(job: WorkerJob) -> None:
            engine = MlxAudioEngine(MOSS_MODEL_ID)
            engine.model = object()
            result = engine.transcribe_file(
                job.temp_file_path, job.params["language"], output_format=job.params["output_format"],
                with_timestamp=job.params["with_timestamp"],
            )
            transport.messages.put(("RESULT", job.uid, result))

        transport.on_send = send

    harness.configure = configure
    with (
        patch("src.core.mlx_engine.generate_transcription", return_value=upstream),
        patch("src.main.TranscriptionService", return_value=harness.service()),
        TestClient(app) as client,
    ):
        response = client.post(
            "/v1/audio/transcriptions", files={"file": _moss_audio(1_000)},
            data={"model": "moss-transcribe-diarize", "language": language, "response_format": response_format},
        )
    assert response.status_code == 200, response.text
    if response_format == "srt":
        assert response.text == "1\n00:00:00,000 --> 00:00:01,000\n[S01]: Hello.\n"
        return
    if response_format == "vtt":
        assert response.headers["content-type"].startswith("text/vtt")
        assert response.text == "WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.000\n[S01]: Hello.\n"
        return
    if response_format == "text":
        expected = {"text": "[S01]: Hello.", "language": language, "duration": None, "segments": None}
    else:
        expected = {"text": "Hello.", "language": "en", "duration": 1.0, "segments": [
            {"id": 0, "speaker": "S01", "start": 0.0, "end": 1.0, "text": "Hello."},
        ]}
    assert response.json() == {"model": "moss-transcribe-diarize", **expected}


@pytest.mark.parametrize(
    "probe_result",
    [
        pytest.param(subprocess.CalledProcessError(1, "ffprobe"), id="unreadable"),
        pytest.param(subprocess.CompletedProcess(["ffprobe"], 0, stdout="N/A\n"), id="missing-duration"),
        pytest.param(subprocess.TimeoutExpired("ffprobe", 30), id="timeout"),
    ],
)
def test_moss_probe_failure_returns_400_before_worker_start(
    probe_result: subprocess.CompletedProcess[str] | subprocess.SubprocessError,
) -> None:
    harness = WorkerHarness()
    def configure(transport: FakeTransport) -> None:
        transport.on_send = lambda job: transport.messages.put(("RESULT", job.uid, "unexpected job"))

    harness.configure = configure
    service = harness.service()
    with patch("src.main.TranscriptionService", return_value=service), TestClient(app) as client:
        with patch("src.adapters.media_probe.subprocess.run", side_effect=[probe_result]) as probe:
            response = client.post(
                "/v1/audio/transcriptions", files={"file": _moss_audio(1_000)},
                data={"model": "moss-transcribe-diarize", "language": "en"},
            )

    assert response.status_code == 400
    assert "Could not determine the MOSS upload duration" in response.json()["detail"]
    probe.assert_called_once()
    assert harness.transports == []
    assert service.queue_size == 0
    assert service.current_model_spec == real_lookup("paraformer")


@pytest.mark.parametrize(
    ("language", "response_format", "status", "detail"),
    [
        ("en", "verbose_json", 422, "1800 seconds"),
        ("auto", "verbose_json", 400, "language=en"),
        ("ja", "verbose_json", 400, "language=en"),
        ("en", "vtt", 422, "1800 seconds"),
    ],
)
def test_moss_capability_rejection_precedes_worker_start(
    language: str, response_format: str, status: int, detail: str,
) -> None:
    harness = WorkerHarness()

    def configure(transport: FakeTransport) -> None:
        transport.on_send = lambda job: transport.messages.put(("RESULT", job.uid, "unexpected job"))

    harness.configure = configure
    service = harness.service()
    with patch("src.main.TranscriptionService", return_value=service), TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions", files={"file": _moss_audio(1_800_001)},
            data={"model": "moss-transcribe-diarize", "language": language,
                  "response_format": response_format},
        )

    assert response.status_code == status
    assert detail in response.json()["detail"]
    assert harness.transports == []
    assert service.queue_size == 0
    assert service.current_model_spec == real_lookup("paraformer")


def test_error_responses_cover_every_kind() -> None:
    assert set(_ERROR_RESPONSES) == set(ErrorKind)


@pytest.mark.parametrize("remote", [False, True], ids=["direct", "worker"])
@pytest.mark.parametrize(("kind", "error_type", "status", "fixed_detail"), [
    (ErrorKind.INVALID_INPUT, TranscriptionInputError, 400, None),
    (ErrorKind.UNSUPPORTED_DURATION, TranscriptionDurationError, 422, None),
    (ErrorKind.INVALID_OUTPUT, TranscriptionOutputError, 422, None),
    (ErrorKind.QUEUE_FULL, QueueFullError, 503, "Server is busy (Queue Full). Please try again later."),
    (ErrorKind.WORKER_UNAVAILABLE, WorkerUnavailableError, 503,
     "Worker temporarily unavailable. Please try again later."),
    (ErrorKind.INTERNAL, ValueError, 500, None),
])
def test_transcription_errors_have_bounded_http_responses(
    remote: bool, kind: ErrorKind, error_type: type[Exception], status: int,
    fixed_detail: str | None, caplog: pytest.LogCaptureFixture,
) -> None:
    spec = real_lookup("paraformer")
    service = _make_mock_service(spec.capabilities, None, spec)
    message = "Worker validation failure"
    service.submit.side_effect = WorkerRemoteError(kind, message) if remote else error_type(message)
    with patch("src.main.TranscriptionService", return_value=service), TestClient(app) as client:
        response = client.post("/v1/audio/transcriptions", files={"file": _audio_file()},
                               data={"model": spec.alias, "language": "en"})
    assert response.status_code == status
    assert response.headers.get("Retry-After") == ("5" if status == 503 else None)
    if status == 500:
        request_id = response.headers["X-Request-ID"]
        assert response.json() == {"detail": f"Internal server error occurred. (Request ID: {request_id})"}
        assert message not in response.text
        assert any(record.exc_info and request_id in record.getMessage() for record in caplog.records)
    else:
        assert response.json() == {"detail": fixed_detail or message}


_FORMAT_MODELS = [
    "paraformer", "qwen3-asr", "cohere-transcribe-2b", "moss-transcribe-diarize",
]
_ACCEPTED_FORMATS = "json, verbose_json, text, txt, srt, vtt"


def _post_format(
    data: dict[str, str], *, model: str = "paraformer", content_type: str = "audio/wav", content: bytes = b"x",
) -> tuple[Response, AsyncMock]:
    """Send one request to a service that would accept any format it receives."""
    service = _make_mock_service(EngineCapabilities(timestamp=True), None)
    submit = AsyncMock(return_value=ExecutionResult("WEBVTT\n\n", model))
    service.submit = submit
    with patch("src.main.TranscriptionService", return_value=service), TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions", files={"file": ("a.wav", content, content_type)},
            data={"model": model, "language": "en", **data},
        )
    return response, submit


@pytest.mark.parametrize("model", _FORMAT_MODELS)
@pytest.mark.parametrize("field", ["response_format", "output_format"])
@pytest.mark.parametrize("value", ["yaml", "SRT", "srtt", " srt"])
def test_unknown_format_is_rejected_before_submission(model: str, field: str, value: str) -> None:
    response, submit = _post_format({field: value}, model=model)
    submit.assert_not_called()
    assert response.status_code == 400
    assert response.json()["detail"] == (
        f"Unsupported output format '{value}'. Accepted values: {_ACCEPTED_FORMATS}."
    )


@pytest.mark.parametrize("field", ["response_format", "output_format"])
@pytest.mark.parametrize(("value", "internal"), [
    ("json", "json"), ("verbose_json", "json"), ("text", "txt"), ("txt", "txt"),
    ("srt", "srt"), ("vtt", "vtt"), ("", "json"),
])
def test_accepted_format_reaches_submission(field: str, value: str, internal: str) -> None:
    response, submit = _post_format({field: value})
    assert response.status_code == 200
    assert submit.call_args.args[1]["output_format"] == internal


@pytest.mark.parametrize(("data", "internal"), [
    ({}, "json"),
    ({"response_format": "srt", "output_format": "txt"}, "srt"),
    ({"response_format": "text", "output_format": "yaml"}, "txt"),
    ({"response_format": "", "output_format": "srt"}, "srt"),
])
def test_format_default_and_precedence(data: dict[str, str], internal: str) -> None:
    response, submit = _post_format(data)
    assert response.status_code == 200
    assert submit.call_args.args[1]["output_format"] == internal


def test_unknown_response_format_is_not_replaced_by_output_format() -> None:
    response, submit = _post_format({"response_format": "yaml", "output_format": "json"})
    submit.assert_not_called()
    assert response.status_code == 400


@pytest.mark.parametrize(("content", "limit_mb", "status"), [(b"", 200, 400), (b"x", 0, 413)])
def test_file_size_errors_precede_format_errors(content: bytes, limit_mb: int, status: int) -> None:
    with patch("src.api.routes.MAX_UPLOAD_SIZE_MB", limit_mb):
        response, submit = _post_format({"response_format": "yaml"}, content=content)
    submit.assert_not_called()
    assert response.status_code == status
    assert "output format" not in response.json()["detail"]


def test_long_unknown_format_is_truncated_in_the_error() -> None:
    response, submit = _post_format({"response_format": "y" * 5000})
    submit.assert_not_called()
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "yyyy..." in detail
    assert len(detail) < 200


@pytest.mark.parametrize(("model", "content_type", "status", "detail"), [
    ("no-such-model", "text/plain", 415, "Unsupported file type"),
    ("no-such-model", "audio/wav", 400, "no-such-model"),
])
def test_file_and_model_errors_precede_format_errors(
    model: str, content_type: str, status: int, detail: str,
) -> None:
    response, submit = _post_format({"response_format": "yaml"}, model=model, content_type=content_type)
    submit.assert_not_called()
    assert response.status_code == status
    assert detail in response.json()["detail"]
    assert "output format" not in response.json()["detail"]
