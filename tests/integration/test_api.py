from typing import cast
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient

from src.core.base_engine import EngineCapabilities
from src.core.funasr_engine import FunASREngine
from src.core.model_registry import ModelSpec
from src.main import app
from src.services.execution import ExecutionPlan, ExecutionResult, TranscriptionResult
from src.services.transcription import TranscriptionService

_PARAFORMER_RESULT = {
    "text": "Integration Test Result",
    "segments": [
        {"speaker": "Speaker 0", "text": "Integration", "start": 0, "end": 1000},
        {"speaker": "Speaker 0", "text": "Test Result", "start": 1000, "end": 2000},
    ],
    "duration": 2.0,
}
_NO_TIMESTAMP_RESULT = {"text": "Transcription result", "segments": None, "duration": 1.0}


def _make_mock_service(
    capabilities: EngineCapabilities,
    submit_result: object,
) -> MagicMock:
    """Build a MagicMock that duck-types TranscriptionService for API-layer tests."""
    service = MagicMock(spec=TranscriptionService)
    type(service).capabilities = PropertyMock(return_value=capabilities)
    service.current_model_spec = None
    async def submit(
        file: UploadFile, params: dict[str, object], request_id: str = "unknown",
        model_spec: ModelSpec | None = None,
    ) -> ExecutionResult:
        selected = model_spec or None
        if not isinstance(selected, ModelSpec):
            selected = ModelSpec("test-model", "test-model", "funasr", "Test runtime", capabilities)
        plan = ExecutionPlan.select(selected, "test-model")
        plan.validate(params)
        return ExecutionResult(cast(TranscriptionResult, submit_result), plan.model)

    service.submit = AsyncMock(side_effect=submit)
    service.start_worker = AsyncMock()
    service.stop_worker = AsyncMock()
    type(service).queue_size = PropertyMock(return_value=0)
    type(service).max_queue_size = PropertyMock(return_value=50)
    return service


@pytest.fixture
def client():
    """TestClient with Paraformer-like capabilities (timestamp + diarization)."""
    mock_service = _make_mock_service(
        EngineCapabilities(timestamp=True, diarization=True, language_detect=True),
        _PARAFORMER_RESULT,
    )
    with patch("src.main.TranscriptionService", return_value=mock_service):
        with TestClient(app) as c:
            yield c


@pytest.fixture
def no_timestamp_client():
    """TestClient for a model with language detection and no timestamps."""
    mock_service = _make_mock_service(
        EngineCapabilities(language_detect=True),
        _NO_TIMESTAMP_RESULT,
    )
    with patch("src.main.TranscriptionService", return_value=mock_service):
        with TestClient(app) as c:
            yield c


def test_health_check(client):
    """测试健康检查接口"""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_transcribe_endpoint_json(client):
    """测试转录接口 - JSON 格式 (OpenAI 兼容)"""
    files = {
        "file": ("test.wav", b"fake audio bytes", "audio/wav")
    }
    data = {
        "language": "zh",
        "output_format": "json"  # 默认值，显式指定
    }

    response = client.post("/v1/audio/transcriptions", files=files, data=data)

    assert response.status_code == 200
    result = response.json()

    # 验证 OpenAI 兼容格式
    assert result["text"] == "Integration Test Result"
    assert "duration" in result
    assert "language" in result
    assert "model" in result
    # JSON 格式应该包含 segments
    assert "segments" in result
    assert result["segments"] is not None

def test_transcribe_endpoint_txt(client):
    """测试转录接口 - TXT 格式 (也返回 JSON 结构以兼容 OpenAI API)"""
    files = {
        "file": ("test.wav", b"fake audio bytes", "audio/wav")
    }
    data = {
        "language": "zh",
        "output_format": "txt"
    }

    response = client.post("/v1/audio/transcriptions", files=files, data=data)

    assert response.status_code == 200
    result = response.json()

    # TXT 格式也返回 JSON 结构，但不包含 segments
    assert result["text"] == "Integration Test Result"
    assert "duration" in result
    # TXT 格式不应该包含 segments
    assert result["segments"] is None

def test_transcribe_no_file(client):
    """测试缺少文件的情况"""
    response = client.post("/v1/audio/transcriptions", data={"language": "zh"})
    assert response.status_code == 422 # Validation Error


@pytest.mark.parametrize("model", ["paraformer", "whisper-1", None])
def test_zero_byte_upload_is_rejected_before_submission(model: str | None) -> None:
    mock_service = _make_mock_service(EngineCapabilities(timestamp=True), _PARAFORMER_RESULT)
    with patch("src.main.TranscriptionService", return_value=mock_service), TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("empty.wav", b"", "audio/wav")},
            data={"model": model} if model is not None else {},
        )

    assert (response.status_code, mock_service.submit.call_count) == (400, 0)


def test_transcribe_default_format(client):
    """测试不传 output_format 参数时的默认行为 (应为 JSON)"""
    files = {
        "file": ("test.wav", b"fake audio bytes", "audio/wav")
    }
    data = {
        "language": "zh"
        # 不传 output_format，应该默认为 json
    }

    response = client.post("/v1/audio/transcriptions", files=files, data=data)

    assert response.status_code == 200
    result = response.json()

    # 默认应该返回 JSON 格式
    assert result["text"] == "Integration Test Result"
    assert "duration" in result
    assert "segments" in result  # JSON 格式应该包含 segments


# === Capability Validation Tests ===

def test_srt_without_timestamp_returns_400(no_timestamp_client):
    """SRT format with a model that lacks timestamps → 400."""
    files = {"file": ("test.wav", b"fake audio bytes", "audio/wav")}
    data = {"output_format": "srt"}

    response = no_timestamp_client.post("/v1/audio/transcriptions", files=files, data=data)

    assert response.status_code == 400
    assert "timestamp" in response.json()["detail"].lower()

def test_with_timestamp_without_capability_returns_400(no_timestamp_client):
    """with_timestamp=true with a model that lacks timestamps → 400."""
    files = {"file": ("test.wav", b"fake audio bytes", "audio/wav")}
    data = {"with_timestamp": "true", "output_format": "txt"}

    response = no_timestamp_client.post("/v1/audio/transcriptions", files=files, data=data)

    assert response.status_code == 400
    assert "timestamp" in response.json()["detail"].lower()


# === response_format (OpenAI alias) Tests ===

def test_response_format_verbose_json(client):
    """response_format=verbose_json maps to json with segments."""
    files = {"file": ("test.wav", b"fake audio bytes", "audio/wav")}
    data = {"response_format": "verbose_json"}

    response = client.post("/v1/audio/transcriptions", files=files, data=data)

    assert response.status_code == 200
    result = response.json()
    assert result["text"] == "Integration Test Result"
    assert result["segments"] is not None

def test_response_format_text(client):
    """response_format=text maps to txt (no segments)."""
    files = {"file": ("test.wav", b"fake audio bytes", "audio/wav")}
    data = {"response_format": "text"}

    response = client.post("/v1/audio/transcriptions", files=files, data=data)

    assert response.status_code == 200
    result = response.json()
    assert result["segments"] is None

def test_response_format_overrides_output_format(client):
    """response_format takes precedence over output_format when both are provided."""
    files = {"file": ("test.wav", b"fake audio bytes", "audio/wav")}
    # response_format=text → txt (no segments), even though output_format=json
    data = {"response_format": "text", "output_format": "json"}

    response = client.post("/v1/audio/transcriptions", files=files, data=data)

    assert response.status_code == 200
    result = response.json()
    # response_format wins → txt → no segments
    assert result["segments"] is None


# === GET /v1/models/current Tests ===

def test_get_current_model(client):
    """GET /v1/models/current returns model info and capabilities."""
    response = client.get("/v1/models/current")

    assert response.status_code == 200
    result = response.json()
    assert "engine_type" in result
    assert "model_id" in result
    assert "capabilities" in result
    caps = result["capabilities"]
    assert "timestamp" in caps
    assert "diarization" in caps
    assert "emotion_tags" in caps
    assert "language_detect" in caps
    assert "queue_size" in result
    assert "max_queue_size" in result


@pytest.mark.parametrize(("duration", "expected"), [(None, None), (True, None), (-1, None), (float("nan"), None), (float("inf"), None), (0, 0.0), (1.5, 1.5)])
def test_verbose_duration_distinguishes_missing_from_measured_zero(duration, expected):
    payload = {"text": "hello"} if duration is None else {"text": "hello", "duration": duration}
    service = _make_mock_service(EngineCapabilities(timestamp=True), payload)
    with patch("src.main.TranscriptionService", return_value=service), TestClient(app) as client:
        response = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"x", "audio/wav")},
                               data={"response_format": "verbose_json"})
    assert response.status_code == 200
    assert response.json()["duration"] == expected


def _paraformer_vtt_response(sentences):
    service = _make_mock_service(EngineCapabilities(timestamp=True), None)
    engine = FunASREngine(device="cpu")
    engine.model = MagicMock()
    engine.model.generate.return_value = [{"text": "speech", "sentence_info": sentences}]

    async def submit(file, params, **kwargs):
        return ExecutionResult(engine.transcribe_file(file.filename, **params), "paraformer")

    service.submit = AsyncMock(side_effect=submit)
    with patch("src.main.TranscriptionService", return_value=service), TestClient(app) as client:
        return client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"x", "audio/wav")},
                           data={"response_format": "vtt"})


def test_webvtt_converts_only_cue_timing_and_escapes_speech():
    response = _paraformer_vtt_response([
        {"start": 1234, "end": 2000, "text": "3,000 < 4,000 & rising\n\n42\n00:00:07,000 --> 00:00:08,000"},
        {"start": 3000, "end": 4000, "text": "Hi"},
    ])
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/vtt")
    assert response.text == (
        "WEBVTT\n\n1\n00:00:01.234 --> 00:00:02.000\n[Speaker 0]: 3,000 &lt; 4,000 &amp; rising\n"
        "42\n00:00:07,000 --&gt; 00:00:08,000\n\n2\n00:00:03.000 --> 00:00:04.000\n[Speaker 0]: Hi\n"
    )


@pytest.mark.parametrize("start,end", [(1, 1), (2, 1), (0, None), (3000.1, 3000.4)])
def test_invalid_webvtt_interval_fails_the_request(start, end):
    response = _paraformer_vtt_response([{"start": start, "end": end, "text": "spoken"}])
    assert response.status_code == 422


@pytest.mark.parametrize("payload", [
    {"text": "spoken"}, "spoken", "1\n00:00:01,000 --> 00:00:01,000\nspoken",
    "1\n00:00:80,000 --> 00:00:90,000\nspoken",
])
def test_webvtt_rejects_unrenderable_model_output(payload):
    service = _make_mock_service(EngineCapabilities(timestamp=True), payload)
    with patch("src.main.TranscriptionService", return_value=service), TestClient(app) as client:
        response = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"x", "audio/wav")},
                               data={"response_format": "vtt"})
    assert response.status_code == 422


def test_webvtt_orders_overlapping_speakers_by_start_time():
    response = _paraformer_vtt_response([
        {"start": 2000, "end": 4000, "text": "second", "spk": 1},
        {"start": 1000, "end": 3000, "text": "first", "spk": 0},
    ])
    assert response.status_code == 200
    assert response.text == ("WEBVTT\n\n2\n00:00:01.000 --> 00:00:03.000\n[Speaker 0]: first\n\n"
                             "1\n00:00:02.000 --> 00:00:04.000\n[Speaker 1]: second\n")
