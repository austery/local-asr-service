from collections.abc import Iterator
from tempfile import SpooledTemporaryFile
from typing import cast
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient
from httpx import Response
from starlette.types import Message, Scope

from src.adapters.cohere_output import normalize_cohere_chunks
from src.core.base_engine import EngineCapabilities, ErrorKind
from src.core.funasr_engine import FunASREngine
from src.core.model_registry import COHERE_2B_MODEL_ALIAS, ModelSpec
from src.main import app, cors_origins
from src.services.execution import ExecutionPlan, ExecutionResult, TranscriptionResult
from src.services.transcription import TranscriptionService
from src.services.worker_session import WorkerRemoteError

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


_UPLOAD_PATH = "/v1/audio/transcriptions"
_ALLOWED_ORIGIN = "https://client.example"
_MIB = 1024 * 1024
_UPLOAD_LIMIT_DETAIL = "File size exceeds maximum allowed (1 MB)"
_PART_START = (
    b'--test-boundary\r\nContent-Disposition: form-data; name="file"; filename="test.wav"\r\n'
    b"Content-Type: audio/wav\r\n\r\n"
)
_PART_END = b"\r\n--test-boundary--\r\n"


@pytest.mark.parametrize("chain", ["cause", "context", "suppressed"])
def test_internal_worker_error_logs_types_and_locations(
    chain: str, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str],
) -> None:
    marker = "api-transcript-marker"
    cause_marker = "api-origin-marker"

    async def fail_submission(*args: object, **kwargs: object) -> ExecutionResult:
        try:
            raise ValueError(cause_marker)
        except ValueError as origin:
            error = WorkerRemoteError(ErrorKind.INTERNAL, marker)
            if chain == "cause":
                raise error from origin
            if chain == "suppressed":
                raise error from None
            raise error  # noqa: B904 - Exercise implicit exception chaining.

    service = _make_mock_service(EngineCapabilities(), _NO_TIMESTAMP_RESULT)
    service.submit.side_effect = fail_submission
    with patch("src.main.TranscriptionService", return_value=service), TestClient(app) as client:
        response = client.post(_UPLOAD_PATH, files={"file": ("test.wav", b"fake audio", "audio/wav")})

    request_id = response.headers["X-Request-ID"]
    assert response.status_code == 500
    assert response.json() == {"detail": f"Internal server error occurred. (Request ID: {request_id})"}
    assert request_id
    stdout, stderr = capfd.readouterr()
    output = caplog.text
    assert f"[{request_id}] Transcription failed" in output
    assert "src.services.worker_session.WorkerRemoteError" in output
    assert "builtins.ValueError" in output
    assert "test_api.py:" in output
    assert "in fail_submission" in output
    for captured in (output, stdout, stderr):
        assert marker not in captured
        assert cause_marker not in captured


@pytest.fixture
def upload_origins() -> Iterator[list[str]]:
    original = cors_origins.copy()
    cors_origins[:] = [_ALLOWED_ORIGIN]
    with patch.object(app, "middleware_stack", None):
        try:
            yield cors_origins
        finally:
            cors_origins[:] = original


@pytest.fixture
def one_mib_upload_limit() -> Iterator[None]:
    with patch("src.config.MAX_UPLOAD_SIZE_MB", 1), patch("src.api.routes.MAX_UPLOAD_SIZE_MB", 1):
        yield


async def _post_upload_frames(
    headers: list[tuple[bytes, bytes]], chunks: list[bytes],
) -> tuple[Response, int]:
    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": _UPLOAD_PATH,
        "raw_path": _UPLOAD_PATH.encode(),
        "root_path": "",
        "query_string": b"",
        "client": ("127.0.0.1", 54321),
        "server": ("asr.example", 8123),
        "headers": [
            (b"host", b"asr.example:8123"),
            (b"content-type", b"multipart/form-data; boundary=test-boundary"),
            *headers,
        ],
    }
    reads = 0
    messages: list[Message] = []

    async def receive() -> Message:
        nonlocal reads
        reads += 1
        if reads > len(chunks):
            return {"type": "http.disconnect"}
        return {"type": "http.request", "body": chunks[reads - 1], "more_body": reads < len(chunks)}

    async def send(message: Message) -> None:
        messages.append(message)

    await app(scope, receive, send)
    start, *body = messages
    assert start["type"] == "http.response.start"
    return Response(
        status_code=start["status"],
        headers=start["headers"],
        content=b"".join(message.get("body", b"") for message in body),
    ), reads


def _assert_upload_rejection_logged(
    response: Response, status: int, caplog: pytest.LogCaptureFixture,
) -> None:
    request_id = response.headers["x-request-id"]
    assert request_id
    assert f"[{request_id}] POST {_UPLOAD_PATH}" in caplog.messages
    assert any(
        f"[{request_id}] Completed" in message and f"Status: {status}" in message
        for message in caplog.messages
    )


async def test_upload_content_length_rejects_without_reading(
    one_mib_upload_limit: None, upload_origins: list[str], caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO", logger="local_asr.main")
    response, reads = await _post_upload_frames(
        [(b"content-length", b"2097152"), (b"origin", _ALLOWED_ORIGIN.encode())], [b""],
    )

    assert (response.status_code, reads) == (413, 0)
    assert response.json() == {"detail": _UPLOAD_LIMIT_DETAIL}
    assert response.headers["access-control-allow-origin"] == _ALLOWED_ORIGIN
    assert response.headers["access-control-allow-credentials"] == "true"
    _assert_upload_rejection_logged(response, 413, caplog)


@pytest.mark.parametrize(
    "length_headers", [[(b"transfer-encoding", b"chunked")], [(b"content-length", b"10")]],
    ids=["chunked", "lying-length"],
)
async def test_upload_stream_limit_stops_reading_and_closes_spool(
    length_headers: list[tuple[bytes, bytes]], one_mib_upload_limit: None,
    upload_origins: list[str], caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO", logger="local_asr.main")
    chunks = [_PART_START + b"a" * (_MIB + 1024), b"b" * (128 * 1024), _PART_END]
    files: list[SpooledTemporaryFile[bytes]] = []

    def open_spool(*, max_size: int) -> SpooledTemporaryFile[bytes]:
        file = SpooledTemporaryFile[bytes](max_size=max_size)
        files.append(file)
        return file

    with patch("starlette.formparsers.SpooledTemporaryFile", side_effect=open_spool):
        response, reads = await _post_upload_frames(
            [*length_headers, (b"origin", _ALLOWED_ORIGIN.encode())], chunks,
        )

    assert (response.status_code, reads) == (413, 2)
    assert response.json() == {"detail": _UPLOAD_LIMIT_DETAIL}
    assert response.headers["access-control-allow-origin"] == _ALLOWED_ORIGIN
    assert response.headers["access-control-allow-credentials"] == "true"
    (file,) = files
    assert file.closed
    _assert_upload_rejection_logged(response, 413, caplog)


@pytest.mark.parametrize(
    ("origin", "length_headers"),
    [
        (b"https://cross-site.example", []),
        (b"https://cross-site.example", [(b"content-length", b"2097152")]),
        (b"null", []),
        (b"http://asr.example:8123/", []),
        (b"http://asr.example:8123?", []),
        (b"http://asr.example:99999", []),
        (b"http://asr.example:80", []),
        (b"https://asr.example:8123", []),
    ],
    ids=["cross-site", "origin-before-size", "null", "path", "query", "bad-port", "wrong-port", "wrong-scheme"],
)
async def test_upload_rejects_disallowed_origin_before_reading(
    origin: bytes, length_headers: list[tuple[bytes, bytes]], one_mib_upload_limit: None,
    upload_origins: list[str], caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO", logger="local_asr.main")
    response, reads = await _post_upload_frames([(b"origin", origin), *length_headers], [b""])

    assert (response.status_code, reads) == (403, 0)
    assert "access-control-allow-origin" not in response.headers
    _assert_upload_rejection_logged(response, 403, caplog)


async def test_malformed_configured_origin_keeps_cors_on_403(
    upload_origins: list[str],
) -> None:
    origin = "http://asr.example:8123/"
    upload_origins[:] = [origin]
    response, reads = await _post_upload_frames([(b"origin", origin.encode())], [b""])

    assert (response.status_code, reads) == (403, 0)
    assert response.headers["access-control-allow-origin"] == origin
    assert response.headers["access-control-allow-credentials"] == "true"


@pytest.mark.parametrize(
    ("method", "path", "status"),
    [("GET", "/health", 200), ("POST", "/health", 405), ("GET", _UPLOAD_PATH, 405)],
)
def test_upload_guard_leaves_other_requests_alone(
    client: TestClient, method: str, path: str, status: int, upload_origins: list[str],
) -> None:
    response = client.request(method, path, headers={"Origin": "https://cross-site.example"})

    assert response.status_code == status


@pytest.mark.parametrize(
    ("request_url", "origin"),
    [
        ("http://asr.example:8123", None),
        ("http://asr.example:8123", "http://ASR.example:8123"),
        ("http://asr.example", "http://asr.example:80"),
        ("https://asr.example", "https://asr.example:443"),
        ("http://asr.example:8123", _ALLOWED_ORIGIN),
    ],
    ids=["no-origin", "same-origin", "default-http-port", "default-https-port", "allowed-origin"],
)
def test_upload_accepts_file_at_exact_limit(
    client: TestClient, request_url: str, origin: str | None,
    one_mib_upload_limit: None, upload_origins: list[str],
) -> None:
    response = client.post(
        request_url + _UPLOAD_PATH,
        files={"file": ("test.wav", b"a" * _MIB, "audio/wav")},
        headers={"Origin": origin} if origin is not None else {},
    )

    assert response.status_code == 200
    assert response.json()["text"] == "Integration Test Result"
    if origin == _ALLOWED_ORIGIN:
        assert response.headers["access-control-allow-origin"] == origin


def test_upload_wildcard_accepts_null_origin(client: TestClient, upload_origins: list[str]) -> None:
    upload_origins[:] = ["*"]
    response = client.post(
        _UPLOAD_PATH,
        files={"file": ("test.wav", b"audio", "audio/wav")},
        headers={"Origin": "null"},
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "null"


def test_upload_handler_rejects_file_one_byte_over_limit(
    client: TestClient, one_mib_upload_limit: None,
) -> None:
    response = client.post(
        _UPLOAD_PATH,
        files={"file": ("test.wav", b"a" * (_MIB + 1), "audio/wav")},
    )

    assert response.status_code == 413
    assert response.json() == {"detail": _UPLOAD_LIMIT_DETAIL}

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


def _paraformer_subtitle_response(sentences, response_format, text="speech"):
    service = _make_mock_service(EngineCapabilities(timestamp=True), None)
    engine = FunASREngine(device="cpu")
    engine.model = MagicMock()
    engine.model.generate.return_value = [{"text": text, "sentence_info": sentences}]

    async def submit(file, params, **kwargs):
        return ExecutionResult(engine.transcribe_file(file.filename, **params), "paraformer")

    service.submit = AsyncMock(side_effect=submit)
    with patch("src.main.TranscriptionService", return_value=service), TestClient(app) as client:
        return client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"x", "audio/wav")},
                           data={"response_format": response_format})


def _paraformer_vtt_response(sentences):
    return _paraformer_subtitle_response(sentences, "vtt")


def test_paraformer_srt_accepts_float_and_equal_times():
    response = _paraformer_subtitle_response([
        {"start": -5, "end": 1500.0, "text": "one", "spk": 0},
        {"start": 1500.4, "end": 1500.4, "text": "two\n\n<b>", "spk": 1},
    ], "srt")
    assert response.status_code == 200
    assert response.text == (
        "1\n00:00:00,000 --> 00:00:01,500\n[Speaker 0]: one\n\n"
        "2\n00:00:01,500 --> 00:00:01,500\n[Speaker 1]: two\n<b>\n"
    )


def test_paraformer_srt_uses_sentences_when_the_full_text_is_missing():
    response = _paraformer_subtitle_response([{"start": 0, "end": 1000, "text": "a", "spk": 0}], "srt", text=None)
    assert (response.status_code, response.text) == (200, "1\n00:00:00,000 --> 00:00:01,000\n[Speaker 0]: a\n")


@pytest.mark.parametrize("response_format", ["srt", "vtt"])
@pytest.mark.parametrize("sentences", [
    [], None, [{"text": "a"}], [{"text": "a", "start": 0}], [{"text": "a", "start": None, "end": 1000}],
    [{"text": "a", "start": "0", "end": 1000}], [{"text": "a", "start": 0, "end": float("nan")}],
])
def test_paraformer_subtitles_need_usable_sentence_times(sentences, response_format):
    response = _paraformer_subtitle_response(sentences, response_format)
    assert response.status_code == 422
    assert "Model returned" in response.json()["detail"]


def test_cohere_unaligned_words_return_422_for_verbose_json() -> None:
    service = _make_mock_service(EngineCapabilities(timestamp=True), None)

    async def submit(file: UploadFile, params: dict[str, object], **kwargs: object) -> ExecutionResult:
        assert params["output_format"] == "json"
        normalized = normalize_cohere_chunks([
            {"text": "private tail", "unaligned_words": [{"word": "private"}, {"word": "tail"}]},
        ], [0.0], 1.0, "en")
        return ExecutionResult(
            {"text": normalized["text"], "language": normalized["language"]}, COHERE_2B_MODEL_ALIAS,
        )

    service.submit = AsyncMock(side_effect=submit)
    with patch("src.main.TranscriptionService", return_value=service), TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions", files={"file": ("a.wav", b"x", "audio/wav")},
            data={"model": COHERE_2B_MODEL_ALIAS, "language": "en", "response_format": "verbose_json"},
        )

    assert response.status_code == 422
    assert response.json()["detail"] == (
        "Cohere could not align 2 words with the audio. The transcript may not match the "
        "audio and its word timing is incomplete. Try another model such as paraformer."
    )


@pytest.mark.parametrize(("response_format", "body"), [("srt", ""), ("vtt", "WEBVTT\n\n")])
@pytest.mark.parametrize("sentences", [[], None])
def test_paraformer_silence_gives_an_empty_subtitle_document(sentences, response_format, body):
    response = _paraformer_subtitle_response(sentences, response_format, text="")
    assert (response.status_code, response.text) == (200, body)


def test_webvtt_converts_only_cue_timing_and_escapes_speech():
    response = _paraformer_vtt_response([
        {"start": 1234, "end": 2000, "text": "3,000 < 4,000 & rising\n\n42\n00:00:07,000 --> 00:00:08,000", "spk": 0},
        {"start": 3000, "end": 4000, "text": "Hi", "spk": 0},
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
