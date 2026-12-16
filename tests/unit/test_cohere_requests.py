"""Cohere selection and HTTP response behavior with no native worker."""

import asyncio
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI, UploadFile
from httpx import ASGITransport, AsyncClient

from src.api.routes import router
from src.core.base_engine import EngineCapabilities, TranscriptionInputError
from src.core.model_registry import (
    COHERE_2B_MODEL_ALIAS,
    COHERE_2B_MODEL_ID,
    is_passthrough,
    list_all,
    lookup,
    model_revision_for,
    normalize_cohere_language,
)
from src.main import app, lifespan
from src.services.execution import ExecutionPlan
from tests.helpers.worker_transport import FakeTransport, WorkerHarness


def test_registry_pins_the_explicit_alias() -> None:
    spec = lookup("cohere-transcribe-2b")
    assert lookup("CohereLabs/cohere-transcribe-2.0") == spec
    assert spec in list_all()
    assert spec.engine_type == "mlx"
    assert spec.capabilities == EngineCapabilities(timestamp=True)
    assert model_revision_for(spec.model_id) == "48365bd792a8542f8a833ee468c261106a9dc80d"
    assert not is_passthrough(spec.alias)
    assert not is_passthrough(spec.model_id)
    for placeholder in (None, "", "whisper-1"):
        assert is_passthrough(placeholder)
        if placeholder is not None:
            with pytest.raises(ValueError, match="Unknown model"):
                lookup(placeholder)


@pytest.mark.parametrize("code", ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh", "auto"])
def test_accepts_each_supported_language(code: str) -> None:
    assert normalize_cohere_language(f" {code.upper()} ") == code


@pytest.mark.parametrize(("alias", "code"), [
    (" ZH-CN ", "zh"), ("zh_cn", "zh"), ("cn", "zh"), ("chinese", "zh"),
    (" EN-US ", "en"), ("en_us", "en"), ("eng", "en"), ("english", "en"),
])
def test_normalizes_language_aliases(alias: str, code: str) -> None:
    assert normalize_cohere_language(alias) == code


@pytest.mark.parametrize("language", [None, "", "  ", "ru", "multi", "en-gb", 1])
def test_rejects_unsupported_languages(language: object) -> None:
    with pytest.raises(TranscriptionInputError, match="ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh, auto"):
        normalize_cohere_language(language)


@pytest.mark.parametrize("model", [COHERE_2B_MODEL_ALIAS, COHERE_2B_MODEL_ID])
def test_execution_plan_requires_explicit_selection_and_supported_language(model: str) -> None:
    plan = ExecutionPlan.select(lookup(model), "paraformer")
    assert plan.is_cohere and plan.is_explicit_only
    assert ExecutionPlan.select(None, model).is_cohere
    with pytest.raises(TranscriptionInputError, match="Select model=cohere-transcribe-2b explicitly"):
        plan.validate({"language": "zh"}, explicit=False)
    with pytest.raises(TranscriptionInputError, match="requires language"):
        plan.validate({"language": "ru"})
    for output_format in ("txt", "json", "srt", "vtt"):
        plan.validate({"language": "en", "output_format": output_format})


@pytest.mark.parametrize("model", [COHERE_2B_MODEL_ALIAS, COHERE_2B_MODEL_ID])
async def test_startup_rejects_cohere_before_constructing_service(model: str) -> None:
    fake_service = SimpleNamespace(start_worker=AsyncMock(), stop_worker=AsyncMock())
    with (
        patch("src.main.get_model_id", return_value=model),
        patch("src.main.TranscriptionService", return_value=fake_service) as service,
        pytest.raises(ValueError, match="Invalid startup MODEL_ID: select cohere-transcribe-2b explicitly"),
    ):
        async with lifespan(app):
            pytest.fail("Startup accepted Cohere")
    service.assert_not_called()


def _upload() -> UploadFile:
    return UploadFile(file=BytesIO(b"audio"))


@pytest.mark.parametrize("language", [None, "ru"])
async def test_invalid_language_rejected_before_worker_start(language: str | None) -> None:
    harness = WorkerHarness()
    service = harness.service()

    def configure(transport: FakeTransport) -> None:
        transport.on_send = lambda job: transport.messages.put(("RESULT", job.uid, "unexpected"))

    harness.configure = configure
    try:
        with pytest.raises(TranscriptionInputError, match="requires language"):
            await service.submit(_upload(), {"language": language}, model_spec=lookup(COHERE_2B_MODEL_ALIAS))
        assert harness.transports == []
    finally:
        await service.stop_worker()


async def test_passthrough_rejects_loaded_cohere_and_restores_startup_after_exit() -> None:
    harness = WorkerHarness()
    service = harness.service()
    startup_spec = service.current_model_spec
    cohere_spec = lookup(COHERE_2B_MODEL_ALIAS)

    def configure(transport: FakeTransport) -> None:
        transport.on_send = lambda job: transport.messages.put(("RESULT", job.uid, "transcribed"))

    harness.configure = configure
    try:
        execution = await service.submit(_upload(), {"language": "zh"}, model_spec=cohere_spec)
        assert execution.model == COHERE_2B_MODEL_ALIAS
        [cohere] = harness.transports
        assert cohere.config.model_id == COHERE_2B_MODEL_ID
        job = await cohere.next_job()
        assert job.requested_model_spec_alias == COHERE_2B_MODEL_ALIAS
        with pytest.raises(TranscriptionInputError, match="Select model=cohere-transcribe-2b explicitly"):
            await service.submit(_upload(), {"language": "zh"})
        assert cohere.jobs.empty()
        assert harness.transports == [cohere]
        with pytest.raises(TranscriptionInputError, match="requires language"):
            await service.submit(_upload(), {"language": "ru"}, model_spec=cohere_spec)
        assert cohere.jobs.empty()

        cohere.messages.put(("IDLE_EXIT", None))
        async with asyncio.timeout(2):
            while service.model_loaded:
                await asyncio.sleep(0.01)
        assert service.current_model_spec == cohere_spec
        execution = await service.submit(_upload(), {})
        assert startup_spec is not None and execution.model == startup_spec.alias
        _, startup = harness.transports
        assert cohere.closed and startup.config.model_id == startup_spec.model_id
        assert (await startup.next_job()).requested_model_spec_alias is None
    finally:
        await service.stop_worker()


async def test_http_cohere_json_keeps_words_and_omits_the_speaker() -> None:
    harness = WorkerHarness()
    service = harness.service()
    test_app = FastAPI()
    test_app.include_router(router)
    test_app.state.service = service
    word = {"word": "Hello.", "start": 10.25, "end": 10.75}

    def configure(transport: FakeTransport) -> None:
        result = {
            "text": "Hello.",
            "language": "en",
            "segments": [{"text": "Hello.", "start": 10.0, "end": 12.0, "words": [word]}],
        }
        transport.on_send = lambda job: transport.messages.put(("RESULT", job.uid, result))

    harness.configure = configure
    try:
        async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
            response = await client.post(
                "/v1/audio/transcriptions",
                data={"model": COHERE_2B_MODEL_ID, "language": "en-us", "response_format": "verbose_json"},
                files={"file": ("clip.wav", b"audio", "audio/wav")},
            )
        assert response.status_code == 200
        body = response.json()
        assert body["model"] == COHERE_2B_MODEL_ALIAS and body["language"] == "en"
        assert body["segments"] == [
            {"id": 0, "start": 10.0, "end": 12.0, "text": "Hello.", "words": [word]},
        ]
    finally:
        await service.stop_worker()
