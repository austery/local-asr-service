"""Check public OpenAPI instructions without starting a service or worker."""

from typing import cast

import pytest
from fastapi import FastAPI

from src.api.routes import router


def mapping(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return cast(dict[str, object], value)


@pytest.fixture
def schema() -> dict[str, object]:
    app = FastAPI()
    app.include_router(router)
    return mapping(app.openapi())


def test_transcription_operation_instructions(schema: dict[str, object]) -> None:
    paths = mapping(schema["paths"])
    operation = mapping(mapping(paths["/v1/audio/transcriptions"])["post"])
    description = operation["description"]
    assert isinstance(description, str)
    for instruction in ("language=en", "language=zh", "verbose_json", "GET /v1/models", "400"):
        assert instruction in description


def test_form_instructions_and_existing_defaults(schema: dict[str, object]) -> None:
    paths = mapping(schema["paths"])
    operation = mapping(mapping(paths["/v1/audio/transcriptions"])["post"])
    content = mapping(mapping(operation["requestBody"])["content"])
    body_ref = mapping(mapping(content["multipart/form-data"])["schema"])["$ref"]
    assert isinstance(body_ref, str)
    schemas = mapping(mapping(schema["components"])["schemas"])
    body = mapping(schemas[body_ref.rsplit("/", 1)[1]])
    properties = mapping(body["properties"])
    assert set(properties) == {
        "file", "model", "language", "response_format", "output_format", "with_timestamp",
    }
    assert body["required"] == ["file"]
    for name, default in (
        ("model", None), ("language", "auto"), ("response_format", None),
        ("output_format", "json"), ("with_timestamp", False),
    ):
        assert mapping(properties[name]).get("default") == default
    assert "default" not in mapping(properties["file"])
    for name, instructions in (
        ("file", ("nonempty", "200 MiB", "MAX_UPLOAD_SIZE_MB", "wav/mp3/m4a/mp4/flac/ogg/webm")),
        ("model", ("current local model",)),
        ("language", ("'en' or 'zh'", "default 'auto'", "invalid", "400")),
        ("response_format", ("verbose_json",)),
    ):
        description = mapping(properties[name])["description"]
        assert isinstance(description, str)
        for instruction in instructions:
            assert instruction in description


def test_startup_model_instructions(schema: dict[str, object]) -> None:
    paths = mapping(schema["paths"])
    operation = mapping(mapping(paths["/v1/audio/transcriptions"])["post"])
    content = mapping(mapping(operation["requestBody"])["content"])
    body_ref = mapping(mapping(content["multipart/form-data"])["schema"])["$ref"]
    assert isinstance(body_ref, str)
    schemas = mapping(mapping(schema["components"])["schemas"])
    body = mapping(schemas[body_ref.rsplit("/", 1)[1]])
    properties = mapping(body["properties"])

    description = operation["description"]
    model_description = mapping(properties["model"])["description"]
    assert isinstance(description, str)
    assert isinstance(model_description, str)
    assert "`MODEL_ID`" in description
    assert "`MODEL_ID=qwen3-asr`" in description
    assert "ENGINE_TYPE=mlx" not in description
    assert "cannot be the startup model" in description
    [legacy_note] = [item for item in description.split("\n- ") if "`ENGINE_TYPE`" in item]
    assert "`FUNASR_MODEL_ID`" in legacy_note
    assert "`MLX_MODEL_ID`" in legacy_note
    assert "deprecated fallbacks" in legacy_note
    assert "`MODEL_ID`" in model_description
    assert "ENGINE_TYPE" not in model_description
