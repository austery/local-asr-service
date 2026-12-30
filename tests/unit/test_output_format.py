"""An unknown output format must fail before any engine reads audio or runs a model."""

from unittest.mock import MagicMock, patch

import pytest

from src.core.base_engine import TranscriptionInputError, parse_output_format
from src.core.funasr_engine import FunASREngine
from src.core.mlx_engine import MlxAudioEngine, _mlx_output_format
from src.core.model_registry import COHERE_2B_MODEL_ID, MOSS_MODEL_ID, QWEN3_ASR_MODEL_ID, lookup
from src.services.execution import ExecutionPlan

_UNKNOWN = ["yaml", "SRT", "srtt"]


@pytest.mark.parametrize("value", [*_UNKNOWN, "", " srt", None, 1, ["srt"]])
def test_parser_rejects_every_other_value(value: object) -> None:
    with pytest.raises(TranscriptionInputError, match="Unsupported output format"):
        parse_output_format(value)


@pytest.mark.parametrize("output_format", _UNKNOWN)
def test_funasr_rejects_unknown_format_before_inference(output_format: str) -> None:
    engine = FunASREngine(device="cpu")
    engine.model = MagicMock()
    with pytest.raises(TranscriptionInputError, match=f"'{output_format}'"):
        engine.transcribe_file("test.wav", output_format=output_format)
    engine.model.generate.assert_not_called()


@pytest.mark.parametrize("model_id", [QWEN3_ASR_MODEL_ID, COHERE_2B_MODEL_ID, MOSS_MODEL_ID])
@pytest.mark.parametrize("option", ["output_format", "format", "response_format"])
@pytest.mark.parametrize("output_format", _UNKNOWN)
def test_mlx_rejects_unknown_format_before_inference(model_id: str, option: str, output_format: str) -> None:
    with (
        patch("src.core.mlx_engine.AudioChunkingService") as chunker,
        patch("src.core.mlx_engine.generate_transcription") as generate,
    ):
        engine = MlxAudioEngine(model_id)
        engine.model = object()
        with pytest.raises(TranscriptionInputError, match=f"Unsupported output format '{output_format}'"):
            engine.transcribe_file("test.wav", "en", **{option: output_format})
    assert chunker.return_value.method_calls == []
    generate.assert_not_called()


@pytest.mark.parametrize("options", [
    {"response_format": False}, {"format": 0}, {"output_format": [], "response_format": "srt"},
])
def test_mlx_does_not_treat_a_falsy_value_as_omitted(options: dict[str, object]) -> None:
    with pytest.raises(TranscriptionInputError, match="Unsupported output format"):
        _mlx_output_format(options)


@pytest.mark.parametrize(("options", "expected"), [
    ({}, "txt"),
    ({"output_format": None, "format": "", "response_format": None}, "txt"),
    ({"output_format": "", "format": "vtt", "response_format": "json"}, "vtt"),
    ({"output_format": "srt", "format": "yaml"}, "srt"),
])
def test_mlx_uses_the_first_format_that_is_set(options: dict[str, object], expected: str) -> None:
    assert _mlx_output_format(options) == expected


@pytest.mark.parametrize("output_format", _UNKNOWN)
def test_moss_admission_rejects_unknown_format(output_format: str) -> None:
    plan = ExecutionPlan.select(lookup("moss-transcribe-diarize"), "moss-transcribe-diarize")
    with pytest.raises(TranscriptionInputError, match=f"Unsupported output format '{output_format}'"):
        plan.validate({"language": "en", "output_format": output_format})
