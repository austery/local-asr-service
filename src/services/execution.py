"""Immutable request selection and completion contracts for the gateway."""

from dataclasses import dataclass
from typing import TypedDict

from src.adapters.media_probe import (
    AudioDurationProbeError,
    AudioToolTimeoutError,
    probe_audio_duration,
)
from src.core.base_engine import EngineCapabilities, TranscriptionInputError, parse_output_format
from src.core.model_registry import (
    COHERE_2B_MODEL_ALIAS,
    COHERE_2B_MODEL_ID,
    MOSS_MODEL_ALIAS,
    MOSS_MODEL_ID,
    ModelSpec,
    is_qwen3_asr_model,
    moss_policy,
    normalize_cohere_language,
    normalize_qwen3_language,
    validate_moss_duration,
)


class TranscriptionResultDict(TypedDict, total=False):
    text: str
    segments: list[dict[str, object]] | None
    duration: float
    language: str
    unlinked_speakers: list[str]


TranscriptionResult = str | TranscriptionResultDict


@dataclass(frozen=True)
class ExecutionResult:
    """Payload and identity from the same execution, independent of later switches."""

    payload: TranscriptionResult
    model: str


@dataclass(frozen=True)
class ExecutionPlan:
    """A selected model; create under the admission lock for passthrough requests."""

    spec: ModelSpec | None
    model: str
    capabilities: EngineCapabilities

    @classmethod
    def select(cls, spec: ModelSpec | None, fallback_model: str) -> "ExecutionPlan":
        return cls(
            spec=spec,
            model=spec.alias if spec is not None else fallback_model,
            capabilities=spec.capabilities if spec is not None else EngineCapabilities(),
        )

    @property
    def is_moss(self) -> bool:
        model_id = self.spec.model_id if self.spec is not None else self.model
        return model_id in (MOSS_MODEL_ID, MOSS_MODEL_ALIAS)

    @property
    def is_cohere(self) -> bool:
        model_id = self.spec.model_id if self.spec is not None else self.model
        return model_id in (COHERE_2B_MODEL_ID, COHERE_2B_MODEL_ALIAS)

    @property
    def is_explicit_only(self) -> bool:
        return self.is_moss or self.is_cohere

    def validate(self, params: dict[str, object], *, explicit: bool = True) -> None:
        output_format = params.get("output_format", "txt")
        model_id = self.spec.model_id if self.spec is not None else self.model
        if is_qwen3_asr_model(model_id):
            normalize_qwen3_language(params.get("language", "auto"))
        if self.is_moss:
            if not explicit:
                raise TranscriptionInputError(
                    f"Select model={MOSS_MODEL_ALIAS} explicitly to use MOSS, or select another local model."
                )
            moss_policy(params.get("language"))
            parse_output_format(output_format)
        if self.is_cohere:
            if not explicit:
                raise TranscriptionInputError(
                    f"Select model={COHERE_2B_MODEL_ALIAS} explicitly to use Cohere, or select another local model."
                )
            normalize_cohere_language(params.get("language"))
        if output_format in ("srt", "vtt") and not self.capabilities.timestamp:
            raise TranscriptionInputError(
                f"{str(output_format).upper()} format requires timestamp support, but '{self.model}' "
                "does not produce timestamps. Use output_format=json or output_format=txt instead."
            )
        if params.get("with_timestamp") and not self.capabilities.timestamp:
            raise TranscriptionInputError(
                f"with_timestamp=true requires timestamp support, but '{self.model}' "
                "does not produce timestamps."
            )

    def validate_audio(self, audio_path: str, language: object) -> float:
        """Check the MOSS upload before worker startup or enqueue and return its duration."""
        try:
            duration = probe_audio_duration(audio_path)
        except (AudioDurationProbeError, AudioToolTimeoutError) as exc:
            raise TranscriptionInputError(
                "Could not determine the MOSS upload duration. Provide readable audio with a known duration."
            ) from exc
        validate_moss_duration(duration, moss_policy(language))
        return duration
