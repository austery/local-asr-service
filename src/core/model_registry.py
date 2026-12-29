"""
Model Registry for dynamic model switching (SPEC-108).

Maps user-facing aliases to full ModelSpecs (model_id + engine_type + capabilities).
Single source of truth for all supported models.
"""

import math
from dataclasses import dataclass
from typing import Literal

from src.adapters.moss_output import ENGLISH_OUTPUT, MANDARIN_OUTPUT, MossOutputRules
from src.core.base_engine import (
    EngineCapabilities,
    TranscriptionDurationError,
    TranscriptionInputError,
)

EngineType = Literal["funasr", "mlx", "deepgram"]
QWEN3_ASR_MODEL_ID = "mlx-community/Qwen3-ASR-1.7B-8bit"
QWEN3_ASR_MODEL_REVISION = "a8379a2e2f9e313c9292cdf1af4055ab56d50d55"
MOSS_MODEL_ALIAS = "moss-transcribe-diarize"
MOSS_MODEL_ID = "OpenMOSS-Team/MOSS-Transcribe-Diarize"
MOSS_MODEL_REVISION = "704aa4a9c304e8520be88901e0d1960158ef5b15"
MOSS_MAX_DURATION_SECONDS = 1800.0
COHERE_2B_MODEL_ALIAS = "cohere-transcribe-2b"
COHERE_2B_MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
COHERE_2B_MODEL_REVISION = "48365bd792a8542f8a833ee468c261106a9dc80d"

_MODEL_REVISIONS: dict[str, str] = {
    QWEN3_ASR_MODEL_ID: QWEN3_ASR_MODEL_REVISION,
    MOSS_MODEL_ID: MOSS_MODEL_REVISION,
    COHERE_2B_MODEL_ID: COHERE_2B_MODEL_REVISION,
}

_COHERE_LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh", "auto"]
_LANGUAGE_CODES: dict[str, str] = {
    "en": "en",
    "en-us": "en",
    "en_us": "en",
    "eng": "en",
    "english": "en",
    "zh": "zh",
    "zh-cn": "zh",
    "zh_cn": "zh",
    "cn": "zh",
    "chinese": "zh",
    "yue": "yue",
    "cantonese": "yue",
}
# OpenAI-compat placeholder values that mean "use the server's current model"
# Empty string is also passthrough: form data serialises None as "" in some clients
_OPENAI_PASSTHROUGH_VALUES: frozenset[str] = frozenset({"whisper-1", ""})


_RETIRED_MODELS = frozenset({
    "apple-speech",
    "apple-speech:speechTranscriber",
    "sensevoice-small",
    "iic/SenseVoiceSmall",
})


class RetiredModelError(ValueError):
    """A retired gateway model was requested."""


@dataclass(frozen=True)
class MossPolicy:
    """Limits for one MOSS language. Each value was measured on that language."""

    output: MossOutputRules
    max_duration_seconds: float
    duration_text: str
    # None keeps the worker's fixed alarm. Otherwise the alarm grows with the audio.
    deadline_per_audio_second: float | None = None
    cache_limit_bytes: int | None = None


MOSS_ENGLISH = MossPolicy(ENGLISH_OUTPUT, MOSS_MAX_DURATION_SECONDS, "30 minutes")
# SPEC-019 records the evidence for each Mandarin value.
MOSS_MANDARIN = MossPolicy(
    MANDARIN_OUTPUT, 3100.0, "about 51 minutes",
    deadline_per_audio_second=1.0, cache_limit_bytes=1 << 30,
)
_MOSS_LANGUAGES: dict[str, MossPolicy] = {"en": MOSS_ENGLISH, "zh": MOSS_MANDARIN}


@dataclass(frozen=True)
class ModelSpec:
    """Complete specification for a named ASR model."""

    alias: str
    model_id: str
    engine_type: EngineType
    description: str
    capabilities: EngineCapabilities


# fmt: off
_REGISTRY: dict[str, ModelSpec] = {
    spec.alias: spec
    for spec in [
        ModelSpec(
            alias="deepgram-nova-3-diarize",
            model_id="nova-3",
            engine_type="deepgram",
            description="Opt-in Deepgram batch Nova-3 with fixed diarizer v1. Explicit en/zh only; live acceptance pending. Never changes the local current model.",
            capabilities=EngineCapabilities(timestamp=True, diarization=True),
        ),
        ModelSpec(
            alias="paraformer",
            model_id="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            engine_type="funasr",
            description="SEACO Paraformer via FunASR runtime on PyTorch MPS/CPU. Mandarin-focused transcription with CAM++ diarization.",
            capabilities=EngineCapabilities(timestamp=True, diarization=True, emotion_tags=False, language_detect=True),
        ),
        ModelSpec(
            alias="qwen3-asr",
            model_id=QWEN3_ASR_MODEL_ID,
            engine_type="mlx",
            description="Qwen3-ASR 1.7B 8-bit via mlx-audio runtime on MLX Metal. Quality-first English/Chinese/mixed-language transcription; no diarization.",
            capabilities=EngineCapabilities(timestamp=True, diarization=False, emotion_tags=False, language_detect=True),
        ),
        ModelSpec(
            alias=MOSS_MODEL_ALIAS,
            model_id=MOSS_MODEL_ID,
            engine_type="mlx",
            description="Opt-in multi-speaker transcription via mlx-audio. Requires language=en with at most 30 minutes, or language=zh with at most 3100 seconds. Speaker labels are local to the recording.",
            capabilities=EngineCapabilities(timestamp=True, diarization=True),
        ),
        ModelSpec(
            alias=COHERE_2B_MODEL_ALIAS,
            model_id=COHERE_2B_MODEL_ID,
            engine_type="mlx",
            description="Opt-in verbatim transcription with word timestamps. Select explicitly per request. Unavailable as a startup model.",
            capabilities=EngineCapabilities(timestamp=True, diarization=False, emotion_tags=False, language_detect=False),
        ),
    ]
}
# fmt: on

# Reverse index: model_id → alias (for resolving full paths back to human aliases)
_MODEL_ID_TO_ALIAS: dict[str, str] = {spec.model_id: spec.alias for spec in _REGISTRY.values()}


# Whisper receives language="auto" unchanged, so it does not detect the language.
# Parakeet returns sentences, while the MLX engine reads segments to build subtitles.
_MODEL_FAMILY_CAPABILITIES: dict[str, EngineCapabilities] = {
    "iic/speech_seaco_paraformer": EngineCapabilities(timestamp=True, diarization=True, language_detect=True),
    "iic/speech_paraformer": EngineCapabilities(timestamp=True, diarization=True, language_detect=True),
    "mlx-community/Qwen3-ASR": EngineCapabilities(timestamp=True, language_detect=True),
    "mlx-community/whisper": EngineCapabilities(timestamp=True),
}


def _registered_spec_for(model: str) -> ModelSpec | None:
    if model in _REGISTRY:
        return _REGISTRY[model]
    alias = _MODEL_ID_TO_ALIAS.get(model)
    return _REGISTRY[alias] if alias is not None else None


def capabilities_for(model_id: str) -> EngineCapabilities:
    """Resolve a registered alias or ID, then the longest family prefix, defaulting to all false."""
    spec = _registered_spec_for(model_id)
    if spec is not None:
        return spec.capabilities

    prefix = max(
        (prefix for prefix in _MODEL_FAMILY_CAPABILITIES if model_id.startswith(prefix)),
        key=len,
        default=None,
    )
    return _MODEL_FAMILY_CAPABILITIES[prefix] if prefix is not None else EngineCapabilities()


def model_revision_for(model_id: str) -> str | None:
    """Return the pinned revision for an exact model ID, if configured."""
    return _MODEL_REVISIONS.get(model_id)


def _normalize_language_code(language: object) -> str | None:
    if not isinstance(language, str):
        return None
    spelling = language.strip().lower()
    return _LANGUAGE_CODES.get(spelling, spelling)


def normalize_cohere_language(language: object) -> str:
    code = _normalize_language_code(language)
    if code is not None and code in _COHERE_LANGUAGES:
        return code
    raise TranscriptionInputError(
        f"{COHERE_2B_MODEL_ALIAS} requires language to be one of: {', '.join(_COHERE_LANGUAGES)}."
    )


_QWEN3_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "zh": "Chinese",
    "yue": "Cantonese",
}

_QWEN3_SUPPORTED_LANGUAGES = frozenset({
    "Chinese",
    "English",
    "Cantonese",
    "Arabic",
    "German",
    "French",
    "Spanish",
    "Portuguese",
    "Indonesian",
    "Italian",
    "Korean",
    "Russian",
    "Thai",
    "Vietnamese",
    "Japanese",
    "Turkish",
    "Hindi",
    "Malay",
    "Dutch",
    "Swedish",
    "Danish",
    "Finnish",
    "Polish",
    "Czech",
    "Filipino",
    "Persian",
    "Greek",
    "Romanian",
    "Hungarian",
    "Macedonian",
})


def is_qwen3_asr_model(model_id: str) -> bool:
    return "qwen3-asr" in model_id.lower()


def normalize_qwen3_language(language: object) -> str | None:
    code = _normalize_language_code(language)
    if code == "auto":
        # Qwen detects each chunk independently only when no language is forced.
        return None
    if code is not None and isinstance(language, str):
        normalized = _QWEN3_LANGUAGE_NAMES.get(code) or language.strip()
        if normalized in _QWEN3_SUPPORTED_LANGUAGES:
            return normalized
    raise TranscriptionInputError(
        f"Unsupported Qwen3-ASR language: {language}. "
        f"Expected one of: {', '.join(sorted(_QWEN3_SUPPORTED_LANGUAGES))}"
    )


def moss_policy(language: object) -> MossPolicy:
    code = _normalize_language_code(language)
    policy = _MOSS_LANGUAGES.get(code) if code is not None else None
    if policy is None:
        raise TranscriptionInputError(
            "MOSS requires an explicit language: language=en for English or language=zh for Mandarin."
        )
    return policy


def validate_moss_request(language: object, output_format: object) -> MossPolicy:
    policy = moss_policy(language)
    if output_format not in ("json", "txt", "srt"):
        raise TranscriptionInputError("MOSS supports json, text, and srt output formats.")
    return policy


def validate_moss_duration(duration: float, policy: MossPolicy) -> None:
    if not math.isfinite(duration) or not 0 < duration <= policy.max_duration_seconds:
        raise TranscriptionDurationError(
            f"MOSS accepts recordings longer than 0 and at most "
            f"{policy.max_duration_seconds:g} seconds ({policy.duration_text})."
        )


def lookup(model: str) -> ModelSpec:
    """
    Resolve a model string to a ModelSpec.

    Resolution order:
      1. Exact alias match         ("paraformer", "qwen3-asr")
      2. Registered model_id match ("mlx-community/Qwen3-ASR-1.7B-8bit")
      3. Prefix-based engine_type inference for unknown full paths
         ("mlx-community/..." → mlx,  "iic/..." / "funasr..." → funasr)

    Raises:
        ValueError: if the string cannot be resolved to any known engine type.
    """
    spec = _registered_spec_for(model)
    if spec is not None:
        return spec

    if model in _RETIRED_MODELS:
        raise RetiredModelError(f"Model '{model}' was retired. Use 'paraformer' or 'qwen3-asr'.")

    # 3. Infer engine_type from path prefix for unregistered full paths
    inferred_engine: EngineType | None = None
    if model.startswith("mlx-community/"):
        inferred_engine = "mlx"
    elif model.startswith("iic/") or "funasr" in model.lower():
        inferred_engine = "funasr"

    if inferred_engine is None:
        raise ValueError(
            f"Unknown model: '{model}'. "
            f"Use GET /v1/models to see built-in models, "
            f"or pass a full path prefixed with 'mlx-community/' or 'iic/'."
        )

    # Resolve the ad-hoc model's capabilities before any engine is loaded.
    return ModelSpec(
        alias=model,
        model_id=model,
        engine_type=inferred_engine,
        description="Custom model (capabilities inferred from the model ID).",
        capabilities=capabilities_for(model),
    )


def is_registered(spec: ModelSpec) -> bool:
    """Return True for a built-in registry model, False for an ad-hoc custom path."""
    return _REGISTRY.get(spec.alias) is spec


def is_passthrough(model: str | None) -> bool:
    """Return True if this model value means 'use the server's current model' (no switch)."""
    return model is None or model in _OPENAI_PASSTHROUGH_VALUES


def list_all() -> list[ModelSpec]:
    """Return all built-in registered models, sorted by alias."""
    return sorted(_REGISTRY.values(), key=lambda s: s.alias)


def alias_for(model_id: str) -> str | None:
    """Return the registered alias for a given model_id, or None if not in registry."""
    return _MODEL_ID_TO_ALIAS.get(model_id)
