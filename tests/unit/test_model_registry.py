"""
Unit tests for ModelRegistry (SPEC-108, cases MR-1..MR-6).

These tests resolve model metadata without loading models.
"""

import pytest

from src.core import model_registry
from src.core.base_engine import EngineCapabilities, TranscriptionInputError
from src.core.model_registry import (
    MOSS_ENGLISH,
    MOSS_MANDARIN,
    MossPolicy,
    RetiredModelError,
    alias_for,
    capabilities_for,
    is_passthrough,
    list_all,
    lookup,
    moss_policy,
    normalize_cohere_language,
    normalize_qwen3_language,
)
from src.services.execution import ExecutionPlan


class TestLookup:
    # MR-1
    def test_should_return_spec_when_alias_is_known(self) -> None:
        spec = lookup("paraformer")

        assert spec.engine_type == "funasr"
        assert "paraformer" in spec.model_id.lower()
        assert spec.alias == "paraformer"

    # MR-2
    def test_should_infer_mlx_engine_when_full_path_has_mlx_community_prefix(self) -> None:
        spec = lookup("mlx-community/some-custom-model")

        assert spec.engine_type == "mlx"
        assert spec.model_id == "mlx-community/some-custom-model"

    # MR-3
    def test_should_infer_funasr_engine_when_full_path_has_iic_prefix(self) -> None:
        spec = lookup("iic/some-custom-model")

        assert spec.engine_type == "funasr"
        assert spec.model_id == "iic/some-custom-model"

    # MR-4
    def test_should_raise_when_alias_is_completely_unknown(self) -> None:
        with pytest.raises(ValueError, match="Unknown model"):
            lookup("not-a-real-model")

    def test_should_resolve_registered_model_id_to_same_spec_as_alias(self) -> None:
        by_alias = lookup("qwen3-asr")
        by_model_id = lookup("mlx-community/Qwen3-ASR-1.7B-8bit")

        assert by_alias == by_model_id

    # Performance Review (2026-02-25): qwen3-asr-mini (Qwen3-ASR-1.7B-4bit) deregistered.
    # Short audio looked promising (36.3x RTF on 60s), but long audio degraded to 9.3x RTF on
    # 23min — autoregressive token dependency causes superlinear slowdown. Inferior to paraformer
    # for the primary use case (20-60min English video). 8-bit variant (qwen3-asr) retained as
    # the English single-speaker option due to lower memory footprint vs paraformer.


class TestCapabilities:
    # MR-5
    def test_should_declare_diarization_capability_for_paraformer(self) -> None:
        spec = lookup("paraformer")

        assert spec.capabilities.diarization is True
        assert spec.capabilities.timestamp is True

    # MR-6
    def test_should_declare_no_diarization_for_mlx_model(self) -> None:
        spec = lookup("qwen3-asr")

        assert spec.capabilities.diarization is False

    @pytest.mark.parametrize(("alias", "model_id", "expected"), [
        (
            "paraformer", "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            EngineCapabilities(timestamp=True, diarization=True, emotion_tags=False, language_detect=True),
        ),
        (
            "qwen3-asr", "mlx-community/Qwen3-ASR-1.7B-8bit",
            EngineCapabilities(timestamp=True, diarization=False, emotion_tags=False, language_detect=True),
        ),
        (
            "moss-transcribe-diarize", "OpenMOSS-Team/MOSS-Transcribe-Diarize",
            EngineCapabilities(timestamp=True, diarization=True, emotion_tags=False, language_detect=False),
        ),
        (
            "cohere-transcribe-2b", "CohereLabs/cohere-transcribe-2.0",
            EngineCapabilities(timestamp=True, diarization=False, emotion_tags=False, language_detect=False),
        ),
    ])
    def test_registered_capabilities(self, alias: str, model_id: str, expected: EngineCapabilities) -> None:
        assert capabilities_for(alias) == expected
        by_model_id = capabilities_for(model_id)
        assert by_model_id == expected
        assert by_model_id == lookup(alias).capabilities

    @pytest.mark.parametrize(("model_id", "expected"), [
        (
            "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-onnx",
            EngineCapabilities(timestamp=True, diarization=True, emotion_tags=False, language_detect=True),
        ),
        (
            "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            EngineCapabilities(timestamp=True, diarization=True, emotion_tags=False, language_detect=True),
        ),
        (
            "mlx-community/Qwen3-ASR-1.7B-4bit",
            EngineCapabilities(timestamp=True, diarization=False, emotion_tags=False, language_detect=True),
        ),
        (
            "mlx-community/whisper-large-v3",
            EngineCapabilities(timestamp=True, diarization=False, emotion_tags=False, language_detect=False),
        ),
    ])
    def test_unregistered_family_capabilities(self, model_id: str, expected: EngineCapabilities) -> None:
        assert capabilities_for(model_id) == expected
        assert lookup(model_id).capabilities == expected

    @pytest.mark.parametrize("model_id", [
        "mlx-community/parakeet-tdt-0.6b-v2",
        "mlx-community/custom",
        "iic/some_unknown_model",
        "some-org/unknown-model",
        "iic/SenseVoiceLarge",
        "iic/SenseVoiceSmall",
        "sensevoice-small",
        "apple-speech",
        "apple-speech:speechTranscriber",
        "deepgram-nova-3-diarize",
        "nova-3",
        "not-a-real-model",
        "",
    ])
    def test_unrecognized_capabilities_default_to_all_false(self, model_id: str) -> None:
        expected = EngineCapabilities(
            timestamp=False, diarization=False, emotion_tags=False, language_detect=False,
        )
        assert capabilities_for(model_id) == expected

    @pytest.mark.parametrize("model", ["qwen3-asr", "mlx-community/Qwen3-ASR-1.7B-8bit"])
    def test_registered_model_wins_over_family_prefix(self, monkeypatch: pytest.MonkeyPatch, model: str) -> None:
        monkeypatch.setattr(model_registry, "_MODEL_FAMILY_CAPABILITIES", {
            "qwen3-": EngineCapabilities(),
            "mlx-community/Qwen3-ASR": EngineCapabilities(),
        })
        assert capabilities_for(model) == lookup("qwen3-asr").capabilities

    def test_longest_prefix_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        expected = EngineCapabilities(timestamp=True, diarization=True)
        monkeypatch.setattr(model_registry, "_MODEL_FAMILY_CAPABILITIES", {
            "iic/": EngineCapabilities(),
            "iic/speech_paraformer": expected,
            "iic/speech_": EngineCapabilities(language_detect=True),
        })
        assert capabilities_for("iic/speech_paraformer-custom") == expected

    def test_capabilities_frozen(self) -> None:
        """Capabilities dataclass is immutable."""
        caps = EngineCapabilities(timestamp=True)
        with pytest.raises(AttributeError):
            caps.timestamp = False  # type: ignore[misc]

    # Performance Review (2026-02-25): parakeet (parakeet-tdt-0.6b-v2) deregistered.
    # Achieved 121.7x RTF on 60s clips but crashes with Metal OOM on audio > ~5min.
    # Root cause: MLX Metal memory budget exceeded on full-length sequences; chunking
    # threshold (50min) is too high for this model. Deregistered until OOM is fixed.


class TestRuntimeContracts:
    def test_moss_alias_and_model_id_resolve_to_same_mlx_spec(self) -> None:
        spec = lookup("moss-transcribe-diarize")
        assert lookup("OpenMOSS-Team/MOSS-Transcribe-Diarize") == spec
        assert spec.engine_type == "mlx"

    def test_qwen3_asr_should_use_mlx_runtime_contract(self) -> None:
        spec = lookup("qwen3-asr")

        assert spec.engine_type == "mlx"
        assert "mlx-audio" in spec.description.lower()
        assert "MLX Metal" in spec.description

    def test_paraformer_should_use_funasr_runtime_contract(self) -> None:
        spec = lookup("paraformer")

        assert spec.engine_type == "funasr"
        assert "FunASR" in spec.description
        assert "PyTorch" in spec.description

    def test_apple_dictation_alias_is_unknown(self) -> None:
        with pytest.raises(ValueError, match="Unknown model"):
            lookup("apple-dictation")

    @pytest.mark.parametrize("model", ["iic/SenseVoiceSmall", "deepgram-nova-3-diarize", "nova-3"])
    def test_retired_model_cannot_resolve_as_custom_model(self, model: str) -> None:
        with pytest.raises(RetiredModelError, match=f"Model '{model}' was retired"):
            lookup(model)


class TestPassthrough:
    def test_should_return_true_for_none(self) -> None:
        assert is_passthrough(None) is True

    def test_should_return_true_for_whisper_1(self) -> None:
        assert is_passthrough("whisper-1") is True

    def test_should_return_false_for_known_alias(self) -> None:
        assert is_passthrough("paraformer") is False

    def test_should_return_false_for_full_path(self) -> None:
        assert is_passthrough("mlx-community/Qwen3-ASR-1.7B-8bit") is False

    def test_should_return_true_for_empty_string(self) -> None:
        """HTTP form data serializes Python None as '' in some clients — must be passthrough."""
        assert is_passthrough("") is True


class TestListAll:
    def test_should_return_all_builtin_models(self) -> None:
        models = list_all()

        aliases = {m.alias for m in models}
        assert "paraformer" in aliases
        assert "qwen3-asr" in aliases
        assert "sensevoice-small" not in aliases
        assert all(model.model_id != "iic/SenseVoiceSmall" for model in models)
        retired = {"deepgram-nova-3-diarize", "nova-3"}
        assert retired.isdisjoint(aliases)
        assert retired.isdisjoint(model.model_id for model in models)

    def test_should_return_models_sorted_by_alias(self) -> None:
        models = list_all()
        aliases = [m.alias for m in models]

        assert aliases == sorted(aliases)


class TestAliasFor:
    def test_should_return_alias_for_registered_model_id(self) -> None:
        alias = alias_for("mlx-community/Qwen3-ASR-1.7B-8bit")

        assert alias == "qwen3-asr"

    def test_should_return_none_for_unknown_model_id(self) -> None:
        assert alias_for("unknown/model") is None

    def test_should_return_none_for_retired_sensevoice_id(self) -> None:
        assert alias_for("iic/SenseVoiceSmall") is None


@pytest.mark.parametrize(
    ("spelling", "qwen_name", "cohere_code", "expected_moss_policy"),
    [
        ("en", "English", "en", MOSS_ENGLISH),
        ("en-us", "English", "en", MOSS_ENGLISH),
        ("en_us", "English", "en", MOSS_ENGLISH),
        ("eng", "English", "en", MOSS_ENGLISH),
        ("english", "English", "en", MOSS_ENGLISH),
        ("zh", "Chinese", "zh", MOSS_MANDARIN),
        ("zh-cn", "Chinese", "zh", MOSS_MANDARIN),
        ("zh_cn", "Chinese", "zh", MOSS_MANDARIN),
        ("cn", "Chinese", "zh", MOSS_MANDARIN),
        ("chinese", "Chinese", "zh", MOSS_MANDARIN),
        ("yue", "Cantonese", None, None),
        ("cantonese", "Cantonese", None, None),
        ("  En-uS\t", "English", "en", MOSS_ENGLISH),
        ("\n Zh_cN ", "Chinese", "zh", MOSS_MANDARIN),
        ("  CaNtoNese ", "Cantonese", None, None),
    ],
)
def test_models_resolve_shared_language_spellings(
    spelling: str,
    qwen_name: str,
    cohere_code: str | None,
    expected_moss_policy: MossPolicy | None,
) -> None:
    assert normalize_qwen3_language(spelling) == qwen_name
    if cohere_code is not None:
        assert normalize_cohere_language(spelling) == cohere_code
    if expected_moss_policy is not None:
        assert moss_policy(spelling) is expected_moss_policy


@pytest.mark.parametrize("language", [None, 5, "", "yue", "cantonese"])
def test_cohere_rejects_unsupported_language(language: object) -> None:
    with pytest.raises(TranscriptionInputError) as exc:
        normalize_cohere_language(language)
    assert str(exc.value) == (
        "cohere-transcribe-2b requires language to be one of: "
        "ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh, auto."
    )


@pytest.mark.parametrize(("code", "name"), [
    ("ar", "Arabic"),
    ("cs", "Czech"),
    ("da", "Danish"),
    ("de", "German"),
    ("el", "Greek"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fa", "Persian"),
    ("fi", "Finnish"),
    ("fil", "Filipino"),
    ("fr", "French"),
    ("hi", "Hindi"),
    ("hu", "Hungarian"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("mk", "Macedonian"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("ro", "Romanian"),
    ("ru", "Russian"),
    ("sv", "Swedish"),
    ("th", "Thai"),
    ("tl", "Filipino"),
    ("tr", "Turkish"),
    ("vi", "Vietnamese"),
    ("yue", "Cantonese"),
    ("zh", "Chinese"),
])
def test_qwen_accepts_supported_code_and_name(code: str, name: str) -> None:
    assert normalize_qwen3_language(code) == name
    assert normalize_qwen3_language(f" {code.upper()} ") == name
    assert normalize_qwen3_language(f" {name.swapcase()} ") == name


@pytest.mark.parametrize("language", ["auto", " AUTO "])
def test_qwen_accepts_auto(language: str) -> None:
    assert normalize_qwen3_language(language) is None


@pytest.mark.parametrize("language", [
    None, 5, "", "jp", "uk", "zh-yue", "zh-fake", "ja-JP", "en-GB", "engliſh",
])
def test_qwen_rejects_unsupported_language(language: object) -> None:
    with pytest.raises(TranscriptionInputError) as exc:
        normalize_qwen3_language(language)
    assert str(exc.value) == (
        f"Unsupported Qwen3-ASR language: {language}. Expected one of: "
        "ar, cs, da, de, el, en, es, fa, fi, fil, fr, hi, hu, id, it, ja, ko, mk, ms, "
        "nl, pl, pt, ro, ru, sv, th, tl, tr, vi, yue, zh, auto. "
        "English language names are also accepted."
    )


@pytest.mark.parametrize("language", ["Japanese", " Japanese ", "japanese", " JAPANESE "])
def test_qwen_accepts_japanese_name(language: str) -> None:
    assert normalize_qwen3_language(language) == "Japanese"


@pytest.mark.parametrize("language", [None, 5, "", "fr", "yue", "cantonese"])
def test_moss_rejects_unsupported_language_before_checking_format(language: object) -> None:
    expected = "MOSS requires an explicit language: language=en for English or language=zh for Mandarin."
    with pytest.raises(TranscriptionInputError) as policy_error:
        moss_policy(language)
    with pytest.raises(TranscriptionInputError) as request_error:
        ExecutionPlan.select(lookup("moss-transcribe-diarize"), "").validate(
            {"language": language, "output_format": "ass"}
        )
    assert str(policy_error.value) == str(request_error.value) == expected


def test_moss_rejects_unsupported_format_for_supported_language() -> None:
    with pytest.raises(TranscriptionInputError, match="Unsupported output format 'ass'"):
        ExecutionPlan.select(lookup("moss-transcribe-diarize"), "").validate(
            {"language": "en-us", "output_format": "ass"}
        )
