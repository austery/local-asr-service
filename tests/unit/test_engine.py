from unittest.mock import MagicMock, patch

import pytest

from src.core.base_engine import EngineCapabilities
from src.core.funasr_engine import (
    DEFAULT_MODEL_ID,
    FunASREngine,
    _resolve_capabilities,
)


class TestEngineCapabilities:
    """Test EngineCapabilities dataclass and prefix-matching resolution."""

    def test_paraformer_capabilities(self):
        """Paraformer models get timestamp + diarization + language_detect."""
        caps = _resolve_capabilities(DEFAULT_MODEL_ID)
        assert caps.timestamp is True
        assert caps.diarization is True
        assert caps.language_detect is True
        assert caps.emotion_tags is False

    @pytest.mark.parametrize("model_id", ["iic/SenseVoiceSmall", "iic/SenseVoiceLarge"])
    def test_sensevoice_has_no_funasr_capability_profile(self, model_id: str) -> None:
        assert _resolve_capabilities(model_id) == EngineCapabilities()

    def test_unknown_model_conservative_defaults(self):
        """Unknown models get all-false capabilities (conservative)."""
        caps = _resolve_capabilities("iic/some_unknown_model")
        assert caps.timestamp is False
        assert caps.diarization is False
        assert caps.emotion_tags is False
        assert caps.language_detect is False

    def test_capabilities_frozen(self):
        """Capabilities dataclass is immutable."""
        caps = EngineCapabilities(timestamp=True)
        with pytest.raises(AttributeError):
            caps.timestamp = False  # type: ignore[misc]

    def test_custom_model_loads_without_speaker_model(self) -> None:
        """A custom FunASR model without diarization still uses VAD and punctuation."""
        with patch("src.core.funasr_engine.AutoModel") as mock_auto:
            engine = FunASREngine(model_id="iic/custom-model", device="cpu")
            engine.load()
            call_kwargs = mock_auto.call_args.kwargs
            assert "spk_model" not in call_kwargs
            assert call_kwargs["vad_model"] == "fsmn-vad"
            assert call_kwargs["punc_model"] == "ct-punc"

    def test_paraformer_load_with_spk_model(self):
        """Paraformer model SHOULD load spk_model='cam++' during load()."""
        with patch("src.core.funasr_engine.AutoModel") as mock_auto:
            engine = FunASREngine(model_id=DEFAULT_MODEL_ID, device="cpu")
            engine.load()
            call_kwargs = mock_auto.call_args.kwargs
            assert call_kwargs["spk_model"] == "cam++"

    def test_longest_prefix_match(self):
        """Longer prefix should win over shorter prefix."""
        # "iic/speech_seaco_paraformer" is longer than "iic/speech_paraformer"
        caps = _resolve_capabilities(
            "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
        )
        assert caps.timestamp is True
        assert caps.diarization is True

    def test_capabilities_property_on_engine(self):
        """Engine exposes capabilities as a property."""
        engine = FunASREngine(model_id=DEFAULT_MODEL_ID, device="cpu")
        assert engine.capabilities.emotion_tags is False
        assert engine.capabilities.diarization is True


class TestFunASREngine:
    """
    测试 src/core/funasr_engine.py
    重点：Mock 掉 funasr.AutoModel，避免下载或加载真实模型
    """

    @pytest.fixture
    def mock_auto_model(self):
        """Mock funasr.AutoModel 类"""
        with patch("src.core.funasr_engine.AutoModel") as mock:
            yield mock

    @pytest.fixture
    def mock_torch(self):
        """Mock torch 模块"""
        with patch("src.core.funasr_engine.torch") as mock:
            yield mock

    @pytest.fixture
    def mock_gc(self):
        """Mock gc 模块"""
        with patch("src.core.funasr_engine.gc") as mock:
            yield mock

    def test_initialization(self):
        """测试引擎初始化"""
        engine = FunASREngine(model_id="test/model", device="cpu")
        assert engine.model_id == "test/model"
        assert engine.device == "cpu"
        assert engine.model is None

    def test_load_model(self, mock_auto_model):
        """测试模型加载逻辑"""
        engine = FunASREngine(device="cpu")

        # 执行加载
        engine.load()

        # 验证 AutoModel 是否被正确调用
        mock_auto_model.assert_called_once()
        call_kwargs = mock_auto_model.call_args.kwargs
        # 使用实际的默认模型 ID
        assert call_kwargs["model"] == DEFAULT_MODEL_ID
        assert call_kwargs["device"] == "cpu"
        assert call_kwargs["disable_update"] is True
        # SPEC-007: 验证说话人分离模型配置
        assert call_kwargs["spk_model"] == "cam++"
        assert call_kwargs["vad_model"] == "fsmn-vad"

        # 验证 engine.model 是否被赋值
        assert engine.model is not None

    def test_load_model_idempotency(self, mock_auto_model):
        """测试重复加载（幂等性）"""
        engine = FunASREngine()
        engine.load()
        engine.load() # 第二次调用

        # 应该只初始化一次
        assert mock_auto_model.call_count == 1

    def test_transcribe_not_loaded(self):
        """测试未加载模型直接推理应报错"""
        engine = FunASREngine()
        with pytest.raises(RuntimeError, match="Model not loaded"):
            engine.transcribe_file("dummy.wav")

    def test_transcribe_success_json(self, mock_auto_model):
        """测试正常推理流程 - JSON 格式输出"""
        # 1. Setup Mock
        mock_instance = MagicMock()
        mock_auto_model.return_value = mock_instance

        # 模拟 generate 返回值: 包含 sentence_info (说话人分离结果)
        mock_instance.generate.return_value = [{
            "text": "Hello World",
            "sentence_info": [
                {"text": "Hello", "start": 0, "end": 500, "spk": 0},
                {"text": "World", "start": 500, "end": 1000, "spk": 0}
            ]
        }]

        # 2. Load Engine
        engine = FunASREngine()
        engine.load()

        # 3. Execute (默认 output_format="json")
        result = engine.transcribe_file("test.wav", output_format="json")

        # 4. Assertions - JSON 格式返回 dict
        assert isinstance(result, dict)
        assert result["text"] == "Hello World"
        assert result.get("duration") is None
        assert "segments" in result
        assert len(result["segments"]) == 2
        assert result["segments"][0]["start"] == 0.0
        assert result["segments"][0]["end"] == 0.5
        assert result["segments"][1]["start"] == 0.5
        assert result["segments"][1]["end"] == 1.0

        # 验证 generate 调用参数
        mock_instance.generate.assert_called_once()
        call_kwargs = mock_instance.generate.call_args.kwargs
        assert call_kwargs["input"] == "test.wav"
        assert call_kwargs["use_itn"] is True

    def test_transcribe_success_txt(self, mock_auto_model):
        """测试 TXT 格式输出"""
        mock_instance = MagicMock()
        mock_auto_model.return_value = mock_instance
        mock_instance.generate.return_value = [{
            "text": "Hello World",
            "sentence_info": [
                {"text": "Hello", "start": 0, "end": 500, "spk": 0}
            ]
        }]

        engine = FunASREngine()
        engine.load()

        result = engine.transcribe_file("test.wav", output_format="txt")

        # TXT 格式返回字符串
        assert isinstance(result, str)
        assert "[Speaker 0]" in result
        assert "Hello" in result

    @pytest.mark.parametrize(
        ("speaker_field", "label"),
        [
            pytest.param({}, "Unknown", id="missing"),
            pytest.param({"spk": None}, "Unknown", id="none"),
            pytest.param({"spk": 0}, "Speaker 0", id="zero"),
        ],
    )
    def test_transcribe_speaker_label_in_all_formats(
        self, speaker_field: dict[str, object], label: str
    ) -> None:
        sentence = {"text": "Hello", "start": 0, "end": 500, **speaker_field}
        model = MagicMock()
        model.generate.return_value = [{"text": "Hello", "sentence_info": [sentence]}]
        engine = FunASREngine(device="cpu")
        engine.model = model

        assert engine.transcribe_file("test.wav", output_format="txt") == f"[{label}]: Hello"
        assert engine.transcribe_file("test.wav", output_format="srt") == (
            f"1\n00:00:00,000 --> 00:00:00,500\n[{label}]: Hello\n"
        )
        assert engine.transcribe_file("test.wav", output_format="vtt") == (
            f"WEBVTT\n\n1\n00:00:00.000 --> 00:00:00.500\n[{label}]: Hello\n"
        )
        assert engine.transcribe_file("test.wav", output_format="json") == {
            "text": "Hello",
            "segments": [{"speaker": label, "text": "Hello", "start": 0.0, "end": 0.5}],
        }

    @pytest.mark.parametrize("last_end", [None, False, float("nan"), 2000])
    def test_sentence_end_never_supplies_recording_duration(self, mock_auto_model, last_end):
        model = mock_auto_model.return_value
        last = {"text": "last"}
        if last_end is not None:
            last["end"] = last_end
        model.generate.return_value = [{"text": "first last", "sentence_info": [{"end": 1000}, last]}]
        engine = FunASREngine()
        engine.load()
        assert engine.transcribe_file("sample.wav", output_format="json").get("duration") is None

    def test_transcribe_no_sentence_info(self, mock_auto_model):
        """测试模型没有返回 sentence_info 时的回退逻辑"""
        mock_instance = MagicMock()
        mock_auto_model.return_value = mock_instance
        # 只返回 text，没有 sentence_info
        mock_instance.generate.return_value = [{"text": "Simple text"}]

        engine = FunASREngine()
        engine.load()

        result = engine.transcribe_file("test.wav", output_format="json")

        # 应该返回 dict，但 segments 为 None
        assert isinstance(result, dict)
        assert result["text"] == "Simple text"
        assert result["segments"] is None

    def test_transcribe_mps_cleanup(self, mock_auto_model, mock_torch):
        """测试 MPS 环境下的显存清理"""
        # Setup
        mock_torch.backends.mps.is_available.return_value = True
        mock_instance = MagicMock()
        mock_auto_model.return_value = mock_instance
        mock_instance.generate.return_value = [{"text": "MPS Test"}]

        # Initialize with MPS
        engine = FunASREngine(device="mps")
        engine.load()

        # Execute
        engine.transcribe_file("test.wav")

        # Verify cleanup
        mock_torch.mps.empty_cache.assert_called_once()
        # Ensure CUDA cleanup was NOT called
        mock_torch.cuda.empty_cache.assert_not_called()

    def test_transcribe_cuda_cleanup(self, mock_auto_model, mock_torch):
        """测试 CUDA 环境下的显存清理"""
        # Setup
        mock_instance = MagicMock()
        mock_auto_model.return_value = mock_instance
        mock_instance.generate.return_value = [{"text": "CUDA Test"}]

        # Initialize with CUDA
        engine = FunASREngine(device="cuda")
        engine.load()

        # Execute
        engine.transcribe_file("test.wav")

        # Verify cleanup
        mock_torch.cuda.empty_cache.assert_called_once()
        mock_torch.mps.empty_cache.assert_not_called()

    def test_release_resources(self, mock_auto_model, mock_torch, mock_gc):
        """测试资源释放逻辑"""
        # Setup
        engine = FunASREngine(device="mps")
        engine.load()
        assert engine.model is not None

        # Execute release
        engine.release()

        # Verify
        assert engine.model is None
        mock_torch.mps.empty_cache.assert_called()
        mock_gc.collect.assert_called_once()
