from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import pytest

from src.adapters.audio_chunking import AudioChunk
from src.core.base_engine import (
    TranscriptionInputError,
    TranscriptionOutputError,
)
from src.core.mlx_engine import _find_repetition_loop
from src.core.model_registry import (
    QWEN3_ASR_MODEL_ID,
    QWEN3_ASR_MODEL_REVISION,
    normalize_qwen3_language,
)


class TestRepetitionLoop:
    def test_detects_chinese_loop_inside_transcript(self) -> None:
        passage = (
            "清晨的雨停了，街道上只剩下几处浅浅的积水。路边的面包店刚打开门，"
            "老板把一扇木窗推开，让烤炉里的香气飘到街上。两位邻居从桥那头走过来，"
            "一边聊着周末的计划，一边等公交车进站。远处的路灯刚好熄灭，"
            "天色慢慢亮起来，第一班车沿着河岸拐了一个弯，从树影里驶出来。"
            "有人提着纸袋走向车门，也有人停下脚步看河面上的鸟。"
        )[:147]
        assert len(passage) == 147
        loop = _find_repetition_loop("我们先聊聊早上的见闻。" + passage * 90 + "接下来是提问时间。")
        assert loop is not None
        assert (loop.period, loop.repeats, loop.span) == (147, 90, 13_230)

    def test_accepts_a_short_repeated_phrase(self) -> None:
        assert _find_repetition_loop("repeat the phrase " * 15) is None

    @pytest.mark.parametrize(
        ("period", "repeats", "tail", "expected_span"),
        [
            (223, 9, 0, None),
            (223, 10, 0, 2_230),
            (199, 10, 9, None),
            (199, 10, 10, 2_000),
            (8, 250, 0, 2_000),
            (400, 10, 0, 4_000),
            (401, 10, 0, None),
        ],
    )
    def test_thresholds(self, period: int, repeats: int, tail: int, expected_span: int | None) -> None:
        passage = "".join(chr(0x4E00 + i) for i in range(period))
        loop = _find_repetition_loop("before" * 201 + passage * repeats + passage[:tail] + "after")
        if expected_span is None:
            assert loop is None
        else:
            assert loop is not None
            assert (loop.period, loop.repeats, loop.span) == (period, repeats, expected_span)

    def test_accepts_long_varied_english_text(self) -> None:
        sentences = [
            "The bakery opened early to prepare several trays of bread for the festival.",
            "At the station, a traveler asked which platform served the northbound train.",
            "A sudden gust sent the empty bicycle rack rolling across the courtyard.",
            "The engineer moved the sensor away from the vent and checked the readings again.",
            "We took the footpath along the river and stopped to watch a rowing crew.",
            "The first speaker explained how the council would divide the repair budget.",
            "Two students carried their clay pots out of the studio to dry in the sun.",
            "Before closing the library, the clerk found a green umbrella under the stairs.",
            "Oranges and pears filled the wooden crates at the back of the market stall.",
            "By the time the guests arrived, the cook had put the soup on the table.",
        ]
        text = " ".join(Random(99).choices(sentences, k=450))
        assert _find_repetition_loop(text) is None

    def test_detects_english_loop_with_varied_whitespace(self) -> None:
        first = "We walked home through the rain."
        second = "We\twalked home\nthrough\u00a0the rain."
        period = len("".join(first.split()))
        loop = _find_repetition_loop(f"{first}\n{second}\t" * 40)
        assert loop is not None
        assert (loop.period, loop.repeats, loop.span) == (period, 80, period * 80)


class TestQwenLanguageNormalization:
    @pytest.mark.parametrize("language", ["auto", " AUTO "])
    def test_should_map_auto_to_none_for_qwen3_asr(self, language: str) -> None:
        assert normalize_qwen3_language(language) is None

    def test_should_map_english_code_for_qwen3_asr(self) -> None:
        assert normalize_qwen3_language("en") == "English"

    def test_should_map_chinese_code_for_qwen3_asr(self) -> None:
        assert normalize_qwen3_language("zh") == "Chinese"

    @pytest.mark.parametrize(
        ("language", "expected"),
        [
            ("zh-CN", "Chinese"),
            ("zh_CN", "Chinese"),
            ("en-US", "English"),
            ("en_US", "English"),
        ],
    )
    def test_should_map_public_locale_for_qwen3_asr(
        self,
        language: str,
        expected: str,
    ) -> None:
        assert normalize_qwen3_language(language) == expected

    def test_should_map_cantonese_code_for_qwen3_asr(self) -> None:
        assert normalize_qwen3_language("yue") == "Cantonese"

    def test_should_reject_unknown_language_for_qwen3_asr(self) -> None:
        with pytest.raises(TranscriptionInputError, match="Unsupported Qwen3-ASR language"):
            normalize_qwen3_language("not-a-language")


class TestMlxAudioEngine:
    """
    测试 src/core/mlx_engine.py
    重点：Mock 掉 mlx_audio 模块和音频切片服务
    """

    @pytest.fixture
    def mock_load_model(self):
        """Mock mlx_audio.stt.utils.load_model"""
        with patch("src.core.mlx_engine.load_model") as mock:
            yield mock

    @pytest.fixture
    def mock_generate_transcription(self):
        """Mock mlx_audio.stt.generate.generate_transcription"""
        with patch("src.core.mlx_engine.generate_transcription") as mock:
            yield mock

    @pytest.fixture
    def mock_chunking_service(self):
        """Mock AudioChunkingService"""
        with patch("src.core.mlx_engine.AudioChunkingService") as mock:
            mock_instance = MagicMock()
            mock_instance.process_audio_with_offsets = MagicMock(return_value=[AudioChunk("test.wav", 0.0)])
            mock.return_value = mock_instance
            yield mock

    @pytest.fixture
    def mock_gc(self):
        """Mock gc 模块"""
        with patch("src.core.mlx_engine.gc") as mock:
            yield mock

    def test_initialization(self, mock_chunking_service):
        """测试引擎初始化"""
        from src.core.mlx_engine import MlxAudioEngine

        engine = MlxAudioEngine(model_id="test/mlx-model")
        assert engine.model_id == "test/mlx-model"
        assert engine.model is None

    def test_default_model_id(self, mock_chunking_service):
        """测试默认模型 ID"""
        from src.core.mlx_engine import MlxAudioEngine

        engine = MlxAudioEngine()
        assert engine.model_id == "mlx-community/Qwen3-ASR-1.7B-8bit"

    def test_load_model(self, mock_load_model, mock_chunking_service):
        """测试模型加载逻辑"""
        from src.core.mlx_engine import MlxAudioEngine

        mock_model = MagicMock()
        mock_load_model.return_value = mock_model

        engine = MlxAudioEngine(model_id="mlx-community/test-model")
        engine.load()

        mock_load_model.assert_called_once_with("mlx-community/test-model")
        assert engine.model is mock_model

    def test_loads_the_cached_qwen3_asr_checkpoint(
        self, mock_load_model: MagicMock, mock_chunking_service: MagicMock
    ) -> None:
        from src.core.mlx_engine import MlxAudioEngine

        engine = MlxAudioEngine()
        engine.load()

        mock_load_model.assert_called_once_with(QWEN3_ASR_MODEL_ID, revision=QWEN3_ASR_MODEL_REVISION)

    def test_load_model_idempotency(self, mock_load_model, mock_chunking_service):
        """测试重复加载（幂等性）"""
        from src.core.mlx_engine import MlxAudioEngine

        mock_load_model.return_value = MagicMock()

        engine = MlxAudioEngine()
        engine.load()
        engine.load()  # 第二次调用

        # 应该只加载一次
        mock_load_model.assert_called_once()

    def test_transcribe_without_load(self, mock_chunking_service):
        """测试未加载模型直接推理应报错"""
        from src.core.mlx_engine import MlxAudioEngine

        engine = MlxAudioEngine()
        with pytest.raises(RuntimeError, match="Model not loaded"):
            engine.transcribe_file("dummy.wav")

    def test_transcribe_success_single_chunk(
        self,
        mock_load_model,
        mock_generate_transcription,
        mock_chunking_service
    ):
        """测试正常推理流程（单个文件，无切片）"""
        from src.core.mlx_engine import MlxAudioEngine

        # Setup
        mock_model = MagicMock()
        mock_load_model.return_value = mock_model

        # Mock chunking service 返回单个文件（无切片）
        mock_chunking_service.return_value.process_audio_with_offsets = MagicMock(
            return_value=[AudioChunk("test.wav", 0.0)]
        )

        mock_result = MagicMock()
        mock_result.text = "  Hello from MLX  "
        mock_generate_transcription.return_value = mock_result

        # Execute
        engine = MlxAudioEngine()
        engine.load()
        result = engine.transcribe_file("test.wav", language="en")

        # Verify
        assert result == "Hello from MLX"  # stripped
        mock_generate_transcription.assert_called_once_with(
            model=mock_model,
            audio="test.wav",
            output_path=ANY,
            format="txt",
            verbose=False,
            language="English",
        )

    def test_transcribe_failure_prints_only_exception_type(
        self,
        mock_load_model: MagicMock,
        mock_generate_transcription: MagicMock,
        mock_chunking_service: MagicMock,
        tmp_path: Path,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        from src.core.mlx_engine import MlxAudioEngine

        marker = "mlx-transcript-marker"
        cause_marker = "mlx-cause-marker"
        error = RuntimeError(marker)
        error.__cause__ = ValueError(cause_marker)
        mock_generate_transcription.side_effect = error
        engine = MlxAudioEngine()
        engine.load()

        with pytest.raises(RuntimeError) as failure:
            engine.transcribe_file(str(tmp_path / "test.wav"))

        assert failure.value is error
        stdout, stderr = capfd.readouterr()
        output = stdout + stderr
        assert "MLX transcription failed: RuntimeError" in output
        assert marker not in output
        assert cause_marker not in output

    def test_transcribe_rejects_unsupported_qwen_language(
        self,
        mock_load_model: MagicMock,
        mock_generate_transcription: MagicMock,
        mock_chunking_service: MagicMock,
    ) -> None:
        from src.core.mlx_engine import MlxAudioEngine

        engine = MlxAudioEngine()
        engine.load()
        with pytest.raises(TranscriptionInputError, match="Unsupported Qwen3-ASR language: jp") as error:
            engine.transcribe_file("test.wav", language="jp")

        assert error.type is TranscriptionInputError
        mock_chunking_service.return_value.process_audio_with_offsets.assert_not_called()
        mock_generate_transcription.assert_not_called()

    @pytest.mark.parametrize("language", ["en", "auto"])
    def test_should_preserve_language_for_non_qwen_mlx_model(
        self,
        mock_load_model: MagicMock,
        mock_generate_transcription: MagicMock,
        mock_chunking_service: MagicMock,
        tmp_path: Path,
        language: str,
    ) -> None:
        from src.core.mlx_engine import MlxAudioEngine

        mock_generate_transcription.return_value = SimpleNamespace(text="Transcript")
        engine = MlxAudioEngine(model_id="mlx-community/whisper-large-v3")
        engine.load()
        engine.transcribe_file(str(tmp_path / "test.wav"), language=language)

        assert mock_generate_transcription.call_args.kwargs["language"] == language

    def test_transcribe_success_multiple_chunks(
        self,
        mock_load_model,
        mock_generate_transcription,
        mock_chunking_service
    ):
        """测试长音频切片后推理（多个切片）"""
        from src.core.mlx_engine import MlxAudioEngine

        # Setup
        mock_model = MagicMock()
        mock_load_model.return_value = mock_model

        # Mock chunking service 返回3个切片
        mock_chunking_service.return_value.process_audio_with_offsets = MagicMock(
            return_value=[AudioChunk(f"chunk_{i}.wav", float(i)) for i in range(3)]
        )

        # Mock 每个切片的转录结果
        mock_results = [
            MagicMock(text="First part"),
            MagicMock(text="Second part"),
            MagicMock(text="Third part"),
        ]
        mock_generate_transcription.side_effect = mock_results

        # Execute
        engine = MlxAudioEngine()
        engine.load()
        result = engine.transcribe_file("long_audio.wav")

        # Verify
        assert result == "First part Second part Third part"
        assert mock_generate_transcription.call_count == 3

    @pytest.mark.parametrize("output_format", ["txt", "json"])
    @pytest.mark.parametrize(("language", "first", "second", "expected"), [
        ("zh", "你好。", "世界", "你好。世界"),
        ("en", "Hello", "world", "Hello world"),
    ])
    def test_transcribe_joins_qwen_chunks_by_boundary_script(
        self,
        mock_load_model: MagicMock,
        mock_generate_transcription: MagicMock,
        mock_chunking_service: MagicMock,
        tmp_path: Path,
        output_format: str,
        language: str,
        first: str,
        second: str,
        expected: str,
    ) -> None:
        from src.core.mlx_engine import MlxAudioEngine

        mock_chunking_service.return_value.process_audio_with_offsets.return_value = [
            AudioChunk(str(tmp_path / "audio.chunk_0.wav"), 0.0),
            AudioChunk(str(tmp_path / "audio.chunk_1.wav"), 30.0),
        ]
        mock_generate_transcription.side_effect = [
            SimpleNamespace(text=first, segments=[
                {"text": f" {first} ", "start": 0.5, "end": 2.0},
            ]),
            SimpleNamespace(text=second, segments=[
                {"text": f" {second} ", "start": 0.25, "end": 1.0},
            ]),
        ]
        engine = MlxAudioEngine(QWEN3_ASR_MODEL_ID)
        engine.load()

        result = engine.transcribe_file(
            str(tmp_path / "audio.wav"), language=language, output_format=output_format
        )

        if output_format == "txt":
            assert result == expected
        else:
            assert result == {
                "text": expected,
                "segments": [
                    {"text": f" {first} ", "start": 0.5, "end": 2.0},
                    {"text": f" {second} ", "start": 30.25, "end": 31.0},
                ],
            }

    def test_transcribe_preserves_single_chunk_json_text(
        self,
        mock_load_model: MagicMock,
        mock_generate_transcription: MagicMock,
        mock_chunking_service: MagicMock,
        tmp_path: Path,
    ) -> None:
        from src.core.mlx_engine import MlxAudioEngine

        path = str(tmp_path / "audio.wav")
        mock_chunking_service.return_value.process_audio_with_offsets.return_value = [
            AudioChunk(path, 0.0)
        ]
        expected = {
            "text": "  你好。  ",
            "language": "zh",
            "segments": [{"text": "  你好。  ", "start": 0.5, "end": 2.0}],
        }
        mock_generate_transcription.return_value = expected
        engine = MlxAudioEngine(QWEN3_ASR_MODEL_ID)
        engine.load()

        assert engine.transcribe_file(path, language="zh", output_format="json") == expected

    @pytest.mark.parametrize("output_format", ["txt", "json", "srt", "vtt"])
    @pytest.mark.parametrize("model_id", [QWEN3_ASR_MODEL_ID, "mlx-community/whisper-large-v3"])
    def test_transcribe_rejects_chunk_with_repetition_loop(
        self,
        tmp_path: Path,
        mock_generate_transcription: MagicMock,
        mock_chunking_service: MagicMock,
        output_format: str,
        model_id: str,
    ) -> None:
        from src.core.mlx_engine import MlxAudioEngine

        upload = tmp_path / "audio.wav"
        upload.touch()
        first = tmp_path / "audio.chunk_0.wav"
        second = tmp_path / "audio.chunk_1.wav"
        first.touch()
        second.touch()
        mock_chunking_service.return_value.process_audio_with_offsets.return_value = [
            AudioChunk(str(first), 0.0),
            AudioChunk(str(second), 30.0),
        ]

        loop_text = "abcdefghij" * 210
        mock_generate_transcription.side_effect = [
            SimpleNamespace(text="first", segments=[{"start": 0.0, "end": 1.0, "text": "first"}]),
            SimpleNamespace(
                text=loop_text, segments=[{"start": 0.0, "end": 1.0, "text": loop_text}]
            ),
        ]
        engine = MlxAudioEngine(model_id=model_id)
        engine.model = object()

        with pytest.raises(
            TranscriptionOutputError,
            match=(
                r"Transcript rejected because the model fell into a repetition loop "
                r"in gateway chunk 2 \(period 10, 210 repeats, span 2100 characters\)"
            ),
        ):
            engine.transcribe_file(str(upload), output_format=output_format)

        assert mock_generate_transcription.call_count == 2
        assert list(tmp_path.iterdir()) == [upload]

    def test_transcribe_should_request_detection_for_qwen3_asr_auto(
        self,
        mock_load_model,
        mock_generate_transcription,
        mock_chunking_service,
    ):
        """The public auto default must use upstream automatic language detection."""
        from src.core.mlx_engine import MlxAudioEngine

        mock_model = MagicMock()
        mock_load_model.return_value = mock_model
        mock_chunking_service.return_value.process_audio_with_offsets = MagicMock(return_value=[AudioChunk("test.wav", 0.0)])

        mock_result = MagicMock()
        mock_result.text = "Auto language"
        mock_generate_transcription.return_value = mock_result

        engine = MlxAudioEngine(model_id="mlx-community/Qwen3-ASR-1.7B-8bit")
        engine.load()
        result = engine.transcribe_file("test.wav")

        assert result == "Auto language"
        mock_generate_transcription.assert_called_once_with(
            model=mock_model,
            audio="test.wav",
            output_path=ANY,
            format="txt",
            verbose=False,
            language=None,
        )

    def test_transcribe_should_keep_speech_after_empty_first_chunk(
        self,
        mock_load_model: MagicMock,
        mock_generate_transcription: MagicMock,
        mock_chunking_service: MagicMock,
    ) -> None:
        from src.core.mlx_engine import MlxAudioEngine

        segments = [
            {"text": "", "language": "None", "start": 0.0, "end": 1200.0},
            {"text": "Later speech", "language": "English", "start": 1200.0, "end": 1260.0},
        ]
        mock_generate_transcription.return_value = MagicMock(
            text=" Later speech", segments=segments, language=["None", "English"],
        )
        engine = MlxAudioEngine()
        engine.load()

        result = engine.transcribe_file("test.wav", output_format="json")

        assert isinstance(result, dict)
        assert result["text"] == "Later speech"
        assert result["segments"] == segments
        assert mock_generate_transcription.call_args.kwargs["language"] is None

    def test_transcribe_with_verbose(
        self,
        mock_load_model,
        mock_generate_transcription,
        mock_chunking_service
    ):
        """测试 verbose 参数传递"""
        from src.core.mlx_engine import MlxAudioEngine

        mock_model = MagicMock()
        mock_load_model.return_value = mock_model

        mock_chunking_service.return_value.process_audio_with_offsets = MagicMock(
            return_value=[AudioChunk("test.wav", 0.0)]
        )

        mock_result = MagicMock()
        mock_result.text = "Test"
        mock_generate_transcription.return_value = mock_result

        engine = MlxAudioEngine()
        engine.load()
        engine.transcribe_file("test.wav", verbose=True)

        mock_generate_transcription.assert_called_once_with(
            model=mock_model,
            audio="test.wav",
            output_path=ANY,
            format="txt",
            verbose=True,
            language=None,
        )

    def test_transcribe_should_honor_output_format_alias(
        self,
        mock_load_model,
        mock_generate_transcription,
        mock_chunking_service,
    ):
        """Worker jobs pass output_format, so MLX must treat it as a first-class alias."""
        from src.core.mlx_engine import MlxAudioEngine

        mock_model = MagicMock()
        mock_load_model.return_value = mock_model
        mock_chunking_service.return_value.process_audio_with_offsets = MagicMock(return_value=[AudioChunk("test.wav", 0.0)])

        mock_result = MagicMock()
        mock_result.text = "Hello JSON"
        mock_result.language = "en"
        mock_result.segments = [{"text": "Hello JSON", "start": 0.0, "end": 1.0}]
        mock_generate_transcription.return_value = mock_result

        engine = MlxAudioEngine(model_id="mlx-community/Qwen3-ASR-1.7B-8bit")
        engine.load()
        result = engine.transcribe_file("test.wav", output_format="json")

        assert result == {
            "text": "Hello JSON",
            "language": "en",
            "segments": [{"text": "Hello JSON", "start": 0.0, "end": 1.0}],
        }
        mock_generate_transcription.assert_called_once_with(
            model=mock_model,
            audio="test.wav",
            output_path=ANY,
            format="json",
            verbose=False,
            language=None,
        )

    def test_transcribe_srt_renders_single_chunk(
        self,
        tmp_path: Path,
        mock_generate_transcription: MagicMock,
        mock_chunking_service: MagicMock,
    ) -> None:
        from src.core.mlx_engine import MlxAudioEngine

        audio = str(tmp_path / "audio.wav")
        mock_chunking_service.return_value.process_audio_with_offsets.return_value = [
            AudioChunk(audio, 0.0)
        ]
        mock_generate_transcription.return_value = SimpleNamespace(
            text="first second",
            segments=[
                {"start": 0.0, "end": 1.125, "text": "  first "},
                {"start": 1.250, "end": 2.0, "text": "second\n"},
            ],
        )
        engine = MlxAudioEngine()
        engine.model = object()

        assert engine.transcribe_file(audio, output_format="srt") == (
            "1\n00:00:00,000 --> 00:00:01,125\nfirst\n\n"
            "2\n00:00:01,250 --> 00:00:02,000\nsecond\n"
        )

    @pytest.mark.parametrize(
        "chunk_start, timestamp_line",
        [
            (30.0, "00:00:30,000 --> 00:00:31,250"),
            (3600.0, "01:00:00,000 --> 01:00:01,250"),
        ],
    )
    def test_transcribe_srt_uses_original_chunk_start(
        self,
        tmp_path: Path,
        mock_generate_transcription: MagicMock,
        mock_chunking_service: MagicMock,
        chunk_start: float,
        timestamp_line: str,
    ) -> None:
        from src.core.mlx_engine import MlxAudioEngine

        audio = str(tmp_path / "audio.wav")
        mock_chunking_service.return_value.process_audio_with_offsets.return_value = [
            AudioChunk(str(tmp_path / "audio.chunk_0.wav"), 0.0),
            AudioChunk(str(tmp_path / "audio.chunk_1.wav"), chunk_start),
        ]
        mock_generate_transcription.side_effect = [
            SimpleNamespace(
                text="first second",
                segments=[
                    {"start": 0.0, "end": 2.0, "text": "first"},
                    {"start": 2.5, "end": 3.0, "text": "second"},
                ],
            ),
            SimpleNamespace(
                text="third",
                segments=[{"start": 0.0, "end": 1.25, "text": "third"}],
            ),
        ]
        engine = MlxAudioEngine()
        engine.model = object()

        assert engine.transcribe_file(audio, output_format="srt") == (
            "1\n00:00:00,000 --> 00:00:02,000\nfirst\n\n"
            "2\n00:00:02,500 --> 00:00:03,000\nsecond\n\n"
            f"3\n{timestamp_line}\nthird\n"
        )

    @pytest.mark.parametrize("include_valid_segment", [True, False])
    def test_transcribe_srt_skips_unusable_segments(
        self,
        tmp_path: Path,
        mock_generate_transcription: MagicMock,
        mock_chunking_service: MagicMock,
        include_valid_segment: bool,
    ) -> None:
        from src.core.mlx_engine import MlxAudioEngine

        audio = str(tmp_path / "audio.wav")
        mock_chunking_service.return_value.process_audio_with_offsets.return_value = [
            AudioChunk(audio, 0.0)
        ]
        segments: list[dict[str, object]] = [
            {"end": 1.0, "text": "missing start"},
            {"start": 1.0, "end": None, "text": "missing end"},
            {"start": "2", "end": 3.0, "text": "nonnumeric start"},
            {"start": True, "end": 3.0, "text": "Boolean start"},
            {"start": 3.0, "end": 2.0, "text": "reversed interval"},
            {"start": -1.0, "end": 0.0, "text": "negative start"},
            {"start": float("nan"), "end": 4.0, "text": "NaN start"},
            {"start": 4.0, "end": float("inf"), "text": "infinite end"},
            {"start": 5.0, "end": 6.0, "text": " \t "},
        ]
        if include_valid_segment:
            segments.append({"start": 6.0, "end": 7.0, "text": "kept"})

        def generate(*, format: str, **options: object) -> SimpleNamespace:
            # mlx-audio's subtitle exporter raises on the untimed text above.
            if format in ("srt", "vtt"):
                raise ValueError("Subtitle export requires timestamps")
            return SimpleNamespace(text="transcribed text", segments=segments)

        mock_generate_transcription.side_effect = generate
        engine = MlxAudioEngine()
        engine.model = object()

        if include_valid_segment:
            assert engine.transcribe_file(audio, output_format="srt") == (
                "1\n00:00:06,000 --> 00:00:07,000\nkept\n"
            )
        else:
            with pytest.raises(TranscriptionOutputError, match="Use response_format=verbose_json or text"):
                engine.transcribe_file(audio, output_format="srt")

    @pytest.mark.parametrize("untimed_text", [" second ", " \t "], ids=["speech", "silence"])
    def test_transcribe_srt_checks_untimed_chunks_individually(
        self,
        tmp_path: Path,
        mock_generate_transcription: MagicMock,
        mock_chunking_service: MagicMock,
        untimed_text: str,
    ) -> None:
        from src.core.mlx_engine import MlxAudioEngine

        audio = str(tmp_path / "audio.wav")
        mock_chunking_service.return_value.process_audio_with_offsets.return_value = [
            AudioChunk(str(tmp_path / "audio.chunk_0.wav"), 0.0),
            AudioChunk(str(tmp_path / "audio.chunk_1.wav"), 30.0),
        ]
        mock_generate_transcription.side_effect = [
            SimpleNamespace(text="first", segments=[{"start": 0.0, "end": 1.0, "text": "first"}]),
            SimpleNamespace(text=untimed_text, segments=None),
        ]
        engine = MlxAudioEngine()
        engine.model = object()

        if untimed_text.strip():
            with pytest.raises(TranscriptionOutputError, match="returned text without segment timestamps"):
                engine.transcribe_file(audio, output_format="srt")
        else:
            assert engine.transcribe_file(audio, output_format="srt") == (
                "1\n00:00:00,000 --> 00:00:01,000\nfirst\n"
            )

    @pytest.mark.parametrize(("model_id", "name"), [
        (QWEN3_ASR_MODEL_ID, "qwen3-asr"),
        ("mlx-community/whisper-large-v3", "mlx-community/whisper-large-v3"),
    ])
    def test_untimed_subtitle_error_names_the_model(
        self,
        tmp_path: Path,
        mock_generate_transcription: MagicMock,
        mock_chunking_service: MagicMock,
        model_id: str,
        name: str,
    ) -> None:
        from src.core.mlx_engine import MlxAudioEngine

        audio = str(tmp_path / "audio.wav")
        mock_chunking_service.return_value.process_audio_with_offsets.return_value = [AudioChunk(audio, 0.0)]
        mock_generate_transcription.return_value = SimpleNamespace(text="speech", segments=None)
        engine = MlxAudioEngine(model_id)
        engine.model = object()

        with pytest.raises(TranscriptionOutputError) as exc:
            engine.transcribe_file(audio, output_format="srt")
        assert str(exc.value) == (
            f"{name} returned text without segment timestamps. "
            "SRT cannot be built. Use response_format=verbose_json or text."
        )

    def test_release(self, mock_load_model, mock_gc, mock_chunking_service):
        """测试资源释放"""
        from src.core.mlx_engine import MlxAudioEngine

        mock_load_model.return_value = MagicMock()

        engine = MlxAudioEngine()
        engine.load()
        assert engine.model is not None

        engine.release()

        assert engine.model is None
        mock_gc.collect.assert_called_once()

    def test_merge_json_results_should_advance_offset_when_last_segment_has_no_end(
        self, mock_chunking_service
    ):
        from src.core.mlx_engine import MlxAudioEngine

        engine = MlxAudioEngine()

        result = engine._merge_json_results([
            {"text": "first", "segments": [{"text": "first", "start": 2.0}]},
            {"text": "second", "segments": [{"text": "second", "start": 0.0, "end": 1.0}]},
        ], [AudioChunk("first.wav", 0.0), AudioChunk("second.wav", 17.0)])

        assert result["segments"][1]["start"] == 17.0
        assert result["segments"][1]["end"] == 18.0

    @pytest.mark.parametrize("text_value", ["", None])
    def test_result_to_dict_should_normalize_empty_text_values(
        self, mock_chunking_service, text_value
    ):
        from src.core.mlx_engine import MlxAudioEngine

        engine = MlxAudioEngine()

        assert engine._result_to_dict({"text": text_value})["text"] == ""

    def test_result_to_dict_should_extract_language_from_object_and_dict(
        self, mock_chunking_service
    ):
        from src.core.mlx_engine import MlxAudioEngine

        engine = MlxAudioEngine()

        object_result = MagicMock()
        object_result.text = "hello"
        object_result.language = "en"
        object_result.segments = []

        assert engine._result_to_dict(object_result)["language"] == "en"
        assert engine._result_to_dict(
            {"text": "hello", "language": "zh", "segments": []}
        )["language"] == "zh"
