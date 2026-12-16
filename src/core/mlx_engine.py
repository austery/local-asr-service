"""
MLX Audio 推理引擎封装类。
支持 Qwen3-ASR、Whisper、Parakeet 等 mlx-audio 兼容模型。
支持自动音频切片（长音频超过限制时）。
支持说话人分离（某些模型特性）。
"""

import gc
import math
import tempfile
import time
from pathlib import Path
from typing import Any, NamedTuple

try:
    from mlx_audio.stt.generate import generate_transcription
    from mlx_audio.stt.utils import load_model
except ImportError:
    generate_transcription = None  # type: ignore
    load_model = None  # type: ignore

from src.adapters.audio_chunking import AudioChunk, AudioChunkingService
from src.adapters.cohere_output import format_cohere_output, normalize_cohere_chunks
from src.adapters.moss_output import format_moss_output, normalize_moss_output
from src.adapters.text import seconds_to_srt_time
from src.core.base_engine import EngineCapabilities, TranscriptionOutputError, render_webvtt
from src.core.model_registry import (
    COHERE_2B_MODEL_ID,
    MOSS_MODEL_ALIAS,
    MOSS_MODEL_ID,
    QWEN3_ASR_MODEL_ID,
    lookup,
    model_revision_for,
    normalize_cohere_language,
    validate_moss_duration,
    validate_moss_request,
)

_MOSS_MAX_TOKENS = 32768
# The long-form English benchmark validated this prompt and its timed format.
_MOSS_ENGLISH_PROMPT = (
    "The spoken language is English. Transcribe the original English speech in English only. "
    "Preserve the original English wording. Do not translate the speech into another language. "
    "Do not translate into Spanish. Do not paraphrase or summarize. "
    "Transcribe the audio into text. Start each segment with the start timestamp and speaker "
    "label ([S01], [S02], [S03], ...), write the corresponding spoken content, and end each "
    "segment with the ending timestamp to clearly mark the segment range. "
    "All segment text must remain in the original English."
)


# Per-model capability profiles (prefix-matched, longest prefix wins)
_MLX_MODEL_CAPABILITIES: dict[str, EngineCapabilities] = {
    "mlx-community/Qwen3-ASR": EngineCapabilities(
        timestamp=True,
        language_detect=True,
    ),
    "mlx-community/whisper": EngineCapabilities(
        timestamp=True,
        language_detect=True,
    ),
    "mlx-community/parakeet": EngineCapabilities(
        timestamp=True,
    ),
}

# Conservative default for unknown MLX models
_MLX_DEFAULT_CAPS = EngineCapabilities()

# Among 11,521 stored transcripts, 9 real loops spanned 6,539–33,610
# characters. Every other file had a maximum repeated span of 969 or less.
_MIN_LOOP_PERIOD = 8
_MAX_LOOP_PERIOD = 400
_MIN_LOOP_REPEATS = 10
_MIN_LOOP_SPAN = 2_000

_QWEN3_LANGUAGE_ALIASES: dict[str, str] = {
    "en": "English",
    "en-us": "English",
    "en_us": "English",
    "eng": "English",
    "english": "English",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh_cn": "Chinese",
    "cn": "Chinese",
    "chinese": "Chinese",
    "yue": "Cantonese",
    "cantonese": "Cantonese",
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


class _RepetitionLoop(NamedTuple):
    period: int
    repeats: int
    span: int


def _find_repetition_loop(text: str) -> _RepetitionLoop | None:
    """Find a contiguous periodic span after removing whitespace."""
    text = "".join(text.split())
    if len(text) < _MIN_LOOP_SPAN:
        return None

    for period in range(_MIN_LOOP_PERIOD, _MAX_LOOP_PERIOD + 1):
        required_span = max(_MIN_LOOP_SPAN, _MIN_LOOP_REPEATS * period)
        if len(text) < required_span:
            break

        # Every qualifying run of matches contains a full aligned probe.
        # Compare probes as strings, then extend matching probes character by character.
        probe_size = (required_span - period) // 2
        limit = len(text) - period
        for start in range(0, limit - probe_size + 1, probe_size):
            end = start + probe_size
            if not text.startswith(text[start:end], start + period):
                continue

            while start > 0 and text[start - 1] == text[start - 1 + period]:
                start -= 1
            while end < limit and text[end] == text[end + period]:
                end += 1
            span = end - start + period
            if span >= required_span:
                return _RepetitionLoop(period, span // period, span)
    return None


def _reject_repetition_loop(result: object, chunk_index: int) -> None:
    text: object = result.get("text") if isinstance(result, dict) else getattr(result, "text", None)
    if isinstance(text, str) and (loop := _find_repetition_loop(text)) is not None:
        raise TranscriptionOutputError(
            "Transcript rejected because the model fell into a repetition loop "
            f"in gateway chunk {chunk_index} "
            f"(period {loop.period}, {loop.repeats} repeats, span {loop.span} characters)."
        )


def _resolve_mlx_capabilities(model_id: str) -> EngineCapabilities:
    """Resolve capabilities via longest-prefix match against model_id."""
    if model_id == MOSS_MODEL_ID:
        return lookup(MOSS_MODEL_ALIAS).capabilities
    if model_id == COHERE_2B_MODEL_ID:
        return lookup(model_id).capabilities
    best_match = ""
    best_caps = _MLX_DEFAULT_CAPS
    for prefix, caps in _MLX_MODEL_CAPABILITIES.items():
        if model_id.startswith(prefix) and len(prefix) > len(best_match):
            best_match = prefix
            best_caps = caps
    return best_caps


def _is_qwen3_asr_model(model_id: str) -> bool:
    return "qwen3-asr" in model_id.lower()


def _normalize_mlx_language(model_id: str, language: str) -> str | None:
    if not _is_qwen3_asr_model(model_id):
        return language
    normalized_language = language.strip()
    normalized_key = normalized_language.lower()
    if normalized_key == "auto":
        # Qwen detects each chunk independently only when no language is forced.
        return None
    normalized = _QWEN3_LANGUAGE_ALIASES.get(normalized_key, language.strip())
    if normalized not in _QWEN3_SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported Qwen3-ASR language: {language}. "
            f"Expected one of: {', '.join(sorted(_QWEN3_SUPPORTED_LANGUAGES))}"
        )
    return normalized


def _normalize_mlx_output_format(options: dict[str, object]) -> str:
    output_format = options.get("output_format") or options.get("format") or options.get("response_format", "txt")
    if output_format in ("json", "verbose_json"):
        return "json"
    if isinstance(output_format, str) and output_format in ("srt", "vtt"):
        return output_format
    return "txt"


def _subtitle_cue(segment: object, offset: float, output_format: str) -> tuple[float, float, str] | None:
    if not isinstance(segment, dict):
        return None
    text = segment.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    start, end = segment.get("start"), segment.get("end")
    if (
        type(start) in (int, float) and type(end) in (int, float)
        and 0 <= start < end and math.isfinite((end + offset) * 1000)
    ):
        return start + offset, end + offset, text.strip()
    if output_format == "vtt":
        raise TranscriptionOutputError("Model returned an invalid WebVTT cue interval.")
    return None


def _render_subtitles(results: list[object], chunks: list[AudioChunk], output_format: str) -> str:
    cues: list[tuple[float, float, str]] = []
    for result, chunk in zip(results, chunks, strict=True):
        cue_count_before_chunk = len(cues)
        segments: object = getattr(result, "segments", None)
        if not isinstance(segments, list):
            segments = []
        for segment in segments:
            cue = _subtitle_cue(segment, chunk.start_seconds, output_format)
            if cue is not None:
                cues.append(cue)
        chunk_text: object = getattr(result, "text", None)
        if (
            len(cues) == cue_count_before_chunk
            and isinstance(chunk_text, str)
            and chunk_text.strip()
        ):
            raise TranscriptionOutputError(
                "qwen3-asr returned text without segment timestamps. "
                f"{output_format.upper()} cannot be built. Use response_format=verbose_json or text."
            )
    if output_format == "vtt":
        return render_webvtt(cues)
    return "".join(
        f"{index}\n{seconds_to_srt_time(start)} --> {seconds_to_srt_time(end)}\n{text}\n\n"
        for index, (start, end, text) in enumerate(cues, 1)
    )


class MlxAudioEngine:
    """
    MLX Audio 通用推理引擎。
    支持所有 mlx-audio 兼容的 STT 模型。
    实现 ASREngine Protocol。
    """

    def __init__(self, model_id: str = QWEN3_ASR_MODEL_ID):
        self.model_id = model_id
        self._capabilities = _resolve_mlx_capabilities(model_id)
        self.model = None
        self.chunking_service = AudioChunkingService()
        print(f"⚙️ MLX Engine initialized. Model: {self.model_id}")

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._capabilities

    def load(self) -> None:
        """
        加载模型。
        mlx-audio 会自动处理：
        1. 检查本地缓存 (~/.cache/huggingface)
        2. 如果不存在，自动下载
        3. 加载到 MLX 统一内存
        """
        if self.model is not None:
            print("⚠️ Model already loaded. Skipping.")
            return

        print(f"🚀 Loading MLX model '{self.model_id}'...")
        print(
            "   (If this is the first run, it will download the model automatically. Please wait.)"
        )

        try:
            start_time = time.time()
            revision = model_revision_for(self.model_id)
            load_options = {"revision": revision} if revision is not None else {}
            self.model = load_model(self.model_id, **load_options)
            duration = time.time() - start_time
            print(f"✅ MLX Model loaded successfully in {duration:.2f}s")
        except Exception as e:
            print(f"❌ Failed to load MLX model: {e}")
            raise e

    def transcribe_file(
        self, file_path: str, language: str = "auto", **kwargs: object
    ) -> str | dict[str, object]:
        """Use MOSS for whole recordings and chunk other MLX requests."""
        if not self.model:
            raise RuntimeError("Model not loaded! Call engine.load() first.")
        if self.model_id == MOSS_MODEL_ID:
            return self._transcribe_moss(file_path, language, kwargs)
        if self.model_id == COHERE_2B_MODEL_ID:
            return self._transcribe_cohere(file_path, language, kwargs)
        return self._transcribe_chunked(file_path, language, **kwargs)

    def _transcribe_cohere(
        self, file_path: str, language: str, options: dict[str, object]
    ) -> str | dict[str, object]:
        output_format = _normalize_mlx_output_format(options)
        code = normalize_cohere_language(language)
        chunks = self.chunking_service.process_audio_with_offsets(file_path)
        results: list[object] = []
        try:
            last_chunk = chunks[-1]
            duration = last_chunk.start_seconds + self.chunking_service.get_audio_duration(last_chunk.path)
            with tempfile.TemporaryDirectory(prefix="mlx_output_", dir=Path(file_path).parent) as output_dir:
                for index, chunk in enumerate(chunks):
                    result = generate_transcription(
                        model=self.model,
                        audio=chunk.path,
                        output_path=str(Path(output_dir) / f"transcript_{index}"),
                        format="txt",
                        verbose=bool(options.get("verbose", False)),
                        language=code,
                        transcript_mode="verbatim",
                        word_timestamps=True,
                    )
                    _reject_repetition_loop(result, index + 1)
                    results.append(result)
        finally:
            for chunk in chunks:
                if chunk.path != file_path:
                    Path(chunk.path).unlink(missing_ok=True)

        normalized = normalize_cohere_chunks(
            results, [chunk.start_seconds for chunk in chunks], duration, code
        )
        if output_format == "json":
            return dict(normalized)
        return format_cohere_output(normalized, output_format)

    def _transcribe_chunked(
        self, file_path: str, language: str = "auto", **kwargs: Any
    ) -> str | dict[str, Any]:
        """
        执行推理，返回转录结果。
        自动处理长音频切片。
        支持多种输出格式（txt, json, srt, vtt）。

        Args:
            file_path: 音频文件路径
            language: 语言代码 (当前 mlx-audio 部分模型支持)
            **kwargs: 其他参数
                - output_format: str - 服务内部输出格式参数
                - verbose: bool - 详细输出
                - format: str - 输出格式 (txt, json, srt, vtt)
                - response_format: str - OpenAI 兼容的响应格式参数

        Returns:
            txt 格式: 转录文本字符串
            json 格式: 包含 text 和 segments 的字典（说话人信息）
        """
        verbose = kwargs.get("verbose", False)
        output_format = _normalize_mlx_output_format(kwargs)

        subtitle_output = output_format in ("srt", "vtt")
        # The upstream subtitle exporter raises on untimed text before returning
        # the segments. Its TXT exporter returns the same inference result.
        export_format = "txt" if subtitle_output else output_format
        try:
            # 步骤1: 检查音频是否需要切片
            chunks = self.chunking_service.process_audio_with_offsets(file_path)

            # 步骤2: 转录所有切片
            results: list[object] = []
            normalized_language = _normalize_mlx_language(self.model_id, language)
            # Export beside the request audio so parent cleanup also covers
            # artifacts left behind when this worker exits unexpectedly.
            with tempfile.TemporaryDirectory(prefix="mlx_output_", dir=Path(file_path).parent) as output_dir:
                for i, chunk in enumerate(chunks):
                    chunk_path = chunk.path
                    print(f"🎙️ Transcribing chunk {i + 1}/{len(chunks)} (format: {output_format})...")
                    try:
                        result = generate_transcription(
                            model=self.model,
                            audio=chunk_path,
                            output_path=str(Path(output_dir) / f"transcript_{i}"),
                            format=export_format,
                            verbose=verbose,
                            language=normalized_language,
                        )
                        _reject_repetition_loop(result, i + 1)
                        results.append(result)
                    finally:
                        # 清理临时切片文件
                        if (chunk_path != chunks[0].path or len(chunks) > 1) and (
                            ".chunk_" in chunk_path or len(chunks) > 1
                        ):
                            Path(chunk_path).unlink(missing_ok=True)

            # 步骤3: 根据格式合并结果
            final_result: str | dict[str, object]
            if output_format == "json":
                final_result = self._merge_json_results(results, chunks)
            elif subtitle_output:
                final_result = _render_subtitles(results, chunks, output_format)
            else:
                texts = []
                for result in results:
                    text = result.text.strip() if hasattr(result, "text") else str(result).strip()
                    texts.append(text)
                final_result = " ".join(texts)

            if len(chunks) > 1:
                print(f"✅ Successfully merged {len(chunks)} chunks")

            return final_result

        except Exception as e:
            print(f"❌ MLX transcription failed: {e}")
            raise e

    def _transcribe_moss(
        self, file_path: str, language: str, options: dict[str, object]
    ) -> str | dict[str, object]:
        output_format = options.get("output_format") or options.get("format") or options.get("response_format", "txt")
        output_format = {"verbose_json": "json", "text": "txt"}.get(str(output_format), str(output_format))
        validate_moss_request(language, output_format)
        duration = self.chunking_service.get_audio_duration(file_path)
        validate_moss_duration(duration)
        # Let upstream decode the original file once. Its audio encoder chunking
        # preserves one decoder call and one recording-wide speaker namespace.
        # Place artifacts under the request-owned directory so parent cleanup
        # also removes them after an OS deadline terminates this worker.
        with tempfile.TemporaryDirectory(prefix="moss_output_", dir=Path(file_path).parent) as output_dir:
            result = generate_transcription(
                model=self.model,
                audio=file_path,
                output_path=str(Path(output_dir) / "transcript"),
                format="json",
                verbose=bool(options.get("verbose", False)),
                prompt=_MOSS_ENGLISH_PROMPT,
                max_tokens=_MOSS_MAX_TOKENS,
                temperature=0.0,
                prefill_step_size=4096,
            )
            try:
                normalized = normalize_moss_output(result, duration, _MOSS_MAX_TOKENS)
            except ValueError as exc:
                raise TranscriptionOutputError(str(exc)) from exc
        if output_format == "json":
            return normalized
        return format_moss_output(normalized, output_format, bool(options.get("with_timestamp", False)))

    def _merge_json_results(self, results: list[object], chunks: list[AudioChunk]) -> dict[str, object]:
        """
        合并多个 JSON 格式的转录结果。

        Args:
            results: Model outputs, in source order.
            chunks: Corresponding source intervals.

        Returns:
            合并后的字典，包含 text 和 segments
        """
        if not results:
            return {"text": "", "segments": []}

        # 如果只有一个结果，直接转换
        if len(results) == 1:
            return self._result_to_dict(results[0])

        # 合并多个结果
        all_text = []
        all_segments = []

        for result, chunk in zip(results, chunks, strict=True):
            result_dict = self._result_to_dict(result)

            # 累加文本
            all_text.append(result_dict.get("text", ""))

            # 调整时间戳并合并 segments
            segments = result_dict.get("segments", [])
            for segment in segments:
                adjusted_segment = segment.copy()
                if "start" in adjusted_segment:
                    adjusted_segment["start"] += chunk.start_seconds
                if "end" in adjusted_segment:
                    adjusted_segment["end"] += chunk.start_seconds
                all_segments.append(adjusted_segment)

        return {"text": " ".join(all_text), "segments": all_segments}

    def _result_to_dict(self, result: Any) -> dict[str, Any]:
        """
        将 mlx-audio 结果对象转换为字典。

        Args:
            result: mlx-audio 返回的结果对象

        Returns:
            包含 text 和 segments 的字典
        """
        result_dict: dict[str, Any] = {"text": "", "segments": []}

        # 提取文本
        if hasattr(result, "text"):
            text = result.text
            result_dict["text"] = text.strip() if isinstance(text, str) else ""
        elif isinstance(result, dict):
            text = result.get("text", "")
            result_dict["text"] = text if isinstance(text, str) else ""

        # 提取语言（自动检测结果）
        if hasattr(result, "language"):
            language = result.language
            if isinstance(language, str):
                result_dict["language"] = language
        elif isinstance(result, dict):
            language = result.get("language")
            if isinstance(language, str):
                result_dict["language"] = language

        # 提取 segments（说话人信息）
        if hasattr(result, "segments"):
            segments = result.segments
            if isinstance(segments, list):
                result_dict["segments"] = [self._normalize_segment(seg) for seg in segments]
        elif isinstance(result, dict) and "segments" in result:
            result_dict["segments"] = [self._normalize_segment(seg) for seg in result["segments"]]

        return result_dict

    def _normalize_segment(self, segment: Any) -> dict[str, Any]:
        """
        标准化 segment 格式。

        Args:
            segment: 原始 segment 对象或字典

        Returns:
            标准化的 segment 字典
        """
        normalized = {}

        # 处理字典格式
        if isinstance(segment, dict):
            normalized = segment.copy()
        # 处理对象格式
        else:
            for attr in ["speaker", "start", "end", "text"]:
                if hasattr(segment, attr):
                    normalized[attr] = getattr(segment, attr)

        return normalized

    def release(self) -> None:
        """
        释放资源。
        MLX 使用统一内存，主要通过 Python GC 清理。
        """
        if self.model:
            print(f"♻️ Releasing MLX model '{self.model_id}'...")
            del self.model
            self.model = None
            gc.collect()
            print("✅ MLX Model released.")
