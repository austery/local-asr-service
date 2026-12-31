import gc
import logging
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import assert_never

import soundfile
import torch
from funasr import AutoModel

from src.adapters.audio_chunking import AudioChunkingService
from src.core.base_engine import (
    TranscriptionOutputError,
    is_builtin_number,
    parse_output_format,
    render_srt,
    render_webvtt,
)
from src.core.model_registry import capabilities_for

# 推荐使用的 Paraformer 模型 ID (支持时间戳，必须用于说话人分离)
# SEACO-Paraformer 是目前阿里最成熟的串联模型，中文识别 SOTA
DEFAULT_MODEL_ID = "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
_FUNASR_SAMPLE_RATE = 16_000
logger = logging.getLogger(__name__)


def _speaker_label(sentence: dict[str, object]) -> str:
    speaker = sentence.get("spk")
    return f"Speaker {speaker}" if speaker is not None else "Unknown"


def _loads_at_source_rate(file_path: str) -> bool:
    """Tell whether FunASR would load a common format whole at a higher rate or in stereo.

    FunASR reads what soundfile can open and gives the rest to ffmpeg. Rare encodings and channel
    layouts stay with FunASR, because ffmpeg can read them differently without an error.
    """
    info = soundfile.info(file_path)
    common = info.format in ("MP3", "FLAC") or (
        info.format in ("WAV", "WAVEX") and info.subtype.startswith("PCM_") and info.endian == "FILE"
    )
    return common and info.channels in (1, 2) and info.samplerate * info.channels > _FUNASR_SAMPLE_RATE


@contextmanager
def _funasr_input(file_path: str) -> Iterator[str]:
    """Yield a 16 kHz mono copy when FunASR would need much memory for the file, else the file.

    The copy only saves memory. If it cannot be made, FunASR gets the file itself.
    """
    directory: TemporaryDirectory[str] | None = None
    audio_path = file_path
    try:
        try:
            if _loads_at_source_rate(file_path):
                # The service removes the upload directory even when this process is killed.
                directory = TemporaryDirectory(
                    prefix="funasr_input_", dir=Path(file_path).parent, ignore_cleanup_errors=True,
                )
                converter = AudioChunkingService(sample_rate=_FUNASR_SAMPLE_RATE)
                audio_path = converter.normalize_audio(file_path, str(Path(directory.name) / "audio.wav"))
        except Exception as exc:
            logger.warning("Audio not converted (%s). FunASR loads the original file.", type(exc).__name__)
            if directory is not None:
                directory.cleanup()
        yield audio_path
    finally:
        if directory is not None:
            directory.cleanup()


class FunASREngine:
    """
    FunASR 推理引擎封装类。
    负责模型的生命周期管理（加载、推理、资源释放）。
    实现 ASREngine Protocol。

    支持两种模式：
    - Paraformer 模型：完整管道 (VAD + ASR + Punc + CAM++ 说话人分离)
    - Other FunASR models: transcription with VAD and punctuation.
    """

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str | None = None):
        self.model_id = model_id
        self._use_speaker_model = capabilities_for(model_id).diarization
        # 自动检测 Apple Silicon (MPS) 环境
        if device is None:
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            self.device = device

        self.model = None
        print(f"⚙️ Engine initialized. Target device: {self.device}")
        if not self._use_speaker_model:
            print(f"ℹ️  Model '{model_id}' does not support diarization. Speaker model disabled.")

    def load(self) -> None:
        """
        加载模型。
        这一步会触发 FunASR 的自动检查机制：
        1. 检查本地缓存 (~/.cache/modelscope)
        2. 如果不存在，自动下载
        3. 加载到内存/显存
        """
        if self.model is not None:
            print("⚠️ Model already loaded. Skipping.")
            return

        print(f"🚀 Loading model '{self.model_id}' on {self.device}...")
        print(
            "   (If this is the first run, it will download the model automatically. Please wait.)"
        )

        try:
            start_time = time.time()

            # 根据模型能力决定加载的管道组件
            # Paraformer: VAD + ASR + Punc + CAM++ (完整说话人分离)
            # Models without diarization use VAD, ASR, and punctuation.
            model_kwargs: dict[str, object] = dict(
                model=self.model_id,
                vad_model="fsmn-vad",  # 语音活动检测，用于切分长音频
                vad_kwargs={"max_single_segment_time": 30000},  # 30秒切片优化
                punc_model="ct-punc",  # 标点符号模型
                device=self.device,
                disable_update=True,  # 禁止每次都去 check update，加快启动速度
                log_level="ERROR",  # 减少刷屏日志
            )
            if self._use_speaker_model:
                model_kwargs["spk_model"] = "cam++"  # 声纹识别模型（说话人分离）

            self.model = AutoModel(**model_kwargs)

            duration = time.time() - start_time
            print(f"✅ Model loaded successfully in {duration:.2f}s")

        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            raise e

    def transcribe_file(
        self,
        file_path: str,
        language: str = "auto",
        output_format: str = "json",  # 选项: 'json', 'txt', 'srt', 'vtt'
        with_timestamp: bool = False,  # txt/srt 中是否包含时间戳
        **kwargs: object,
    ) -> dict[str, object] | str:
        """
        执行推理，支持多种输出格式。

        Args:
            file_path: 音频文件路径
            language: 语言代码 (auto, zh, en, yue, ja, ko)
            output_format: 输出格式
                - 'json': 返回完整结构化数据 (推荐存储，包含时间戳和说话人)
                - 'txt': 返回人类易读文本 (适合 RAG/LLM)
                - 'srt': 返回 SRT 字幕格式
                - 'vtt': 返回 WebVTT 字幕格式
                其他值在推理前抛出 TranscriptionInputError
            with_timestamp: 如果是 txt 格式，是否在行首保留 [00:12] 时间标记

        Returns:
            根据 output_format 返回不同格式:
            - json: {"text": str, "segments": List[Dict]}
            - txt: str
            - srt: str
            - vtt: str

        注意：这是同步阻塞方法，必须在 Service 层通过线程池调用。
        """
        if not self.model:
            raise RuntimeError("Model not loaded! Call engine.load() first.")

        effective_format = parse_output_format(output_format)

        # 从 kwargs 提取 FunASR 特定参数
        use_itn = kwargs.get("use_itn", True)

        with _funasr_input(file_path) as audio_path:
            res = self.model.generate(
                input=audio_path,
                cache={},
                use_itn=use_itn,  # 逆文本标准化 (一百 -> 100)
                batch_size_s=60,  # 批处理大小 (60秒音频切片)
                merge_vad=True,  # 自动合并短句
                merge_length_s=15,
            )

        # 解析结果
        result_data = res[0] if res else {}
        text = result_data.get("text", "")

        sentence_info = result_data.get("sentence_info") or []

        # === 内存优化：打扫战场 ===
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()

        if effective_format in ("srt", "vtt"):
            cues = self._subtitle_cues(text, sentence_info)
            return render_webvtt(cues) if effective_format == "vtt" else render_srt(cues)

        # 兜底：如果模型没返回分句信息，直接返回全文
        if not sentence_info:
            if effective_format == "json":
                return {"text": text, "segments": None}
            return text

        # 根据输出格式渲染
        if effective_format == "txt":
            return self._format_as_txt(sentence_info, with_timestamp)
        if effective_format == "json":
            return self._format_as_json(text, sentence_info)
        assert_never(effective_format)

    @staticmethod
    def _subtitle_cues(text: str, sentence_info: list[dict]) -> list[tuple[float, float, str]]:
        """Build cues in seconds. Speech without usable sentence times fails the request."""
        if not sentence_info and text.strip():
            raise TranscriptionOutputError("Model returned speech without subtitle timestamps.")
        cues = []
        for sentence in sentence_info:
            start, end = sentence.get("start"), sentence.get("end")
            if not is_builtin_number(start) or not is_builtin_number(end):
                raise TranscriptionOutputError("Model returned incomplete subtitle timestamps.")
            speaker = _speaker_label(sentence)
            payload = sentence.get("text", "")
            cues.append((start / 1000, end / 1000, f"[{speaker}]: {payload}"))
        return cues

    def _format_as_json(self, text: str, sentence_info: list[dict]) -> dict:
        """
        返回完整的结构化数据。
        这是你的"数字资产"，包含所有原始信息以便后续处理。
        """
        segments = [
            {
                "speaker": _speaker_label(info),
                "text": info.get("text", ""),
                "start": self._ms_to_seconds(info.get("start", 0)),
                "end": self._ms_to_seconds(info.get("end", 0)),
            }
            for info in sentence_info
        ]
        # FunASR supplies sentence endpoints. Trailing silence can extend past the last sentence.
        return {"text": text, "segments": segments}

    @staticmethod
    def _ms_to_seconds(value: object) -> float:
        if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
            return round(float(value) / 1000.0, 3)
        return 0.0

    def _format_as_txt(self, sentence_info: list[dict], with_timestamp: bool) -> str:
        """
        生成人类易读的访谈文本。
        适合用于 RAG 知识库或 LLM 处理。

        格式样例:
        - 纯净模式: [Speaker 0]: 大家好...
        - 带时间戳: [02:15] [Speaker 0]: 大家好...
        """
        lines = []

        for info in sentence_info:
            text = info.get("text", "")
            start_ms = info.get("start", 0)

            # 格式化时间戳 (仅当用户需要时)
            time_tag = ""
            if with_timestamp and start_ms is not None:
                # 毫秒 -> MM:SS
                seconds = int(start_ms / 1000)
                m, s = divmod(seconds, 60)
                time_tag = f"[{m:02d}:{s:02d}] "

            # 组合一行
            line = f"{time_tag}[{_speaker_label(info)}]: {text}"
            lines.append(line)

        return "\n".join(lines)

    def release(self) -> None:
        """
        释放显存资源。
        用于热更新模型或服务关闭时清理资源。
        """
        if self.model:
            print(f"♻️ Releasing model '{self.model_id}'...")
            del self.model
            self.model = None

            if self.device == "mps":
                torch.mps.empty_cache()
            elif self.device == "cuda":
                torch.cuda.empty_cache()

            gc.collect()
            print("✅ Model released and memory cleared.")
