"""
音频切片服务 (Audio Chunking Service)

用于处理超长音频，提供智能切片功能。
核心策略：
1. 归一化：转换为 mono, 16kHz（Whisper 模型最优格式）
2. 智能切片：如果超过限制，在静音点切分（避免断词）

Reference: puresubs/AudioChunkingService.ts
"""

import math
import re
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from src.adapters.pipeline_chunking import ChunkWindow
from src.config import (
    AUDIO_BITRATE,
    AUDIO_SAMPLE_RATE,
    MAX_AUDIO_DURATION_MINUTES,
    SILENCE_NOISE_DB,
    SILENCE_THRESHOLD_SEC,
)

_PROBE_TIMEOUT_SECONDS = 30.0
_FFMPEG_BASE_TIMEOUT_SECONDS = 60.0
_FFMPEG_TIMEOUT_PER_AUDIO_SECOND = 0.25
_NORMALIZATION_FALLBACK_TIMEOUT_SECONDS = 1800.0


class AudioToolTimeoutError(RuntimeError):
    """A media tool exceeded its time limit."""


def _ffmpeg_timeout(duration_seconds: float) -> float:
    if not math.isfinite(duration_seconds) or duration_seconds < 0:
        raise ValueError("Audio duration must be finite and non-negative.")
    return _FFMPEG_BASE_TIMEOUT_SECONDS + _FFMPEG_TIMEOUT_PER_AUDIO_SECOND * duration_seconds


def _run_media_tool(
    command: list[str],
    *,
    step: str,
    timeout: float,
    audio_path: str | None = None,
    output_path: str | None = None,
    stdout: int = subprocess.DEVNULL,
    stderr: int = subprocess.PIPE,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    output = Path(output_path) if output_path is not None else None
    original = output.stat() if output is not None and output.exists() else None
    try:
        return subprocess.run(
            command, stdout=stdout, stderr=stderr, check=check, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        # subprocess.run kills and reaps the child before raising.
        if output is not None and output.exists():
            current = output.stat()
            if original is None or current != original or current.st_mtime_ns != original.st_mtime_ns:
                output.unlink()
        name = Path(audio_path or command[0]).name
        raise AudioToolTimeoutError(f"{step} timed out after {timeout:g} s for {name}") from None


def probe_audio_duration(audio_path: str) -> float:
    """Read the uploaded file duration with the bounded ffprobe call."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        audio_path,
    ]

    try:
        result = _run_media_tool(
            cmd,
            step="Audio duration probe",
            timeout=_PROBE_TIMEOUT_SECONDS,
            audio_path=audio_path,
            stdout=subprocess.PIPE,
        )
        duration = float(result.stdout.strip())
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("Audio duration must be finite and non-negative.")
        return duration
    except (subprocess.CalledProcessError, ValueError) as e:
        raise RuntimeError(f"Failed to get audio duration: {e}") from e


class AudioNormalizationResult(NamedTuple):
    """音频归一化结果"""

    normalized_path: str
    file_size_bytes: int
    duration_seconds: float


class AudioChunk(NamedTuple):
    path: str
    start_seconds: float


@dataclass
class SilenceInterval:
    """静音区间"""

    start: float  # 开始时间(秒)
    end: float  # 结束时间(秒)
    duration: float  # 持续时间(秒)


class AudioChunkingService:
    """
    音频切片服务

    支持两种切片策略：
    - 策略A (优先)：基于静音检测的智能切片
    - Fallback: use contiguous fixed windows.
    """

    def __init__(
        self,
        max_duration_minutes: int = MAX_AUDIO_DURATION_MINUTES,
        silence_threshold_sec: float = SILENCE_THRESHOLD_SEC,
        silence_noise_db: str = SILENCE_NOISE_DB,
        sample_rate: int = AUDIO_SAMPLE_RATE,
        bitrate: str = AUDIO_BITRATE,
    ) -> None:
        if max_duration_minutes <= 0:
            raise ValueError("Maximum audio chunk duration must be positive.")
        self.max_duration_seconds = max_duration_minutes * 60
        self.silence_threshold_sec = silence_threshold_sec
        self.silence_noise_db = silence_noise_db
        self.sample_rate = sample_rate
        self.bitrate = bitrate

        # 检查 ffmpeg 和 ffprobe 是否可用
        self._check_ffmpeg_availability()

        print("🎛️  AudioChunkingService initialized:")
        print(f"   - Max duration: {max_duration_minutes} min")
        print(f"   - Silence threshold: {silence_threshold_sec}s @ {silence_noise_db}")
        print(f"   - Sample rate: {sample_rate}Hz, Bitrate: {bitrate}")

    def _check_ffmpeg_availability(self) -> None:
        """检查 ffmpeg 和 ffprobe 是否可用"""
        try:
            _run_media_tool(
                ["ffmpeg", "-version"],
                step="ffmpeg version check",
                timeout=_PROBE_TIMEOUT_SECONDS,
                stderr=subprocess.DEVNULL,
            )
            _run_media_tool(
                ["ffprobe", "-version"],
                step="ffprobe version check",
                timeout=_PROBE_TIMEOUT_SECONDS,
                stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            raise RuntimeError(
                "❌ ffmpeg and ffprobe are required for audio chunking. "
                "Install with: brew install ffmpeg"
            ) from e

    def process_audio(self, input_path: str) -> list[str]:
        """
        处理音频：归一化并在必要时切片。

        注意：此方法是同步的（内部全是 subprocess.run 调用），
        在 Service 层通过 run_in_threadpool 调用。

        Args:
            input_path: 原始音频文件路径

        Returns:
            音频文件路径列表（如果不需要切片则只有一个路径）
        """
        return [chunk.path for chunk in self.process_audio_with_offsets(input_path)]

    def process_audio_with_offsets(self, input_path: str) -> list[AudioChunk]:
        """Return audio chunks and their start times in the recording."""
        print(f"🎵 Processing audio: {Path(input_path).name}")

        # Step 1: 归一化音频（mono, 16kHz）
        normalized = self._normalize_audio(input_path)
        print(
            f"   ✓ Normalized: {normalized.file_size_bytes / 1024 / 1024:.2f}MB, "
            f"{normalized.duration_seconds:.1f}s"
        )

        # Step 2: 检查是否需要切片
        if normalized.duration_seconds <= self.max_duration_seconds:
            print("   ✓ Duration OK, no chunking needed")
            return [AudioChunk(normalized.normalized_path, 0.0)]

        # Step 3: 需要切片
        print(
            f"   ⚠️  Audio duration ({normalized.duration_seconds / 60:.1f} min) "
            f"exceeds limit ({self.max_duration_seconds / 60:.1f} min)"
        )

        # 策略A: 尝试静音切片（自适应阈值）
        thresholds = ["-40dB", "-35dB", "-30dB", "-25dB"]
        for threshold in thresholds:
            print(f"   🔍 Trying silence-based splitting at {threshold}...")
            try:
                chunks = self._try_silence_split(
                    normalized.normalized_path,
                    normalized.duration_seconds,
                    threshold,
                )
                if chunks:
                    print(f"   ✅ Success with silence splitting at {threshold}")
                    return chunks
            except AudioToolTimeoutError:
                raise
            except Exception as e:
                print(f"   ⚠️  Failed at {threshold}: {e}")
                continue

        # Each sample must belong to exactly one window.
        count = math.ceil(normalized.duration_seconds / self.max_duration_seconds)
        cuts = [normalized.duration_seconds * i / count for i in range(1, count)]
        return self._split_audio_at_points(
            normalized.normalized_path, cuts, normalized.duration_seconds
        )

    def _normalize_audio(self, input_path: str) -> AudioNormalizationResult:
        """
        归一化音频到最优格式 (WAV PCM 16kHz Mono)
        - 单声道（语音不需要立体声）
        - 16kHz 采样率（Whisper 标准）
        - PCM s16le 编码（无损，解码极快）
        """
        input_p = Path(input_path)

        # Fast path: use Python's wave module to check WAV format (no subprocess)
        if input_p.suffix.lower() == ".wav":
            try:
                with wave.open(input_path, "rb") as wf:
                    if wf.getnchannels() == 1 and wf.getframerate() == self.sample_rate:
                        duration = wf.getnframes() / wf.getframerate()
                        file_size = input_p.stat().st_size
                        print(
                            f"   ✨ Audio is already {self.sample_rate}Hz mono WAV. Skipping normalization."
                        )
                        return AudioNormalizationResult(
                            normalized_path=input_path,
                            file_size_bytes=file_size,
                            duration_seconds=duration,
                        )
            except wave.Error:
                pass  # Not a valid WAV — fall through to ffmpeg normalization

        output_path = str(input_p.with_suffix(".normalized.wav"))
        try:
            timeout = _ffmpeg_timeout(self._get_audio_duration(input_path))
        except (RuntimeError, OSError):
            # Some inputs can be decoded even when ffprobe cannot determine their duration.
            timeout = _NORMALIZATION_FALLBACK_TIMEOUT_SECONDS

        print("   🔧 Normalizing audio to 16k WAV...")

        cmd = [
            "ffmpeg",
            "-i",
            input_path,
            "-ac",
            "1",  # Mono
            "-ar",
            str(self.sample_rate),  # 16kHz
            "-c:a",
            "pcm_s16le",  # WAV standard format
            "-y",  # Overwrite
            output_path,
        ]

        try:
            _run_media_tool(
                cmd,
                step="Audio normalization",
                timeout=timeout,
                audio_path=input_path,
                output_path=output_path,
            )

            file_size = Path(output_path).stat().st_size
            duration = self._get_audio_duration(output_path)

            return AudioNormalizationResult(
                normalized_path=output_path,
                file_size_bytes=file_size,
                duration_seconds=duration,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Audio normalization failed: {e.stderr}") from e

    def _get_audio_duration(self, audio_path: str) -> float:
        return probe_audio_duration(audio_path)

    def get_audio_duration(self, audio_path: str) -> float:
        return self._get_audio_duration(audio_path)

    def extract_pipeline_chunk(
        self,
        audio_path: str,
        output_path: str,
        window: ChunkWindow,
    ) -> str:
        if not isinstance(window, ChunkWindow):
            raise TypeError("window must be a ChunkWindow")

        cmd = [
            "ffmpeg",
            "-i",
            audio_path,
            "-ss",
            str(window.start),
            "-to",
            str(window.end),
            "-ac",
            "1",
            "-ar",
            str(self.sample_rate),
            "-c:a",
            "pcm_s16le",
            "-y",
            output_path,
        ]
        try:
            _run_media_tool(
                cmd,
                step=f"Pipeline chunk {window.index} extraction",
                # -ss/-to follow -i, so ffmpeg decodes from the start; cost scales with end.
                timeout=_ffmpeg_timeout(window.end),
                audio_path=audio_path,
                output_path=output_path,
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"Failed to extract pipeline chunk {window.index}: {e.stderr}"
            ) from e
        return output_path

    def _detect_silence(
        self,
        audio_path: str,
        threshold: str,
        duration_seconds: float,
    ) -> list[SilenceInterval]:
        """
        使用 ffmpeg silencedetect 检测静音区间

        Args:
            audio_path: 音频文件路径
            threshold: 噪音阈值（如 "-30dB"）

        Returns:
            静音区间列表
        """
        cmd = [
            "ffmpeg",
            "-i",
            audio_path,
            "-af",
            f"silencedetect=noise={threshold}:d={self.silence_threshold_sec}",
            "-f",
            "null",
            "-",
        ]

        try:
            result = _run_media_tool(
                cmd,
                step="Silence detection",
                timeout=_ffmpeg_timeout(duration_seconds),
                audio_path=audio_path,
                stdout=subprocess.PIPE,
                check=False,
            )
            output = result.stdout + result.stderr

            # 解析 silencedetect 输出
            # Format: [silencedetect @ ...] silence_start: 12.345
            #         [silencedetect @ ...] silence_end: 13.456 | silence_duration: 1.111
            silences: list[SilenceInterval] = []
            current_start: float | None = None

            for line in output.split("\n"):
                start_match = re.search(r"silence_start:\s+([\d.]+)", line)
                end_match = re.search(r"silence_end:\s+([\d.]+)", line)

                if start_match:
                    current_start = float(start_match.group(1))
                elif end_match and current_start is not None:
                    end = float(end_match.group(1))
                    silences.append(
                        SilenceInterval(
                            start=current_start,
                            end=end,
                            duration=end - current_start,
                        )
                    )
                    current_start = None

            return silences
        except AudioToolTimeoutError:
            raise
        except Exception as e:
            print(f"   ❌ Silence detection failed: {e}")
            return []

    def _try_silence_split(
        self,
        audio_path: str,
        duration_seconds: float,
        threshold: str,
    ) -> list[AudioChunk]:
        """
        尝试在静音点切分音频

        如果切分点不足或切片仍过大，返回空列表
        """
        # 1. 检测静音
        silences = self._detect_silence(audio_path, threshold, duration_seconds)
        if not silences:
            return []

        # 2. 计算理想切分点数量
        num_chunks = math.ceil(duration_seconds / self.max_duration_seconds)
        if num_chunks < 2:
            return []

        # 3. 计算理想切分时间点
        ideal_split_times = [(duration_seconds / num_chunks) * i for i in range(1, num_chunks)]

        # 4. 将理想时间点对齐到最近的静音中点
        actual_split_times = [
            self._find_nearest_silence_midpoint(silences, ideal_time)
            for ideal_time in ideal_split_times
        ]

        # 5. 去重并验证
        unique_splits = sorted(set(actual_split_times))
        unique_splits = [t for t in unique_splits if 1.0 < t < duration_seconds - 1.0]

        if not unique_splits and num_chunks > 1:
            return []

        # 6. 执行切分
        chunks = self._split_audio_at_points(audio_path, unique_splits, duration_seconds)

        # 7. 验证所有切片都在时长限制内
        all_valid = all(
            self._get_audio_duration(chunk.path) <= self.max_duration_seconds for chunk in chunks
        )

        if not all_valid:
            print("      ❌ Some chunks still exceed limit. Discarding...")
            for chunk in chunks:
                Path(chunk.path).unlink(missing_ok=True)
            return []

        return chunks

    def _find_nearest_silence_midpoint(
        self,
        silences: list[SilenceInterval],
        target_time: float,
    ) -> float:
        """找到最接近目标时间的静音区间中点"""
        if not silences:
            return target_time

        def midpoint(s: SilenceInterval) -> float:
            return (s.start + s.end) / 2

        nearest = min(silences, key=lambda s: abs(midpoint(s) - target_time))
        return midpoint(nearest)

    def _split_audio_at_points(
        self,
        audio_path: str,
        split_times: list[float],
        duration_seconds: float,
    ) -> list[AudioChunk]:
        """在指定时间点切分音频"""
        audio_p = Path(audio_path)
        # Round each cut once. Independent time-based seeks and durations can round
        # differently. The last slice extends through the final decoded sample.
        starts = [0, *(round(t * self.sample_rate) for t in split_times)]
        chunks: list[AudioChunk] = []

        for i, first_frame in enumerate(starts):
            trim = f"atrim=start_sample={first_frame}"
            end = duration_seconds
            if i + 1 < len(starts):
                trim += f":end_sample={starts[i + 1]}"
                end = starts[i + 1] / self.sample_rate
            start = first_frame / self.sample_rate
            chunk_path = str(audio_p.with_suffix(f".chunk_{i}{audio_p.suffix}"))

            print(f"Creating chunk {i} at {start:.3f}s")

            cmd = [
                "ffmpeg",
                "-i",
                audio_path,
                "-af",
                trim,
                "-c:a",
                "pcm_s16le",
                "-y",
                chunk_path,
            ]

            try:
                _run_media_tool(
                    cmd,
                    step=f"Chunk {i} extraction",
                    # atrim decodes from the start of the input, so the cost scales with end.
                    timeout=_ffmpeg_timeout(end),
                    audio_path=audio_path,
                    output_path=chunk_path,
                )
                chunks.append(AudioChunk(chunk_path, start))

                chunk_size = Path(chunk_path).stat().st_size
                print(f"      ✓ Chunk {i}: {chunk_size / 1024 / 1024:.2f}MB")
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"Failed to create chunk {i}: {e.stderr}") from e

        return chunks
