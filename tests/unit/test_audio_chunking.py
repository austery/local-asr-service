"""
测试 src/adapters/audio_chunking.py

Most tests stub FFmpeg. The PCM boundary regression uses the installed binary.
重点验证：
- 归一化逻辑（跳过已优化的 WAV / 正常转码）
- 短音频直通（无切片）
- 静音检测解析
- 切分点对齐算法
- Contiguous fallback windows
"""
import os
import signal
import subprocess
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.adapters import media_probe
from src.adapters.audio_chunking import (
    AudioChunk,
    AudioChunkingService,
    AudioNormalizationResult,
    SilenceInterval,
)
from src.adapters.media_probe import AudioToolTimeoutError
from src.adapters.pipeline_chunking import ChunkWindow
from src.core.base_engine import TranscriptionInputError


@pytest.fixture
def mock_ffmpeg():
    """Mock 所有 subprocess.run 调用"""
    with patch("src.adapters.media_probe.subprocess.run") as mock:
        # 默认让 ffmpeg/ffprobe 版本检查通过
        mock.return_value = MagicMock(
            stdout="", stderr="", returncode=0
        )
        yield mock


@pytest.fixture
def service(mock_ffmpeg):
    """创建 AudioChunkingService，跳过 ffmpeg 可用性检查"""
    return AudioChunkingService(
        max_duration_minutes=50,
        silence_threshold_sec=0.5,
        silence_noise_db="-30dB",
        sample_rate=16000,
        bitrate="64k",
    )


class TestNormalization:
    """测试音频归一化逻辑"""

    def test_skip_normalization_for_optimal_wav(self, service, mock_ffmpeg, tmp_path):
        """16kHz mono WAV 应该跳过 FFmpeg 转码 (uses Python wave module, no subprocess)"""
        # Create a real 16kHz mono WAV file (0.1s of silence)
        wav_file = tmp_path / "test.wav"
        num_frames = 1600  # 0.1s at 16kHz
        with wave.open(str(wav_file), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * num_frames)

        result = service._normalize_audio(str(wav_file))

        assert result.normalized_path == str(wav_file)
        assert abs(result.duration_seconds - 0.1) < 0.01
        # No ffprobe or ffmpeg calls for format detection — wave module handles it
        for c in mock_ffmpeg.call_args_list:
            assert c[0][0][0] != "ffmpeg" or "-version" in c[0][0]
            assert c[0][0][0] != "ffprobe" or "-version" in c[0][0]

    def test_normalize_non_wav(self, service, mock_ffmpeg, tmp_path):
        """非 WAV 文件应该执行 FFmpeg 转码"""
        mp3_file = tmp_path / "test.mp3"
        mp3_file.write_bytes(b"\x00" * 100)

        # 需要创建输出文件让 Path.stat() 不报错
        output_path = tmp_path / "test.normalized.wav"
        output_path.write_bytes(b"\x00" * 50)

        def side_effect(*args, **kwargs):
            cmd = args[0]
            result = MagicMock()
            result.stdout = ""
            result.stderr = ""
            result.returncode = 0
            if cmd[0] == "ffprobe" and "format=duration" in cmd:
                result.stdout = "25.0"
            return result

        mock_ffmpeg.side_effect = side_effect

        result = service._normalize_audio(str(mp3_file))

        assert result.normalized_path == str(output_path)
        assert result.duration_seconds == 25.0

    def test_truncated_wav_header_falls_back_to_ffmpeg(
        self, service: AudioChunkingService, mock_ffmpeg: MagicMock, tmp_path: Path,
    ) -> None:
        source = tmp_path / "truncated.wav"
        source.write_bytes(b"RIFF")
        output = source.with_suffix(".normalized.wav")

        def run(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
            if command[0] == "ffmpeg":
                assert command[1:3] == ["-i", str(source)]
                assert command[-1] == str(output)
                output.write_bytes(b"normalized audio")
            return subprocess.CompletedProcess(command, 0, stdout="1.0")

        mock_ffmpeg.side_effect = run
        result = service._normalize_audio(str(source))

        assert result.normalized_path == str(output)
        assert result.file_size_bytes == len(b"normalized audio")
        assert result.duration_seconds == 1.0

    @pytest.mark.parametrize(("returncode", "error_type"), [
        (1, TranscriptionInputError),
        (-signal.SIGKILL, RuntimeError),
    ])
    def test_normalization_classifies_ffmpeg_failure(
        self, service: AudioChunkingService, mock_ffmpeg: MagicMock, tmp_path: Path,
        returncode: int, error_type: type[Exception], caplog: pytest.LogCaptureFixture,
    ) -> None:
        source = tmp_path / "unreadable.mp3"
        source.write_bytes(b"invalid audio")
        diagnostic = f"{source}: Invalid data found when processing input"

        def run(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
            if command[0] == "ffmpeg":
                raise subprocess.CalledProcessError(returncode, command, stderr=diagnostic)
            return subprocess.CompletedProcess(command, 0, stdout="1.0")

        mock_ffmpeg.side_effect = run
        with pytest.raises(error_type) as error:
            service._normalize_audio(str(source))

        assert error.type is error_type
        assert (
            "src.adapters.audio_chunking",
            30,
            f"Audio normalization failed (exit {returncode}): {diagnostic}",
        ) in caplog.record_tuples
        if error_type is TranscriptionInputError:
            assert diagnostic not in str(error.value)
            assert str(source) not in str(error.value)
            cause = error.value.__cause__
            assert isinstance(cause, subprocess.CalledProcessError)
            assert cause.stderr == diagnostic


class TestProcessAudio:
    """测试 process_audio 主流程"""

    def test_split_failure_prints_only_exception_type_and_falls_back(
        self, service: AudioChunkingService, capsys: pytest.CaptureFixture[str],
    ) -> None:
        error = RuntimeError("split-message-marker")
        error.__cause__ = ValueError("split-cause-marker")
        normalized = AudioNormalizationResult("test.wav", 1024, 5000.0)
        chunks = [AudioChunk("chunk_0.wav", 0.0), AudioChunk("chunk_1.wav", 2500.0)]

        with (
            patch.object(service, "_normalize_audio", return_value=normalized),
            patch.object(service, "_try_silence_split", side_effect=error),
            patch.object(service, "_split_audio_at_points", return_value=chunks) as fallback,
        ):
            assert service.process_audio_with_offsets("test.wav") == chunks

        fallback.assert_called_once_with("test.wav", [2500.0], 5000.0)
        stdout, stderr = capsys.readouterr()
        output = stdout + stderr
        assert "split-message-marker" not in output
        assert "split-cause-marker" not in output
        assert "Failed at -40dB: RuntimeError" in output

    def test_short_audio_no_chunking(self, service, mock_ffmpeg, tmp_path):
        """短音频（<50min）应直接返回，不切片"""
        # Create a real 16kHz mono WAV file (2 minutes = 120s)
        wav_file = tmp_path / "short.wav"
        num_frames = 16000 * 120  # 120s at 16kHz
        with wave.open(str(wav_file), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * num_frames)

        chunks = service.process_audio(str(wav_file))

        assert len(chunks) == 1
        assert chunks[0] == str(wav_file)

    @pytest.mark.parametrize(
        "duration, silence_output, suffix, starts",
        [
            (5000.0, "silence_start: 2449.5\nsilence_end: 2450.5 | silence_duration: 1.0", "chunk", [0.0, 2450.0]),
            (5000.0, "", "chunk", [0.0, 2500.0]),
            (3206.75, "silence_start: 1601.5\nsilence_end: 1602.5 | silence_duration: 1.0", "chunk", [0.0, 1602.0]),
        ],
        ids=["silence-split", "contiguous-fallback", "just-over-limit-with-silence"],
    )
    def test_reports_start_times_used_to_extract_chunks(
        self,
        service: AudioChunkingService,
        mock_ffmpeg: MagicMock,
        tmp_path: Path,
        duration: float,
        silence_output: str,
        suffix: str,
        starts: list[float],
    ) -> None:
        source = tmp_path / "source.mp3"
        seeks: list[float] = []

        def run(command: list[str], **options: object) -> MagicMock:
            if command[0] == "ffprobe":
                measured = duration if command[-1].endswith(".normalized.wav") else 2550.0
                return MagicMock(stdout=str(measured))
            if "-af" in command:
                audio_filter = command[command.index("-af") + 1]
                if audio_filter.startswith("silencedetect"):
                    return MagicMock(stdout="", stderr=silence_output)
                first_frame = audio_filter.removeprefix("atrim=start_sample=").split(":")[0]
                seeks.append(int(first_frame) / service.sample_rate)
            Path(command[-1]).write_bytes(b"audio")
            return MagicMock()

        mock_ffmpeg.side_effect = run
        chunks = service.process_audio_with_offsets(str(source))
        paths = [
            str(tmp_path / f"source.normalized.{suffix}_{i}.wav") for i in range(len(starts))
        ]

        assert seeks == starts
        assert [(chunk.path, chunk.start_seconds) for chunk in chunks] == list(
            zip(paths, starts, strict=True)
        )

    def test_extract_pipeline_chunk_should_use_ffmpeg_with_window(
        self,
        service,
        mock_ffmpeg,
        tmp_path,
    ):
        source = tmp_path / "source.wav"
        source.write_bytes(b"fake wav")
        output = tmp_path / "chunk_000.wav"
        window = ChunkWindow(index=0, start=10.0, end=20.0, emit_start=10.0, emit_end=20.0)

        service.extract_pipeline_chunk(str(source), str(output), window)

        command = mock_ffmpeg.call_args_list[-1][0][0]
        assert command[:4] == ["ffmpeg", "-i", str(source), "-ss"]
        assert command[4] == "10.0"
        assert "-to" in command
        assert "20.0" in command
        assert str(output) in command


class TestSilenceDetection:
    """测试静音检测解析"""

    def test_detection_failure_prints_only_exception_type_and_returns_empty(
        self, service: AudioChunkingService, mock_ffmpeg: MagicMock, capsys: pytest.CaptureFixture[str],
    ) -> None:
        error = RuntimeError("silence-message-marker")
        error.__cause__ = ValueError("silence-cause-marker")
        mock_ffmpeg.side_effect = error

        assert service._detect_silence("test.wav", "-30dB", 30.0) == []

        stdout, stderr = capsys.readouterr()
        output = stdout + stderr
        assert "silence-message-marker" not in output
        assert "silence-cause-marker" not in output
        assert "Silence detection failed: RuntimeError" in output

    def test_parse_silence_output(self, service, mock_ffmpeg):
        """测试 ffmpeg silencedetect 输出解析"""
        # 模拟 ffmpeg 的 silencedetect 输出
        ffmpeg_output = (
            "[silencedetect @ 0x1234] silence_start: 10.5\n"
            "[silencedetect @ 0x1234] silence_end: 11.2 | silence_duration: 0.7\n"
            "[silencedetect @ 0x1234] silence_start: 25.0\n"
            "[silencedetect @ 0x1234] silence_end: 26.5 | silence_duration: 1.5\n"
        )

        mock_ffmpeg.return_value = MagicMock(
            stdout="",
            stderr=ffmpeg_output,
            returncode=0,
        )

        silences = service._detect_silence("test.wav", "-30dB", 30.0)

        assert len(silences) == 2
        assert silences[0].start == 10.5
        assert silences[0].end == 11.2
        assert abs(silences[0].duration - 0.7) < 0.01
        assert silences[1].start == 25.0
        assert silences[1].end == 26.5

    def test_no_silence_found(self, service, mock_ffmpeg):
        """没有检测到静音时返回空列表"""
        mock_ffmpeg.return_value = MagicMock(
            stdout="",
            stderr="some other ffmpeg output\n",
            returncode=0,
        )

        silences = service._detect_silence("test.wav", "-30dB", 30.0)

        assert silences == []

    def test_incomplete_silence_pair(self, service, mock_ffmpeg):
        """只有 silence_start 没有 silence_end 时忽略"""
        ffmpeg_output = (
            "[silencedetect @ 0x1234] silence_start: 10.5\n"
            # 没有对应的 silence_end
        )

        mock_ffmpeg.return_value = MagicMock(
            stdout="",
            stderr=ffmpeg_output,
            returncode=0,
        )

        silences = service._detect_silence("test.wav", "-30dB", 30.0)

        assert silences == []


class TestSplitPointAlignment:
    """测试切分点对齐到静音中点的算法"""

    def test_find_nearest_silence_midpoint(self, service):
        """理想切分时间应该对齐到最近的静音中点"""
        silences = [
            SilenceInterval(start=10.0, end=12.0, duration=2.0),  # midpoint=11.0
            SilenceInterval(start=25.0, end=27.0, duration=2.0),  # midpoint=26.0
            SilenceInterval(start=55.0, end=57.0, duration=2.0),  # midpoint=56.0
        ]

        # 目标时间 30.0 应该对齐到 midpoint=26.0（最近）
        result = service._find_nearest_silence_midpoint(silences, 30.0)
        assert result == 26.0

        # 目标时间 10.0 应该对齐到 midpoint=11.0（最近）
        result = service._find_nearest_silence_midpoint(silences, 10.0)
        assert result == 11.0

    def test_empty_silences_returns_target(self, service):
        """没有静音区间时返回原始目标时间"""
        result = service._find_nearest_silence_midpoint([], 30.0)
        assert result == 30.0


class TestSRTFormat:
    """测试 FunASR 引擎的 SRT 格式输出"""

    def test_format_as_srt(self):
        """验证 SRT 格式输出正确"""
        from src.core.funasr_engine import FunASREngine

        engine = FunASREngine(device="cpu")
        engine.model = MagicMock()

        sentence_info = [
            {"text": "Hello World", "start": 5000, "end": 20000, "spk": 0},
            {"text": "How are you", "start": 21000, "end": 35000, "spk": 1},
        ]

        engine.model.generate.return_value = [{"text": "speech", "sentence_info": sentence_info}]
        result = engine.transcribe_file("test.wav", output_format="srt")

        assert "1\n" in result
        assert "00:00:05,000 --> 00:00:20,000" in result
        assert "[Speaker 0]: Hello World" in result
        assert "2\n" in result
        assert "00:00:21,000 --> 00:00:35,000" in result
        assert "[Speaker 1]: How are you" in result


@pytest.mark.parametrize("minutes", [0, -1])
def test_invalid_chunk_duration_rejected_before_processing(minutes):
    with pytest.raises(ValueError, match="duration"):
        AudioChunkingService(max_duration_minutes=minutes)


def test_pcm_windows_preserve_every_sample_at_fractional_cuts(tmp_path):
    source = tmp_path / "source.wav"
    rate = 16000
    # Three equal windows cannot divide this sample count evenly.
    frame_count = 120 * rate + 1
    frames = (bytes(range(256)) * (frame_count // 128 + 1))[:frame_count * 2]
    with wave.open(str(source), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes(frames)
    chunks = AudioChunkingService(max_duration_minutes=1).process_audio_with_offsets(str(source))
    assert len(chunks) == 3
    position = 0
    for chunk in chunks:
        assert chunk.start_seconds == position / rate
        with wave.open(chunk.path, "rb") as wav:
            count = wav.getnframes()
            assert 0 < count <= 60 * rate
            assert wav.readframes(count) == frames[2 * position:2 * (position + count)]
        position += count
    assert position == frame_count


class TestMediaTimeouts:
    @pytest.mark.parametrize("tool", ["ffmpeg", "ffprobe"])
    def test_version_timeout(self, mock_ffmpeg: MagicMock, tool: str) -> None:
        def run(command: list[str], **options: object) -> MagicMock:
            assert options.get("timeout") == 30.0
            if command[0] == tool:
                raise subprocess.TimeoutExpired(command, 30.0)
            return MagicMock()

        mock_ffmpeg.side_effect = run
        with pytest.raises(AudioToolTimeoutError, match=rf"^{tool} version check .*30 s for {tool}$"):
            AudioChunkingService()

    @pytest.mark.parametrize(
        ("probe_result", "expected_timeout"),
        [("120", 90.0), ("480", 180.0), ("timeout", 1800.0), ("failed", 1800.0), ("nan", 1800.0)],
    )
    def test_normalization_uses_input_duration_or_fallback(
        self,
        service: AudioChunkingService,
        mock_ffmpeg: MagicMock,
        tmp_path: Path,
        probe_result: str,
        expected_timeout: float,
    ) -> None:
        source = tmp_path / "source.mp3"
        output = tmp_path / "source.normalized.wav"

        def run(command: list[str], **options: object) -> MagicMock:
            if command[0] == "ffprobe":
                assert options.get("timeout") == 30.0
                if command[-1] == str(output):
                    assert output.is_file()
                    return MagicMock(stdout="30")
                assert command[-1] == str(source)
                assert not output.exists()
                if probe_result == "timeout":
                    raise subprocess.TimeoutExpired(command, 30.0)
                if probe_result == "failed":
                    raise subprocess.CalledProcessError(1, command)
                return MagicMock(stdout=probe_result)

            assert options.get("timeout") == expected_timeout
            assert command[-1] == str(output)
            output.write_bytes(b"audio")
            return MagicMock()

        mock_ffmpeg.side_effect = run
        assert service.process_audio(str(source)) == [str(output)]

    @pytest.mark.parametrize(
        ("phase", "expected_message"),
        [
            ("normalization", "Audio normalization timed out after 121 s for source.mp3"),
            ("output probe", "Audio duration probe timed out after 30 s for source.normalized.wav"),
            ("silence", "Silence detection timed out after 91 s for source.normalized.wav"),
            ("split", "Chunk 2 extraction timed out after 91 s for source.normalized.wav"),
        ],
    )
    def test_request_timeout_stops_processing(
        self,
        mock_ffmpeg: MagicMock,
        tmp_path: Path,
        phase: str,
        expected_message: str,
    ) -> None:
        service = AudioChunkingService(max_duration_minutes=1)
        source = tmp_path / "source.mp3"
        output = tmp_path / "source.normalized.wav"
        partial: Path | None = None
        failed_command: list[str] | None = None

        def run(command: list[str], **options: object) -> MagicMock:
            nonlocal partial, failed_command
            timeout = options.get("timeout")
            assert failed_command is None, "A timeout must end the request"
            if command[0] == "ffprobe":
                assert timeout == 30.0
                if command[-1] == str(source):
                    return MagicMock(stdout="244")
                assert command[-1] == str(output)
                if phase != "output probe":
                    return MagicMock(stdout="124")
            elif "-af" not in command:
                assert timeout == 121.0
                output.write_bytes(b"audio")
                if phase != "normalization":
                    return MagicMock()
                partial = output
            elif "silencedetect" in command[command.index("-af") + 1]:
                assert timeout == 91.0
                if phase != "silence":
                    return MagicMock(
                        stdout="", stderr="silence_start: 39\nsilence_end: 41\n"
                        "silence_start: 83\nsilence_end: 85\n",
                    )
            else:
                chunk = Path(command[-1])
                chunk.write_bytes(b"audio")
                if chunk.name == "source.normalized.chunk_0.wav":
                    assert timeout == 70.0  # Ends at 40 seconds
                    return MagicMock()
                if chunk.name == "source.normalized.chunk_1.wav":
                    assert timeout == 81.0  # Ends at 84 seconds; atrim decodes from the start
                    return MagicMock()
                assert chunk.name == "source.normalized.chunk_2.wav"
                assert timeout == 91.0  # Ends at 124 seconds
                partial = chunk

            failed_command = command
            assert isinstance(timeout, float)
            raise subprocess.TimeoutExpired(command, timeout)

        mock_ffmpeg.side_effect = run
        with pytest.raises(AudioToolTimeoutError) as error:
            service.process_audio(str(source))
        assert str(error.value) == expected_message
        assert mock_ffmpeg.call_args.args[0] == failed_command
        if partial is not None:
            assert not partial.exists()

    @pytest.mark.parametrize(("duration", "existing_output"), [(10.0, None), (100.0, b"existing")])
    def test_pipeline_chunk_timeout(
        self,
        service: AudioChunkingService,
        mock_ffmpeg: MagicMock,
        tmp_path: Path,
        duration: float,
        existing_output: bytes | None,
    ) -> None:
        source = tmp_path / "source.wav"
        output = tmp_path / "chunk.wav"
        window = ChunkWindow(index=1, start=20, end=20 + duration, emit_start=20, emit_end=20 + duration)
        if existing_output is not None:
            output.write_bytes(existing_output)

        def run(command: list[str], **options: object) -> MagicMock:
            timeout = options.get("timeout")
            assert timeout == 60.0 + 0.25 * (20 + duration)  # Scales with window end
            assert isinstance(timeout, float)
            if existing_output is None:
                output.write_bytes(b"partial")
            raise subprocess.TimeoutExpired(command, timeout)

        mock_ffmpeg.side_effect = run
        with pytest.raises(AudioToolTimeoutError, match=r"^Pipeline chunk 1 extraction .* for source\.wav$"):
            service.extract_pipeline_chunk(str(source), str(output), window)
        if existing_output is None:
            assert not output.exists()
        else:
            assert output.read_bytes() == existing_output

    def test_pipeline_timeout_kills_and_reaps_real_child(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = tmp_path / "child.pid"
        ffmpeg = tmp_path / "ffmpeg"
        ffmpeg.write_text(
            '#!/bin/sh\n'
            '[ "$1" = "-version" ] && exit 0\n'
            'printf "%s" "$$" > "$TEST_FFMPEG_PID_FILE"\n'
            'for output do :; done\n'
            'printf "partial" > "$output"\n'
            'exec /bin/sleep 2\n'
        )
        ffmpeg.chmod(0o700)
        ffprobe = tmp_path / "ffprobe"
        ffprobe.write_text('#!/bin/sh\nexit 0\n')
        ffprobe.chmod(0o700)
        monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
        monkeypatch.setenv("TEST_FFMPEG_PID_FILE", str(recorder))
        monkeypatch.setattr(media_probe, "_FFMPEG_BASE_TIMEOUT_SECONDS", 0.5)

        service = AudioChunkingService()
        source = tmp_path / "source.wav"
        output = tmp_path / "chunk.wav"
        window = ChunkWindow(index=0, start=0.0, end=1.0, emit_start=0.0, emit_end=1.0)
        with pytest.raises(AudioToolTimeoutError, match=r"timed out after 0\.75 s"):
            service.extract_pipeline_chunk(str(source), str(output), window)

        with pytest.raises(ProcessLookupError):
            os.kill(int(recorder.read_text()), 0)
        assert not output.exists()
