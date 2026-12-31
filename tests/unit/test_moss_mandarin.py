"""Mandarin MOSS limits (SPEC-019), and proof that English keeps its own."""

import json
import signal
import struct
import subprocess
import sys
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.adapters import audio_chunking
from src.adapters.audio_chunking import DecodedAudioTail, decode_audio_tail
from src.adapters.media_probe import probe_audio_duration
from src.core.base_engine import (
    TranscriptionDurationError,
    TranscriptionInputError,
    TranscriptionOutputError,
)
from src.core.mlx_engine import MlxAudioEngine
from src.core.model_registry import MOSS_MODEL_ID
from src.workers import model_worker

GIB = 1 << 30
DEFAULT_LIMIT = 48 * GIB
TAIL_ERROR = "MOSS output leaves an uncovered tail over 15 seconds; it may have stopped early."
SAMPLE_RATE = 16_000
MANDARIN_PROMPT = (
    "音频中的语言是普通话。请用简体中文逐字转写原始语音，保留原话，不要翻译、改写或总结。"
    "请将音频转写为文本。每个片段以开始时间戳和说话人标签（[S01]、[S02]、[S03]……）开头，写出对应的说话内容，"
    "并在片段末尾加上结束时间戳，以清楚标明片段范围。"
)
Turn = tuple[float, float, str, str]


def _result(*turns: Turn, tokens: int = 20) -> SimpleNamespace:
    return SimpleNamespace(
        text=" ".join(f"[{a}][{who}]{text}[{b}]" for a, b, who, text in turns),
        segments=[{"start": a, "end": b, "speaker_id": who, "text": f"[{who}] {text}"} for a, b, who, text in turns],
        generation_tokens=tokens,
    )


GOOD = _result((0.0, 1.0, "S01", "你好。"), (1.0, 2.0, "S02", "嗯。"))


@dataclass
class FakeMlx:
    """MLX's process-wide cache limit, with the order of calls."""

    limit: int = DEFAULT_LIMIT
    calls: list[str] = field(default_factory=list)
    clear_error: Exception | None = None

    def set_cache_limit(self, limit: int) -> int:
        previous, self.limit = self.limit, limit
        self.calls.append(f"limit={limit}")
        return previous

    def clear_cache(self) -> None:
        self.calls.append("clear")
        if self.clear_error is not None:
            raise self.clear_error


@dataclass
class Runtime:
    engine: MlxAudioEngine
    generate: MagicMock
    mlx: FakeMlx
    set_duration: Callable[[float], None]


@pytest.fixture
def runtime() -> Iterator[Runtime]:
    mlx = FakeMlx()
    with (
        patch("src.core.mlx_engine.AudioChunkingService") as chunker,
        patch("src.core.mlx_engine.generate_transcription", return_value=GOOD) as generate,
        patch("src.core.mlx_engine.mx", mlx),
    ):
        probe = chunker.return_value.get_audio_duration
        probe.return_value = 2.0
        engine = MlxAudioEngine(MOSS_MODEL_ID)
        engine.model = object()

        def set_duration(value: float) -> None:
            probe.return_value = value

        yield Runtime(engine, generate, mlx, set_duration)
        assert mlx.limit == DEFAULT_LIMIT


def _run(runtime: Runtime, language: str = "zh", audio: str = "recording.wav") -> dict[str, object]:
    result = runtime.engine.transcribe_file(audio, language, output_format="json")
    assert isinstance(result, dict)
    return result


@pytest.mark.parametrize("language", ["zh", "zh-CN", "zh_cn", "cn", "Chinese", " ZH "])
def test_mandarin_aliases_use_the_round_4_prompt(runtime: Runtime, language: str) -> None:
    assert _run(runtime, language)["language"] == "zh"
    call = dict(runtime.generate.call_args.kwargs)
    assert Path(call.pop("output_path")).name == "transcript"
    assert call == {
        "model": runtime.engine.model, "audio": "recording.wav", "format": "json", "verbose": False,
        "prompt": MANDARIN_PROMPT, "max_tokens": 32768, "temperature": 0.0, "prefill_step_size": 4096,
    }


def test_english_call_is_unchanged_and_never_touches_the_cache_limit(runtime: Runtime) -> None:
    from benchmarks.moss_longform_bench import ENGLISH_PROMPT

    assert _run(runtime, "en")["language"] == "en"
    call = dict(runtime.generate.call_args.kwargs)
    call.pop("output_path")
    assert call == {
        "model": runtime.engine.model, "audio": "recording.wav", "format": "json", "verbose": False,
        "prompt": ENGLISH_PROMPT, "max_tokens": 32768, "temperature": 0.0, "prefill_step_size": 4096,
    }
    assert runtime.mlx.calls == []


def test_mandarin_rejects_unsupported_formats(runtime: Runtime) -> None:
    with pytest.raises(TranscriptionInputError, match="Unsupported output format 'ass'"):
        runtime.engine.transcribe_file("recording.wav", "zh", output_format="ass")
    runtime.generate.assert_not_called()


def test_mandarin_subtitles_follow_the_sorted_segment_order(runtime: Runtime) -> None:
    runtime.set_duration(3.0)
    runtime.generate.return_value = _result((1.0, 2.0, "S01", "一。"), (0.9, 3.0, "S02", "二。"))
    assert runtime.engine.transcribe_file("recording.wav", "zh", output_format="srt") == (
        "1\n00:00:00,900 --> 00:00:03,000\n[S02]: 二。\n\n2\n00:00:01,000 --> 00:00:02,000\n[S01]: 一。\n"
    )
    assert runtime.engine.transcribe_file("recording.wav", "zh", output_format="vtt") == (
        "WEBVTT\n\n1\n00:00:00.900 --> 00:00:03.000\n[S02]: 二。\n\n2\n00:00:01.000 --> 00:00:02.000\n[S01]: 一。\n"
    )


def test_mandarin_accepts_exactly_3100_seconds(runtime: Runtime) -> None:
    runtime.set_duration(3100.0)
    runtime.generate.return_value = _result((0.0, 3100.0, "S01", "长。"))
    assert _run(runtime)["duration"] == 3100.0


@pytest.mark.parametrize("duration", [18000.001, 0.0, float("nan")])
def test_mandarin_rejects_other_durations_before_inference(runtime: Runtime, duration: float) -> None:
    runtime.set_duration(duration)
    with pytest.raises(TranscriptionDurationError, match="18000 seconds"):
        _run(runtime)
    runtime.generate.assert_not_called()
    assert runtime.mlx.calls == []


@pytest.mark.parametrize("outcome", ["success", "failure", "rejection", "clear_failure"])
def test_cache_limit_covers_inference_and_is_always_restored(runtime: Runtime, outcome: str) -> None:
    seen: list[int] = []

    def generate(**_: object) -> SimpleNamespace:
        seen.append(runtime.mlx.limit)
        if outcome == "failure":
            raise RuntimeError("upstream failure")
        return _result((0.0, 2.0, "S01", "好。"), tokens=32768) if outcome == "rejection" else GOOD

    runtime.generate.side_effect = generate
    if outcome == "clear_failure":
        runtime.mlx.clear_error = RuntimeError("clear failure")
    if outcome == "success":
        _run(runtime)
    else:
        with pytest.raises((RuntimeError, TranscriptionOutputError)):
            _run(runtime)
    assert seen == [GIB]
    assert runtime.mlx.calls == [f"limit={GIB}", "clear", f"limit={DEFAULT_LIMIT}"]


@pytest.mark.parametrize(("start", "accepted"), [(9.96, True), (9.5, True), (9.49, False)])
def test_mandarin_sorts_a_small_step_back(runtime: Runtime, start: float, accepted: bool) -> None:
    runtime.set_duration(12.0)
    runtime.generate.return_value = _result(
        (0.0, 10.0, "S01", "一。"), (10.0, 11.0, "S02", "二。"), (start, 12.0, "S03", "三。"),
    )
    if not accepted:
        with pytest.raises(TranscriptionOutputError, match="unordered"):
            _run(runtime)
        return
    result = _run(runtime)
    assert result["text"] == "一。 三。 二。"
    assert result["segments"] == [
        {"start": 0.0, "end": 10.0, "speaker": "S01", "text": "一。"},
        {"start": start, "end": 12.0, "speaker": "S03", "text": "三。"},
        {"start": 10.0, "end": 11.0, "speaker": "S02", "text": "二。"},
    ]


@pytest.mark.parametrize(("latest", "start"), [(1.10, 0.60), (16.01, 15.51), (1024.13, 1023.63)])
def test_a_step_back_of_exactly_half_a_second_survives_rounding(
    runtime: Runtime, latest: float, start: float,
) -> None:
    runtime.set_duration(latest + 2)
    runtime.generate.return_value = _result((latest, latest + 1, "S01", "一。"), (start, latest + 2, "S02", "二。"))
    assert _run(runtime)["text"] == "二。 一。"


def test_equal_starts_keep_the_model_order(runtime: Runtime) -> None:
    runtime.generate.return_value = _result((1.0, 2.0, "S02", "甲。"), (1.0, 1.5, "S01", "乙。"))
    assert _run(runtime)["text"] == "甲。 乙。"


def test_small_steps_back_cannot_add_up(runtime: Runtime) -> None:
    runtime.set_duration(12.0)
    runtime.generate.return_value = _result(
        (10.0, 11.0, "S01", "一。"), (9.6, 11.0, "S02", "二。"), (9.2, 12.0, "S03", "三。"),
    )
    with pytest.raises(TranscriptionOutputError, match="unordered"):
        _run(runtime)


def test_english_still_rejects_the_smallest_step_back(runtime: Runtime) -> None:
    runtime.generate.return_value = _result((1.0, 1.5, "S01", "A."), (0.99, 2.0, "S02", "B."))
    with pytest.raises(TranscriptionOutputError, match="unordered"):
        _run(runtime, "en")


@pytest.mark.parametrize(("language", "duration", "accepted"), [
    ("zh", 17.0, True), ("zh", 17.01, False), ("en", 32.0, True), ("en", 32.01, False),
])
def test_each_language_has_its_own_tail_limit(
    runtime: Runtime, language: str, duration: float, accepted: bool,
) -> None:
    runtime.set_duration(duration)
    with patch("src.core.mlx_engine.decode_audio_tail", return_value=DecodedAudioTail(duration, duration)) as decode:
        if accepted:
            assert _run(runtime, language)["duration"] == duration
        else:
            limit = {"zh": 15, "en": 30}[language]
            with pytest.raises(TranscriptionOutputError, match=f"tail over {limit} seconds"):
                _run(runtime, language)
    assert decode.call_count == int(language == "zh" and not accepted)
    runtime.generate.assert_called_once()


@pytest.mark.parametrize(("duration", "covered"), [(16.01, 1.01), (25.01, 10.01), (1024.13, 1009.13)])
def test_a_tail_of_exactly_fifteen_seconds_survives_rounding(
    runtime: Runtime, duration: float, covered: float,
) -> None:
    runtime.set_duration(duration)
    runtime.generate.return_value = _result((0.0, covered, "S01", "好。"))
    assert _run(runtime)["duration"] == duration


def _no_marker() -> SimpleNamespace:
    # Upstream returns one segment without a speaker when it finds no markers.
    return SimpleNamespace(text="嗯", segments=[{"start": 0.0, "end": 2.0, "text": "嗯"}], generation_tokens=2)


def _bad_text() -> SimpleNamespace:
    result = _result((0.0, 2.0, "S01", "你好。"))
    result.text = result.text.replace("你好", "再见")
    return result


@pytest.mark.parametrize("bad", [
    pytest.param(_no_marker(), id="no-marker"),
    pytest.param(_bad_text(), id="raw-text-differs"),
    pytest.param(_result((0.0, 2.0, "X", "好。")), id="bad-label"),
    pytest.param(_result((0.0, 2.0, "S01", " ")), id="empty-text"),
    pytest.param(_result((0.0, 2.0, "S01", "好。"), tokens=32768), id="token-cap"),
])
def test_mandarin_rejects_damaged_output(runtime: Runtime, bad: SimpleNamespace) -> None:
    runtime.generate.return_value = bad
    with pytest.raises(TranscriptionOutputError):
        _run(runtime)


def test_run_is_logged_without_text_even_when_rejected(
    runtime: Runtime, caplog: pytest.LogCaptureFixture,
) -> None:
    runtime.set_duration(60.0)
    with (
        patch("src.core.mlx_engine.decode_audio_tail", return_value=DecodedAudioTail(60.0, 59.0)),
        caplog.at_level("INFO", logger="src.adapters.moss_output"),
        pytest.raises(TranscriptionOutputError),
    ):
        _run(runtime)
    assert "output_tokens=20 cap_reached=False covered_end=2.00 duration=60.00" in caplog.text
    assert "你好" not in caplog.text


def _write_wav(
    path: Path, duration: float, *, background: int = 0, samples: tuple[tuple[float, int], ...] = (),
) -> None:
    pcm = bytearray(struct.pack("<h", background) * round(duration * SAMPLE_RATE))
    for time, sample in samples:
        struct.pack_into("<h", pcm, 2 * round(time * SAMPLE_RATE), sample)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)


@pytest.mark.parametrize("background", [0, 32, -32])
def test_silence_and_quiet_noise_accept_without_confirmation(
    runtime: Runtime, tmp_path: Path, caplog: pytest.LogCaptureFixture, background: int,
) -> None:
    source = tmp_path / "recording.wav"
    _write_wav(source, 22.0, background=background, samples=((1.5, 2000),))
    runtime.set_duration(22.0)
    with (
        patch("src.core.mlx_engine.decode_audio_tail", wraps=decode_audio_tail) as decode,
        caplog.at_level("INFO", logger="src.core.mlx_engine"),
    ):
        assert _run(runtime, audio=str(source))["text"] == "你好。 嗯。"
    runtime.generate.assert_called_once()
    assert decode.call_args.args[2] == 0.0
    assert "accepted by audio level: audible_tail=0.000000 tail=20.000000" in caplog.text
    assert not Path(decode.call_args.args[1]).parent.exists()


def _write_compressed_recording(path: Path, encoder: str) -> None:
    options = (
        ["-q:a", "5", "-write_xing", "1"]
        if encoder == "libmp3lame" else ["-b:a", "32k", "-vbr", "off"]
    )
    # A tone stands in for speech, followed by 20 seconds of digital silence.
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=sample_rate=16000:duration=46",
            "-af", "apad=pad_dur=20", "-c:a", encoder, *options, str(path),
        ],
        check=True, capture_output=True, timeout=10,
    )


@pytest.mark.parametrize(("extension", "encoder"), [("mp3", "libmp3lame"), ("webm", "libopus")])
def test_cut_off_recording_is_rejected_before_audio_level(
    runtime: Runtime, tmp_path: Path, caplog: pytest.LogCaptureFixture, extension: str, encoder: str,
) -> None:
    source = tmp_path / f"recording.{extension}"
    decode_target = "src.core.mlx_engine.decode_audio_tail"
    encoders = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], check=True, capture_output=True, text=True, timeout=10,
    ).stdout.split()
    if encoder == "libopus" and encoder not in encoders:
        duration = 66.0
        clip = DecodedAudioTail(44.0, 44.0 - 1 / SAMPLE_RATE)
        decode = patch(decode_target, return_value=clip)
    else:
        _write_compressed_recording(source, encoder)
        uncut_duration = probe_audio_duration(str(source))
        encoded = source.read_bytes()
        if extension == "mp3":
            assert b"Xing" in encoded[:1024]
        source.write_bytes(encoded[: len(encoded) * 2 // 3])
        duration = probe_audio_duration(str(source))
        assert duration == pytest.approx(uncut_duration, abs=0.1)
        clip = decode_audio_tail(str(source), str(tmp_path / "decoded.wav"), 0.0, duration)
        decode = patch(decode_target, wraps=decode_audio_tail)
    assert duration - clip.duration > 15.0  # Enter the tail check.
    assert clip.last_audible_sample_time == pytest.approx(clip.duration, abs=0.1)

    runtime.set_duration(duration)
    runtime.generate.return_value = _result((0.0, clip.duration, "S01", "你好。"))
    with decode as read_tail, caplog.at_level("INFO"), pytest.raises(TranscriptionOutputError) as error:
        _run(runtime, audio=str(source))
    read_tail.assert_called_once()
    assert str(error.value) == TAIL_ERROR
    assert [record.getMessage() for record in caplog.records if record.name == "src.core.mlx_engine"] == [
        f"MOSS tail rejected by short decode: decoded_end={clip.duration:.6f} duration={duration:.6f}",
    ]
    runtime.generate.assert_called_once()


def test_uncut_mp3_with_a_silent_ending_is_accepted(
    runtime: Runtime, tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    source = tmp_path / "recording.mp3"
    _write_compressed_recording(source, "libmp3lame")
    runtime.set_duration(probe_audio_duration(str(source)))
    runtime.generate.return_value = _result((0.0, 46.0, "S01", "你好。"))

    with caplog.at_level("INFO"):
        assert _run(runtime, audio=str(source))["text"] == "你好。"
    assert "accepted by audio level" in caplog.text
    runtime.generate.assert_called_once()


@pytest.mark.parametrize(("clip_duration", "accepted"), [
    (207.999, False), (208.0, True), (208.001, True), (213.0, True),
])
def test_decoded_end_uses_the_recording_timeline_and_allows_a_two_second_shortfall(
    runtime: Runtime, clip_duration: float, accepted: bool,
) -> None:
    runtime.set_duration(270.0)
    runtime.generate.return_value = _result((0.0, 240.0, "S01", "你好。"))
    clip = DecodedAudioTail(clip_duration, 180.0)
    with patch("src.core.mlx_engine.decode_audio_tail", return_value=clip) as decode:
        if accepted:
            assert _run(runtime)["text"] == "你好。"
        else:
            with pytest.raises(TranscriptionOutputError) as error:
                _run(runtime)
            assert str(error.value) == TAIL_ERROR
    assert decode.call_args.args[2:] == (60.0, 270.0)
    runtime.generate.assert_called_once()


def test_a_shortfall_of_exactly_two_seconds_survives_binary_rounding(runtime: Runtime) -> None:
    runtime.set_duration(270.3)
    runtime.generate.return_value = _result((0.0, 240.1, "S01", "你好。"))
    with patch("src.core.mlx_engine.decode_audio_tail", return_value=DecodedAudioTail(208.2, 180.0)):
        assert _run(runtime)["text"] == "你好。"


def test_a_48_khz_stereo_recording_is_measured_on_its_own_timeline(runtime: Runtime, tmp_path: Path) -> None:
    """Podcasts arrive in this format. The tail must still be read as mono 16 kHz."""
    source = tmp_path / "recording.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setparams((2, 2, 48_000, 0, "NONE", "not compressed"))
        audio.writeframes(struct.pack("<hh", 2000, 2000) * 48_000 * 10 + bytes(4 * 48_000 * 20))
    runtime.set_duration(30.0)
    runtime.generate.return_value = _result((0.0, 10.0, "S01", "你好。"))
    with patch("src.core.mlx_engine.decode_audio_tail", wraps=decode_audio_tail) as decode:
        assert _run(runtime, audio=str(source))["text"] == "你好。"
    decode.assert_called_once()
    runtime.generate.assert_called_once()


@pytest.mark.parametrize(("last_sample", "accepted"), [(17.0, True), (17.0 + 1 / SAMPLE_RATE, False)])
def test_audible_tail_limit_counts_the_last_sample_over_either_polarity(
    runtime: Runtime, tmp_path: Path, last_sample: float, accepted: bool,
) -> None:
    source = tmp_path / "recording.wav"
    _write_wav(source, 22.0, samples=((last_sample, -33),))
    runtime.set_duration(22.0)
    if accepted:
        assert _run(runtime, audio=str(source))["duration"] == 22.0
    else:
        with pytest.raises(TranscriptionOutputError) as error:
            _run(runtime, audio=str(source))
        assert str(error.value) == TAIL_ERROR
    runtime.generate.assert_called_once()


@pytest.mark.parametrize(("output_format", "expected"), [
    ("json", json.dumps({
        "text": "原文。", "segments": [{"start": 220.0, "end": 221.25, "speaker": "S01", "text": "原文。"}],
        "duration": 241.25, "language": "zh",
    }, ensure_ascii=False)),
    ("txt", "[03:40] [S01]: 原文。"),
    ("srt", "1\n00:03:40,000 --> 00:03:41,250\n[S01]: 原文。\n"),
    ("vtt", "WEBVTT\n\n1\n00:03:40.000 --> 00:03:41.250\n[S01]: 原文。\n"),
])
def test_confirmation_keeps_the_original_result_and_uses_an_accurate_clip(
    runtime: Runtime, tmp_path: Path, caplog: pytest.LogCaptureFixture, output_format: str, expected: str,
) -> None:
    source = tmp_path / "recording.wav"
    _write_wav(source, 241.25, samples=((41.25 - 1 / SAMPLE_RATE, 222), (41.25, 333), (241.0, 500)))
    runtime.set_duration(241.25)
    original = _result((220.0, 221.25, "S01", "原文。"))
    confirmation = _result((178.0, 180.25, "S09", "复核。"))

    def generate(**options: object) -> SimpleNamespace:
        assert runtime.mlx.limit == GIB
        audio = Path(str(options["audio"]))
        if audio == source:
            return original
        assert audio.parent.parent == source.parent
        assert audio.parent == Path(str(options["output_path"])).parent
        with wave.open(str(audio), "rb") as clip:
            assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, SAMPLE_RATE)
            assert clip.getnframes() == 200 * SAMPLE_RATE
            assert clip.readframes(1) == struct.pack("<h", 333)
        return confirmation

    runtime.generate.side_effect = generate
    with (
        caplog.at_level("INFO"),
        patch.object(audio_chunking, "_run_media_tool", wraps=audio_chunking._run_media_tool) as ffmpeg,
    ):
        result = runtime.engine.transcribe_file(
            str(source), "zh", output_format=output_format, with_timestamp=True, verbose=True,
        )
    rendered = json.dumps(result, ensure_ascii=False) if isinstance(result, dict) else result
    assert rendered.encode() == expected.encode()
    first, second = (dict(call.kwargs) for call in runtime.generate.call_args_list)
    assert first.pop("audio") == str(source)
    clip_path = Path(second.pop("audio"))
    assert first.pop("output_path") != second.pop("output_path")
    assert first == second
    assert first["verbose"] is True
    ffmpeg.assert_called_once()
    command = ffmpeg.call_args.args[0]
    assert command.index("-i") < command.index("-ss")
    assert ffmpeg.call_args.kwargs["timeout"] == 60.0 + 0.25 * 241.25
    assert not clip_path.parent.exists()
    assert source.exists()
    assert "accepted by confirmation: covered_end=221.250000 confirmed_end=221.500000" in caplog.text
    assert "原文" not in caplog.text and "复核" not in caplog.text
    assert runtime.mlx.calls == [f"limit={GIB}", "clear", f"limit={DEFAULT_LIMIT}"]


@pytest.fixture
def audible_tail() -> Iterator[MagicMock]:
    def decode(_source: str, target: str, start: float, duration: float) -> DecodedAudioTail:
        Path(target).touch()
        return DecodedAudioTail(duration - start, duration - start - 0.001)

    with patch("src.core.mlx_engine.decode_audio_tail", side_effect=decode) as mock:
        yield mock
        if mock.called:
            assert not Path(mock.call_args.args[1]).parent.exists()


@pytest.mark.parametrize(("second_end", "accepted"), [
    (178.0, True), (182.0, True), (177.999999, False), (182.000001, False), (230.0, False),
])
def test_confirmation_compares_both_directions_at_the_exact_limit(
    runtime: Runtime, audible_tail: MagicMock, caplog: pytest.LogCaptureFixture,
    second_end: float, accepted: bool,
) -> None:
    runtime.set_duration(300.0)
    runtime.generate.side_effect = [
        _result((0.0, 240.25, "S01", "原文。")), _result((1.0, second_end, "S07", "复核。")),
    ]
    with caplog.at_level("INFO"):
        if accepted:
            assert _run(runtime)["text"] == "原文。"
            assert "accepted by confirmation" in caplog.text
        else:
            with pytest.raises(TranscriptionOutputError) as error:
                _run(runtime)
            assert str(error.value) == TAIL_ERROR
            assert "rejected by confirmation" in caplog.text
    assert "原文" not in caplog.text and "复核" not in caplog.text
    assert runtime.generate.call_count == 2
    audible_tail.assert_called_once()


@pytest.mark.parametrize(("covered", "uncovered", "confirmed"), [
    (210.25, 600.001, True), (210.25, 600.002, False),
    (180.0, 20.0, False), (209.99, 20.0, False), (210.0, 20.0, True),
])
def test_only_a_bounded_tail_and_distinct_start_allow_confirmation(
    runtime: Runtime, audible_tail: MagicMock, covered: float, uncovered: float, confirmed: bool,
) -> None:
    duration = covered + uncovered
    runtime.set_duration(duration)
    runtime.generate.side_effect = [
        _result((0.0, covered, "S01", "原文。")), _result((0.0, 180.0, "S06", "复核。")),
    ]
    if confirmed:
        assert _run(runtime)["text"] == "原文。"
    else:
        with pytest.raises(TranscriptionOutputError) as error:
            _run(runtime)
        assert str(error.value) == TAIL_ERROR
    assert runtime.generate.call_count == (2 if confirmed else 1)
    assert audible_tail.call_args.args[2:] == (max(0.0, covered - 180.0), duration)


def test_silence_after_the_last_sound_does_not_count_toward_the_length_limit(
    runtime: Runtime, audible_tail: MagicMock,
) -> None:
    runtime.set_duration(841.0)
    runtime.generate.side_effect = [
        _result((0.0, 240.0, "S01", "原文。")), _result((0.0, 180.0, "S06", "复核。")),
    ]
    audible_tail.side_effect = None
    audible_tail.return_value = DecodedAudioTail(781.0, 200.0)
    assert _run(runtime)["text"] == "原文。"
    assert runtime.generate.call_count == 2


def test_the_length_limit_uses_the_decoded_audio_not_the_probed_duration(
    runtime: Runtime, audible_tail: MagicMock,
) -> None:
    runtime.set_duration(840.0)
    runtime.generate.return_value = _result((0.0, 240.0, "S01", "原文。"))
    audible_tail.side_effect = None
    audible_tail.return_value = DecodedAudioTail(781.0, 780.9)
    with pytest.raises(TranscriptionOutputError):
        _run(runtime)
    runtime.generate.assert_called_once()


def test_the_confirmation_length_limit_does_not_reject_silence(
    runtime: Runtime, audible_tail: MagicMock,
) -> None:
    runtime.set_duration(801.0)
    runtime.generate.return_value = _result((0.0, 200.0, "S01", "原文。"))
    audible_tail.side_effect = None
    audible_tail.return_value = DecodedAudioTail(781.0, 179.0)
    assert _run(runtime)["text"] == "原文。"
    runtime.generate.assert_called_once()


@pytest.mark.parametrize("fault", ["label", "tokens", "raw", "order", "bounds"])
@pytest.mark.parametrize("pass_number", [1, 2])
def test_both_passes_enforce_all_other_output_rules(
    runtime: Runtime, audible_tail: MagicMock, fault: str, pass_number: int,
) -> None:
    runtime.set_duration(260.0)
    end = 240.0 if pass_number == 1 else 180.0
    bad = _result(
        (160.0, end, "X" if fault == "label" else "S02", "损坏。"),
        tokens=32768 if fault == "tokens" else 20,
    )
    if fault == "raw":
        bad.text = bad.text.replace("损坏", "错误")
    if fault == "order":
        bad = _result((160.0, end, "S02", "损坏。"), (159.0, end, "S03", "错误。"))
    if fault == "bounds":
        bad = _result((160.0, 261.0 if pass_number == 1 else 201.0, "S02", "损坏。"))
    responses = [bad] if pass_number == 1 else [_result((0.0, 240.0, "S01", "原文。")), bad]
    runtime.generate.side_effect = responses
    with pytest.raises(TranscriptionOutputError) as error:
        _run(runtime)
    first_errors = {
        "label": "valid speaker label", "tokens": "token budget", "raw": "segments disagree",
        "order": "unordered timestamps", "bounds": "out-of-bounds segment",
    }
    if pass_number == 1:
        assert first_errors[fault] in str(error.value)
        audible_tail.assert_not_called()
    else:
        assert str(error.value) == TAIL_ERROR
        audible_tail.assert_called_once()
    assert runtime.generate.call_count == pass_number


def test_confirmation_allows_the_mandarin_step_back(runtime: Runtime, audible_tail: MagicMock) -> None:
    runtime.set_duration(260.0)
    runtime.generate.side_effect = [
        _result((0.0, 240.0, "S01", "原文。")),
        _result((160.0, 170.0, "S01", "复核。"), (159.5, 180.0, "S02", "复核。")),
    ]
    assert _run(runtime)["text"] == "原文。"
    assert runtime.generate.call_count == 2


@pytest.mark.parametrize("decoded", [b"RIFF broken header", b"", None])
def test_an_unreadable_clip_rejects_the_tail(runtime: Runtime, tmp_path: Path, decoded: bytes | None) -> None:
    """A bad header, an empty file and a missing file: wave.Error, EOFError and OSError."""
    def decode(command: list[str], **_: object) -> None:
        if decoded is not None:
            Path(command[-1]).write_bytes(decoded)

    runtime.set_duration(22.0)
    with patch.object(audio_chunking, "_run_media_tool", side_effect=decode), pytest.raises(
        TranscriptionOutputError,
    ) as error:
        _run(runtime, audio=str(tmp_path / "recording.wav"))
    assert str(error.value) == TAIL_ERROR
    runtime.generate.assert_called_once()


def test_decode_failure_rejects_the_tail_and_cleans_up(runtime: Runtime, tmp_path: Path) -> None:
    source = tmp_path / "broken.wav"
    source.write_bytes(b"invalid audio")
    runtime.set_duration(22.0)
    with pytest.raises(TranscriptionOutputError) as error:
        _run(runtime, audio=str(source))
    assert str(error.value) == TAIL_ERROR
    assert isinstance(error.value.__cause__, subprocess.CalledProcessError)
    runtime.generate.assert_called_once()
    assert not Path(runtime.generate.call_args.kwargs["output_path"]).parent.exists()


def test_a_damaged_recording_is_not_taken_for_silence(runtime: Runtime, tmp_path: Path) -> None:
    """ffmpeg reads this file up to the damage. Without -xerror it would report success."""
    source = tmp_path / "damaged.wav"
    _write_wav(source, 22.0, samples=((1.5, 2000),))
    with source.open("r+b") as audio:
        audio.truncate(source.stat().st_size - 201)
    runtime.set_duration(22.0)
    with pytest.raises(TranscriptionOutputError) as error:
        _run(runtime, audio=str(source))
    assert str(error.value) == TAIL_ERROR
    runtime.generate.assert_called_once()


@pytest.mark.parametrize(("bytes_on_disk", "message"), [(0, "no samples"), (1, "truncated WAV"), (2, "truncated WAV")])
def test_unusable_decoded_wav_rejects_the_tail(
    runtime: Runtime, tmp_path: Path, bytes_on_disk: int, message: str,
) -> None:
    runtime.set_duration(22.0)

    def decode(command: list[str], **_: object) -> None:
        clip = Path(command[-1])
        _write_wav(clip, 1.0 if bytes_on_disk else 0.0)
        if bytes_on_disk:
            with clip.open("r+b") as audio:
                audio.truncate(clip.stat().st_size - SAMPLE_RATE * 2 + bytes_on_disk)

    with patch.object(audio_chunking, "_run_media_tool", side_effect=decode), pytest.raises(
        TranscriptionOutputError,
    ) as error:
        _run(runtime, audio=str(tmp_path / "recording.wav"))
    assert str(error.value) == TAIL_ERROR
    assert message in str(error.value.__cause__)
    runtime.generate.assert_called_once()
    assert not Path(runtime.generate.call_args.kwargs["output_path"]).parent.exists()


def test_confirmation_inference_failure_cleans_up(runtime: Runtime, audible_tail: MagicMock) -> None:
    runtime.set_duration(260.0)
    runtime.generate.side_effect = [_result((0.0, 240.0, "S01", "原文。")), RuntimeError("inference failed")]
    with pytest.raises(RuntimeError, match="inference failed"):
        _run(runtime)
    assert runtime.generate.call_count == 2
    audible_tail.assert_called_once()


def test_both_passes_run_under_the_same_worker_alarm(runtime: Runtime, audible_tail: MagicMock) -> None:
    def generate(**_: object) -> SimpleNamespace:
        assert timer.call_args_list == [((signal.ITIMER_REAL, 900.0), {})]
        end = 240.0 if runtime.generate.call_count == 1 else 180.0
        return _result((0.0, end, "S01", "原文。"))

    runtime.set_duration(260.0)
    runtime.generate.side_effect = generate
    job = model_worker.WorkerJob("job", "recording.wav", {"language": "zh", "duration_seconds": 260.0})
    with patch("src.workers.model_worker.signal.setitimer") as timer:
        model_worker._transcribe_with_deadline(runtime.engine, job, MOSS_MODEL_ID)
    assert runtime.generate.call_count == 2
    audible_tail.assert_called_once()
    assert timer.call_args_list == [((signal.ITIMER_REAL, 900.0), {}), ((signal.ITIMER_REAL, 0), {})]


@pytest.mark.parametrize(("params", "expected"), [
    ({"language": "en"}, 900.0),
    ({"language": "en", "duration_seconds": 1800.0}, 900.0),
    ({"language": "zh", "duration_seconds": 60.0}, 900.0),
    ({"language": "zh", "duration_seconds": 3069.2}, 3069.2),
    ({"language": "en", "duration_seconds": 1800.001}, 1800.001),
    ({"language": "en", "duration_seconds": 18000.0}, 5700.0),
    ({"language": "zh", "duration_seconds": 18000.0}, 5700.0),
])
def test_deadline_grows_for_mandarin_and_split_english(params: dict[str, object], expected: float) -> None:
    with patch("src.workers.model_worker.signal.setitimer") as timer:
        with model_worker._inference_deadline(MOSS_MODEL_ID, params):
            pass
    assert timer.call_args_list[0].args == (signal.ITIMER_REAL, expected)


@pytest.mark.parametrize("duration", [None, True, "60", 0.0, -1.0, float("nan"), float("inf")])
def test_mandarin_job_without_a_valid_duration_fails(duration: object) -> None:
    jobs: Queue[model_worker.WorkerJob | None] = Queue()
    jobs.put(model_worker.WorkerJob("job", "recording.wav", {"language": "zh", "duration_seconds": duration}))
    jobs.put(None)
    results: Queue[tuple[object, ...]] = Queue()
    engine = MagicMock()
    with patch.object(model_worker, "create_engine", return_value=engine), pytest.raises(SystemExit):
        model_worker._run_worker(jobs, results, "mlx", MOSS_MODEL_ID, 0)  # type: ignore[arg-type]
    assert results.get_nowait() == ("READY", None)
    assert results.get_nowait()[:3] == ("ERROR", "job", "internal")
    engine.transcribe_file.assert_not_called()


@pytest.mark.parametrize(("duration", "returncode"), [(0.05, -signal.SIGALRM), (5.0, 0)])
def test_real_alarm_follows_the_job_duration(duration: float, returncode: int) -> None:
    script = f"""
import time
from queue import Queue
from unittest.mock import Mock, patch
from src.workers import model_worker

model_worker.model_registry.MOSS_INFERENCE_TIMEOUT_SECONDS = 0.05
jobs = Queue()
jobs.put(model_worker.WorkerJob("job", "a.wav", {{"language": "zh", "duration_seconds": {duration}}}))
jobs.put(None)
engine = Mock()
engine.transcribe_file.side_effect = lambda *args, **kwargs: time.sleep(0.4)
with patch.object(model_worker, "create_engine", return_value=engine), patch.object(model_worker, "LOG_FILE", None):
    model_worker.run_worker(jobs, Queue(), "mlx", model_worker.MOSS_MODEL_ID, 0)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=10)
    assert result.returncode == returncode, result.stderr.decode()


def test_one_worker_serves_english_mandarin_english(runtime: Runtime) -> None:
    limits: list[int] = []

    def generate(**_: object) -> SimpleNamespace:
        limits.append(runtime.mlx.limit)
        return GOOD

    runtime.generate.side_effect = generate
    jobs: Queue[model_worker.WorkerJob | None] = Queue()
    for uid, language in (("1", "en"), ("2", "zh"), ("3", "en")):
        jobs.put(model_worker.WorkerJob(
            uid, "recording.wav", {"language": language, "output_format": "json", "duration_seconds": 2.0},
        ))
    jobs.put(None)
    results: Queue[tuple[object, ...]] = Queue()
    with patch.object(model_worker, "create_engine", return_value=runtime.engine), pytest.raises(SystemExit):
        model_worker._run_worker(jobs, results, "mlx", MOSS_MODEL_ID, 0)  # type: ignore[arg-type]
    messages = [results.get_nowait() for _ in range(4)]
    assert [message[0] for message in messages] == ["READY", "RESULT", "RESULT", "RESULT"]
    first, mandarin, last = (message[2] for message in messages[1:])
    assert first == last
    assert isinstance(mandarin, dict) and mandarin["language"] == "zh"
    assert limits == [DEFAULT_LIMIT, GIB, DEFAULT_LIMIT]
    assert runtime.mlx.limit == DEFAULT_LIMIT
