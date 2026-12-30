"""Exercise split MOSS through the engine with synthetic model results."""

import itertools
import math
import os
import random
import signal
import subprocess
import sys
import time
import traceback
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.adapters import audio_chunking, media_probe
from src.adapters.audio_chunking import DecodedAudioTail, cut_pcm_wav, decode_audio_pcm
from src.core import mlx_engine, model_registry
from src.core.base_engine import TranscriptionDurationError, TranscriptionOutputError
from src.core.mlx_engine import MlxAudioEngine
from src.core.model_registry import MOSS_MODEL_ID, moss_policy
from tests.unit.test_moss_mandarin import FakeMlx, _result

_PRIVATE = "synthetic transcript must stay out of logs"
_PARTS = [(0, 1320), (1140, 2460), (2280, 3600)]


def _turns(start: float, *turns: tuple[float, float, str], text: str = _PRIVATE, tokens: int = 20) -> SimpleNamespace:
    return _result(*[(a - start, b - start, label, text) for a, b, label in turns], tokens=tokens)


def _three_runs() -> list[SimpleNamespace]:
    return [
        _turns(0, (0, 1230, "S01"), (1230, 1320, "S02")),
        _turns(1140, (1140, 2460, "S03")),
        _turns(2280, (2280, 3600, "S04")),
    ]


@dataclass
class SplitRuntime:
    engine: MlxAudioEngine
    audio: Path
    mlx: FakeMlx
    decode: MagicMock
    cut: MagicMock
    generate: MagicMock
    duration: float = 3600.0
    shortfall: float = 0.0
    decode_wall: float = 0.0
    probe_wall: float = 0.0
    clock: float = 0.0
    runs: Iterator[SimpleNamespace | Exception] | None = None
    bounds: list[tuple[float, float]] = field(default_factory=list)
    caps: list[int] = field(default_factory=list)

    def probe(self, _audio: str) -> float:
        self.clock += self.probe_wall
        return self.duration

    def decode_pcm(self, audio: str, dest: str, duration: float, limit: float) -> float:
        assert Path(audio) == self.audio
        assert duration == self.duration
        assert limit == 18003.0
        Path(dest).write_bytes(b"decoded audio")
        self.clock += self.decode_wall
        return duration - self.shortfall

    def cut_pcm(self, source: str, dest: str, start: float, end: float) -> float:
        assert Path(source).is_file()
        # The parent cleans the request directory after an alarm. Nothing may lie outside it.
        assert Path(dest).is_relative_to(self.audio.parent) and Path(source).is_relative_to(self.audio.parent)
        assert Path(source).name == ("part.wav" if Path(dest).name == "tail.wav" else "decoded.wav")
        if Path(dest).name == "part.wav":
            assert not list(self.audio.parent.rglob("part.wav"))
            self.bounds.append((start, end))
        Path(dest).write_bytes(b"part audio")
        return round(end - start, 5)

    def infer(self, *, audio: str, output_path: str, max_tokens: int, **options: object) -> SimpleNamespace:
        assert self.mlx.limit == 1 << 30
        assert Path(audio).is_file()
        assert Path(audio).is_relative_to(self.audio.parent) and Path(output_path).is_relative_to(self.audio.parent)
        assert options["temperature"] == 0.0 and options["prefill_step_size"] == 4096
        assert options["format"] == "json" and options["verbose"] is False
        Path(output_path).with_suffix(".json").write_text(_PRIVATE)
        self.caps.append(max_tokens)
        self.clock += 10.0
        if self.runs is not None:
            result = next(self.runs)
            if isinstance(result, Exception):
                raise result
            return result
        start, end = self.bounds[-1]
        return _turns(start, (start, end, "S01"))

    def transcribe(self, language: str = "zh", **options: object) -> dict[str, object]:
        result = self.engine.transcribe_file(str(self.audio), language, output_format="json", **options)
        assert isinstance(result, dict)
        return result


@pytest.fixture
def split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SplitRuntime]:
    audio = tmp_path / "upload.wav"
    audio.touch()
    mlx = FakeMlx()
    with patch.object(mlx_engine, "AudioChunkingService"):
        engine = MlxAudioEngine(MOSS_MODEL_ID)
    engine.model = object()
    runtime = SplitRuntime(engine, audio, mlx, MagicMock(), MagicMock(), MagicMock())
    engine.chunking_service.get_audio_duration.side_effect = runtime.probe
    runtime.decode.side_effect = runtime.decode_pcm
    runtime.cut.side_effect = runtime.cut_pcm
    runtime.generate.side_effect = runtime.infer
    monkeypatch.setattr(mlx_engine, "mx", mlx)
    monkeypatch.setattr(mlx_engine, "decode_audio_pcm", runtime.decode)
    monkeypatch.setattr(mlx_engine, "cut_pcm_wav", runtime.cut)
    monkeypatch.setattr(mlx_engine, "generate_transcription", runtime.generate)
    monkeypatch.setattr(mlx_engine, "time", SimpleNamespace(monotonic=lambda: runtime.clock))
    yield runtime
    assert list(tmp_path.iterdir()) == [audio]
    assert mlx.limit == FakeMlx().limit
    if mlx.calls:
        assert mlx.calls == [f"limit={1 << 30}", "clear", f"limit={FakeMlx().limit}"]


@pytest.mark.parametrize(("duration", "shortfall"), [(3100.001, 0.0), (3600.0, 2.0), (18000.0, 0.0)])
def test_split_uses_one_decode_and_the_sample_duration(split: SplitRuntime, duration: float, shortfall: float) -> None:
    split.duration, split.shortfall = duration, shortfall
    result = split.transcribe()
    assert result["duration"] == duration - shortfall
    assert result["segments"][-1]["end"] == round(duration - shortfall, 3)
    assert result["unlinked_speakers"] == []
    split.decode.assert_called_once()
    assert len(split.bounds) >= 2
    assert len(split.bounds) == split.generate.call_count
    assert split.caps == [32768] * len(split.bounds)
    assert split.generate.call_args.kwargs["prompt"] == mlx_engine._MOSS_MANDARIN_PROMPT


def test_split_never_asks_upstream_to_print_the_transcript(split: SplitRuntime) -> None:
    """`infer` asserts verbose=False on every call. One pass still passes the option through."""
    split.transcribe(verbose=True)
    assert split.generate.call_count == 3


@pytest.mark.parametrize("failure", ["short", "ffmpeg"])
def test_decode_failure_returns_uncovered_tail_before_inference(split: SplitRuntime, failure: str) -> None:
    if failure == "short":
        split.shortfall = 2.001
    else:
        def fail(*args: object) -> float:
            split.decode_pcm(*args)
            raise subprocess.CalledProcessError(1, "ffmpeg", stderr=_PRIVATE)
        split.decode.side_effect = fail
    with pytest.raises(TranscriptionOutputError, match="0–3600.000 s.*tail") as exc:
        split.transcribe()
    assert _PRIVATE not in str(exc.value)
    split.decode.assert_called_once()
    split.generate.assert_not_called()


@pytest.mark.parametrize("language", ["zh", "en"])
def test_a_decode_exactly_two_seconds_short_survives_binary_rounding(
    split: SplitRuntime, monkeypatch: pytest.MonkeyPatch, language: str,
) -> None:
    monkeypatch.setitem(model_registry._MOSS_LANGUAGES, "en", replace(moss_policy("en"), total_seconds=18000))
    split.duration = 4096.006
    split.decode.side_effect = lambda audio, dest, *_: Path(dest).write_bytes(b"decoded") and 65_504_096 / 16000
    assert split.transcribe(language)["duration"] == 4094.006


@pytest.mark.parametrize(("extra", "accepted"), [(2.0, True), (2.001, False)])
def test_decoded_audio_cannot_pass_the_total_limit(split: SplitRuntime, extra: float, accepted: bool) -> None:
    split.duration, split.shortfall = 17999.0, -(1.0 + extra)
    if accepted:
        assert split.transcribe()["duration"] == 18000.0 + extra
    else:
        with pytest.raises(TranscriptionDurationError, match="18000 seconds"):
            split.transcribe()
        split.generate.assert_not_called()


def test_a_tail_that_confirmation_rejects_gets_the_moved_retry(
    split: SplitRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, _, last = _three_runs()
    split.runs = iter([
        first, _turns(1140, (1140, 2420, "S03")), _result((0.0, 200.0, "S03", "confirm")),
        _turns(1123, (1123, 1230, "S01"), (1230, 2460, "S02")), last,
    ])
    monkeypatch.setattr(mlx_engine, "read_pcm_tail", MagicMock(return_value=DecodedAudioTail(220.0, 220.0)))
    assert split.transcribe()["duration"] == 3600.0
    assert split.bounds == [*_PARTS[:2], (1123, 2460), _PARTS[-1]]


def test_an_inference_error_hides_the_upstream_message_from_the_worker_log(split: SplitRuntime) -> None:
    """The worker logs the whole exception chain, and an upstream message can hold transcript text."""
    split.runs = iter([_three_runs()[0], RuntimeError(_PRIVATE)])
    with pytest.raises(RuntimeError) as error:
        split.transcribe()
    assert _PRIVATE not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize("index", [0, 1])
def test_validation_retry_moves_the_correct_bound(split: SplitRuntime, index: int) -> None:
    attempts = [_turns(start, (start, end, "S01")) for start, end in _PARTS]
    start, end = _PARTS[index]
    moved = (start, end - 17) if index == 0 else (start - 17, end)
    attempts[index:index + 1] = [_result(tokens=32768), _turns(moved[0], (*moved, "S01"))]
    split.runs = iter(attempts)
    assert split.transcribe()["duration"] == 3600.0
    assert split.bounds == [*_PARTS[:index + 1], moved, *_PARTS[index + 1:]]


@pytest.mark.parametrize("runtime_error", [False, True])
def test_middle_part_failure_stops_and_cleans_up(
    split: SplitRuntime, caplog: pytest.LogCaptureFixture, runtime_error: bool,
) -> None:
    caplog.set_level("INFO")
    error = RuntimeError(_PRIVATE) if runtime_error else _result(tokens=32768)
    split.runs = iter([_three_runs()[0], error, _result(tokens=32768)])
    if runtime_error:
        with pytest.raises(RuntimeError, match="MOSS part 2 failed"):
            split.transcribe()
        assert split.bounds == _PARTS[:2]
    else:
        with pytest.raises(TranscriptionOutputError, match=r"part 2 \(1123.000–2460.000 s\).*token budget"):
            split.transcribe()
        assert split.bounds == [*_PARTS[:2], (1123, 2460)]
    assert _PRIVATE not in caplog.text
    assert "try=1" in caplog.text and "wall=" in caplog.text and "rejected" in caplog.text


def test_short_replies_on_both_sides_of_the_cut_never_give_an_empty_success(
    split: SplitRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
    split.duration = 3120.0
    split.runs = iter([_turns(0, (1564.0, 1564.4, "S01")), _turns(1470, (1556.0, 1556.4, "S01"))])
    monkeypatch.setattr(mlx_engine, "read_pcm_tail", MagicMock(return_value=DecodedAudioTail(1800.0, 0.0)))
    assert [(seg["start"], seg["end"]) for seg in split.transcribe()["segments"]] == [(1556.0, 1556.4), (1564.0, 1564.4)]


def test_an_english_part_with_exactly_thirty_seconds_of_tail_is_accepted(
    split: SplitRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(model_registry._MOSS_LANGUAGES, "en", replace(moss_policy("en"), total_seconds=18000))
    assert 80.01 - 50.01 > 30
    split.runs = iter([
        _turns(0, (0, 50.01, "S01")), _turns(1140, (1140, 2460, "S01")), _turns(2280, (2280, 3600, "S01")),
    ])
    monkeypatch.setattr(mlx_engine, "read_pcm_tail", MagicMock(return_value=DecodedAudioTail(1320.0, 80.01)))
    split.transcribe("en")
    assert split.bounds == _PARTS and split.generate.call_count == 3


def test_mandarin_parts_use_the_mandarin_tail_limit_and_cut_the_tail_with_its_context(
    split: SplitRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """20 s of speech after the transcript: English accepts that much, Mandarin has to confirm it."""
    split.runs = iter([
        _turns(0, (0, 1320, "S01")), _turns(1140, (1140, 2440, "S01")),
        _result((0.0, 180.0, "S01", "confirm")), _turns(2280, (2280, 3600, "S01")),
    ])
    monkeypatch.setattr(mlx_engine, "read_pcm_tail", MagicMock(return_value=DecodedAudioTail(200.0, 200.0)))
    split.transcribe()
    assert split.generate.call_count == 4
    [clip] = [call.args for call in split.cut.call_args_list if Path(call.args[1]).name == "tail.wav"]
    assert clip[2:] == (1120.0, 1320.0)


def test_a_rejected_part_never_logs_unexpected_token_metadata(
    split: SplitRuntime, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")
    broken = [_result((0.0, 10.0, "S01", "x")) for _ in range(2)]
    for result in broken:
        result.generation_tokens = _PRIVATE
    split.runs = iter(broken)
    with pytest.raises(TranscriptionOutputError):
        split.transcribe()
    assert "tokens=unknown" in caplog.text and _PRIVATE not in caplog.text


def test_an_absurdly_long_speaker_number_gets_the_moved_retry(split: SplitRuntime) -> None:
    label = "S" + "1" * 4301
    split.runs = iter([
        _turns(0, (0, 1320, label)), _turns(0, (0, 1303, "S01")),
        _turns(1140, (1140, 2460, "S01")), _turns(2280, (2280, 3600, "S01")),
    ])
    assert split.transcribe()["unlinked_speakers"] == []
    assert split.bounds[:2] == [(0, 1320), (0, 1303)]


@pytest.mark.parametrize(("last_sample", "confirm"), [(200.0, False), (220.0, True)])
def test_english_split_uses_english_tail_and_confirmation_rules(
    split: SplitRuntime, monkeypatch: pytest.MonkeyPatch, last_sample: float, confirm: bool,
) -> None:
    monkeypatch.setitem(model_registry._MOSS_LANGUAGES, "en", replace(moss_policy("en"), total_seconds=18000))
    first = _turns(0, (0, 1320, "S01"))
    middle = _turns(1140, (1140, 2420, "S03"))
    last = _turns(2280, (2280, 3600, "S04"))
    confirmation = [_result((0.0, 180.0, "S03", "confirm"))] if confirm else []
    split.runs = iter([first, middle, *confirmation, last])
    read_tail = MagicMock(return_value=DecodedAudioTail(220.0, last_sample))
    monkeypatch.setattr(mlx_engine, "read_pcm_tail", read_tail)
    assert split.transcribe("en")["language"] == "en"
    assert split.generate.call_count == (4 if confirm else 3)
    assert split.generate.call_args.kwargs["prompt"] == mlx_engine._MOSS_ENGLISH_PROMPT
    read_tail.assert_called_once()


def test_an_english_confirmation_with_a_time_step_back_is_rejected(
    split: SplitRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mandarin rules would accept a step back of 0.1 s, and the moved retry would not run."""
    monkeypatch.setitem(model_registry._MOSS_LANGUAGES, "en", replace(moss_policy("en"), total_seconds=18000))
    split.runs = iter([
        _turns(0, (0, 1320, "S01")), _turns(1140, (1140, 2420, "S01")),
        _result((179.0, 179.5, "S01", "a"), (178.9, 180.0, "S01", "b")),
        _turns(1123, (1123, 2460, "S01")), _turns(2280, (2280, 3600, "S01")),
    ])
    monkeypatch.setattr(mlx_engine, "read_pcm_tail", MagicMock(return_value=DecodedAudioTail(220.0, 220.0)))
    split.transcribe("en")
    assert split.bounds == [*_PARTS[:2], (1123, 2460), _PARTS[-1]]


def test_english_split_keeps_a_following_part_when_decode_crosses_the_threshold(
    split: SplitRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(model_registry._MOSS_LANGUAGES, "en", replace(moss_policy("en"), total_seconds=18000))
    split.duration = 1800.001
    split.shortfall = 2.0
    assert split.transcribe("en")["duration"] == pytest.approx(1798.001)
    assert len(split.bounds) == 2


def test_a_part_cut_from_a_truncated_wav_is_an_error(tmp_path: Path) -> None:
    source = tmp_path / "decoded.wav"
    with wave.open(str(source), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", ""))
        output.writeframes(bytes(2 * 20))
    source.write_bytes(source.read_bytes()[:-10])
    with pytest.raises(RuntimeError, match="truncated WAV"):
        cut_pcm_wav(str(source), str(tmp_path / "part.wav"), 0.0, 20 / 16000)


@pytest.fixture
def tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], Path]:
    """Put a shell script in the place of ffmpeg. It records its process id first."""
    def install(script: str) -> Path:
        path, pid = tmp_path / "ffmpeg", tmp_path / "pid"
        path.write_text(f'#!/bin/sh\necho $$ > "{pid}.new"\nmv "{pid}.new" "{pid}"\n{script}\n')
        path.chmod(0o755)
        monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
        return pid
    return install


def _is_running(pid: int) -> bool:
    result = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False)
    # Without output, ps says "not found" with 1 and no message. Anything else is a failed check, not an ended process.
    assert result.stdout.strip() or (result.returncode == 1 and not result.stderr.strip()), result
    return bool(result.stdout.strip()) and "Z" not in result.stdout


def _wait_until_gone(pid: int) -> bool:
    deadline = time.monotonic() + 5
    while _is_running(pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    if _is_running(pid):
        os.kill(pid, signal.SIGKILL)
        return False
    return True


def test_pcm_decode_and_sample_cut_keep_every_sample(tmp_path: Path, tool: Callable[[str], Path]) -> None:
    tool(f"""printf '%s\\n' "$*" > "{tmp_path / 'arguments'}"; for n in 0 1 2 3 4 5 6 7 8 9; do printf "$n\\000"; done""")
    decoded, part = (str(tmp_path / name) for name in ["decoded.wav", "part.wav"])
    assert decode_audio_pcm("source.m4a", decoded, 3600.0, 18003.0) == 10 / 16000
    assert (tmp_path / "arguments").read_text().split() == [
        "-v", "error", "-xerror", "-i", "source.m4a",
        "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1",
    ]
    assert math.isclose(cut_pcm_wav(decoded, part, 3 / 16000, 9 / 16000), 6 / 16000)
    with wave.open(part, "rb") as output:
        assert output.getparams()[:4] == (1, 2, 16000, 6)
        assert output.readframes(10)[::2] == b"345678"


def test_decode_stops_at_the_limit_and_ends_the_tool(tmp_path: Path, tool: Callable[[str], Path]) -> None:
    """A header can claim less than the file holds. Neither the disk nor the tool may run on."""
    pid = tool("exec cat /dev/zero")
    decoded = tmp_path / "decoded.wav"
    assert decode_audio_pcm("source.m4a", str(decoded), 3600.0, 90.0) == 90.0
    assert decoded.stat().st_size == 90 * 32000 + 44
    assert not _is_running(int(pid.read_text()))


@pytest.mark.parametrize(("script", "error"), [
    ("exit 0", RuntimeError), ("printf abc", RuntimeError), ("printf abcd; exit 3", subprocess.CalledProcessError),
])
def test_decode_rejects_no_or_broken_output(
    tmp_path: Path, tool: Callable[[str], Path], script: str, error: type[Exception],
) -> None:
    tool(script)
    with pytest.raises(error):
        decode_audio_pcm("source.m4a", str(tmp_path / "decoded.wav"), 3600.0, 90.0)


def test_a_missing_tool_is_a_decode_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        decode_audio_pcm("source.m4a", str(tmp_path / "decoded.wav"), 3600.0, 90.0)


@pytest.mark.parametrize("script", ["exec sleep 30", "exec 1>&-; exec sleep 30"])
def test_decode_has_a_timeout(
    tmp_path: Path, tool: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch, script: str,
) -> None:
    """Also when the tool closes its output and then hangs."""
    pid = tool(script)
    monkeypatch.setattr(audio_chunking, "_ffmpeg_timeout", lambda _: 0.5)
    started = time.monotonic()
    with pytest.raises(media_probe.AudioToolTimeoutError, match="timed out after 0.5 s for source.m4a"):
        decode_audio_pcm("source.m4a", str(tmp_path / "decoded.wav"), 3600.0, 90.0)
    assert time.monotonic() - started < 10
    assert not _is_running(int(pid.read_text()))


@pytest.mark.parametrize("end", ["SIGTERM", "SIGKILL", "SIGALRM"])
def test_the_tool_ends_with_the_worker(tmp_path: Path, tool: Callable[[str], Path], end: str) -> None:
    """A model switch, a forced stop and the job alarm end the worker without running any Python code."""
    pid_file = tool("exec cat /dev/zero")
    code = f"""
import signal
from src.adapters.audio_chunking import decode_audio_pcm
if {end!r} == "SIGALRM":
    signal.setitimer(signal.ITIMER_REAL, 1.0)
decode_audio_pcm("in.m4a", {str(tmp_path / "out.wav")!r}, 3600.0, 60000.0)
"""
    # The file would reach 1.9 GB. A paced reader keeps it small.
    pace = "import time\nimport src.adapters.audio_chunking as a\na._PIPE_READ_BYTES = 4096\nreal = a.wave.Wave_write.writeframesraw\ndef slow(self, data):\n    time.sleep(0.01)\n    real(self, data)\na.wave.Wave_write.writeframesraw = slow\n"
    worker = subprocess.Popen([sys.executable, "-c", pace + code])
    try:
        deadline = time.monotonic() + 20
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        if end != "SIGALRM":
            worker.send_signal(getattr(signal, end))
        assert worker.wait(timeout=20) == -getattr(signal, end)
        assert _wait_until_gone(int(pid_file.read_text()))
    finally:
        worker.kill()
        worker.wait()


_TICKS = 10  # The random recordings use times in tenths of a second, so every check is exact.
_TICKS_PER_LETTER = 3
_Turn = tuple[int, int, int, int]  # start, end, person, first letter


def _random_recording(rng: random.Random, length: int) -> list[_Turn]:
    """Turns of two people: long ones, runs of short ones, pauses or none, and a third person under them."""
    turns: list[_Turn] = []
    now = person = letter = 0
    while now < length:
        run, longest = (rng.randint(5, 14), 15) if rng.random() < 0.3 else (1, rng.choice([30, 120, 400]))
        for _ in range(run):
            stop = min(length, now + rng.randint(6, longest))
            for who, a, b in [(person, now, stop), (2, now + 2, stop - 2)][:1 + (rng.random() < 0.2)]:
                if b - a >= _TICKS_PER_LETTER:
                    turns.append((a, b, who, letter))
                    letter += (b - a) // _TICKS_PER_LETTER + 1
            now = stop + rng.choice([0, 0, 2, 5, 12])
            person = rng.randint(0, 1)
    return turns


def _letters(turn: _Turn, start: int, end: int) -> str:
    """One letter for every 0.3 s of a turn. No letter comes twice in 18,000 of them."""
    first, last = (start - turn[0]) // _TICKS_PER_LETTER, (end - 1 - turn[0]) // _TICKS_PER_LETTER
    return "".join(chr(0x4E00 + (turn[3] + n) % 18000) for n in range(first, last + 1))


def _heard(rng: random.Random, turns: list[_Turn], start: int, end: int) -> list[tuple[int, int, str, str]]:
    """One model output: it may miss a stretch, one voice or single turns, and divides turns at will."""
    miss_from = rng.randint(start, end) if rng.random() < 0.6 else end
    miss_to, mute = miss_from + rng.randint(5, 250), rng.choice([None, 0, 1])
    segments = [(start, start + 1, "S01", "a"), (end - 1, end, "S01", "z")]
    for turn in turns:
        a, b = max(turn[0], start), min(turn[1], end)
        missed = miss_from <= a < miss_to and mute in (None, turn[2])
        if b - a < 3 or missed or rng.random() < (0.3 if turn[2] == 2 else 0.02):
            continue
        points = [a, *([rng.randint(a + 1, b - 1)] if rng.random() < 0.3 else []), b]
        segments += [(x, y, f"S{turn[2] + 1:02}", _letters(turn, x, y)) for x, y in itertools.pairwise(points)]
    return sorted(segments)


@pytest.mark.parametrize("batch", range(4))
def test_random_recordings_keep_what_the_first_transcripts_have(split: SplitRuntime, batch: int) -> None:
    """The rule in SPEC-020, section 3, step 7, checked with letters and tenths of a second, not with the join code."""
    for seed in range(batch * 60, batch * 60 + 60):
        rng = random.Random(seed)
        split.duration = rng.choice([3120.0, 3600.0, 5460.0])
        length = round(split.duration * _TICKS)
        turns = _random_recording(rng, length)
        outputs = [
            _heard(rng, turns, round(a * _TICKS), round(b * _TICKS))
            for a, b in mlx_engine.plan(split.duration, at_least_two=True)
        ]
        split.runs = iter([
            _result(*[((a - part[0][0]) / _TICKS, (b - part[0][0]) / _TICKS, label, text) for a, b, label, text in part])
            for part in outputs
        ])
        split.mlx.calls.clear()
        segments = split.transcribe()["segments"]
        assert segments == sorted(segments, key=lambda seg: seg["start"])

        first = [segment for part in outputs for segment in part]
        heard, kept = bytearray(length), bytearray(length)
        for marks, spans in (
            (heard, [(a, b) for a, b, _, _ in first]),
            (kept, [(round(seg["start"] * _TICKS), round(seg["end"] * _TICKS)) for seg in segments]),
        ):
            for a, b in spans:
                marks[a:b] = b"\1" * (b - a)
        stretches = bytes(a and not b or 2 * b for a, b in zip(heard, kept, strict=True)).split(b"\2")
        assert max(run.count(1) for run in stretches) <= 2 * _TICKS, f"seed {seed}: a stretch"
        returned = {char for seg in segments for char in seg["text"]}
        for a, b, _, text in first:
            assert kept[a:b].count(0) <= (b - a) / 2, f"seed {seed}: time of a segment"
            assert sum(char not in returned for char in text) <= len(text) / 2, f"seed {seed}: text of a segment"
