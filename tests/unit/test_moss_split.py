"""Exercise split MOSS through the engine with synthetic model results."""

import itertools
import math
import os
import random
import signal
import subprocess
import sys
import threading
import time
import traceback
import wave
from collections.abc import Iterator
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


def _marked_runs() -> list[SimpleNamespace]:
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
    first, _, last = _marked_runs()
    split.runs = iter([
        first, _turns(1140, (1140, 2420, "S03")), _result((0.0, 200.0, "S03", "confirm")),
        _turns(1123, (1123, 1230, "S01"), (1230, 2460, "S02")), last,
    ])
    monkeypatch.setattr(mlx_engine, "read_pcm_tail", MagicMock(return_value=DecodedAudioTail(220.0, 220.0)))
    assert split.transcribe()["duration"] == 3600.0
    assert split.bounds == [*_PARTS[:2], (1123, 2460), _PARTS[-1]]


def test_two_marked_parts_are_both_repeated_and_kept(split: SplitRuntime) -> None:
    split.duration = 5460.0
    parts = mlx_engine.plan(5460.0)
    assert len(parts) == 4
    (_, e0), (s1, e1), (s2, e2), (s3, e3) = parts
    a, b = s1 + 90, s3 + 90
    split.runs = iter([
        _turns(0, (0, a, "S01"), (a, e0, "S02")),
        _turns(s1, (s1, e1, "S01")),
        _turns(s2, (s2, b, "S01"), (b, e2, "S02")),
        _turns(s3, (s3, e3, "S01")),
        _turns(s1 - 17, (s1 - 17, a, "S01"), (a, e1, "S02"), text="second repeated"),
        _turns(s3 - 17, (s3 - 17, b, "S01"), (b, e3, "S02"), text="fourth repeated"),
    ])
    result = split.transcribe()
    assert split.bounds[4:] == [(s1 - 17, e1), (s3 - 17, e3)]
    assert "second repeated" in result["text"] and "fourth repeated" in result["text"]


def test_an_inference_error_hides_the_upstream_message_from_the_worker_log(split: SplitRuntime) -> None:
    """The worker logs the whole exception chain, and an upstream message can hold transcript text."""
    split.runs = iter([_marked_runs()[0], RuntimeError(_PRIVATE)])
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
    split.runs = iter([_marked_runs()[0], error, _result(tokens=32768)])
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


def test_a_repeat_that_drops_a_sentence_is_not_kept(split: SplitRuntime, caplog: pytest.LogCaptureFixture) -> None:
    """The case from review round 4. New speech elsewhere must not hide the lost sentence."""
    caplog.set_level("INFO")
    first, _, last = _marked_runs()
    middle = _turns(1140, (1140, 1900, "S03"), (1900, 1903, "S03"), (1950, 2460, "S03"))
    repeat = _turns(
        1123, (1123, 1230, "S01"), (1230, 1900, "S02"), (1903, 2460, "S02"), text="repeat result",
    )
    split.runs = iter([first, middle, last, repeat])
    result = split.transcribe()
    assert "repeat result" not in result["text"]
    assert "MOSS repeat part 2 failed (_MossPartRejected)" in caplog.text
    assert "MOSS join check: lost speech=3.00 s" in caplog.text


def test_a_marked_first_part_is_repeated_with_an_earlier_end(split: SplitRuntime) -> None:
    split.runs = iter([
        _turns(0, (0, 1320, "S01")),
        _turns(1140, (1140, 1230, "S01"), (1230, 2460, "S02")),
        _turns(2280, (2280, 3600, "S01")),
        _turns(0, (0, 1230, "S01"), (1230, 1303, "S02"), text="repeat result"),
    ])
    result = split.transcribe()
    assert split.bounds == [*_PARTS, (0, 1303)]
    assert "repeat result" in result["text"] and result["unlinked_speakers"] == []


@pytest.mark.parametrize("step", ["join", "lost_seconds"])
@pytest.mark.parametrize("error", [ValueError(_PRIVATE), MemoryError(_PRIVATE)])
def test_a_failed_join_or_check_of_the_repeat_keeps_the_first_result(
    split: SplitRuntime, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, step: str, error: Exception,
) -> None:
    caplog.set_level("INFO")
    split.runs = iter([*_marked_runs(), _corrected()])
    real, calls = getattr(mlx_engine, step), []

    def fail_second(*args: object) -> object:
        calls.append(step)
        if len(calls) == 2:
            raise error
        return real(*args)

    monkeypatch.setattr(mlx_engine, step, fail_second)
    result = split.transcribe()
    assert len(calls) == 2
    assert result["duration"] == 3600.0 and "repeat result" not in result["text"]
    assert f"MOSS repeat part 2 failed ({type(error).__name__})" in caplog.text and _PRIVATE not in caplog.text


def test_short_replies_on_both_sides_of_the_cut_never_give_an_empty_success(
    split: SplitRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
    split.duration = 3120.0
    split.runs = iter([_turns(0, (1564.0, 1564.4, "S01")), _turns(1470, (1556.0, 1556.4, "S01"))])
    monkeypatch.setattr(mlx_engine, "read_pcm_tail", MagicMock(return_value=DecodedAudioTail(1800.0, 0.0)))
    assert [(seg["start"], seg["end"]) for seg in split.transcribe()["segments"]] == [(1556.0, 1556.4), (1564.0, 1564.4)]

    split.bounds.clear()
    split.mlx.calls.clear()
    split.runs = iter([_turns(0, (1564.0, 1564.4, "S01")), _turns(1470, (1556.0, 1556.4, "S01"))])
    real = mlx_engine.join
    monkeypatch.setattr(mlx_engine, "join", lambda parts: replace(real(parts), segments=[]))
    with pytest.raises(TranscriptionOutputError, match="join lost"):
        split.transcribe()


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


def test_a_join_that_loses_speech_is_an_explicit_error(split: SplitRuntime, monkeypatch: pytest.MonkeyPatch) -> None:
    real = mlx_engine.join

    def broken(parts: list[mlx_engine.Part]) -> mlx_engine.Joined:
        joined = real(parts)
        return replace(joined, segments=joined.segments[1:])

    monkeypatch.setattr(mlx_engine, "join", broken)
    with pytest.raises(TranscriptionOutputError, match=r"join lost [0-9.]+ s of speech"):
        split.transcribe()


def test_the_repeat_budget_uses_the_wall_time_of_the_marked_part(split: SplitRuntime) -> None:
    infer, walls = split.infer, iter([0.0, 90.0, 0.0])

    def slow(**options: object) -> SimpleNamespace:
        split.clock += next(walls)
        return infer(**options)

    split.generate.side_effect = slow
    # 3,600 s in all. Part 2 took 100 s, so its repeat needs 360 s, and only 300 s are left.
    split.decode_wall = 3600.0 - 120.0 - 300.0
    split.runs = iter(_marked_runs())
    split.transcribe()
    assert split.generate.call_count == 3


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


def test_an_absurdly_long_speaker_number_gets_the_moved_retry(split: SplitRuntime) -> None:
    label = "S" + "1" * 4301
    split.runs = iter([
        _turns(0, (0, 1320, label)), _turns(0, (0, 1303, "S01")),
        _turns(1140, (1140, 2460, "S01")), _turns(2280, (2280, 3600, "S01")),
    ])
    assert split.transcribe()["unlinked_speakers"] == []
    assert split.bounds[:2] == [(0, 1320), (0, 1303)]


def test_ending_the_worker_during_the_decode_also_ends_ffmpeg(tmp_path: Path) -> None:
    """A model switch ends the worker with SIGTERM. A real child process stands in for ffmpeg."""
    pid_file, tool = tmp_path / "pid", tmp_path / "ffmpeg"
    tool.write_text(f'#!/bin/sh\necho $$ > "{pid_file}.new"\nmv "{pid_file}.new" "{pid_file}"\nexec sleep 30\n')
    tool.chmod(0o755)
    code = "from src.adapters.audio_chunking import decode_audio_pcm; decode_audio_pcm('in.m4a', 'out.wav', 3600.0, 18003.0)"
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    worker = subprocess.Popen([sys.executable, "-c", code], env=env)
    pid = 0
    try:
        deadline = time.monotonic() + 20
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        pid = int(pid_file.read_text())
        worker.terminate()
        assert worker.wait(timeout=5) == 128 + signal.SIGTERM
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        pid = 0
    finally:
        worker.kill()
        worker.wait()
        if pid:
            os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("threads", [0, 1])
def test_sigterm_while_the_tool_starts_still_ends_it(tmp_path: Path, threads: int) -> None:
    """The signal arrives after the tool exists and before the caller can wait for it.

    The worker has queue threads, so the system may deliver the signal to one of them.
    """
    code = f"""
import os, pathlib, signal, subprocess, threading, time
from src.adapters import media_probe
for _ in range({threads}):
    threading.Thread(target=time.sleep, args=(20,), daemon=True).start()
real = subprocess.Popen.__init__
def start(self, *args, **kwargs):
    real(self, *args, **kwargs)
    pathlib.Path({str(tmp_path / 'pid')!r}).write_text(str(self.pid))
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(0.05)
subprocess.Popen.__init__ = start
media_probe._run_media_tool(["sleep", "30"], step="Test", timeout=30, end_with_process=True)
"""
    worker = subprocess.run([sys.executable, "-c", code], timeout=20, check=False)
    pid = int((tmp_path / "pid").read_text())
    try:
        assert worker.returncode == 128 + signal.SIGTERM
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    except BaseException:
        subprocess.run(["kill", "-9", str(pid)], check=False)
        raise


def test_only_the_split_decode_accepts_raw_bytes_in_a_tool_error() -> None:
    """Other models keep today's behavior for the same file."""
    command = ["sh", "-c", "printf '\\377' >&2; exit 3"]
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(subprocess.CalledProcessError) as error:
        media_probe._run_media_tool(command, step="Test", timeout=20, end_with_process=True)
    assert error.value.returncode == 3 and error.value.stderr == "\ufffd"
    assert signal.getsignal(signal.SIGTERM) == before
    with pytest.raises(UnicodeDecodeError):
        media_probe._run_media_tool(command, step="Test", timeout=20)


def test_a_tool_that_ends_with_the_process_still_has_a_timeout(tmp_path: Path) -> None:
    started = time.monotonic()
    with pytest.raises(media_probe.AudioToolTimeoutError, match="timed out after 0.2 s"):
        media_probe._run_media_tool(["sleep", "30"], step="Test", timeout=0.2, end_with_process=True)
    assert time.monotonic() - started < 10


def _corrected(*, text: str = "repeat result", tokens: int = 20, end: float = 2460) -> SimpleNamespace:
    return _turns(1123, (1123, 1230, "S01"), (1230, end, "S02"), text=text, tokens=tokens)


@pytest.mark.parametrize(("outcome", "log_word"), [
    ("kept", "kept"), ("still marked", "dropped"), ("new mark", "dropped"),
    ("validation", "failed"), ("exception", "failed"), ("cap", "failed"), ("cut", "failed"),
])
def test_optional_repeat_never_replaces_a_result_with_an_invalid_one(
    split: SplitRuntime, caplog: pytest.LogCaptureFixture, outcome: str, log_word: str,
) -> None:
    caplog.set_level("INFO")
    turn = "repeat result"
    attempts = {
        "kept": _corrected(),
        "still marked": _turns(1123, (1123, 2460, "S01"), text=turn),
        "new mark": _turns(
            1123, (1123, 1230, "S01"), (1230, 2370, "S02"), (2370, 2460, "S01"), text=turn,
        ),
        "validation": _result(tokens=20),
        "exception": RuntimeError(_PRIVATE),
        "cap": _corrected(tokens=30),
    }

    def cut(*args: object) -> float:
        if outcome == "cut" and args[2] == 1123:
            raise OSError(_PRIVATE)
        return split.cut_pcm(*args)

    split.cut.side_effect = cut
    initial = _marked_runs()
    initial[1].generation_tokens = 21
    if outcome == "cap":
        attempts[outcome].generation_tokens = 31
    split.runs = iter([*initial, attempts.get(outcome, _corrected())])
    result = split.transcribe()
    assert (turn in result["text"]) == (outcome == "kept")
    assert split.bounds == (_PARTS if outcome == "cut" else [*_PARTS, (1123, 2460)])
    assert split.caps == ([32768] * 3 if outcome == "cut" else [32768] * 3 + [31])
    assert f"MOSS repeat part 2 {log_word}" in caplog.text
    assert "MOSS part 2 1140.000–2460.000 s try=1 tokens=21 wall=10.000 s accepted" in caplog.text
    assert "MOSS join 1 cut=" in caplog.text and "linked=" in caplog.text and "marks=" in caplog.text
    assert _PRIVATE not in caplog.text and turn not in caplog.text


@pytest.mark.parametrize("probe", [0.0, 10.0])
@pytest.mark.parametrize(("elapsed_decode", "repeat"), [(3480, True), (3480.001, False)])
def test_repeat_reserves_three_times_wall_time_plus_sixty_seconds(
    split: SplitRuntime, caplog: pytest.LogCaptureFixture, elapsed_decode: float, repeat: bool, probe: float,
) -> None:
    """The time counts from engine entry, so a slow probe leaves less of it."""
    caplog.set_level("INFO")
    split.probe_wall, split.decode_wall = probe, elapsed_decode - probe
    split.runs = iter([*_marked_runs(), _corrected()])
    result = split.transcribe()
    assert ("repeat result" in result["text"]) == repeat
    assert ("MOSS repeat part 2 skipped: time left=89.999 s needed=90.000 s" in caplog.text) != repeat
    assert split.generate.call_count == (4 if repeat else 3)


def test_a_repeat_that_runs_too_long_is_stopped_and_the_first_result_returned(
    split: SplitRuntime, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Real signal and thread. The first request is lost to an error inside a finalizer, the second works."""
    caplog.set_level("INFO")
    monkeypatch.setattr(mlx_engine, "_MOSS_REPEAT_STOP_INTERVAL_SECONDS", 0.1)
    before, alarm = signal.getsignal(signal.SIGUSR1), signal.getsignal(signal.SIGALRM)
    split.runs = iter(_marked_runs())
    infer = split.infer
    stopped: list[str] = []

    def slow_repeat(**options: object) -> SimpleNamespace:
        if split.generate.call_count < 4:
            return infer(**options)
        for attempt in ("first", "second"):
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    pass
            except RuntimeError:
                stopped.append(attempt)
                if attempt == "second":
                    raise
        raise AssertionError("the repeat was not stopped")

    split.generate.side_effect = slow_repeat
    limits = []
    real = mlx_engine._run_within
    monkeypatch.setattr(mlx_engine, "_run_within", lambda seconds, action: limits.append(seconds) or real(0.1, action))
    result = split.transcribe()
    assert result["duration"] == 3600.0 and stopped == ["first", "second"]
    assert limits == [3600.0 - 30.0 - 60.0]
    assert "MOSS repeat part 2 failed (_MossRepeatTimeoutError)" in caplog.text
    assert (signal.getsignal(signal.SIGUSR1), signal.getsignal(signal.SIGALRM)) == (before, alarm)
    assert not [thread for thread in threading.enumerate() if thread.name == "MossRepeatWatch"]


def test_repeat_never_exceeds_the_normal_token_budget(split: SplitRuntime) -> None:
    attempts = _marked_runs()
    attempts[1].generation_tokens = 30000
    split.runs = iter([*attempts, _corrected()])
    assert "repeat result" in split.transcribe()["text"]
    assert split.caps == [32768] * 4


@pytest.mark.parametrize("last_sample", [1337.0, 1310.0])
def test_repeat_can_check_audio_but_never_confirms(
    split: SplitRuntime, monkeypatch: pytest.MonkeyPatch, last_sample: float,
) -> None:
    split.runs = iter([*_marked_runs(), _corrected(end=2420)])
    # Clip covers the 180 s of context plus the 40 s tail.
    read_tail = MagicMock(return_value=DecodedAudioTail(220.0, last_sample - 1117.0))
    monkeypatch.setattr(mlx_engine, "read_pcm_tail", read_tail)
    result = split.transcribe()
    assert split.generate.call_count == 4
    assert ("repeat result" in result["text"]) == (last_sample == 1310)
    read_tail.assert_called_once()


def test_a_part_already_retried_is_never_repeated(split: SplitRuntime, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO")
    first, _, last = _marked_runs()
    split.runs = iter([
        first, _result(tokens=32768), _turns(1123, (1123, 2460, "S03")), last,
    ])
    result = split.transcribe()
    assert result["unlinked_speakers"]
    assert split.bounds == [*_PARTS[:2], (1123, 2460), _PARTS[-1]]
    assert "MOSS repeat part 2 skipped: already retried" in caplog.text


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


def test_english_split_keeps_a_following_part_when_decode_crosses_the_threshold(
    split: SplitRuntime, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(model_registry._MOSS_LANGUAGES, "en", replace(moss_policy("en"), total_seconds=18000))
    split.duration = 1800.001
    split.shortfall = 2.0
    assert split.transcribe("en")["duration"] == pytest.approx(1798.001)
    assert len(split.bounds) == 2


def test_pcm_decode_and_sample_cut_use_bounded_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def run(command: list[str], **kwargs: object) -> None:
        calls.append((command, kwargs))
        with wave.open(command[-1], "wb") as output:
            output.setparams((1, 2, 16000, 0, "NONE", ""))
            output.writeframes(b"".join(sample.to_bytes(2, "little") for sample in range(12)))

    monkeypatch.setattr(audio_chunking, "_run_media_tool", run)
    decoded, part = (str(tmp_path / name) for name in ["decoded.wav", "part.wav"])
    assert decode_audio_pcm("source.m4a", decoded, 3600.0, 18003.0) == 12 / 16000
    duration = cut_pcm_wav(decoded, part, 3 / 16000, 10 / 16000)
    assert math.isclose(duration, 7 / 16000)
    with wave.open(part, "rb") as output:
        assert output.getparams()[:4] == (1, 2, 16000, 7)
        assert list(output.readframes(10)[::2]) == list(range(3, 10))
    [(command, options)] = calls
    assert command == [
        "ffmpeg", "-v", "error", "-xerror", "-i", "source.m4a",
        "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-map_metadata", "-1", "-t", "18003.000000", "-fs", "576096000", "-y", decoded,
    ]
    assert options["timeout"] == 960.0 and options["end_with_process"] is True


@pytest.mark.parametrize("fault", ["empty", "rate", "channels", "width", "truncated"])
def test_decode_rejects_unusable_pcm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    dest = tmp_path / "decoded.wav"

    def run(command: list[str], **kwargs: object) -> None:
        channels = 2 if fault == "channels" else 1
        width = 1 if fault == "width" else 2
        rate = 44100 if fault == "rate" else 16000
        with wave.open(command[-1], "wb") as output:
            output.setparams((channels, width, rate, 0, "NONE", ""))
            if fault != "empty":
                output.writeframes(b"\0" * channels * width * 10)
        if fault == "truncated":
            dest.write_bytes(dest.read_bytes()[:-2])

    monkeypatch.setattr(audio_chunking, "_run_media_tool", run)
    with pytest.raises(RuntimeError, match="Audio decoding produced"):
        decode_audio_pcm("source.m4a", str(dest), 3600.0, 18003.0)


def test_a_part_cut_from_a_truncated_wav_is_an_error(tmp_path: Path) -> None:
    source = tmp_path / "decoded.wav"
    with wave.open(str(source), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", ""))
        output.writeframes(bytes(2 * 20))
    source.write_bytes(source.read_bytes()[:-10])
    with pytest.raises(RuntimeError, match="truncated WAV"):
        cut_pcm_wav(str(source), str(tmp_path / "part.wav"), 0.0, 20 / 16000)


def test_split_time_check_uses_the_alarm_duration_from_admission(split: SplitRuntime) -> None:
    split.decode_wall = 3450
    split.runs = iter([*_marked_runs(), _corrected()])
    # The admission probe is the alarm's input. A later probe may report a different length.
    result = split.transcribe(duration_seconds=3560.0)
    assert "repeat result" not in result["text"]
    assert split.generate.call_count == 3


_TICKS = 10  # The random recordings use times in tenths of a second, so every check is exact.
_Turn = tuple[int, int, int]


def _random_recording(rng: random.Random, start: int, end: int) -> list[_Turn]:
    """Turns of two people from `start` to `end`: long ones, runs of short ones, pauses or none."""
    turns, now, person = [], start, 0
    while now < end:
        run, longest = (rng.randint(5, 14), 15) if rng.random() < 0.3 else (1, rng.choice([30, 120, 400]))
        for _ in range(run):
            stop = min(end, now + rng.randint(6, longest))
            turns.append((now, stop, person))
            now = stop + rng.choice([0, 0, 2, 5, 12])
            person = rng.randint(0, 1)
    return turns


def _heard(rng: random.Random, turns: list[_Turn], start: int, end: int, merge: bool, careful: bool) -> SimpleNamespace:
    """One model output: it may miss a stretch, one voice or single turns, and divides turns at will.

    A careful one misses only one short turn, so that the losses of several could add up.
    """
    miss_from = rng.randint(start, end) if rng.random() < 0.6 else end
    miss_to, mute = miss_from + rng.randint(5, 250), rng.choice([None, 0, 1])
    if careful:
        miss_from = rng.choice([a for a, b, _ in turns if start <= a and b <= end and 10 <= b - a < 20])
        miss_to, mute = miss_from + 1, None
    segments = []
    for a, b, person in turns:
        a, b = max(a, start), min(b, end)
        if b - a < 3 or (miss_from <= a < miss_to and mute in (None, person)) or (not careful and rng.random() < 0.02):
            continue
        points = [a, *([rng.randint(a + 1, b - 1)] if rng.random() < 0.3 else []), b]
        label = "S01" if merge or person == 0 else "S02"
        segments += [(x / _TICKS, y / _TICKS, label) for x, y in itertools.pairwise(points)]
    return _turns(start / _TICKS, (start / _TICKS, start / _TICKS + 0.1, "S01"), *segments, (end / _TICKS - 0.1, end / _TICKS, "S01"))


def _worst_loss(first: list[tuple[int, int]], final: list[tuple[int, int]], length: int) -> float:
    """Independent of the join: mark tenths of a second, then count lost ones until kept speech returns."""
    heard, kept = bytearray(length), bytearray(length)
    for marks, spans in ((heard, first), (kept, final)):
        for a, b in spans:
            marks[a:b] = b"\1" * (b - a)
    stretches = [run.count(1) for run in bytes(a and not b or 2 * b for a, b in zip(heard, kept, strict=True)).split(b"\2")]
    unheard = [lost for a, b in first if (lost := kept[a:b].count(0)) > max(5, (b - a) / 2)]
    return max(max(stretches), sum(unheard)) / _TICKS


def _transcribe_random(split: SplitRuntime, seed: int) -> tuple[float, int]:
    """Return the worst loss in seconds and the number of repeats that ran."""
    rng = random.Random(seed)
    split.duration = rng.choice([3120.0, 3600.0, 5460.0])
    length = round(split.duration * _TICKS)
    turns = _random_recording(rng, 0, length)
    planned = len(mlx_engine.plan(split.duration, at_least_two=True))
    phase = rng.randint(0, 1)  # Every other part puts both people under one label, so it gets a mark.
    first: list[tuple[int, int]] = []
    split.bounds.clear()
    split.mlx.calls.clear()

    def infer(**_: object) -> SimpleNamespace:
        start, end = (round(edge * _TICKS) for edge in split.bounds[-1])
        is_first = len(split.bounds) <= planned
        merge = is_first and len(split.bounds) % 2 == phase
        result = _heard(rng, turns, start, end, merge, careful=not is_first)
        if is_first:
            first.extend((start + round(seg["start"] * _TICKS), start + round(seg["end"] * _TICKS)) for seg in result.segments)
        return result

    split.generate.side_effect = infer
    segments = split.transcribe()["segments"]
    final = [(round(seg["start"] * _TICKS), round(seg["end"] * _TICKS)) for seg in segments]
    return _worst_loss(first, final, length), len(split.bounds) - planned


@pytest.mark.parametrize("batch", range(4))
def test_random_recordings_never_lose_speech_that_a_first_transcript_has(split: SplitRuntime, batch: int) -> None:
    """Missed stretches, divided turns, cuts on turn edges and several repeats: SPEC-020, section 3, step 7."""
    repeats = 0
    for seed in range(batch * 60, batch * 60 + 60):
        loss, repeated = _transcribe_random(split, seed)
        assert loss <= 2.0, f"seed {seed}"
        repeats += repeated > 1
    assert repeats > 5
