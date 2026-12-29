"""Mandarin MOSS limits (SPEC-019), and proof that English keeps its own."""

import signal
import subprocess
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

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


def _run(runtime: Runtime, language: str = "zh") -> dict[str, object]:
    result = runtime.engine.transcribe_file("recording.wav", language, output_format="json")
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


@pytest.mark.parametrize("duration", [3100.001, 0.0, float("nan")])
def test_mandarin_rejects_other_durations_before_inference(runtime: Runtime, duration: float) -> None:
    runtime.set_duration(duration)
    with pytest.raises(TranscriptionDurationError, match="3100 seconds"):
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
    if accepted:
        assert _run(runtime, language)["duration"] == duration
    else:
        limit = {"zh": 15, "en": 30}[language]
        with pytest.raises(TranscriptionOutputError, match=f"tail over {limit} seconds"):
            _run(runtime, language)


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
    with caplog.at_level("INFO", logger="src.adapters.moss_output"), pytest.raises(TranscriptionOutputError):
        _run(runtime)
    assert "output_tokens=20 cap_reached=False covered_end=2.00 duration=60.00" in caplog.text
    assert "你好" not in caplog.text


@pytest.mark.parametrize(("params", "expected"), [
    ({"language": "en"}, 900.0),
    ({"language": "en", "duration_seconds": 1800.0}, 900.0),
    ({"language": "zh", "duration_seconds": 60.0}, 900.0),
    ({"language": "zh", "duration_seconds": 3069.2}, 3069.2),
])
def test_deadline_grows_only_for_mandarin(params: dict[str, object], expected: float) -> None:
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
    assert results.get_nowait()[:3] == ("ERROR", "job", "ValueError")
    engine.transcribe_file.assert_not_called()


@pytest.mark.parametrize(("duration", "returncode"), [(0.05, -signal.SIGALRM), (5.0, 0)])
def test_real_alarm_follows_the_job_duration(duration: float, returncode: int) -> None:
    script = f"""
import time
from queue import Queue
from unittest.mock import Mock, patch
from src.workers import model_worker

model_worker.MOSS_INFERENCE_TIMEOUT_SECONDS = 0.05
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
