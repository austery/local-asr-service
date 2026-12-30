"""
MLX Audio 推理引擎封装类。
支持 Qwen3-ASR、Whisper、Parakeet 等 mlx-audio 兼容模型。
支持自动音频切片（长音频超过限制时）。
支持说话人分离（某些模型特性）。
"""

import gc
import logging
import math
import signal
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

try:
    import mlx.core as mx
except ImportError:
    mx = None  # type: ignore

try:
    from mlx_audio.stt.generate import generate_transcription
    from mlx_audio.stt.utils import load_model
except ImportError:
    generate_transcription = None  # type: ignore
    load_model = None  # type: ignore

from src.adapters.audio_chunking import (
    AudioChunk,
    AudioChunkingService,
    DecodedAudioTail,
    cut_pcm_wav,
    decode_audio_pcm,
    decode_audio_tail,
    read_pcm_tail,
)
from src.adapters.cohere_output import format_cohere_output, normalize_cohere_chunks
from src.adapters.moss_join import (
    MAX_LOST_SECONDS,
    Joined,
    Part,
    Span,
    globalize,
    join,
    lost_seconds,
    plan,
)
from src.adapters.moss_output import (
    MossOutputRules,
    MossSegment,
    MossTranscript,
    UncoveredMossTail,
    format_moss_output,
    log_moss_run,
    normalize_moss_output,
)
from src.adapters.text import join_transcript_texts
from src.core.base_engine import (
    OutputFormat,
    TranscriptionOutputError,
    is_builtin_number,
    parse_output_format,
    render_srt,
    render_webvtt,
)
from src.core.model_registry import (
    COHERE_2B_MODEL_ID,
    MOSS_MODEL_ID,
    MOSS_SPLIT_CACHE_LIMIT_BYTES,
    QWEN3_ASR_MODEL_ID,
    MossPolicy,
    alias_for,
    is_qwen3_asr_model,
    model_revision_for,
    moss_policy,
    moss_timeout,
    normalize_cohere_language,
    normalize_qwen3_language,
    validate_moss_duration,
)

logger = logging.getLogger(__name__)

_MOSS_MAX_TOKENS = 32768
# A 17 s move changes MOSS's 30 s read windows. It repaired one saved shared label.
_MOSS_RETRY_SHIFT_SECONDS = 17.0
# Reserve time for a slower repeat, the earlier worker alarm, and the final join.
_MOSS_REPEAT_TIME_FACTOR = 3
_MOSS_REPEAT_MARGIN_SECONDS = 60
_MOSS_REPEAT_STOP_INTERVAL_SECONDS = 5.0
_MOSS_REPEAT_TOKEN_FACTOR = 1.5
_MOSS_DECODE_ERRORS = (OSError, RuntimeError, EOFError, wave.Error, subprocess.CalledProcessError)

type MossGenerate = Callable[[str, Path, int], object]


class _MossPartRejected(TranscriptionOutputError):
    """The validator rejected a part, so a moved retry is allowed."""
_MOSS_TAIL_CONTEXT_SECONDS = 180.0
# Containers can round and pad slightly. Finished private recordings differed by well under 0.1 s.
_MOSS_DECODED_END_TOLERANCE_SECONDS = 2.0
# Keeps a shortfall of exactly that size from failing through binary rounding, in every language.
_MOSS_TIME_SLACK_SECONDS = 1e-6
_MOSS_MAX_LABEL_LENGTH = 1000
# MOSS encodes audio in 30 s windows. The second run must drop at least one of them: on (almost)
# the same input this deterministic model repeats an early stop and would confirm itself.
_MOSS_MIN_CONFIRM_START_SECONDS = 30.0
_MOSS_MAX_CONFIRM_TAIL_SECONDS = 600.0
_MOSS_CONFIRM_END_TOLERANCE_SECONDS = 2.0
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
# The round 4 prompt, copied exactly. With the upstream default prompt the model ended a
# 51-minute recording at 40 minutes; with this one it finished (SPEC-019, section 3).
_MOSS_MANDARIN_PROMPT = (
    "音频中的语言是普通话。请用简体中文逐字转写原始语音，保留原话，不要翻译、改写或总结。"
    "请将音频转写为文本。每个片段以开始时间戳和说话人标签（[S01]、[S02]、[S03]……）开头，写出对应的说话内容，"
    "并在片段末尾加上结束时间戳，以清楚标明片段范围。"
)
_MOSS_PROMPTS = {"en": _MOSS_ENGLISH_PROMPT, "zh": _MOSS_MANDARIN_PROMPT}


@contextmanager
def _mlx_cache_limit(limit: int | None) -> Iterator[None]:
    """Bound MLX's buffer cache for one job, then restore the shared worker's limit.

    On long recordings the freed KV buffers otherwise add several GiB to the peak.
    """
    if limit is None:
        yield
        return
    previous = mx.set_cache_limit(limit)
    try:
        yield
    finally:
        try:
            mx.clear_cache()
        finally:
            mx.set_cache_limit(previous)


def _read_moss_tail(
    audio: str, clip: str, start: float, duration: float, *, decoded: bool,
) -> DecodedAudioTail:
    if decoded:
        cut_pcm_wav(audio, clip, start, duration)
        return read_pcm_tail(clip)
    return decode_audio_tail(audio, clip, start, duration)


def _confirm_moss_tail(  # noqa: PLR0913
    file_path: str, output_dir: Path, duration: float, tail: UncoveredMossTail,
    generate: MossGenerate | None, rules: MossOutputRules, *, decoded: bool = False,
) -> None:
    covered_end = tail.transcript.covered_end
    clip_start = max(0.0, covered_end - _MOSS_TAIL_CONTEXT_SECONDS)
    clip_path = str(output_dir / "tail.wav")
    uncovered = duration - covered_end
    # One English pass keeps its exact limits. Parts allow for binary rounding in every language.
    slack = max(rules.float_slack, _MOSS_TIME_SLACK_SECONDS) if decoded else rules.float_slack
    rejection = _MossPartRejected(str(tail)) if decoded else TranscriptionOutputError(str(tail))
    try:
        clip = _read_moss_tail(file_path, clip_path, clip_start, duration, decoded=decoded)
    except _MOSS_DECODE_ERRORS as exc:
        # The end stays unproven, so the answer is the same 422 as for any other uncovered tail.
        logger.warning(
            "MOSS tail decode failed (%s): covered_end=%.6f duration=%.6f", type(exc).__name__, covered_end, duration
        )
        raise rejection from exc
    decoded_end = clip_start + clip.duration
    if duration - decoded_end > _MOSS_DECODED_END_TOLERANCE_SECONDS + slack:
        logger.info("MOSS tail rejected by short decode: decoded_end=%.6f duration=%.6f", decoded_end, duration)
        raise rejection from tail
    audible_tail = max(0.0, clip.last_audible_sample_time - (covered_end - clip_start))
    if audible_tail <= rules.max_tail_seconds + slack:
        logger.info("MOSS tail accepted by audio level: audible_tail=%.6f tail=%.6f", audible_tail, uncovered)
        return
    if generate is None:
        raise rejection from tail
    if audible_tail > _MOSS_MAX_CONFIRM_TAIL_SECONDS:
        logger.info("MOSS tail rejected by length: audible_tail=%.6f tail=%.6f", audible_tail, uncovered)
        raise rejection from tail
    if clip_start < _MOSS_MIN_CONFIRM_START_SECONDS:
        logger.info("MOSS tail rejected without a distinct start: covered_end=%.6f", covered_end)
        raise rejection from tail
    try:
        result = generate(clip_path, output_dir / "tail_transcript", _MOSS_MAX_TOKENS)
    except Exception:
        logger.info("MOSS tail confirmation failed: clip_start=%.6f duration=%.6f", clip_start, clip.duration)
        raise
    log_moss_run(result, clip.duration, _MOSS_MAX_TOKENS)
    try:
        confirmation = normalize_moss_output(
            result, clip.duration, _MOSS_MAX_TOKENS, rules, check_tail=False,
        )
    except ValueError:
        logger.info("MOSS tail confirmation was invalid: clip_start=%.6f duration=%.6f", clip_start, clip.duration)
        raise rejection from tail
    confirmed_end = clip_start + confirmation.covered_end
    # Compare on the clip timeline to avoid rounding from adding and subtracting clip_start.
    difference = abs(confirmation.covered_end - _MOSS_TAIL_CONTEXT_SECONDS)
    if difference > _MOSS_CONFIRM_END_TOLERANCE_SECONDS:
        logger.info("MOSS tail rejected by confirmation: covered_end=%.6f confirmed_end=%.6f", covered_end, confirmed_end)
        raise rejection from tail
    logger.info("MOSS tail accepted by confirmation: covered_end=%.6f confirmed_end=%.6f", covered_end, confirmed_end)


class _MossPartRun(NamedTuple):
    part: Part
    tokens: int
    wall_seconds: float


def _retry_bounds(index: int, bounds: Span) -> Span:
    start, end = bounds
    if index == 0:
        return start, end - _MOSS_RETRY_SHIFT_SECONDS
    return start - _MOSS_RETRY_SHIFT_SECONDS, end


def _join_moss_runs(runs: list[_MossPartRun], first: list[MossSegment]) -> Joined:
    """Join the parts and refuse a result that lost speech which the first accepted transcripts have."""
    joined = join([run.part for run in runs])
    for index, report in enumerate(joined.reports, start=1):
        logger.info(
            "MOSS join %d cut=%.3f (%s) split_speech=%.2f s linked=%s unlinked=%s marks=%s/%s",
            index, report.cut, report.method, report.split_seconds, report.links, report.new_labels,
            report.earlier_marks, report.later_marks,
        )
    # Always compare with the first transcripts. Small losses of several repeats would add up unseen.
    lost = lost_seconds(first, joined.segments) if joined.segments else math.inf
    logger.info("MOSS join check: lost speech=%.2f s", lost)
    if lost > MAX_LOST_SECONDS + _MOSS_TIME_SLACK_SECONDS:
        raise _MossPartRejected(f"MOSS join lost {lost:.2f} s of speech.")
    return joined


class _MossRepeatTimeoutError(RuntimeError):
    """The optional repeat used up its time."""


def _run_within[T](seconds: float, action: Callable[[], T]) -> T:
    """Run `action` in the main thread and raise in it after `seconds`, between two generated tokens.

    The job alarm would end the process and lose the finished result. This leaves the alarm alone, so
    it still ends a native call that hangs.
    """
    main, active, done = threading.get_ident(), True, threading.Event()

    def interrupt(_signum: int, _frame: object) -> None:
        if active:
            raise _MossRepeatTimeoutError

    def watch() -> None:
        # Python drops an exception that a signal raises inside a finalizer, so ask again.
        wait = seconds
        while not done.wait(wait):
            signal.pthread_kill(main, signal.SIGUSR1)
            wait = _MOSS_REPEAT_STOP_INTERVAL_SECONDS

    previous = signal.signal(signal.SIGUSR1, interrupt)
    watcher = threading.Thread(target=watch, name="MossRepeatWatch", daemon=True)
    try:
        watcher.start()
        return action()
    finally:
        active = False  # First, so that a late signal cannot interrupt this cleanup.
        done.set()
        watcher.join()
        signal.signal(signal.SIGUSR1, previous)


class _MossSplitJob:
    def __init__(self, pcm: Path, rules: MossOutputRules, generate: MossGenerate, deadline: float):
        self.pcm = pcm
        self.rules = rules
        self.generate = generate
        self.deadline = deadline

    def _validate(
        self, result: object, audio: Path, duration: float, cap: int, *, repeat: bool,
    ) -> MossTranscript:
        try:
            transcript = normalize_moss_output(result, duration, cap, self.rules)
        except UncoveredMossTail as exc:
            _confirm_moss_tail(
                str(audio), audio.parent, duration, exc,
                None if repeat else self.generate, self.rules, decoded=True,
            )
            transcript = exc.transcript
        except ValueError as exc:
            raise _MossPartRejected(str(exc)) from exc
        if any(len(segment["speaker"]) > _MOSS_MAX_LABEL_LENGTH for segment in transcript.payload["segments"]):
            # The join allocates numbers, and Python refuses to convert very long ones.
            raise _MossPartRejected("MOSS produced an invalid speaker label.")
        return transcript

    def _run(
        self, index: int, bounds: Span, attempt: int, *, repeat_cap: int | None = None,
    ) -> _MossPartRun:
        started = time.monotonic()
        start, end = bounds
        cap = _MOSS_MAX_TOKENS if repeat_cap is None else repeat_cap
        tokens: object = None
        status = "accepted"
        try:
            with tempfile.TemporaryDirectory(prefix="part_", dir=self.pcm.parent) as scratch:
                audio = Path(scratch) / "part.wav"
                duration = cut_pcm_wav(str(self.pcm), str(audio), start, end)
                result = self.generate(str(audio), audio.parent / "transcript", cap)
                tokens = getattr(result, "generation_tokens", None)
                transcript = self._validate(result, audio, duration, cap, repeat=repeat_cap is not None)
        except Exception as exc:
            reason = str(exc) if isinstance(exc, _MossPartRejected) and repeat_cap is None else type(exc).__name__
            status = f"rejected ({reason})"
            raise
        finally:
            wall = time.monotonic() - started
            logger.info(
                "MOSS part %d %.3f–%.3f s try=%d tokens=%s wall=%.3f s %s",
                index + 1, start, end, attempt, tokens if type(tokens) is int else "unknown", wall, status,
            )
        assert isinstance(tokens, int)  # The validator checked the token count.
        return _MossPartRun(Part(start, end, globalize(transcript.payload["segments"], start)), tokens, wall)

    def transcribe(self, duration: float) -> Joined:
        runs: list[_MossPartRun] = []
        retried: set[int] = set()
        # A small decode shortfall can cross the English one-pass boundary.
        # Keep two parts so a shortened first retry still has a following part.
        for index, bounds in enumerate(plan(duration, at_least_two=True)):
            try:
                try:
                    run = self._run(index, bounds, 1)
                except _MossPartRejected:
                    retried.add(index)
                    bounds = _retry_bounds(index, bounds)
                    run = self._run(index, bounds, 2)
            except _MossPartRejected as exc:
                start, end = bounds
                raise TranscriptionOutputError(f"MOSS part {index + 1} ({start:.3f}–{end:.3f} s): {exc}") from None
            except Exception as exc:
                raise RuntimeError(f"MOSS part {index + 1} failed ({type(exc).__name__}).") from None
            runs.append(run)

        first = [segment for run in runs for segment in run.part.segments]
        try:
            joined = _join_moss_runs(runs, first)
        except _MossPartRejected as exc:
            raise TranscriptionOutputError(str(exc)) from None
        for index, run in enumerate(runs):
            if index in joined.marked_parts:
                joined = self._repeat(runs, index, run, joined, retried, first)
        return joined

    def _repeat(  # noqa: PLR0913
        self, runs: list[_MossPartRun], index: int, run: _MossPartRun, joined: Joined, retried: set[int],
        first: list[MossSegment],
    ) -> Joined:
        if index in retried:
            logger.info("MOSS repeat part %d skipped: already retried", index + 1)
            return joined
        started = time.monotonic()
        needed = _MOSS_REPEAT_TIME_FACTOR * run.wall_seconds + _MOSS_REPEAT_MARGIN_SECONDS
        if self.deadline - started < needed:
            logger.info(
                "MOSS repeat part %d skipped: time left=%.3f s needed=%.3f s", index + 1, self.deadline - started, needed
            )
            return joined

        cap = min(_MOSS_MAX_TOKENS, int(_MOSS_REPEAT_TOKEN_FACTOR * run.tokens))
        bounds = _retry_bounds(index, (run.part.start, run.part.end))

        def attempt() -> tuple[_MossPartRun, Joined]:
            repeated = self._run(index, bounds, 2, repeat_cap=cap)
            return repeated, _join_moss_runs([*runs[:index], repeated, *runs[index + 1:]], first)

        try:
            replacement, candidate = _run_within(
                self.deadline - time.monotonic() - _MOSS_REPEAT_MARGIN_SECONDS, attempt,
            )
            marks = candidate.marked_parts
        except Exception as exc:
            logger.info(
                "MOSS repeat part %d failed (%s) wall=%.3f s", index + 1, type(exc).__name__, time.monotonic() - started,
            )
            return joined
        if index in marks or marks - joined.marked_parts:
            logger.info("MOSS repeat part %d dropped", index + 1)
            return joined
        runs[index] = replacement
        logger.info("MOSS repeat part %d kept", index + 1)
        return candidate


def _transcribe_moss_split(  # noqa: PLR0913
    file_path: str, directory: Path, duration: float, policy: MossPolicy,
    generate: MossGenerate, deadline: float,
) -> dict[str, object]:
    pcm = directory / "decoded.wav"
    # A header can claim less than the file holds. Stop just past the limit, so that such a file
    # is still refused below but cannot fill the disk.
    decode_limit = policy.total_seconds + _MOSS_DECODED_END_TOLERANCE_SECONDS + 1.0
    try:
        decoded_duration = decode_audio_pcm(file_path, str(pcm), duration, decode_limit)
    except _MOSS_DECODE_ERRORS as exc:
        logger.info("MOSS recording decode failed (%s): duration=%.6f", type(exc).__name__, duration)
        raise TranscriptionOutputError(f"MOSS recording (0–{duration:.3f} s) has an unreadable tail.") from None
    if duration - decoded_duration > _MOSS_DECODED_END_TOLERANCE_SECONDS + _MOSS_TIME_SLACK_SECONDS:
        logger.info("MOSS recording decode was short: decoded_end=%.6f duration=%.6f", decoded_duration, duration)
        raise TranscriptionOutputError(f"MOSS recording (0–{duration:.3f} s) has an uncovered tail after decoding.")
    if decoded_duration - _MOSS_DECODED_END_TOLERANCE_SECONDS > policy.total_seconds:
        validate_moss_duration(decoded_duration, policy)
    joined = _MossSplitJob(pcm, policy.output, generate, deadline).transcribe(decoded_duration)
    return {
        "text": " ".join(segment["text"] for segment in joined.segments),
        "segments": joined.segments,
        "duration": decoded_duration,
        "language": policy.output.language,
        "unlinked_speakers": joined.unlinked_speakers,
    }


# Among 11,521 stored transcripts, 9 real loops spanned 6,539–33,610
# characters. Every other file had a maximum repeated span of 969 or less.
_MIN_LOOP_PERIOD = 8
_MAX_LOOP_PERIOD = 400
_MIN_LOOP_REPEATS = 10
_MIN_LOOP_SPAN = 2_000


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


def _mlx_output_format(options: dict[str, object]) -> OutputFormat:
    """Read the first format that is set. None or an empty string counts as omitted, which means txt."""
    for name in ("output_format", "format", "response_format"):
        value = options.get(name)
        if value is not None and value != "":
            return parse_output_format(value)
    return "txt"


def _subtitle_cue(segment: object, offset: float, output_format: str) -> tuple[float, float, str] | None:
    if not isinstance(segment, dict):
        return None
    text = segment.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    start, end = segment.get("start"), segment.get("end")
    if (
        is_builtin_number(start) and is_builtin_number(end)
        and 0 <= start < end and math.isfinite((end + offset) * 1000)
    ):
        return start + offset, end + offset, text.strip()
    if output_format == "vtt":
        raise TranscriptionOutputError("Model returned an invalid WebVTT cue interval.")
    return None


def _render_subtitles(
    results: list[object], chunks: list[AudioChunk], output_format: str, model: str,
) -> str:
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
                f"{model} returned text without segment timestamps. "
                f"{output_format.upper()} cannot be built. Use response_format=verbose_json or text."
            )
    if output_format == "vtt":
        return render_webvtt(cues)
    return render_srt(cues)


class MlxAudioEngine:
    """
    MLX Audio 通用推理引擎。
    支持所有 mlx-audio 兼容的 STT 模型。
    实现 ASREngine Protocol。
    """

    def __init__(self, model_id: str = QWEN3_ASR_MODEL_ID):
        self.model_id = model_id
        self.model = None
        self.chunking_service = AudioChunkingService()
        print(f"⚙️ MLX Engine initialized. Model: {self.model_id}")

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
        output_format = _mlx_output_format(options)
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
        self, file_path: str, language: str = "auto", **kwargs: object
    ) -> str | dict[str, object]:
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
        output_format = _mlx_output_format(kwargs)

        subtitle_output = output_format in ("srt", "vtt")
        # The upstream subtitle exporter raises on untimed text before returning
        # the segments. Its TXT exporter returns the same inference result.
        export_format = "txt" if subtitle_output else output_format
        try:
            normalized_language = (
                normalize_qwen3_language(language) if is_qwen3_asr_model(self.model_id) else language
            )
            # 步骤1: 检查音频是否需要切片
            chunks = self.chunking_service.process_audio_with_offsets(file_path)

            # 步骤2: 转录所有切片
            results: list[object] = []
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
                final_result = _render_subtitles(
                    results, chunks, output_format, alias_for(self.model_id) or self.model_id,
                )
            else:
                texts = []
                for result in results:
                    text = result.text if hasattr(result, "text") else str(result)
                    texts.append(text)
                final_result = join_transcript_texts(texts)

            if len(chunks) > 1:
                print(f"✅ Successfully merged {len(chunks)} chunks")

            return final_result

        except Exception as e:
            print(f"❌ MLX transcription failed: {e}")
            raise e

    def _transcribe_moss(
        self, file_path: str, language: str, options: dict[str, object]
    ) -> str | dict[str, object]:
        started = time.monotonic()
        output_format = _mlx_output_format(options)
        policy = moss_policy(language)
        duration = self.chunking_service.get_audio_duration(file_path)
        validate_moss_duration(duration, policy)
        split = duration > policy.one_pass_seconds
        # Place artifacts under the request-owned directory so parent cleanup
        # also removes them after an OS deadline terminates this worker.
        with (
            _mlx_cache_limit(MOSS_SPLIT_CACHE_LIMIT_BYTES if split else policy.cache_limit_bytes),
            tempfile.TemporaryDirectory(prefix="moss_output_", dir=Path(file_path).parent) as output_dir,
        ):
            def generate(audio: str, output_path: Path, cap: int) -> object:
                return generate_transcription(
                    model=self.model,
                    audio=audio,
                    output_path=str(output_path),
                    format="json",
                    verbose=not split and bool(options.get("verbose", False)),
                    prompt=_MOSS_PROMPTS[policy.output.language],
                    max_tokens=cap,
                    temperature=0.0,
                    prefill_step_size=4096,
                )

            directory = Path(output_dir)
            if split:
                deadline = started + moss_timeout(policy, options.get("duration_seconds", duration))
                payload = _transcribe_moss_split(file_path, directory, duration, policy, generate, deadline)
            else:
                result = generate(file_path, directory / "transcript", _MOSS_MAX_TOKENS)
                log_moss_run(result, duration, _MOSS_MAX_TOKENS)
                try:
                    transcript = normalize_moss_output(result, duration, _MOSS_MAX_TOKENS, policy.output)
                except UncoveredMossTail as exc:
                    if policy.output.language != "zh":
                        raise TranscriptionOutputError(str(exc)) from exc
                    _confirm_moss_tail(file_path, directory, duration, exc, generate, policy.output)
                    transcript = exc.transcript
                except ValueError as exc:
                    if policy.output.language == "zh":
                        logger.info("MOSS output rejected before the tail check: duration=%.6f", duration)
                    raise TranscriptionOutputError(str(exc)) from exc
                else:
                    if policy.output.language == "zh":
                        logger.info(
                            "MOSS tail accepted by coverage: covered_end=%.6f duration=%.6f",
                            transcript.covered_end, duration,
                        )
                payload = dict(transcript.payload)
        if output_format == "json":
            return payload
        return format_moss_output(payload, output_format, bool(options.get("with_timestamp", False)))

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

        return {"text": join_transcript_texts(all_text), "segments": all_segments}

    def _result_to_dict(self, result: object) -> dict[str, Any]:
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

    def _normalize_segment(self, segment: object) -> dict[str, object]:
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
