"""
ASR 引擎抽象接口定义。
使用 Protocol 实现结构化子类型 (Structural Subtyping)。
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from html import escape
from typing import ClassVar, Literal, Protocol, TypeGuard, get_args, runtime_checkable

OutputFormat = Literal["json", "txt", "srt", "vtt"]
OUTPUT_FORMATS: frozenset[str] = frozenset(get_args(OutputFormat))

# Every accepted request value. The OpenAI names verbose_json and text are aliases.
_OUTPUT_FORMAT_NAMES: dict[str, OutputFormat] = {
    "json": "json",
    "verbose_json": "json",
    "text": "txt",
    "txt": "txt",
    "srt": "srt",
    "vtt": "vtt",
}
_MAX_ECHOED_FORMAT_LENGTH = 40


@dataclass(frozen=True)
class EngineCapabilities:
    """Immutable declaration of model features for request validation before inference."""

    timestamp: bool = False
    diarization: bool = False
    emotion_tags: bool = False
    language_detect: bool = False


class ErrorKind(StrEnum):
    INVALID_INPUT = "invalid_input"
    UNSUPPORTED_DURATION = "unsupported_duration"
    INVALID_OUTPUT = "invalid_output"
    QUEUE_FULL = "queue_full"
    WORKER_UNAVAILABLE = "worker_unavailable"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    INTERNAL = "internal"


class TranscriptionInputError(ValueError):
    """Input falls outside an engine's supported operating scope."""

    kind: ClassVar[ErrorKind] = ErrorKind.INVALID_INPUT


class TranscriptionDurationError(TranscriptionInputError):
    """A recording's duration falls outside an engine's supported range."""

    kind = ErrorKind.UNSUPPORTED_DURATION


class TranscriptionOutputError(ValueError):
    """Upstream output fails the public transcription contract."""

    kind: ClassVar[ErrorKind] = ErrorKind.INVALID_OUTPUT


def get_error_kind(exc: Exception) -> ErrorKind:
    kind: object = getattr(exc, "kind", None)
    return kind if isinstance(kind, ErrorKind) else ErrorKind.INTERNAL


def describe_exception(exc: BaseException) -> str:
    """Describe exception types and locations, omitting messages that may contain transcript text."""
    descriptions: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None:
        if id(current) in seen:
            descriptions.append("[exception chain cycle]")
            break
        seen.add(id(current))

        kind = type(current)
        frames: list[str] = []
        traceback = current.__traceback__
        while traceback is not None:
            code = traceback.tb_frame.f_code
            frames.append(f"{code.co_filename}:{traceback.tb_lineno} in {code.co_name}")
            traceback = traceback.tb_next
        locations = " -> ".join(frames) + " (innermost)" if frames else "no traceback"
        descriptions.append(f"{kind.__module__}.{kind.__qualname__} [{locations}]")

        cause = current.__cause__
        current = cause if cause is not None else current.__context__
    return " <- ".join(descriptions)


def parse_output_format(value: object) -> OutputFormat:
    """Return the output format for an accepted name. Match exactly and never guess."""
    if isinstance(value, str) and value in _OUTPUT_FORMAT_NAMES:
        return _OUTPUT_FORMAT_NAMES[value]
    received = repr(value)
    if len(received) > _MAX_ECHOED_FORMAT_LENGTH:
        received = received[:_MAX_ECHOED_FORMAT_LENGTH] + "..."
    raise TranscriptionInputError(
        f"Unsupported output format {received}. Accepted values: {', '.join(_OUTPUT_FORMAT_NAMES)}."
    )


def is_builtin_number(value: object) -> TypeGuard[int | float]:
    """Check for exact int or float values in subtitle timestamps."""
    return type(value) in (int, float)


def _subtitle_timestamp(milliseconds: int, separator: str) -> str:
    hours, rest = divmod(milliseconds, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    seconds, millis = divmod(rest, 1_000)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{millis:03}"


def render_webvtt(cues: Iterable[tuple[float, float, str]]) -> str:
    """Render structured cues without interpreting transcript text as markup."""
    rendered: list[tuple[int, str]] = []
    for index, (start, end, text) in enumerate(cues, 1):
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise TranscriptionOutputError("Model returned an invalid WebVTT cue interval.")
        try:
            start_ms, end_ms = round(start * 1000), round(end * 1000)
        except OverflowError as exc:
            raise TranscriptionOutputError("Model returned an unrepresentable WebVTT time.") from exc
        if start_ms == end_ms:
            raise TranscriptionOutputError("Model returned an invalid WebVTT cue interval.")
        payload = "\n".join(escape(line, quote=False) for line in text.splitlines() if line.strip())
        if payload:
            timing = f"{_subtitle_timestamp(start_ms, '.')} --> {_subtitle_timestamp(end_ms, '.')}"
            rendered.append((start_ms, f"{index}\n{timing}\n{payload}\n"))
    rendered.sort(key=lambda item: item[0])
    return "WEBVTT\n\n" + "\n".join(cue for _, cue in rendered)


def _srt_timestamp(seconds: float) -> str:
    try:
        milliseconds = round(seconds * 1000)
    except (OverflowError, ValueError) as exc:
        raise TranscriptionOutputError("Model returned an invalid SRT cue time.") from exc
    return _subtitle_timestamp(max(milliseconds, 0), ",")


def render_srt(cues: Iterable[tuple[float, float, str]]) -> str:
    """Render cues in the given order. The document ends with exactly one newline."""
    rendered: list[str] = []
    for start, end, text in cues:
        timing = f"{_srt_timestamp(start)} --> {_srt_timestamp(end)}"
        # A blank line inside the text would end the cue early.
        payload = "\n".join(line for line in text.splitlines() if line.strip())
        if payload:
            rendered.append(f"{len(rendered) + 1}\n{timing}\n{payload}\n")
    return "\n".join(rendered)


@runtime_checkable
class ASREngine(Protocol):
    """
    ASR 引擎抽象接口。
    所有引擎实现必须遵循此接口。
    """

    def load(self) -> None:
        """
        加载模型到内存/显存。
        这一步可能触发模型下载（如果本地不存在）。
        """
        ...

    def transcribe_file(
        self,
        file_path: str,
        language: str = "auto",
        *,
        output_format: str = ...,
        with_timestamp: bool = ...,
        **kwargs: object,
    ) -> str | dict[str, object]:
        """
        执行推理，返回转录文本。

        Args:
            file_path: 音频文件路径
            language: 语言代码 (zh, en, auto 等)
            **kwargs: 引擎特定参数

        Returns:
            转录文本
        """
        ...

    def release(self) -> None:
        """
        释放显存/内存资源。
        用于热更新模型或服务关闭时清理资源。
        """
        ...
