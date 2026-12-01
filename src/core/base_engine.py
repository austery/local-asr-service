"""
ASR 引擎抽象接口定义。
使用 Protocol 实现结构化子类型 (Structural Subtyping)。
"""

import re
from dataclasses import dataclass
from html import escape
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class EngineCapabilities:
    """
    Declares what a loaded ASR model can produce.

    Frozen so capabilities are immutable after engine initialization.
    Used by the API layer to validate requests before they reach the engine.
    """

    timestamp: bool = False
    diarization: bool = False
    emotion_tags: bool = False
    language_detect: bool = False


class TranscriptionInputError(ValueError):
    """Input falls outside an engine's supported operating scope."""


class TranscriptionOutputError(ValueError):
    """Upstream output fails the public transcription contract."""


_SRT_TIME = r"(\d{2,}):([0-5]\d):([0-5]\d),(\d{3})"
_SRT_TIMING = re.compile(f"{_SRT_TIME} --> {_SRT_TIME}")
_SRT_BOUNDARY = re.compile(r"\n{2,}(?=\d+\n\d{2,}:\d{2}:\d{2},\d{3} --> )")


def srt_to_webvtt(subtitles: str) -> str:
    """Render numbered SRT cues. Reject times that cannot form a valid WebVTT cue."""
    cues: list[tuple[tuple[int, ...], str]] = []
    for block in _SRT_BOUNDARY.split(subtitles.strip()):
        if not block:
            continue
        lines = block.splitlines()
        timing = _SRT_TIMING.fullmatch(lines[1]) if lines[1:] and lines[0].isdigit() else None
        if timing is None:
            raise TranscriptionOutputError("Model returned invalid subtitle cues.")
        start = tuple(map(int, timing.group(1, 2, 3, 4)))
        end = tuple(map(int, timing.group(5, 6, 7, 8)))
        if end <= start:
            raise TranscriptionOutputError("Model returned an invalid WebVTT cue interval.")
        payload = "\n".join(line for line in lines[2:] if line.strip())
        if payload:
            cue = "\n".join([lines[0], lines[1].replace(",", "."), escape(payload, quote=False), ""])
            cues.append((start, cue))
    cues.sort(key=lambda item: item[0])
    return "WEBVTT\n\n" + "\n".join(cue for _, cue in cues)


@runtime_checkable
class ASREngine(Protocol):
    """
    ASR 引擎抽象接口。
    所有引擎实现必须遵循此接口。
    """

    @property
    def capabilities(self) -> EngineCapabilities:
        """Return the capabilities of the currently loaded model."""
        ...

    def load(self) -> None:
        """
        加载模型到内存/显存。
        这一步可能触发模型下载（如果本地不存在）。
        """
        ...

    def transcribe_file(
        self, file_path: str, language: str = "auto", **kwargs: Any
    ) -> str | dict[str, Any]:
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
