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


def srt_to_webvtt(subtitles: str) -> str:
    """Render the numbered SRT cues produced by the engines as WebVTT."""
    cues = []
    for block in re.split(r"\n{2,}(?=\d+\n)", subtitles.strip()):
        if not block:
            continue
        lines = block.splitlines()
        if not lines[1:] or not re.fullmatch(
            r"\d{2,}:\d{2}:\d{2},\d{3} --> \d{2,}:\d{2}:\d{2},\d{3}", lines[1]
        ):
            raise TranscriptionOutputError("Model returned invalid subtitle cues.")
        payload = "\n".join(line for line in lines[2:] if line.strip())
        if payload:
            cues.append("\n".join([lines[0], lines[1].replace(",", "."), escape(payload, quote=False)]))
    return "WEBVTT\n\n" + ("\n\n".join(cues) + "\n" if cues else "")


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
