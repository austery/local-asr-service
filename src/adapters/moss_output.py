"""Validate upstream MOSS output and normalize public text/speaker fields.

No model inference or speaker reconciliation lives here. Interior gaps are
allowed because real recordings contain silence; the long-form English benchmark
found gaps of up to about 50 seconds that were silence in the human reference.
Truncation is detected by the token cap and by an uncovered tail.
"""

import logging
import math
import re
from dataclasses import dataclass
from typing import NamedTuple, TypedDict

from src.core.base_engine import render_srt, render_webvtt

logger = logging.getLogger(__name__)

_SEGMENT_PATTERN = re.compile(
    r"\[(\d+(?:\.\d+)?)\]\[(S\d+)\](.*?)\[(\d+(?:\.\d+)?)\]", re.DOTALL
)
_LOGGED_GAP_SECONDS = 10.0
_ENDPOINT_TOLERANCE_SECONDS = 0.25


@dataclass(frozen=True)
class MossOutputRules:
    """What one language accepts as complete, ordered output."""

    language: str
    max_tail_seconds: float
    start_step_back_seconds: float
    # Keeps a value exactly on a limit from failing through binary rounding (16.01 - 0.5).
    float_slack: float = 0.0


# The benchmark's largest legitimate uncovered English tail was 16.5 s (AMI IS1009a).
ENGLISH_OUTPUT = MossOutputRules("en", 30.0, 0.0)
# The largest in 16 Mandarin runs was 9.2 s, and the largest step back 0.14 s (SPEC-019).
MANDARIN_OUTPUT = MossOutputRules("zh", 15.0, 0.5, float_slack=1e-6)


class MossSegment(TypedDict):
    start: float
    end: float
    speaker: str
    text: str


class MossPayload(TypedDict):
    text: str
    segments: list[MossSegment]
    duration: float
    language: str


class MossTranscript(NamedTuple):
    payload: MossPayload
    covered_end: float


class UncoveredMossTail(ValueError):
    """An otherwise valid transcript leaves a long tail."""

    def __init__(self, transcript: MossTranscript, limit: float) -> None:
        super().__init__(
            f"MOSS output leaves an uncovered tail over {limit:g} seconds; it may have stopped early."
        )
        self.transcript = transcript


@dataclass(frozen=True)
class _Segment:
    start: float
    end: float
    speaker: str
    text: str

    def to_dict(self) -> MossSegment:
        return {"start": self.start, "end": self.end, "speaker": self.speaker, "text": self.text}


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError("MOSS produced a non-finite or invalid timestamp.")
    return float(value)


def _normalize_segment(value: object, duration: float) -> _Segment:
    if not isinstance(value, dict):
        raise ValueError("MOSS produced an invalid segment.")
    start, end = _timestamp(value.get("start")), _timestamp(value.get("end"))
    speaker, text = value.get("speaker_id"), value.get("text")
    if not isinstance(speaker, str) or re.fullmatch(r"S\d+", speaker) is None:
        raise ValueError("MOSS produced a segment without a valid speaker label.")
    if not isinstance(text, str) or not text.startswith(f"[{speaker}]"):
        raise ValueError("MOSS segment text and speaker label disagree.")
    text = text.removeprefix(f"[{speaker}]").strip()
    if not text or start < 0 or end <= start or end > duration + _ENDPOINT_TOLERANCE_SECONDS:
        raise ValueError("MOSS produced empty text or an out-of-bounds segment.")
    end = min(end, duration)
    if start >= end:
        raise ValueError("MOSS segment starts outside the recording.")
    return _Segment(start, end, speaker, text)


def _validate_raw_text(raw: object, segments: list[_Segment], duration: float) -> None:
    if not isinstance(raw, str):
        raise ValueError("MOSS returned no raw transcript.")
    matches = list(_SEGMENT_PATTERN.finditer(raw))
    if len(matches) != len(segments) or _SEGMENT_PATTERN.sub("", raw).strip():
        raise ValueError("MOSS output is incomplete or contains unparsed text; use a shorter recording.")
    for match, segment in zip(matches, segments, strict=True):
        expected = _Segment(
            float(match[1]), min(float(match[4]), duration), match[2], match[3].strip()
        )
        if expected != segment:
            raise ValueError("MOSS raw transcript and parsed segments disagree.")


def _order_segments(segments: list[_Segment], step_back: float) -> list[_Segment]:
    """Sort small steps back in time. Compare with the latest start, so they cannot add up."""
    latest_start = 0.0
    for segment in segments:
        if segment.start < latest_start - step_back:
            raise ValueError("MOSS produced unordered timestamps.")
        latest_start = max(latest_start, segment.start)
    return sorted(segments, key=lambda segment: segment.start)


def _coverage(segments: list[_Segment]) -> tuple[float, list[float]]:
    covered_until = 0.0
    long_gaps: list[float] = []
    for segment in segments:
        if segment.start - covered_until > _LOGGED_GAP_SECONDS:
            long_gaps.append(segment.start - covered_until)
        covered_until = max(covered_until, segment.end)
    return covered_until, long_gaps


def log_moss_run(result: object, duration: float, max_tokens: int) -> None:
    """Log how the run ended, before validation can reject it. Never log transcript text."""
    tokens = getattr(result, "generation_tokens", None)
    segments = getattr(result, "segments", None)
    ends = [
        end for segment in (segments if isinstance(segments, list) else [])
        if isinstance(segment, dict) and isinstance(end := segment.get("end"), int | float)
    ]
    logger.info(
        "MOSS run: output_tokens=%s cap_reached=%s covered_end=%s duration=%.2f",
        tokens if isinstance(tokens, int) else "unknown",
        isinstance(tokens, int) and tokens >= max_tokens,
        f"{max(ends):.2f}" if ends else "none", duration,
    )


def normalize_moss_output(
    result: object, duration: float, max_tokens: int, rules: MossOutputRules = ENGLISH_OUTPUT,
    *, check_tail: bool = True,
) -> MossTranscript:
    """Validate output and return its JSON payload and covered end."""
    tokens = getattr(result, "generation_tokens", None)
    if isinstance(tokens, bool) or not isinstance(tokens, int) or not 0 < tokens < max_tokens:
        raise ValueError("MOSS output token budget was exhausted or token metadata is invalid.")
    raw_segments = getattr(result, "segments", None)
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("MOSS returned no speaker segments.")
    segments = [_normalize_segment(segment, duration) for segment in raw_segments]
    _validate_raw_text(getattr(result, "text", None), segments, duration)
    # Compare with the raw text in its own order first. Sorting earlier would break that match.
    segments = _order_segments(segments, rules.start_step_back_seconds + rules.float_slack)
    covered_end, long_gaps = _coverage(segments)
    transcript = MossTranscript({
        "text": " ".join(segment.text for segment in segments),
        "segments": [segment.to_dict() for segment in segments],
        "duration": duration,
        "language": rules.language,
    }, covered_end)
    if check_tail and duration - covered_end > rules.max_tail_seconds + rules.float_slack:
        raise UncoveredMossTail(transcript, rules.max_tail_seconds)
    if long_gaps:
        logger.info(
            "MOSS output has %d uncovered interior spans over %.0f s (longest %.1f s).",
            len(long_gaps), _LOGGED_GAP_SECONDS, max(long_gaps),
        )
    return transcript


def format_moss_output(result: dict[str, object], output_format: str, with_timestamp: bool) -> str:
    """Render already validated segments as text, SRT or WebVTT."""
    raw_segments = result["segments"]
    assert isinstance(raw_segments, list)
    cues: list[tuple[float, float, str]] = []
    for segment in raw_segments:
        assert isinstance(segment, dict)
        start, end = _timestamp(segment["start"]), _timestamp(segment["end"])
        cues.append((start, end, f"[{segment['speaker']}]: {segment['text']}"))
    if output_format == "vtt":
        return render_webvtt(cues)
    if output_format == "srt":
        return render_srt(cues)
    return "\n".join(
        (f"[{int(start // 60):02}:{int(start % 60):02}] " if with_timestamp else "") + text
        for start, _, text in cues
    )
