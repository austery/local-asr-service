"""Read one unattributed, clean-verbatim reference stream from human WebVTT."""

from __future__ import annotations

import math
import re
from html import unescape
from pathlib import Path

from benchmarks.ami_reference_words import ReferenceWord

TIMESTAMP = r"(?:\d{2,}:)?[0-5]\d:[0-5]\d\.\d{3}"
CUE_TIMING = re.compile(rf"^({TIMESTAMP})[ \t]+-->[ \t]+({TIMESTAMP})(?:[ \t]+.*)?$")
TAG = re.compile(r"<[^>]*>")
ANNOTATION = re.compile(r"\[[^\]]*\]")
SPEAKER_MARKER = re.compile(r"^\s*-[ \t]+")
# The Hoover captions mark these non-word events with parentheses.
HOOVER_SOUND = re.compile(r"\((?:upbeat classical music|gentle music|crosstalk)\)", re.I)


def _seconds(value: str) -> float:
    *hours, minutes, seconds = value.split(":")
    return (int(hours[0]) * 3600 if hours else 0) + int(minutes) * 60 + float(seconds)


def _cue_tokens(lines: list[str]) -> list[str]:
    tokens = []
    for line in lines:
        line = SPEAKER_MARKER.sub("", unescape(TAG.sub("", line)))
        line = ANNOTATION.sub(" ", line)
        if not HOOVER_SOUND.fullmatch(line.strip()):
            tokens.extend(line.split())
    return tokens


def parse_vtt(source: str, start: float, end: float) -> list[ReferenceWord]:
    """Estimate word times uniformly within each cue. Select onsets in [start, end)."""
    if not all(map(math.isfinite, (start, end))) or not 0 <= start < end:
        raise ValueError("Reference window must be finite, nonnegative and increasing")
    source = source.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    header, *blocks = re.split(r"\n(?:[ \t]*\n)+", source.strip())
    if re.fullmatch(r"WEBVTT(?:[ \t].*)?", header.split("\n", 1)[0]) is None:
        raise ValueError("Expected a WEBVTT header")

    words = []
    for block in blocks:
        first, *lines = block.splitlines()
        if re.fullmatch(r"NOTE(?:[ \t].*)?|STYLE|REGION", first):
            continue
        timing = first if "-->" in first else lines.pop(0) if lines else ""
        match = CUE_TIMING.fullmatch(timing)
        if match is None:
            raise ValueError(f"Invalid WebVTT cue timing: {timing!r}")
        onset, offset = map(_seconds, match.groups())
        if onset >= offset:
            raise ValueError(f"Non-increasing WebVTT cue: {timing!r}")
        tokens = _cue_tokens(lines)
        if not tokens or offset <= start or onset >= end:
            continue
        step = (offset - onset) / len(tokens)
        for index, token in enumerate(tokens):
            word_start = onset + index * step
            if start <= word_start < end:
                word_end = offset if index + 1 == len(tokens) else onset + (index + 1) * step
                words.append(ReferenceWord(token, word_start, word_end))
    return sorted(words, key=lambda word: word.start)


def read_reference_words(path: Path, start: float, end: float) -> list[ReferenceWord]:
    return parse_vtt(path.read_text(encoding="utf-8-sig"), start, end)
