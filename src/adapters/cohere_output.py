"""Normalize Cohere window output and build subtitles from aligned words."""

import math
import unicodedata
from typing import TypedDict

from src.adapters.text import join_transcript_texts
from src.core.base_engine import TranscriptionOutputError, render_srt, render_webvtt

_WORD_TIME_TOLERANCE = 0.05
_CUE_PAUSE = 0.8
_CUE_MAX_SECONDS = 7.0
_CUE_MAX_CJK_CHARS = 42
_CUE_MAX_OTHER_CHARS = 84
_MILLISECONDS_PER_SECOND = 1000
_SENTENCE_ENDS = tuple("。！？.!?")


class CohereWord(TypedDict):
    word: str
    start: float
    end: float


class CohereSegment(TypedDict):
    start: float
    end: float
    text: str
    words: list[CohereWord]


class CohereOutput(TypedDict):
    text: str
    language: str
    segments: list[CohereSegment]


def _field(record: object, name: str) -> object:
    return record.get(name) if isinstance(record, dict) else getattr(record, name, None)


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _mostly_cjk(text: str) -> bool:
    letters = [char for char in text if char.isalpha()]
    cjk_letters = sum(
        unicodedata.name(char, "").startswith(("CJK ", "HIRAGANA ", "KATAKANA ", "HANGUL "))
        for char in letters
    )
    return cjk_letters * 2 > len(letters)


def _uses_no_spaces(language: str, text: str) -> bool:
    return language in ("zh", "ja") or (language == "auto" and _mostly_cjk(text))


def _time(value: object, label: str) -> float:
    if isinstance(value, int | float) and not isinstance(value, bool):
        try:
            seconds = float(value)
        except OverflowError:
            seconds = math.inf
        if math.isfinite(seconds):
            return seconds
    raise TranscriptionOutputError(f"Cohere returned a non-finite or invalid {label} timestamp.")


def _interval(record: object, offset: float, label: str) -> tuple[float, float]:
    start = _time(_field(record, "start"), label)
    end = _time(_field(record, "end"), label)
    if not 0 <= start <= end:
        raise TranscriptionOutputError(f"Cohere returned an invalid {label} timestamp interval.")
    return start + offset, end + offset


def _normalize_segment(segment: object, offset: float) -> CohereSegment:
    start, end = _interval(segment, offset, "segment")
    words: list[CohereWord] = []
    raw_words = _field(segment, "words")
    if isinstance(raw_words, list):
        for raw_word in raw_words:
            word_start, word_end = _interval(raw_word, offset, "word")
            word = _text(_field(raw_word, "word")) or _text(_field(raw_word, "text"))
            words.append({"word": word, "start": word_start, "end": word_end})
    return {"start": start, "end": end, "text": _text(_field(segment, "text")), "words": words}


def _require_complete_alignment(result: object) -> None:
    unaligned_words = _field(result, "unaligned_words")
    if unaligned_words is None:
        return
    if not isinstance(unaligned_words, list):
        raise TranscriptionOutputError("Cohere returned invalid unaligned_words metadata.")
    if unaligned_words:
        raise TranscriptionOutputError(
            f"Cohere could not align {len(unaligned_words)} words with the audio. The transcript may "
            "not match the audio and its word timing is incomplete. Try another model such as paraformer."
        )


def normalize_cohere_chunks(
    results: list[object], chunk_offsets: list[float], duration: float, language: str
) -> CohereOutput:
    """Validate alignment, then offset word timestamps into the recording."""
    segments: list[CohereSegment] = []
    text_parts: list[str] = []
    for result, offset in zip(results, chunk_offsets, strict=True):
        _require_complete_alignment(result)
        raw_segments = _field(result, "segments")
        chunk_segments = (
            [_normalize_segment(segment, offset) for segment in raw_segments]
            if isinstance(raw_segments, list) else []
        )
        spoken = any(any(char.isalnum() for char in segment["text"]) for segment in chunk_segments)
        if spoken and not any(segment["words"] for segment in chunk_segments):
            # Upstream can lose every timed word of a chunk without listing them as unaligned.
            # Checked per chunk: per segment would reject words assigned to a neighbouring segment
            # and punctuation-only segments, which have no alignable characters.
            raise TranscriptionOutputError(
                "Cohere returned transcript text without word timestamps, so its word timing "
                "is incomplete. Try another model such as paraformer."
            )
        segments.extend(chunk_segments)
        segment_texts = [segment["text"] for segment in chunk_segments if segment["text"]]
        if segment_texts:
            text_parts.extend(segment_texts)
        elif result_text := _text(_field(result, "text")):
            text_parts.append(result_text)

    previous_start = 0.0
    for word in (word for segment in segments for word in segment["words"]):
        if not 0 <= word["start"] <= word["end"] <= duration + _WORD_TIME_TOLERANCE:
            raise TranscriptionOutputError("Cohere word timestamps fall outside the recording.")
        if word["start"] < previous_start:
            raise TranscriptionOutputError("Cohere word timestamps decrease within the recording.")
        previous_start = word["start"]

    return {"text": join_transcript_texts(text_parts), "language": language, "segments": segments}


def _cue(start: float, end: float, text: str) -> tuple[float, float, str]:
    start_ms = round(start * _MILLISECONDS_PER_SECOND)
    if round(end * _MILLISECONDS_PER_SECOND) <= start_ms:
        # Aligned words may have zero duration or overlap the previous cue.
        end = (start_ms + 1) / _MILLISECONDS_PER_SECOND
    return start, end, text


def build_word_cues(words: list[CohereWord], language: str) -> list[tuple[float, float, str]]:
    """Group ordered words without splitting a word or overlapping cues."""
    no_spaces = _uses_no_spaces(language, "".join(w["word"] for w in words))
    separator = "" if no_spaces else " "
    char_limit = _CUE_MAX_CJK_CHARS if no_spaces else _CUE_MAX_OTHER_CHARS
    cues: list[tuple[float, float, str]] = []
    start = end = 0.0
    text = ""
    for word in words:
        token = word["word"].strip()
        if not token:
            continue
        word_start, word_end = word["start"], word["end"]
        combined = f"{text}{separator}{token}"
        if text and (
            text.endswith(_SENTENCE_ENDS)
            or word_start - end >= _CUE_PAUSE - 1e-9
            or max(end, word_end) - start > _CUE_MAX_SECONDS
            or len(combined) > char_limit
        ):
            cues.append(_cue(start, end, text))
            text = ""
        if text:
            text = combined
            end = max(end, word_end)
        else:
            start = max(word_start, cues[-1][1]) if cues else word_start
            end = max(start, word_end)
            text = token
    if text:
        cues.append(_cue(start, end, text))
    return cues


def format_cohere_output(output: CohereOutput, output_format: str) -> str:
    if output_format == "txt":
        return output["text"]
    words = [word for segment in output["segments"] for word in segment["words"]]
    cues = build_word_cues(words, output["language"])
    if output["text"] and not cues:
        raise TranscriptionOutputError(
            "cohere-transcribe-2b returned text without word timestamps. "
            f"{output_format.upper()} cannot be built. Use response_format=verbose_json or text."
        )
    if output_format == "vtt":
        return render_webvtt(cues)
    return render_srt(cues)
