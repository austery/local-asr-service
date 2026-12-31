"""Model-free checks for Cohere transcript and subtitle normalization."""

import math
from types import SimpleNamespace

import pytest

from src.adapters.cohere_output import (
    CohereWord,
    build_word_cues,
    format_cohere_output,
    normalize_cohere_chunks,
)
from src.core.base_engine import TranscriptionOutputError


def _word(word: str, start: float, end: float) -> CohereWord:
    return {"word": word, "start": start, "end": end}


@pytest.mark.parametrize(("language", "first", "second", "expected"), [
    ("zh", "你好", "世界", "你好世界"),
    ("ja", "今日", "です", "今日です"),
    ("en", "Hello", "world", "Hello world"),
    ("auto", "你好", "世界!", "你好世界!"),
    ("auto", "Hello", "世界", "Hello 世界"),
])
def test_chunk_and_segment_formats_and_recording_offsets(
    language: str, first: str, second: str, expected: str,
) -> None:
    results: list[object] = [
        SimpleNamespace(segments=[{"start": 0, "end": 1, "text": first, "words": [
            _word(first, 0.25, 0.75),
        ]}]),
        {"segments": [SimpleNamespace(start=0.5, end=1.5, text=second, words=[
            {"text": second, "start": 0.75, "end": 1.25},
        ])]},
    ]
    assert normalize_cohere_chunks(results, [0.0, 10.0], 12.0, language) == {
        "text": expected, "language": language, "segments": [
            {"start": 0.0, "end": 1.0, "text": first, "words": [_word(first, 0.25, 0.75)]},
            {"start": 10.5, "end": 11.5, "text": second, "words": [_word(second, 10.75, 11.25)]},
        ],
    }


def test_joins_window_text_using_the_recording_language() -> None:
    result = {"text": "你好 世界", "segments": [
        {"text": "你好", "start": 0, "end": 1, "words": [{"word": "你好", "start": 0, "end": 1}]},
        {"text": "世界", "start": 1, "end": 2, "words": [{"word": "世界", "start": 1, "end": 2}]},
    ]}
    assert normalize_cohere_chunks([result], [0], 2, "auto")["text"] == "你好世界"


@pytest.mark.parametrize("words", [[], None])
def test_rejects_a_text_segment_without_timed_words_in_a_later_chunk(words: object) -> None:
    timed = {"segments": [{"text": "a b", "start": 0, "end": 1, "words": [
        {"word": "a", "start": 0, "end": 0.4}, {"word": "b", "start": 0.5, "end": 1}]}], "unaligned_words": []}
    untimed_segment: dict[str, object] = {"text": "private words", "start": 0, "end": 1}
    if words is not None:
        untimed_segment["words"] = words
    untimed = {"segments": [untimed_segment], "unaligned_words": []}
    with pytest.raises(TranscriptionOutputError) as error:
        normalize_cohere_chunks([timed, untimed], [0, 30], 31, "en")
    assert "private" not in str(error.value)
    assert str(error.value).startswith("Cohere returned transcript text without word timestamps")


@pytest.mark.parametrize("text", [".", "…", "?", "♪"])
def test_accepts_a_punctuation_only_segment_without_words(text: str) -> None:
    result = {"segments": [
        {"text": "a", "start": 0, "end": 1, "words": [{"word": "a", "start": 0, "end": 1}]},
        {"text": text, "start": 1, "end": 2, "words": []},
    ], "unaligned_words": []}
    assert len(normalize_cohere_chunks([result], [0], 2, "en")["segments"]) == 2
    alone = {"segments": [{"text": text, "start": 0, "end": 1, "words": []}], "unaligned_words": []}
    assert normalize_cohere_chunks([alone], [0], 2, "en")["segments"][0]["words"] == []


def test_accepts_a_segment_whose_words_were_assigned_to_its_neighbour() -> None:
    result = {"segments": [
        {"text": "a", "start": 0, "end": 1, "words": [
            {"word": "a", "start": 0, "end": 0.5}, {"word": "b", "start": 0.9, "end": 1.2}]},
        {"text": "b", "start": 1, "end": 2, "words": []},
    ], "unaligned_words": []}
    assert len(normalize_cohere_chunks([result], [0], 2, "en")["segments"]) == 2


def test_accepts_an_empty_text_segment_without_words() -> None:
    result = {"segments": [{"text": "  ", "start": 0, "end": 1, "words": []}], "unaligned_words": []}
    assert normalize_cohere_chunks([result], [0], 2, "en")["segments"][0]["words"] == []


@pytest.mark.parametrize("result", [
    {"text": "Hello"}, {"text": "Hello", "unaligned_words": None}, {"text": "Hello", "unaligned_words": []},
    SimpleNamespace(text="Hello"), SimpleNamespace(text="Hello", unaligned_words=None),
    SimpleNamespace(text="Hello", unaligned_words=[]),
])
def test_accepts_missing_or_empty_unaligned_words(result: object) -> None:
    assert normalize_cohere_chunks([result], [0], 2, "en") == {"text": "Hello", "language": "en", "segments": []}


@pytest.mark.parametrize("unaligned_words", ["", (), {"word": "private"}, False])
def test_rejects_malformed_unaligned_words(unaligned_words: object) -> None:
    result = {"text": "Hello", "unaligned_words": unaligned_words}
    with pytest.raises(TranscriptionOutputError, match=r"^Cohere returned invalid unaligned_words metadata\.$"):
        normalize_cohere_chunks([result], [0], 2, "en")


@pytest.mark.parametrize(("first", "second", "expected"), [
    ("用", "Python", "用 Python"),
    ("Python", "写", "Python 写"),
    ("用 Python", "API 写", "用 Python API 写"),
])
def test_zh_chunk_text_keeps_spaces_at_latin_boundaries(
    first: str, second: str, expected: str,
) -> None:
    results: list[object] = [{"text": first}, {"text": second}]
    assert normalize_cohere_chunks(results, [0.0, 10.0], 12.0, "zh")["text"] == expected


@pytest.mark.parametrize(("word", "message"), [
    (_word("bad", math.nan, 1.0), "invalid word timestamp"),
    (_word("bad", 0.0, math.inf), "invalid word timestamp"),
    (_word("bad", -0.1, 1.0), "invalid word timestamp interval"),
    (_word("bad", 1.0, 0.5), "invalid word timestamp interval"),
    (_word("bad", 0.5, 2.051), "outside the recording"),
])
def test_rejects_invalid_word_times(word: CohereWord, message: str) -> None:
    result = {"segments": [{"start": 0, "end": 2, "text": "bad", "words": [word]}]}
    with pytest.raises(TranscriptionOutputError, match=message):
        normalize_cohere_chunks([result], [0], 2, "en")


def test_rejects_a_decreasing_word_start_across_chunks() -> None:
    results: list[object] = [
        {"segments": [{"start": 0, "end": 1.04, "text": "first", "words": [_word("first", 1.02, 1.04)]}]},
        {"segments": [{"start": 0, "end": 1, "text": "second", "words": [_word("second", 0.0, 0.5)]}]},
    ]
    with pytest.raises(TranscriptionOutputError, match="timestamps decrease"):
        normalize_cohere_chunks(results, [0, 1], 2, "en")


def test_accepts_equal_word_starts_and_the_duration_tolerance() -> None:
    words = [_word("A", 1.0, 1.0), _word("word", 1.0, 1.05)]
    result = {"segments": [{"start": 0, "end": 1, "text": "A word", "words": words}]}
    assert normalize_cohere_chunks([result], [0], 1, "en")["segments"][0]["words"] == words


@pytest.mark.parametrize("punctuation", tuple("。！？.!?"))
def test_sentence_punctuation_ends_a_cue(punctuation: str) -> None:
    words = [_word(f"One{punctuation}", 0.0, 0.5), _word("Two", 0.6, 1.0)]
    assert build_word_cues(words, "en") == [(0.0, 0.5, f"One{punctuation}"), (0.6, 1.0, "Two")]


def test_pause_threshold_splits_at_exactly_point_eight_seconds() -> None:
    words = [_word("A", 0.0, 0.4), _word("B", 1.2, 1.4), _word("C", 2.19, 2.8)]
    assert build_word_cues(words, "en") == [(0.0, 0.4, "A"), (1.2, 2.8, "B C")]


def test_cue_duration_limit_includes_exactly_seven_seconds() -> None:
    words = [_word("A", 0.0, 3.5), _word("B", 3.5, 7.0), _word("C", 7.0, 7.1)]
    assert build_word_cues(words, "en") == [(0.0, 7.0, "A B"), (7.0, 7.1, "C")]


@pytest.mark.parametrize(("language", "first", "second", "next_word", "expected"), [
    ("zh", "字" * 21, "语" * 21, "词", "字" * 21 + "语" * 21),
    ("auto", "字" * 21, "语" * 21, "词", "字" * 21 + "语" * 21),
    ("en", "a" * 41, "b" * 42, "c", "a" * 41 + " " + "b" * 42),
])
def test_cue_length_includes_separators_and_uses_language_limit(
    language: str, first: str, second: str, next_word: str, expected: str,
) -> None:
    words = [_word(first, 0.0, 0.1), _word(second, 0.1, 0.2), _word(next_word, 0.2, 0.3)]
    assert build_word_cues(words, language) == [(0.0, 0.2, expected), (0.2, 0.3, next_word)]


def test_korean_cues_keep_spaces_between_words() -> None:
    # Korean is written with spaces; upstream alignment only drops them for zh and ja.
    words = [_word("안녕하세요", 0.0, 0.5), _word("여러분", 0.5, 0.9)]
    assert build_word_cues(words, "ko") == [(0.0, 0.9, "안녕하세요 여러분")]


def test_cue_start_is_clamped_and_zero_width_cues_remain_visible() -> None:
    words = [_word("First.", 0.0, 0.5), _word("Next!", 0.25, 0.4), _word("  ", 0.42, 0.5)]
    assert build_word_cues(words, "en") == [(0.0, 0.5, "First."), (0.5, 0.501, "Next!")]


def test_zero_width_at_a_half_millisecond_renders_a_valid_vtt_interval() -> None:
    result = {"segments": [{"start": 0, "end": 1, "text": "Word", "words": [
        _word("Word", 0.0015, 0.0015),
    ]}]}
    output = normalize_cohere_chunks([result], [0], 1, "en")
    assert format_cohere_output(output, "vtt") == "WEBVTT\n\n1\n00:00:00.002 --> 00:00:00.003\nWord\n"


@pytest.mark.parametrize("output_format", ["srt", "vtt"])
def test_nonempty_text_without_words_cannot_be_subtitled(output_format: str) -> None:
    output = normalize_cohere_chunks([{"text": "Untimed"}], [0.0], 2.0, "en")
    with pytest.raises(TranscriptionOutputError, match="cohere-transcribe-2b returned text without word timestamps"):
        format_cohere_output(output, output_format)
    assert format_cohere_output(output, "txt") == "Untimed"


def test_silence_is_a_valid_empty_subtitle_document() -> None:
    output = normalize_cohere_chunks([{"text": ""}], [0.0], 2.0, "en")
    assert format_cohere_output(output, "srt") == ""
    assert format_cohere_output(output, "vtt") == "WEBVTT\n\n"
