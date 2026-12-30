"""The one SRT format: numbering, time text, blank lines and the final newline."""

import pytest

from src.core.base_engine import TranscriptionOutputError, render_srt


@pytest.mark.parametrize(("cues", "expected"), [
    pytest.param([], "", id="no-cues"),
    pytest.param([(0, 1, "a")], "1\n00:00:00,000 --> 00:00:01,000\na\n", id="one-final-newline"),
    pytest.param(
        [(5, 6, "late"), (1, 2, "early")],
        "1\n00:00:05,000 --> 00:00:06,000\nlate\n\n2\n00:00:01,000 --> 00:00:02,000\nearly\n",
        id="keeps-order",
    ),
    pytest.param([(2.0, 2.0, "a")], "1\n00:00:02,000 --> 00:00:02,000\na\n", id="equal-times"),
    pytest.param(
        [(0, 1, "one\n\n \ntwo\n")], "1\n00:00:00,000 --> 00:00:01,000\none\ntwo\n", id="drops-blank-lines"
    ),
    pytest.param([(0, 1, "<i>a & b</i>")], "1\n00:00:00,000 --> 00:00:01,000\n<i>a & b</i>\n", id="no-escape"),
    pytest.param(
        [(0, 1, " \n"), (1, 2, "b")], "1\n00:00:01,000 --> 00:00:02,000\nb\n", id="skips-a-cue-without-text"
    ),
])
def test_document(cues: list[tuple[float, float, str]], expected: str) -> None:
    assert render_srt(cues) == expected


@pytest.mark.parametrize(("seconds", "expected"), [
    (0, "00:00:00,000"),
    (-1, "00:00:00,000"),
    (-0.1, "00:00:00,000"),
    (1.234, "00:00:01,234"),
    (1.5, "00:00:01,500"),
    (5, "00:00:05,000"),
    (59.9996, "00:01:00,000"),
    (65, "00:01:05,000"),
    (3599.9996, "01:00:00,000"),
    (3661.234, "01:01:01,234"),
    (3661.5, "01:01:01,500"),
])
def test_time_text(seconds: float, expected: str) -> None:
    assert render_srt([(seconds, seconds, "a")]) == f"1\n{expected} --> {expected}\na\n"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 1e308])
@pytest.mark.parametrize("position", ["start", "end"])
def test_unrepresentable_time_is_rejected(value: float, position: str) -> None:
    cue = (value, 1.0, "a") if position == "start" else (0.0, value, "a")
    with pytest.raises(TranscriptionOutputError, match="invalid SRT cue time"):
        render_srt([cue])
