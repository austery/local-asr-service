import pytest

from src.adapters.text import seconds_to_srt_time


@pytest.mark.parametrize(("seconds", "expected"), [
    (0, "00:00:00,000"),
    (-1, "00:00:00,000"),
    (1.234, "00:00:01,234"),
    (59.9996, "00:01:00,000"),
    (3661.234, "01:01:01,234"),
])
def test_seconds_to_srt_time(seconds: float, expected: str) -> None:
    assert seconds_to_srt_time(seconds) == expected
