from collections.abc import Iterable, Sequence
from unicodedata import category, east_asian_width

_HAN_AND_KANA_RANGES = (
    (0x3005, 0x3005),  # Ideographic iteration mark (々)
    (0x3007, 0x3007),  # Ideographic number zero (〇)
    (0x3021, 0x3029),  # Hangzhou numerals
    (0x3031, 0x3035),  # Vertical kana repeat marks
    (0x3038, 0x303B),  # Hangzhou tens and vertical ideographic iteration mark
    (0x3040, 0x30FF),  # Hiragana and Katakana, including ー
    (0x31F0, 0x31FF),  # Katakana Phonetic Extensions
    (0x3400, 0x4DBF),  # Han Extension A
    (0x4E00, 0x9FFF),  # Unified Han ideographs
    (0xF900, 0xFAFF),  # Han compatibility ideographs
    (0xFF66, 0xFF9F),  # Halfwidth Katakana
    (0x16FE3, 0x16FE3),  # Old Chinese iteration mark
    (0x1AFF0, 0x1B16F),  # Kana supplement and extensions
    (0x20000, 0x2EE5F),  # Han Extensions B through F and I
    (0x2F800, 0x2FA1F),  # Han compatibility ideographs supplement
    (0x30000, 0x3347F),  # Han Extensions G, H and J
)


def _is_cjk_or_fullwidth_punctuation(char: str) -> bool:
    return category(char).startswith("P") and east_asian_width(char) in {"W", "F", "H"}


def _edge_is_han_or_kana(characters: Iterable[str]) -> bool:
    for char in characters:
        if char.isalnum():
            code_point = ord(char)
            return any(start <= code_point <= end for start, end in _HAN_AND_KANA_RANGES)
    return False


def join_transcript_texts(parts: Sequence[str]) -> str:
    """Join stripped, nonempty parts without a space next to CJK or fullwidth punctuation.

    Otherwise omit the space only if the nearest alphanumeric on each side is Han or kana.
    """
    joined: list[str] = []
    previous = ""
    for part in parts:
        text = part.strip()
        if not text:
            continue
        if previous and not (
            _is_cjk_or_fullwidth_punctuation(previous[-1])
            or _is_cjk_or_fullwidth_punctuation(text[0])
            or (_edge_is_han_or_kana(reversed(previous)) and _edge_is_han_or_kana(text))
        ):
            joined.append(" ")
        joined.append(text)
        previous = text
    return "".join(joined)


def seconds_to_srt_time(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
