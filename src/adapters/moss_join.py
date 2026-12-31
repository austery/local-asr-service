"""Join MOSS parts: match speakers by time, and keep speech by time and text."""

import math
import re
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import NamedTuple

from src.adapters.moss_output import MossSegment

# SPEC-020 tested three minutes of overlap for speaker evidence.
OVERLAP_SECONDS = 180.0
# SPEC-020 used parts of at most 30 minutes in the long recording tests.
PART_SECONDS = 1800.0
# The saved overlap outputs set the minimum solo speech two labels must share.
_MIN_SHARED_SECONDS = 3.0
# The saved overlap outputs require twice as much shared speech as any rival.
_LEAD = 2.0
# The saved overlap outputs require half of the smaller label's solo speech.
_MIN_FRACTION = 0.5
# The experiment counted gaps of at least 300 ms in both parts as pauses.
_MIN_PAUSE_SECONDS = 0.3
# The experiment kept cuts 30 s from either part edge.
_CUT_EDGE_SECONDS = 30.0
# Binary rounding of summed spans must not move a value that is exactly on a limit.
_SLACK = 1e-6
_MIN_SEGMENT_SECONDS = 0.001
# A dropped segment comes back when more than this share of its time or of its text is missing.
_MAX_MISSING_SHARE = 0.5
# Or when more words than this are missing. Good runs differ by at most 8 letters in one segment there.
_MAX_MISSING_WORDS = 10
# Two good runs of the same audio differ by at most 1.23 s in one stretch in the 22 saved overlaps.
_MAX_LOST_SECONDS = 2.0
# So the two parts can date the same words this far apart.
_TEXT_WINDOW_SECONDS = 1.5
# Bounds the text comparison. Real segments stay far below it. Only a runaway segment can pass it.
_MAX_TEXT_PAIRS = 50_000_000
# A Chinese character counts as a word. Single letters would match between unrelated English sentences.
_CHINESE = "\u3007\u3400-\u9fff\U00020000-\U0003ffff"
_WORD = re.compile(rf"[{_CHINESE}]|[^\W_{_CHINESE}]+")

type Span = tuple[float, float]
type Speech = dict[str, list[Span]]
type Shares = dict[tuple[str, str], float]


class Part(NamedTuple):
    start: float
    end: float
    segments: list[MossSegment]


@dataclass(frozen=True)
class JoinReport:
    cut: float
    method: str
    split_seconds: float
    links: dict[str, str]
    new_labels: list[str]


@dataclass(frozen=True)
class Joined:
    segments: list[MossSegment]
    unlinked_speakers: list[str]
    reports: list[JoinReport]
    # Per join: the dropped segments that came back.
    restored: list[list[MossSegment]]


def plan(duration: float, *, at_least_two: bool = False) -> list[Span]:
    """Use equal parts to avoid a short last part."""
    if duration <= PART_SECONDS and not at_least_two:
        return [(0.0, duration)]
    count = max(2, math.ceil((duration - OVERLAP_SECONDS) / (PART_SECONDS - OVERLAP_SECONDS)))
    step = (duration - OVERLAP_SECONDS) / count
    starts = [round(i * step, 2) for i in range(count)]
    if duration - starts[-1] > PART_SECONDS:
        # Rounding down made the last part too long. Rounding up keeps every part within the limit.
        starts = [math.ceil(round(i * step * 100, 6)) / 100 for i in range(count)]
    return [*zip(starts, [round(start + OVERLAP_SECONDS, 2) for start in starts[1:]] + [duration], strict=True)]


def globalize(segments: list[MossSegment], offset: float) -> list[MossSegment]:
    shifted: list[MossSegment] = []
    for segment in segments:
        start = round(segment["start"] + offset, 3)
        # Rounding must not close a very short segment. A subtitle cue needs a length.
        end = max(round(segment["end"] + offset, 3), round(start + _MIN_SEGMENT_SECONDS, 3))
        shifted.append(MossSegment(start=start, end=end, speaker=segment["speaker"], text=segment["text"]))
    return sorted(shifted, key=lambda segment: segment["start"])


def _union(spans: list[Span]) -> list[Span]:
    merged: list[Span] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def _solo_speech(segments: list[MossSegment], lo: float, hi: float) -> Speech:
    spans: Speech = {}
    for segment in segments:
        start, end = max(lo, segment["start"]), min(hi, segment["end"])
        if end > start:
            spans.setdefault(segment["speaker"], []).append((start, end))
    spans = {label: _union(intervals) for label, intervals in spans.items()}

    edges = sorted({edge for intervals in spans.values() for interval in intervals for edge in interval})
    solo: Speech = {label: [] for label in spans}
    for start, end in zip(edges, edges[1:], strict=False):
        active = [
            label for label, intervals in spans.items()
            if any(left <= start and end <= right for left, right in intervals)
        ]
        if len(active) == 1:
            solo[active[0]].append((start, end))
    return {label: _union(intervals) for label, intervals in solo.items()}


def _total(spans: list[Span]) -> float:
    return sum(end - start for start, end in spans)


def _shared(first: list[Span], second: list[Span]) -> float:
    return sum(max(0.0, min(b, d) - max(a, c)) for a, b in first for c, d in second)


def match(
    before: list[MossSegment], after: list[MossSegment], lo: float, hi: float,
) -> dict[str, str]:
    """Return links from labels of the later part to labels of the earlier part."""
    first, second = _solo_speech(before, lo, hi), _solo_speech(after, lo, hi)
    shares = {(a, b): _shared(first[a], second[b]) for a in first for b in second}
    links: dict[str, str] = {}
    for later in second:
        earlier = max(first, key=lambda label: shares[label, later], default=None)
        if earlier is None:
            continue
        best = shares[earlier, later]
        rival = max(
            [shares[a, later] for a in first if a != earlier]
            + [shares[earlier, b] for b in second if b != later],
            default=0.0,
        )
        smaller = min(_total(first[earlier]), _total(second[later]))
        if best + _SLACK >= max(_MIN_SHARED_SECONDS, _LEAD * rival, _MIN_FRACTION * smaller):
            links[later] = earlier
    return links


def cut_time(
    before: list[MossSegment], after: list[MossSegment], lo: float, hi: float,
) -> tuple[float, str, float]:
    """Cut in the nearest common pause, or split as little speech as possible. Also return the split seconds."""
    left, right, middle = lo + _CUT_EDGE_SECONDS, hi - _CUT_EDGE_SECONDS, (lo + hi) / 2
    busy = _union([
        (seg["start"], seg["end"])
        for seg in before + after if seg["end"] > lo and seg["start"] < hi
    ])
    pauses: list[tuple[float, float]] = []
    last = lo
    for start, end in [*busy, (hi, hi)]:
        # No slack here: a pause that rounding hides only moves the cut to another valid place.
        if start - last >= _MIN_PAUSE_SECONDS:
            point = min(max(middle, last + _MIN_PAUSE_SECONDS / 2), start - _MIN_PAUSE_SECONDS / 2)
            if left <= point <= right:
                pauses.append((abs(point - middle), point))
        last = max(last, end)
    if pauses:
        return round(min(pauses)[1], 3), "pause", 0.0

    near = [seg for seg in before + after if seg["end"] > left and seg["start"] < right]

    def rank(point: float) -> tuple[float, float]:
        cost = sum(
            min(point - seg["start"], seg["end"] - point)
            for seg in near if seg["start"] < point < seg["end"]
        )
        return round(cost, 2), abs(point - middle)

    candidates = {point for seg in near for point in (seg["start"], seg["end"]) if left <= point <= right}
    # The window edges matter when one turn fills the overlap. A cut at its middle could drop both
    # versions, because the two parts date the turn a little differently.
    cut = min(sorted(candidates | {left, middle, right}), key=rank)
    return round(cut, 3), "no pause", rank(cut)[0]


def _middle(segment: MossSegment) -> float:
    return (segment["start"] + segment["end"]) / 2


def _speech(segments: Iterable[MossSegment]) -> list[Span]:
    return _union([(segment["start"], segment["end"]) for segment in segments])


def _uncovered(segment: MossSegment, cover: list[Span]) -> float:
    start, end = segment["start"], segment["end"]
    first = max(0, bisect_right(cover, (start, math.inf)) - 1)
    last = bisect_right(cover, (end, math.inf))
    return end - start - _shared([(start, end)], cover[first:last])


def _lost_stretches(speech: list[Span], cover: list[Span]) -> list[tuple[Span, float]]:
    """Return each stretch without kept speech and the seconds of `speech` lost in it.

    Only kept speech ends a stretch. A pause between lost sentences does not, or a run of short
    sentences would pass one by one.
    """
    edges = [(-math.inf, -math.inf), *cover, (math.inf, math.inf)]
    stretches: list[tuple[Span, float]] = []
    index = 0
    for (_, left), (right, _) in zip(edges, edges[1:], strict=False):
        while index < len(speech) and speech[index][1] <= left:
            index += 1
        lost, ahead = 0.0, index
        while ahead < len(speech) and speech[ahead][0] < right:
            lost += min(speech[ahead][1], right) - max(speech[ahead][0], left)
            ahead += 1
        if lost > 0:
            stretches.append(((left, right), lost))
    return stretches


def _words(segment: MossSegment, lo: float = -math.inf, hi: float = math.inf) -> list[str]:
    """Return the words that a segment has from `lo` to `hi`, if it speaks evenly."""
    words = _WORD.findall(segment["text"].casefold())
    start, end = segment["start"], segment["end"]
    first = (max(lo, start) - start) / (end - start) * len(words)
    last = (min(hi, end) - start) / (end - start) * len(words)
    return words[math.floor(first + _SLACK):math.ceil(last - _SLACK)]


def _found(words: list[str], other_words: list[str]) -> int:
    """Return how many words are in the other words, in order."""
    if words == other_words:
        return len(words)
    if len(words) * len(other_words) > _MAX_TEXT_PAIRS:
        return 0
    return sum(block.size for block in SequenceMatcher(None, words, other_words, autojunk=False).get_matching_blocks())


def _belongs_to_another(other: MossSegment, segment: MossSegment, own: list[MossSegment]) -> bool:
    """Whether a kept segment is the other part's version of a neighbour and says nothing about `segment`.

    It is when a neighbour has the same words, or has all of them and `segment` does not.
    """
    words, segment_words = _words(other), _words(segment)
    if words == segment_words:
        return False
    neighbours = [_words(neighbour) for neighbour in own if neighbour is not segment]
    return words in neighbours or (
        _found(words, segment_words) < len(words)
        and any(_found(words, neighbour) == len(words) for neighbour in neighbours)
    )


def _lacks_text(segment: MossSegment, own: list[MossSegment], others: list[MossSegment]) -> bool:
    """Whether the other part's kept text lacks too many words of a segment at that time.

    Time alone cannot see a second voice under another, or different words. Similar words nearby must
    not hide a lost sentence, so a neighbour counts only near the segment, and not at all when it is
    the other version of another sentence.
    """
    words = _words(segment)
    lo, hi = segment["start"] - _TEXT_WINDOW_SECONDS, segment["end"] + _TEXT_WINDOW_SECONDS

    def near(part: list[MossSegment]) -> list[MossSegment]:
        return sorted((seg for seg in part if seg["start"] < hi and seg["end"] > lo), key=lambda seg: seg["start"])

    own_near = near(own)
    other_words = [
        word for other in near(others) if not _belongs_to_another(other, segment, own_near)
        for word in _words(other, lo, hi)
    ]
    missing = len(words) - _found(words, other_words)
    return missing > _MAX_MISSING_WORDS or missing > _MAX_MISSING_SHARE * len(words)


def _restore(parts: list[list[MossSegment]], cuts: list[float]) -> tuple[list[MossSegment], list[list[MossSegment]]]:
    """Return the segments on their side of each cut, and per join the dropped ones that must come back.

    One part can miss a sentence, or the parts can divide speech at different points. The midpoint rule
    may then drop words from both. Repeating a turn is better than losing words silently.
    """
    bounds = [-math.inf, *cuts, math.inf]
    kept: list[list[MossSegment]] = [[] for _ in parts]
    dropped: list[tuple[int, int, MossSegment]] = []
    for index, part in enumerate(parts):
        for segment in part:
            if _middle(segment) < bounds[index]:
                dropped.append((index, index - 1, segment))
            elif _middle(segment) >= bounds[index + 1]:
                dropped.append((index, index + 1, segment))
            else:
                kept[index].append(segment)
    segments = [segment for part in kept for segment in part]
    speech, cover = _speech(segment for part in parts for segment in part), _speech(segments)
    lost = [_uncovered(segment, cover) for _, _, segment in dropped]
    share = [seconds / (segment["end"] - segment["start"]) for seconds, (_, _, segment) in zip(lost, dropped, strict=True)]

    restored: list[list[MossSegment]] = [[] for _ in cuts]
    # Most lost speech first, or a short reply could split the gap of a longer sentence. Then least
    # repetition: a long turn could cover the missing sentence and repeat far more speech.
    for position in sorted(range(len(dropped)), key=lambda item: (-lost[item], -share[item])):
        index, other, segment = dropped[position]
        uncovered = _uncovered(segment, cover)
        needed = uncovered > _MAX_MISSING_SHARE * (segment["end"] - segment["start"]) + _SLACK
        if not needed and uncovered > _SLACK:
            needed = any(
                seconds > _MAX_LOST_SECONDS + _SLACK and _shared([(segment["start"], segment["end"])], [stretch]) > _SLACK
                for stretch, seconds in _lost_stretches(speech, cover)
            )
        if needed or _lacks_text(segment, parts[index], kept[other]):
            kept[index].append(segment)
            restored[min(index, other)].append(segment)
            segments.append(segment)
            cover = _speech(segments)
    return sorted(segments, key=lambda seg: seg["start"]), restored


def _remap(segments: list[MossSegment], names: dict[str, str]) -> list[MossSegment]:
    remapped: list[MossSegment] = []
    for segment in segments:
        renamed = segment.copy()
        renamed["speaker"] = names[segment["speaker"]]
        remapped.append(renamed)
    return remapped


def _first_names(segments: list[MossSegment]) -> tuple[dict[str, str], int]:
    labels = dict.fromkeys(segment["speaker"] for segment in segments)
    highest = max((int(label[1:]) for label in labels), default=0)
    names: dict[str, str] = {}
    used: set[int] = set()
    for label in labels:
        number = int(label[1:])
        if number in used:
            highest += 1
            number = highest
            label_out = f"S{number:02}"
        else:
            label_out = label if label.isascii() and len(label) >= len("S01") else f"S{number:02}"
        names[label] = label_out
        used.add(number)
    return names, highest


def join(parts: list[Part]) -> Joined:
    """Link adjacent parts and keep segments on the side that holds their midpoint."""
    first_names, highest = _first_names(parts[0].segments)
    before = _remap(parts[0].segments, first_names)
    mapped = [before]
    reports: list[JoinReport] = []
    new_labels: set[str] = set()
    for earlier, later in zip(parts, parts[1:], strict=False):
        after = later.segments
        links = match(before, after, later.start, earlier.end)
        names = dict(links)
        new: list[str] = []
        labels = sorted(
            dict.fromkeys(segment["speaker"] for segment in after),
            key=lambda label: min(segment["start"] for segment in after if segment["speaker"] == label),
        )
        for label in labels:
            if label not in links:
                highest += 1
                names[label] = f"S{highest:02}"
                new.append(names[label])
        after = _remap(after, names)
        new_labels.update(new)
        mapped.append(after)
        cut, method, split_seconds = cut_time(before, after, later.start, earlier.end)
        reports.append(JoinReport(cut, method, split_seconds, links, new))
        before = after

    segments, restored = _restore(mapped, [report.cut for report in reports])
    unlinked = list(dict.fromkeys(
        segment["speaker"] for segment in segments if segment["speaker"] in new_labels
    ))
    return Joined(segments, unlinked, reports, restored)
