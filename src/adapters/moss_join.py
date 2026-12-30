"""Join MOSS parts using only their timed segments."""

import math
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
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
# The shared-label experiment compared the two largest shares.
_MARK_SPEAKERS = 2
# The saved overlap outputs require half of the smaller label's solo speech.
_MIN_FRACTION = 0.5
# The experiment counted gaps of at least 300 ms in both parts as pauses.
_MIN_PAUSE_SECONDS = 0.3
# The experiment kept cuts 30 s from either part edge.
_CUT_EDGE_SECONDS = 30.0
# Binary rounding of summed spans must not move a value that is exactly on a limit.
_SLACK = 1e-6
_MIN_SEGMENT_SECONDS = 0.001
# Speech this long may vanish from a join or a repeat. Two good runs of the same audio differ by
# pauses and turn ends: at most 1.23 s in one stretch in the 22 saved overlaps.
MAX_LOST_SECONDS = 2.0
# A dropped segment counts as unheard above half its length and this. No segment of those overlaps does.
_MIN_UNHEARD_SECONDS = 0.5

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
    earlier_marks: list[str]
    later_marks: list[str]


@dataclass(frozen=True)
class Joined:
    segments: list[MossSegment]
    unlinked_speakers: list[str]
    reports: list[JoinReport]

    @property
    def marked_parts(self) -> set[int]:
        return {
            part
            for index, report in enumerate(self.reports)
            for part, labels in ((index, report.earlier_marks), (index + 1, report.later_marks))
            if labels
        }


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


def _marks(speech: Speech, other: Speech, shares: Shares) -> list[str]:
    marked: list[str] = []
    for label in speech:
        top = sorted((shares[label, rival] for rival in other), reverse=True)
        if len(top) >= _MARK_SPEAKERS and top[1] >= _MIN_SHARED_SECONDS - _SLACK and top[0] < _LEAD * top[1] - _SLACK:
            marked.append(label)
    return marked


def match(
    before: list[MossSegment], after: list[MossSegment], lo: float, hi: float,
) -> tuple[dict[str, str], list[str], list[str]]:
    """Return links and shared-label marks for the earlier and later parts."""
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
    return (
        links,
        _marks(first, second, shares),
        _marks(second, first, {(b, a): value for (a, b), value in shares.items()}),
    )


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


def _is_unheard(segment: MossSegment, cover: list[Span]) -> bool:
    """Whether most of a segment has no speech at its time. This finds a lost voice between kept replies."""
    half = (segment["end"] - segment["start"]) / 2
    return _uncovered(segment, cover) > max(_MIN_UNHEARD_SECONDS, half) + _SLACK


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


def lost_seconds(first: list[MossSegment], final: list[MossSegment]) -> float:
    """Return the speech of `first` that `final` lost: the worst stretch, or all unheard segments together.

    Compare by time. A plain total would hide lost sentences behind new speech elsewhere.
    """
    cover = _speech(final)
    worst = max((lost for _, lost in _lost_stretches(_speech(first), cover)), default=0.0)
    return max(worst, sum(_uncovered(segment, cover) for segment in first if _is_unheard(segment, cover)))


def _restore_lost(kept: list[MossSegment], dropped: list[MossSegment]) -> list[MossSegment]:
    """Return dropped segments that must come back, so that the join itself never loses speech.

    One part can miss a sentence, or the parts can divide one stretch at different points. The
    midpoint rule then drops it from both. Repeating a turn is better than losing words silently.
    """
    speech, cover = _speech([*kept, *dropped]), _speech(kept)
    restored: list[MossSegment] = []

    def share(segment: MossSegment) -> float:
        return _uncovered(segment, cover) / (segment["end"] - segment["start"])

    # Least repetition first: a long turn could cover the missing sentence and repeat far more speech.
    for segment in sorted((seg for seg in dropped if _uncovered(seg, cover) > _SLACK), key=share, reverse=True):
        needed = _is_unheard(segment, cover) or any(
            lost > MAX_LOST_SECONDS + _SLACK and _shared([(segment["start"], segment["end"])], [stretch]) > _SLACK
            for stretch, lost in _lost_stretches(speech, cover)
        )
        if needed:
            restored.append(segment)
            cover = _speech([*kept, *restored])
    return restored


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
        links, earlier_marks, later_marks = match(before, after, later.start, earlier.end)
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
        reports.append(JoinReport(cut, method, split_seconds, links, new, earlier_marks, later_marks))
        before = after

    bounds = [-1.0, *(report.cut for report in reports), math.inf]
    segments = [
        segment for index, part in enumerate(mapped) for segment in part
        if bounds[index] <= _middle(segment) < bounds[index + 1]
    ]
    dropped = [
        segment for index, part in enumerate(mapped) for segment in part
        if not bounds[index] <= _middle(segment) < bounds[index + 1]
    ]
    # Two short replies can each fall on the other side of the cut. Never turn speech into an empty result.
    segments += _restore_lost(segments, dropped) if segments else dropped
    segments.sort(key=lambda segment: segment["start"])
    unlinked = list(dict.fromkeys(
        segment["speaker"] for segment in segments if segment["speaker"] in new_labels
    ))
    return Joined(segments, unlinked, reports)
