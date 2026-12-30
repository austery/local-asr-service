"""Model-free overlap rules and joins with planted speaker faults."""

import re

import pytest

from src.adapters import moss_join
from src.adapters.moss_join import Part, cut_time, globalize, join, lost_seconds, match, plan
from src.adapters.moss_output import MossSegment


def _segment(start: float, end: float, label: str, text: str = "turn") -> MossSegment:
    return MossSegment(start=start, end=end, speaker=label, text=text)


@pytest.mark.parametrize("duration", [1799.999, 1800.0, 1800.001, 3100.001, 5039.992, 17327.0, 18000.0])
def test_plan_covers_the_recording_with_equal_parts(duration: float) -> None:
    parts = plan(duration)
    assert parts[0][0] == 0 and parts[-1][1] == duration
    lengths = [end - start for start, end in parts]
    assert max(lengths) <= 1800 + 1e-9
    assert max(lengths) - min(lengths) <= 0.010001
    assert all(end - start == pytest.approx(180.0) for (_, end), (start, _) in zip(parts, parts[1:], strict=False))
    assert (len(parts) == 1) == (duration <= 1800.0)


@pytest.mark.parametrize("gap", [0.5, -1.0])
def test_permuted_labels_and_each_turn_once_over_two_cuts(gap: float) -> None:
    timeline = [
        _segment(start, start + 5.0 - gap, f"S{index % 3 + 1:02}", f"turn {index}")
        for index, start in enumerate(range(0, 1500, 5))
    ]
    parts = []
    for index, (start, end) in enumerate([(0, 720), (540, 1260), (1080, 1501)]):
        local = [
            _segment(
                seg["start"] - start, seg["end"] - start,
                f"S{(int(seg['speaker'][1:]) - 1 + index) % 3 + 1:02}", seg["text"],
            )
            for seg in timeline if start <= seg["start"] and seg["end"] <= end
        ]
        parts.append(Part(start, end, globalize(list(reversed(local)), start)))
    joined = join(parts)
    assert joined.segments == timeline
    assert joined.unlinked_speakers == []
    assert joined.marked_parts == set()
    assert [report.method for report in joined.reports] == ["pause" if gap > 0 else "no pause"] * 2
    assert all(len(report.links) == 3 for report in joined.reports)


def test_silent_speaker_gets_a_fresh_label_and_only_returned_labels_are_reported() -> None:
    joined = join([
        Part(0, 220, [_segment(0, 30, "S2"), _segment(100, 220, "S09")]),
        Part(40, 400, [
            _segment(41, 41.5, "S07"), _segment(100, 220, "S02"), _segment(240, 310, "S09"),
            _segment(320, 391, "S08"),
        ]),
        Part(220, 550, [
            _segment(240, 310, "S11"), _segment(320, 391, "S14"), _segment(400, 550, "S12"),
        ]),
    ])
    assert joined.reports[0].new_labels == ["S10", "S11", "S12"]
    assert joined.reports[1].new_labels == ["S13"]
    assert joined.unlinked_speakers == ["S11", "S12", "S13"]
    assert [seg["speaker"] for seg in joined.segments] == ["S02", "S09", "S11", "S12", "S13"]
    assert all(re.fullmatch(r"S[0-9]{2,}", seg["speaker"]) for seg in joined.segments)


def test_alternate_spellings_in_first_part_keep_distinct_numbers() -> None:
    joined = join([Part(0, 20, [_segment(0, 10, "S001"), _segment(10, 20, "S1")])])
    assert [seg["speaker"] for seg in joined.segments] == ["S001", "S02"]


def test_crosstalk_does_not_link_a_label() -> None:
    first = [_segment(0, 60, "S01")]
    second = [_segment(0, 60, "S02"), _segment(10, 40, "S03")]
    assert match(first, second, 0, 180) == ({"S02": "S01"}, [], [])


def test_crosstalk_alone_cannot_make_a_link() -> None:
    first = [_segment(0, 60, "S01")]
    second = [
        _segment(0, 60, "S02"), _segment(0, 20, "S03"),
        _segment(20, 40, "S04"), _segment(40, 60, "S05"),
    ]
    assert match(first, second, 0, 180) == ({}, [], [])


def test_unlinked_labels_follow_first_returned_appearance() -> None:
    joined = join([
        Part(0, 220, [_segment(0, 30, "S01")]),
        Part(40, 400, [
            _segment(45, 45.5, "S09"), _segment(170, 180, "S08"), _segment(190, 200, "S09"),
        ]),
    ])
    assert joined.reports[0].new_labels == ["S02", "S03"]
    assert joined.unlinked_speakers == ["S03", "S02"]


@pytest.mark.parametrize("shared", [2.999, 3.0])
def test_link_minimum_shared_seconds(shared: float) -> None:
    links, _, _ = match([_segment(0, 4, "S01")], [_segment(0, shared, "S02")], 0, 180)
    assert links == ({"S02": "S01"} if shared == 3 else {})


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize("rival", [3.001, 3.0])
def test_link_requires_twice_the_rival_on_each_side(swapped: bool, rival: float) -> None:
    merged = [_segment(0, 10, "S01")]
    separate = [_segment(0, 6, "S02"), _segment(6, 6 + rival, "S03")]
    before, after = (separate, merged) if swapped else (merged, separate)
    links, _, _ = match(before, after, 0, 180)
    expected = {"S01": "S02"} if swapped else {"S02": "S01"}
    assert links == (expected if rival == 3 else {})


@pytest.mark.parametrize("extra", [0.001, 0.0])
def test_link_requires_half_of_the_smaller_labels_time(extra: float) -> None:
    before = [_segment(0, 6 + extra, "S01")]
    after = [_segment(3 + extra, 10, "S02")]
    links, _, _ = match(before, after, 0, 180)
    assert links == ({"S02": "S01"} if extra == 0 else {})


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize(("larger", "smaller", "marked"), [
    (3.0, 2.999, False), (3.0, 3.0, True), (3.001, 3.001, True),
    (5.999, 3.0, True), (6.0, 3.0, False), (6.001, 3.0, False),
])
def test_shared_label_mark_uses_the_two_largest_shares_in_both_directions(
    swapped: bool, larger: float, smaller: float, marked: bool,
) -> None:
    merged = [_segment(0, 20, "S01")]
    separate = [
        _segment(0, 1, "S02"),
        _segment(2, 2 + larger, "S03"),
        _segment(10, 10 + smaller, "S04"),
    ]
    first, second = (separate, merged) if swapped else (merged, separate)
    links, first_marks, second_marks = match(first, second, 0, 180)
    if marked:
        assert links == {}
    expected = ([], ["S01"]) if swapped else (["S01"], [])
    assert (first_marks, second_marks) == (expected if marked else ([], []))


def test_pause_must_be_common_long_enough_and_inside_the_cut_window() -> None:
    common = [_segment(0, 15, "S01"), _segment(25, 62, "S01"), _segment(63, 180, "S01")]
    after = [*common, _segment(62.35, 63, "S02")]
    before = [*common, _segment(62, 62.05, "S02")]
    assert cut_time(before, after, 0, 180) == (62.2, "pause", 0.0)

    after[-1] = _segment(62.349, 63, "S02")
    cut, method, _ = cut_time(before, after, 0, 180)
    assert 30 <= cut <= 150
    assert method != "pause"


@pytest.mark.parametrize("later_end", [220.0, 219.98])
def test_one_turn_over_the_whole_overlap_is_kept_once(later_end: float) -> None:
    joined = join([
        Part(0, 220, [_segment(40, 220, "S01", "earlier version")]),
        Part(40, 260, [_segment(40, later_end, "S02", "later version")]),
    ])
    assert joined.reports[0].method == "no pause"
    assert len(joined.segments) == 1
    assert joined.segments[0]["speaker"] == "S01"


@pytest.mark.parametrize("swapped", [False, True])
def test_a_sentence_that_the_parts_date_differently_is_kept_once(swapped: bool) -> None:
    """The review case: a cut at 1230 drops both versions of one sentence, or keeps both when swapped."""
    one = [_segment(1140, 1169.85, "S01", "a"), _segment(1169.85, 1230, "S01", "b"), _segment(1230, 1231, "S01", "c"), _segment(1230.9, 1320, "S01", "d")]
    two = [_segment(1140, 1169.85, "S01", "a"), _segment(1169.85, 1229.5, "S01", "b"), _segment(1229.4, 1230.4, "S01", "c"), _segment(1230.3, 1320, "S01", "d")]
    first, second = (two, one) if swapped else (one, two)
    joined = join([
        Part(0, 1320, [_segment(0, 1140, "S01", "start"), *first]),
        Part(1140, 2460, [*second, _segment(1320, 2460, "S01", "end")]),
    ])
    assert [seg["text"] for seg in joined.segments] == ["start", "a", "b", "c", "d", "end"]
    assert joined.reports[0].split_seconds > 0


@pytest.mark.parametrize(("first_piece", "second_piece"), [(20, 20), (20, 10), (10, 20)])
def test_speech_that_the_parts_divide_at_different_points_is_never_lost(first_piece: int, second_piece: int) -> None:
    def turns(piece: int) -> list[MossSegment]:
        edges = [1140, *range(1140 + piece, 1320, 20), 1320]
        return [_segment(a, b, "S01", f"{a}") for a, b in zip(edges, edges[1:], strict=False)]

    joined = join([
        Part(0, 1320, [_segment(0, 1140, "S01"), *turns(first_piece)]),
        Part(1140, 2460, [*turns(second_piece), _segment(1320, 2460, "S01")]),
    ])
    times = [sum(seg["start"] <= tick < seg["end"] for seg in joined.segments) for tick in range(2460)]
    assert min(times) == 1
    assert sum(count > 1 for count in times) == (0 if first_piece == second_piece else 10)
    assert joined.segments == sorted(joined.segments, key=lambda seg: seg["start"])


def test_a_turn_that_only_one_part_has_survives_a_cut_just_inside_it() -> None:
    joined = join([
        Part(0, 1320, [_segment(0, 1229.998, "S01"), _segment(1229.998, 1240, "S01", "only here"), _segment(1240, 1320, "S01")]),
        Part(1140, 2460, [_segment(1140, 1230, "S01"), _segment(1240, 2460, "S01")]),
    ])
    assert joined.reports[0].cut == 1230 and joined.reports[0].split_seconds == 0
    assert [seg["text"] for seg in joined.segments].count("only here") == 1


_NEAR_THE_CUT = [-0.01, 0.0, 0.01]


@pytest.mark.parametrize("in_both", [False, True])
@pytest.mark.parametrize("missing_from", ["later", "earlier"])
@pytest.mark.parametrize(("edge", "offset"), [
    *[("start", offset) for offset in _NEAR_THE_CUT], *[("end", offset) for offset in _NEAR_THE_CUT],
    ("start", 30.0), ("end", -30.0),
])
def test_a_sentence_near_the_cut_is_returned_exactly_once(
    monkeypatch: pytest.MonkeyPatch, edge: str, offset: float, missing_from: str, in_both: bool,
) -> None:
    """Hold the cut at 1230, because it would follow the sentence. The sentence starts or ends around it."""
    monkeypatch.setattr(moss_join, "cut_time", lambda *_: (1230.0, "pause", 0.0))
    start = round(1230 + offset - (10 if edge == "end" else 0), 2)
    sentence = _segment(start, start + 10, "S02", "only here")
    around = [_segment(1140, start, "S01"), _segment(start + 10, 1320, "S01")]
    has, lacks = [*around, sentence], [*around, *([sentence] if in_both else [])]
    earlier, later = (has, lacks) if missing_from == "later" else (lacks, has)
    joined = join([
        Part(0, 1320, [_segment(0, 1140, "S01"), *earlier]),
        Part(1140, 2460, [*later, _segment(1320, 2460, "S01")]),
    ])
    assert [seg["text"] for seg in joined.segments].count("only here") == 1
    assert joined.segments == sorted(joined.segments, key=lambda seg: seg["start"])
    ticks = [sum(seg["start"] <= tick + 0.5 < seg["end"] for seg in joined.segments) for tick in range(2460)]
    assert set(ticks) == {1}


@pytest.mark.parametrize("missing_from", ["later", "earlier"])
def test_a_sentence_far_from_a_cut_in_a_pause_is_kept_when_one_part_misses_it(missing_from: str) -> None:
    start = 1260 if missing_from == "later" else 1190
    has = [_segment(1140, 1229.8, "S01"), _segment(start, start + 8, "S02", "only here"), _segment(1230.2, 1320, "S01")]
    lacks = [
        _segment(a, b, "S01") for a, b in [(1140, 1190), (1198, 1229.8), (1230.2, 1260), (1268, 1320)]
    ]
    earlier, later = (has, lacks) if missing_from == "later" else (lacks, has)
    joined = join([Part(0, 1320, earlier), Part(1140, 2460, later)])
    assert (joined.reports[0].cut, joined.reports[0].method) == (1230.0, "pause")
    assert [seg["text"] for seg in joined.segments].count("only here") == 1


def test_a_turn_that_starts_at_a_cut_the_later_part_talks_over_is_kept() -> None:
    """The case from review round 4: the cut is exactly the start of a turn that the later part lacks."""
    joined = join([
        Part(0, 1650, [_segment(0, 1560, "S01"), _segment(1560, 1570, "S02", "only here"), _segment(1569, 1650, "S01")]),
        Part(1470, 3120, [_segment(1470, 1560.2, "S01"), _segment(1570, 3120, "S01")]),
    ])
    assert joined.reports[0].cut == 1560
    assert "only here" in [seg["text"] for seg in joined.segments]


def _spans(*spans: tuple[float, float], label: str = "S01") -> list[MossSegment]:
    return [_segment(start, end, label) for start, end in spans]


@pytest.mark.parametrize("pause", [0.0, 0.4, 1.0])
def test_lost_sentences_add_up_until_kept_speech_returns(pause: float) -> None:
    short = [_segment(100 + i * (1 + pause), 101 + i * (1 + pause), "S01") for i in range(12)]
    assert lost_seconds([*_spans((0, 100)), *short], _spans((0, 100), (200, 300))) == pytest.approx(12)


def test_a_pause_does_not_end_a_lost_stretch_at_the_edge_of_two_turns() -> None:
    """1.5 s at the end of one turn and 1.5 s at the start of the next. Most of each turn is kept."""
    assert lost_seconds(_spans((0, 10), (10.4, 20.4)), _spans((0, 8.5), (11.9, 20.4))) == pytest.approx(3)


def test_a_lost_voice_between_kept_replies_is_counted() -> None:
    kept = [_segment(i * 3, i * 3 + 1.5, "S01") for i in range(10)]
    lost = [_segment(i * 3 + 1.5, i * 3 + 3, "S02") for i in range(10)]
    assert lost_seconds([*kept, *lost], kept) == pytest.approx(15)


def test_small_timing_differences_are_not_lost_speech() -> None:
    first = _spans((15000, 15100))
    # 100 pauses of 0.5 s inside one turn: no stretch and no segment is lost.
    assert lost_seconds(first, _spans(*[(15000 + i, 15000.5 + i) for i in range(100)])) == pytest.approx(0.5)
    assert lost_seconds(first, _spans((15000, 15040), (15060, 15300))) == pytest.approx(20)
    assert lost_seconds(first, _spans((14000, 16000))) == 0


@pytest.mark.parametrize("missing_from", ["later", "earlier"])
@pytest.mark.parametrize("pause", [0.0, 0.4])
def test_a_run_of_short_sentences_that_one_part_misses_is_kept(missing_from: str, pause: float) -> None:
    """The case from review round 5: each sentence alone is short enough to ignore."""
    start = 1250 if missing_from == "later" else 1190
    short = [_segment(start + i * (1 + pause), start + 1 + i * (1 + pause), "S02", f"s{i}") for i in range(12)]
    lacks = _spans((1140, start), (start + 20, 1320))
    has = [*lacks, *short]
    earlier, later = (has, lacks) if missing_from == "later" else (lacks, has)
    texts = [seg["text"] for seg in join([Part(0, 1320, earlier), Part(1140, 2460, later)]).segments]
    assert [text for text in texts if text != "turn"] == [f"s{i}" for i in range(12)]


def test_a_restored_sentence_is_the_one_that_repeats_the_least() -> None:
    lacks = _spans((1140, 1229.8), (1230.2, 1260), (1268, 1320))
    has = [*_spans((1140, 1229.8), (1230.2, 1320)), _segment(1260, 1268, "S02", "only here")]
    joined = join([Part(0, 1320, has), Part(1140, 2460, lacks)])
    assert [(seg["start"], seg["end"]) for seg in joined.segments] == [
        (1140, 1229.8), (1230.2, 1260), (1260, 1268), (1268, 1320),
    ]


@pytest.mark.parametrize("shift", [0.0, 100.0])
def test_only_speech_inside_the_overlap_is_evidence(shift: float) -> None:
    """Speech of the same labels outside the overlap would lower the shared part below one half."""
    outside = (0, 90) if shift == 0 else (290, 380)
    first, second = _spans((100, 103), outside), _spans((100, 103), outside, label="S02")
    # The same extra time in both labels, but only one part heard it in the overlap window.
    assert match(first, _spans((100, 103), label="S02"), 100, 280)[0] == {"S02": "S01"}
    assert match(_spans((100, 103)), second, 100, 280)[0] == {"S02": "S01"}
    assert match(_spans(outside), _spans(outside, label="S02"), 100, 280)[0] == {}


def test_the_cut_takes_the_nearest_pause_and_never_leaves_its_window() -> None:
    def around(*pauses: tuple[float, float]) -> list[MossSegment]:
        edges = [0.0, *(edge for pause in pauses for edge in pause), 180.0]
        return _spans(*zip(edges[::2], edges[1::2], strict=True))

    two = around((40, 41), (95, 96))
    assert cut_time(two, two, 0, 180) == (95.15, "pause", 0.0)
    for outside in ((10, 11), (160, 161)):
        only = around(outside)
        cut, method, _ = cut_time(only, only, 0, 180)
        assert 30 <= cut <= 150 and method == "no pause"


def test_the_mark_limit_holds_after_binary_rounding() -> None:
    """1.01 s and 1.99 s are 3 s together, but their binary sum is a little less."""
    merged = _spans((0, 40))
    separate = [*_spans((0, 4), label="S02"), *_spans((18.67, 19.68), (29.82, 31.81), label="S03")]
    assert (19.68 - 18.67) + (31.81 - 29.82) < 3
    assert match(merged, separate, 0, 180)[1] == ["S01"]


@pytest.mark.parametrize("duration", [3600.0, 5039.992, 5402.26, 7766.19, 17327.01])
def test_every_overlap_is_exactly_three_minutes(duration: float) -> None:
    parts = plan(duration)
    assert [round(end - start, 6) for (_, end), (start, _) in zip(parts, parts[1:], strict=False)] == [180.0] * (len(parts) - 1)


def test_without_a_pause_the_cut_splits_the_least_speech_and_may_use_the_window_edge() -> None:
    before = [_segment(0, 180, "S01")]
    after = [_segment(0, 70, "S01"), _segment(69.5, 180, "S02")]
    assert cut_time(before, after, 0, 180) == (30.0, "no pause", 60.0)


@pytest.mark.parametrize("offset", [0.0, 1140.0, 15000.0])
def test_limits_hold_after_binary_rounding_of_summed_spans(offset: float) -> None:
    first = [_segment(offset + 10, offset + 11.01, "S01"), _segment(offset + 15.13, offset + 17.12, "S01")]
    second = [_segment(offset + 10, offset + 11.01, "S02"), _segment(offset + 15.13, offset + 17.12, "S02")]
    assert match(first, second, offset, offset + 180)[0] == {"S02": "S01"}

    merged = [_segment(offset, offset + 9.15, "S01")]
    separate = [_segment(offset, offset + 6.10, "S02"), _segment(offset + 6.10, offset + 9.15, "S03")]
    links, earlier, _ = match(merged, separate, offset, offset + 180)
    assert links == {"S02": "S01"} and earlier == []


def test_labels_that_start_together_are_numbered_in_their_order() -> None:
    labels = [f"S{number:02}" for number in range(39, 19, -1)]
    joined = join([
        Part(0, 200, [_segment(0, 10, "S01")]),
        Part(20, 400, [_segment(300, 310, label, label) for label in labels]),
    ])
    assert [seg["text"] for seg in joined.segments[1:]] == labels
    assert [seg["speaker"] for seg in joined.segments[1:]] == joined.reports[0].new_labels
    assert joined.reports[0].new_labels == [f"S{number:02}" for number in range(2, 22)]


def test_globalize_never_closes_a_short_segment() -> None:
    [segment] = globalize([_segment(1707.0, 1707.00025, "S01")], 1493.0)
    assert (segment["start"], segment["end"]) == (3200.0, 3200.001)


def test_globalize_rounds_each_endpoint_to_recording_time() -> None:
    assert globalize([_segment(0.1234, 0.5678, "S01")], 10) == [_segment(10.123, 10.568, "S01")]
