"""Model-free overlap rules and joins with planted speaker faults."""

import re
import time

import pytest

from src.adapters import moss_join
from src.adapters.moss_join import Part, cut_time, globalize, join, match, plan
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
    assert [report.method for report in joined.reports] == ["pause" if gap > 0 else "no pause"] * 2
    assert all(len(report.links) == 3 for report in joined.reports)


def test_silent_speaker_gets_a_fresh_label_and_only_returned_labels_are_reported() -> None:
    joined = join([
        Part(0, 220, [_segment(0, 45, "S2", "turn " * 100), _segment(100, 220, "S09")]),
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
    assert match(first, second, 0, 180) == {"S02": "S01"}


def test_crosstalk_alone_cannot_make_a_link() -> None:
    first = [_segment(0, 60, "S01")]
    second = [
        _segment(0, 60, "S02"), _segment(0, 20, "S03"),
        _segment(20, 40, "S04"), _segment(40, 60, "S05"),
    ]
    assert match(first, second, 0, 180) == {}


def test_unlinked_labels_follow_first_returned_appearance() -> None:
    joined = join([
        Part(0, 220, [_segment(0, 50, "S01", "turn " * 100)]),
        Part(40, 400, [
            _segment(45, 45.5, "S09"), _segment(170, 180, "S08"), _segment(190, 200, "S09"),
        ]),
    ])
    assert joined.reports[0].new_labels == ["S02", "S03"]
    assert joined.unlinked_speakers == ["S03", "S02"]


@pytest.mark.parametrize("shared", [2.999, 3.0])
def test_link_minimum_shared_seconds(shared: float) -> None:
    links = match([_segment(0, 4, "S01")], [_segment(0, shared, "S02")], 0, 180)
    assert links == ({"S02": "S01"} if shared == 3 else {})


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize("rival", [3.001, 3.0])
def test_link_requires_twice_the_rival_on_each_side(swapped: bool, rival: float) -> None:
    merged = [_segment(0, 10, "S01")]
    separate = [_segment(0, 6, "S02"), _segment(6, 6 + rival, "S03")]
    before, after = (separate, merged) if swapped else (merged, separate)
    links = match(before, after, 0, 180)
    expected = {"S01": "S02"} if swapped else {"S02": "S01"}
    assert links == (expected if rival == 3 else {})


@pytest.mark.parametrize("extra", [0.001, 0.0])
def test_link_requires_half_of_the_smaller_labels_time(extra: float) -> None:
    before = [_segment(0, 6 + extra, "S01")]
    after = [_segment(3 + extra, 10, "S02")]
    links = match(before, after, 0, 180)
    assert links == ({"S02": "S01"} if extra == 0 else {})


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
        return [_segment(a, b, "S01", " ".join(f"w{second}" for second in range(a, b))) for a, b in zip(edges, edges[1:], strict=False)]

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


def _around(*missing: tuple[float, float]) -> list[MossSegment]:
    """Speech over a 180 s overlap with a pause at 1230, except in the missing spans."""
    edges = [1140.0, *(edge for span in sorted([*missing, (1229.8, 1230.2)]) for edge in span), 1320.0]
    return [_segment(a, b, "S01", f"at {a:g}") for a, b in zip(edges[::2], edges[1::2], strict=True) if b > a]


def _restored(only_earlier: list[MossSegment], common: list[MossSegment], later: list[MossSegment] | None = None) -> list[str]:
    joined = join([
        Part(0, 1320, [_segment(0, 1140, "S01", "start"), *common, *only_earlier]),
        Part(1140, 2460, [*(common if later is None else later), _segment(1320, 2460, "S01", "end")]),
    ])
    assert joined.reports[0].cut == 1230
    return [seg["text"] for seg in joined.restored[0]]


@pytest.mark.parametrize("length", [0.4, 10.0])
def test_a_second_voice_under_another_comes_back(length: float) -> None:
    """Its time is covered, so only its text shows that it is missing."""
    assert _restored([_segment(1250, 1250 + length, "S02", "No, wait")], _around()) == ["No, wait"]


def test_short_replies_between_kept_turns_come_back() -> None:
    gaps = [(1240 + 5 * n, 1240.4 + 5 * n) for n in range(12)]
    replies = [_segment(a, b, "S02", f"reply {n}") for n, (a, b) in enumerate(gaps)]
    assert sorted(_restored(replies, _around(*gaps))) == sorted(seg["text"] for seg in replies)


def test_a_sentence_at_a_cut_without_a_pause_comes_back_once() -> None:
    joined = join([
        Part(0, 1320, [_segment(0, 1140, "S01"), _segment(1140, 1230, "S01", "b"), _segment(1230, 1231, "S01", "c"), _segment(1230.9, 1320, "S01", "d")]),
        Part(1140, 2460, [_segment(1140, 1229.5, "S01", "b"), _segment(1229.4, 1230.4, "S01", "c"), _segment(1230.3, 2460, "S01", "d")]),
    ])
    assert [seg["text"] for seg in joined.segments] == ["turn", "b", "c", "d"]


def test_one_sentence_dated_to_both_sides_of_the_cut_comes_back_once() -> None:
    """The case from review round 7: the midpoint rule drops every segment."""
    joined = join([
        Part(0, 1650, [_segment(1558, 1564, "S01", "same words"), _segment(1560, 1650, "S01", "right")]),
        Part(1470, 3120, [_segment(1470, 1560, "S01", "left"), _segment(1556, 1562, "S01", "same words")]),
    ])
    assert [seg["text"] for seg in joined.segments] == ["left", "same words", "right"]


@pytest.mark.parametrize(("covered", "back"), [(5.0, []), (4.99, ["one two"])])
def test_a_segment_comes_back_when_more_than_half_of_its_time_is_missing(covered: float, back: list[str]) -> None:
    """The kept text has its words, so only time decides. The stretch rule would act above 2 s."""
    scale = 0.3
    later = [*_around((1250, 1250 + 10 * scale)), _segment(1250, 1250 + covered * scale, "S01", "one two")]
    assert _restored([_segment(1250, 1250 + 10 * scale, "S01", "one two")], _around((1250, 1253)), later) == back


@pytest.mark.parametrize(("gap", "back"), [(2.0, []), (2.01, ["one two three"])])
def test_a_segment_comes_back_for_a_missing_stretch_over_two_seconds(gap: float, back: list[str]) -> None:
    later = [*_around((1250, 1270)), _segment(1250, 1260, "S01", "one two"), _segment(1260 + gap, 1270, "S01", "three")]
    assert _restored([_segment(1250, 1270, "S01", "one two three")], _around((1250, 1270)), later) == back


@pytest.mark.parametrize("gap", [0.0, 0.4])
def test_a_pause_does_not_end_a_missing_stretch(gap: float) -> None:
    """Each turn lacks 1.5 s. Together they lack 3 s between two kept words."""
    turns = [_segment(1250, 1260, "S01", "one"), _segment(1260 + gap, 1270 + gap, "S01", "two")]
    later = [*_around((1250, 1270 + gap)), _segment(1250, 1258.5, "S01", "one"), _segment(1261.5 + gap, 1270 + gap, "S01", "two")]
    assert _restored(turns, _around((1250, 1270 + gap)), later) == ["one"]


@pytest.mark.parametrize(("kept_text", "back"), [
    ("one two THREE four", False), ("one, two; three - four!", False), ("one two x y", False),
    ("one x y z", True), ("...", True),
])
def test_a_segment_comes_back_when_more_than_half_of_its_words_are_missing(kept_text: str, back: bool) -> None:
    text = "One two three four"
    later = [*_around((1250, 1260)), _segment(1250, 1260, "S01", kept_text)]
    assert _restored([_segment(1250, 1260, "S01", text)], _around((1250, 1260)), later) == ([text] if back else [])


@pytest.mark.parametrize("words", [[f"w{n}" for n in range(40)], [chr(0x4E00 + n) for n in range(40)]])
@pytest.mark.parametrize(("missing", "back"), [(10, False), (11, True)])
def test_a_segment_comes_back_when_more_than_ten_words_are_missing(words: list[str], missing: int, back: bool) -> None:
    """The second half of a turn can vanish under another voice, so its time is covered."""
    space = " " if len(words[0]) > 1 else ""
    text, kept = space.join(words), space.join(words[missing:])
    later = [*_around((1250, 1260)), _segment(1250, 1260, "S01", kept)]
    assert _restored([_segment(1250, 1260, "S01", text)], _around((1250, 1260)), later) == ([text] if back else [])


def test_letters_of_unrelated_words_do_not_match() -> None:
    """17 of the 29 letters match in order, and no word does."""
    lost = _segment(1251, 1255, "S02", "I cannot hear a thing you are saying")
    common = [*_around((1250, 1260)), _segment(1250, 1260, "S01", "And then we will get started on our next presentation")]
    assert _restored([lost], common) == [lost["text"]]


def test_a_clause_just_before_a_segment_counts() -> None:
    """The other part has the same words 1.2 s earlier and in two pieces. Nothing is missing."""
    common = _around((1240, 1262))
    first = [_segment(1250 + 2.5 * n, 1252.5 + 2.5 * n, "S01", f"one{n} two{n} three{n} four{n}") for n in range(4)]
    second = [
        piece for n in range(4) for piece in (
            _segment(1248.8 + 2.5 * n, 1249.95 + 2.5 * n, "S01", f"one{n} two{n} three{n}"),
            _segment(1249.95 + 2.5 * n, 1251.3 + 2.5 * n, "S01", f"four{n}"),
        )
    ]
    assert _restored(first, common, [*common, *second]) == []


@pytest.mark.parametrize(("early", "back"), [(1.4, False), (1.6, True)])
def test_the_text_window_is_one_and_a_half_seconds(early: float, back: bool) -> None:
    """Another voice covers the time, so only the text decides."""
    common = _around()
    said = _segment(1250, 1251, "S02", "yes")
    other = _segment(1250 - early - 0.05, 1250 - early + 0.05, "S02", "yes")
    assert _restored([said], common, sorted([*common, other], key=lambda seg: seg["start"])) == (["yes"] if back else [])


@pytest.mark.parametrize("heard", ["", "so "])
@pytest.mark.parametrize("overlap", [0.0, 0.01, 0.5])
def test_a_neighbour_that_says_the_same_words_does_not_hide_a_lost_answer(overlap: float, heard: str) -> None:
    """The cases from the review of the simplified code: 10 ms of overlap hid a whole answer.

    With an extra word the neighbour is not just a version of the question, so only the window helps.
    """
    answer = _segment(1256, 1262, "S02", "we should wait for the lawyer and never pay in advance")
    question = _segment(1250, 1256, "S01", "should we wait for the lawyer and pay in advance or not")
    meanwhile = _segment(1256, 1262, "S01", "I am going downstairs")
    later_question = _segment(1250, 1256 + overlap, "S01", heard + question["text"])
    later = [*_around((1250, 1262)), later_question, meanwhile]
    assert _restored([question, answer, meanwhile], _around((1250, 1262)), later) == [answer["text"]]


@pytest.mark.parametrize(("shift", "back"), [(1.2, []), (5.5, ["alpha bravo charlie delta"])])
def test_the_same_words_a_little_later_are_not_missing(shift: float, back: list[str]) -> None:
    later = [*_around(), _segment(1250 + shift, 1253 + shift - 0.01, "S02", "alpha bravo charlie delta")]
    assert _restored([_segment(1250, 1253.5, "S02", "alpha bravo charlie delta")], _around(), later) == back


def test_a_reply_does_not_split_the_gap_of_a_longer_sentence() -> None:
    """4 s of a sentence are missing with a 2 s reply inside. The reply alone would leave two gaps of 1 s."""
    sentence = _segment(1250, 1260, "S01", "please come at nine and bring your passport thank you")
    later = [*_around((1250, 1260)), _segment(1250, 1253, "S01", "please come at nine"), _segment(1257, 1260, "S01", "thank you")]
    back = _restored([sentence, _segment(1254, 1256, "S02", "all right")], _around((1250, 1260)), later)
    assert back == [sentence["text"], "all right"]


def test_a_sentence_that_repeats_the_end_of_the_one_before_comes_back() -> None:
    """The case from review 3 of the simplified code: the sentence before supplied half of the missing words."""
    question = _segment(1250, 1252.5, "S01", "say it again, the rent for next month")
    lost = _segment(1252.5, 1255, "S01", "the rent for next month, never send it twice")
    meanwhile = _segment(1252.5, 1255, "S02", "I just called him")
    common = [*_around((1250, 1255)), question, meanwhile]
    assert _restored([lost], common) == [lost["text"]]
    # The same words in one piece are not missing.
    whole = _segment(1250, 1255, "S01", f"{question['text']} {lost['text']}")
    assert _restored([question, lost], _around((1250, 1255)), [*_around((1250, 1255)), whole]) == []


def test_an_answer_that_repeats_the_whole_question_comes_back() -> None:
    """The case from review 4 of the simplified code: the question stood in for half of the answer."""
    question = _segment(1250, 1251.5, "S01", "今天能不能签合同？")
    answer = _segment(1251.6, 1254.8, "S02", "今天能不能签合同，必须先让律师确认。")
    meanwhile = _segment(1251.6, 1254.8, "S03", "喂，大家听得到我说话吗？声音有点小。")
    assert _restored([answer], [*_around((1250, 1251.5)), question, meanwhile]) == [answer["text"]]


def test_a_piece_of_a_neighbour_does_not_stand_in_for_a_lost_sentence() -> None:
    """The other part divides the sentence before. Its second piece shares half of the lost words."""
    before = _segment(1250, 1252.5, "S01", "再说一下下个月的房租吧")
    lost = _segment(1252.5, 1255, "S01", "下个月的房租千万别再转了")
    meanwhile = _segment(1252.5, 1255, "S02", "我刚刚跟中介通过电话")
    pieces = [_segment(1250, 1251.2, "S01", "再说一下"), _segment(1251.2, 1252.5, "S01", "下个月的房租吧")]
    around = _around((1250, 1252.5))
    assert lost["text"] in _restored([before, lost], [*around, meanwhile], [*around, *pieces, meanwhile])


def test_pieces_of_a_sentence_count_when_a_neighbour_says_the_same_and_more() -> None:
    said = _segment(1250, 1252, "S01", "one two three four")
    longer = _segment(1252, 1254, "S02", "one two three four five")
    pieces = [_segment(1250, 1251, "S01", "one two"), _segment(1251, 1252, "S01", "three four")]
    around = _around((1250, 1252))
    assert _restored([said], [*around, longer], [*around, *pieces, longer]) == []


def test_every_chinese_character_counts() -> None:
    """The zero in a year is outside the main block, and a run of them must not count as one word."""
    text = "二〇〇一年到二〇〇三年的档案目前都还不能对外开放"
    later = [*_around((1250, 1256)), _segment(1250, 1253, "S02", "请大家保持安静好吗"), _segment(1253, 1256, "S01", text[11:])]
    assert _restored([_segment(1250, 1256, "S01", text)], _around((1250, 1256)), later) == [text]


@pytest.mark.parametrize("speaker", ["S01", "S02"])
def test_a_reply_that_contradicts_an_earlier_sentence_comes_back(speaker: str) -> None:
    """The other part has the earlier sentence in one long turn. A wider search in it would find most of the reply."""
    before, between, after = (" ".join(f"{name}{n}" for n in range(count)) for name, count in (("p", 55), ("m", 8), ("q", 100)))
    said = "we should send the signed contract to the bank today"
    reply = "we should never send the signed contract to the bank before our lawyer has reviewed every clause"
    first = [
        _segment(1240, 1262, "S01", before), _segment(1262, 1266, "S01", said), _segment(1266, 1270, "S01", between),
        _segment(1270, 1276.8, speaker, reply), _segment(1276.8, 1319, "S01", after),
    ]
    whole = _segment(1240, 1319, "S01", f"{before} {said} {between} {after}")
    around = _around((1240, 1319))
    assert reply in _restored(first, around, [*around, whole])


def test_digits_are_text() -> None:
    later = [*_around((1250, 1260)), _segment(1250, 1260, "S01", "number")]
    assert _restored([_segment(1250, 1260, "S01", "number 1234 5678")], _around((1250, 1260)), later) == ["number 1234 5678"]


def test_punctuation_is_not_missing_text() -> None:
    later = [*_around((1250, 1260)), _segment(1250, 1260, "S01", "Yes no")]
    assert _restored([_segment(1250, 1260, "S01", "Yes ... , , , no ?!")], _around((1250, 1260)), later) == []


def test_text_is_compared_with_the_other_part_at_the_same_time_only() -> None:
    reply = _segment(1250, 1251, "S02", "yes")
    assert _restored([reply, _segment(1270, 1271, "S02", "yes")], [*_around(), _segment(1290, 1291, "S03", "yes")]) == ["yes", "yes"]
    assert _restored([reply], [*_around(), _segment(1250.5, 1251.5, "S03", "Yes.")]) == []


def test_one_changed_word_is_not_noticed() -> None:
    """A known limit, stated in SPEC-020: the kept side wins without a sign."""
    # The same holds for a second voice that uses mostly the words of the first.
    later = [*_around((1250, 1260)), _segment(1250, 1260, "S01", "do sign")]
    assert _restored([_segment(1250, 1260, "S01", "do not sign")], _around((1250, 1260)), later) == []


def test_a_runaway_segment_is_repeated_instead_of_compared_for_hours() -> None:
    text = "a " * 9000
    later = [*_around((1250, 1260)), _segment(1250, 1260, "S01", "a " * 8999)]
    started = time.monotonic()
    assert _restored([_segment(1250, 1260, "S01", text)], _around((1250, 1260)), later) == [text]
    assert time.monotonic() - started < 5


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
    assert match(first, _spans((100, 103), label="S02"), 100, 280) == {"S02": "S01"}
    assert match(_spans((100, 103)), second, 100, 280) == {"S02": "S01"}
    assert match(_spans(outside), _spans(outside, label="S02"), 100, 280) == {}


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
    assert match(first, second, offset, offset + 180) == {"S02": "S01"}

    merged = [_segment(offset, offset + 9.15, "S01")]
    separate = [_segment(offset, offset + 6.10, "S02"), _segment(offset + 6.10, offset + 9.15, "S03")]
    links = match(merged, separate, offset, offset + 180)
    assert links == {"S02": "S01"}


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
