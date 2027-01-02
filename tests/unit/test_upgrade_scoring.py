"""Freeze the Paraformer metric arithmetic and verdict boundaries without inference."""

import copy

import pytest

from scripts import upgrade_scoring as scoring


def sample(**changes: object) -> scoring.Row:
    return dict({"ref_n": 100, "errors": 0, "cp_errors": 0, "der": 0,
                 "speakers": 2, "omissions": []}, **changes)


@pytest.mark.parametrize("metric", ["cer", "cpcer", "der"])
@pytest.mark.parametrize(
    ("delta", "spread", "want", "der_want"),
    [(1, 0, "PASS", "PASS"), (1.000001, 0, "FAIL", "REVIEW"),
     (0.5, 0.5, "PASS", "PASS"), (0.500001, 0.5, "REVIEW", "PASS"),
     (1.5, 0.5, "REVIEW", "PASS"), (1.500001, 0.5, "FAIL", "REVIEW"),
     (-0.5, 1.6, "REVIEW", "PASS")],
)
def test_rate_boundaries(metric: str, delta: float, spread: float, want: str, der_want: str) -> None:
    old = [{metric: 20}, {metric: 20 + spread}, {metric: 20}]
    row, = scoring.reference_rules("clip", [metric], {metric: 20 + delta}, old, "control")
    assert row["verdict"] == (der_want if metric == "der" else want)
    assert row["d"] == pytest.approx(delta)
    assert row["v"] == pytest.approx(spread)


@pytest.mark.parametrize(("new", "want"), [(2, "PASS"), (3, "REVIEW"), (4, "REVIEW"), (5, "FAIL")])
def test_speaker_distance(new: int, want: str) -> None:
    old = [{"speakers": count} for count in (3, 2, 4)]
    row, = scoring.reference_rules("clip", ["speakers"], {"speakers": new, "ref_speakers": 2}, old, "control")
    assert row["verdict"] == want


@pytest.mark.parametrize(("span", "want"), [((10, 11), "PASS"), ((11.01, 12), "FAIL"),
                                          ((28, 29), "FAIL"), ((29, 30), "PASS"), ((11, 29), "REVIEW"),
                                          ((10, 29.1), "REVIEW")])
def test_silence_edges(span: tuple[float, float], want: str) -> None:
    # The judged interior is (11, 29) on both segment endpoints.
    start, end = span
    measured = scoring.silence([{"start": start, "end": end, "speaker": "1", "text": "测试"}],
                               {"start": 10, "end": 30})
    row, = scoring.reference_rules("clip", ["silence"], {"silence": measured}, [], "")
    assert row["verdict"] == want


def test_missed_totals_and_nonoverlapping_spans() -> None:
    old = [{"a": scoring.metrics(sample(omissions=[(0, 6)])), "b": scoring.metrics(sample())} for _ in range(3)]
    result = scoring.missed_rule(old[0], old, "control")
    assert result["verdict"] == "PASS"
    changed = {"a": old[0]["a"], "b": scoring.metrics(sample(omissions=[(0, 6)]))}
    result = scoring.missed_rule(changed, old, "control")
    assert result["verdict"] == "REVIEW"
    assert result["new_omissions"] == {"b": [(0, 6)]}


@pytest.mark.parametrize(("new", "want", "added"), [
    ([(20, 26)], "REVIEW", [(20, 26)]),  # Equal total: one old omission gone, one new.
    ([(20, 22)], "REVIEW", [(20, 22)]),  # Smaller total, but a new omission.
    ([(0, 8)], "REVIEW", None),  # No new place, but a longer omission.
    ([(1, 6)], "PASS", None),
    ([], "PASS", None),
])
def test_new_omission_needs_review_without_a_higher_total(
    new: list[tuple[int, int]], want: str, added: list[tuple[int, int]] | None
) -> None:
    old = [{"a": scoring.metrics(sample(omissions=[(0, 6)]))} for _ in range(3)]
    result = scoring.missed_rule({"a": scoring.metrics(sample(omissions=new))}, old, "control")
    assert result["verdict"] == want
    assert result["new_omissions"] == ({"a": added} if added else {})


def test_metric_order_normalization_permutation_and_omission() -> None:
    ref = scoring.segments([dict(start=30, end=40, speaker="B", text="甲乙丙丁戊己庚辛壬癸甲乙丙丁戊己庚辛壬癸"),
                            dict(start=0, end=10, speaker="A", text="ＡＢＣ１２３，defgh[噪声]")])
    hyp = [dict(s, speaker=label) for s, label in zip(ref, ("8", "7"), strict=True)]
    clean = scoring.score_clip(ref, hyp, {"duration_seconds": 60})
    assert scoring.normalize("<b>A １２，中文！</b>") == "a12中文"
    assert [clean[k] for k in ("cer", "cpcer", "der", "omitted_s")] == [0, 0, 0, 0]
    dropped = scoring.score_clip(ref, hyp[1:], {"duration_seconds": 60})
    assert dropped["omissions"] == [(30, 40)]
    merged = scoring.score_clip(ref, [dict(s, speaker="1") for s in hyp], {"duration_seconds": 60})
    assert merged["cer"] == 0 < merged["cpcer"] and merged["der"] > 0


@pytest.mark.parametrize("key", ["package", "baseline", "python", "torch", "sha256", "reference_sha256",
                                 "short", "negative", "nan", "nonnumeric", "missing-metric", "bad-span", "bad-list"])
def test_recorded_identity_and_values(key: str) -> None:
    clip = {"file": "clip", "sha256": "a", "reference_sha256": "r"}
    entry = {"package": "funasr", "python": "3.12.15", "packages": {"funasr": "1.4.29", "torch": "2"},
             "recordings": {"clip": copy.copy(clip)}, "date": "2027-01-01", "runs": {"clip": [sample(), sample()]}}
    base = scoring.Evidence({"funasr": "1.4.29", "torch": "2"}, "3.12.15")
    assert len(base.recorded(entry, clip)) == 2
    if key in ("package", "python"):
        entry[key] = "changed"
    elif key in ("baseline", "torch"):
        entry["packages"]["funasr" if key == "baseline" else "torch"] = "changed"
    elif key in clip:
        clip[key] = "changed"
    elif key == "short":
        entry["runs"]["clip"].pop()
    elif key == "missing-metric":
        del entry["runs"]["clip"][0]["der"]
    elif key == "bad-list":
        entry["runs"]["clip"][0]["omissions"] = ""
    elif key == "bad-span":
        entry["runs"]["clip"][0]["omissions"] = [(10, 5)]
    else:
        entry["runs"]["clip"][0]["der"] = {"negative": -1, "nan": float("nan"), "nonnumeric": "0"}[key]
    with pytest.raises((ValueError, KeyError)):
        base.recorded(entry, clip)


def test_omissions_preserve_reference_order() -> None:
    text = "甲乙丙丁戊己庚辛壬癸"
    refs = scoring.segments([dict(start=20, end=25, text=text, speaker="A"),
                             dict(start=0, end=5, text=text, speaker="A")])
    # The frozen scorer merges backward turns of a speaker in the supplied order.
    # This left-to-right order case makes accidental reference sorting observable.
    refs[1]["speaker"] = "B"
    assert scoring.omissions(refs, []) == [(20, 25), (0, 5)]


@pytest.mark.parametrize("metric", ["cer", "cpcer", "der", "speakers"])
def test_missing_variation_never_passes(metric: str) -> None:
    result, = scoring.reference_rules("clip", [metric], {metric: 0}, [], "get a control")
    assert result["verdict"] == "REVIEW"
    assert result["reason"] == "get a control"
