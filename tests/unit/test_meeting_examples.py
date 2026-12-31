"""Small artificial meetings exercise the public scoring and replay paths."""

import json
import shutil
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from benchmarks.ami_reference_words import ReferenceWord
from examples import meetings
from examples.corpus import CORPUS, Meeting, Segment, read_grid, verify
from examples.meeting_metrics import characters, mandarin_scores, read_segments, score
from examples.report import DATA, latency_table, recognition_table, tables

FIRST = Segment(0, 1, "A", "你好")
SECOND = Segment(1.5, 3, "B", "再见")
REF = [FIRST, SECOND]


def test_character_normalization_drops_only_known_markup() -> None:
    assert characters("A、Ｂ１２，中文！ [NOISE] <sil> <|zh|> (Go) [雨]") == "ab12中文go雨"


def test_grid_keeps_simultaneous_speakers_and_rejects_mid_turn_cut() -> None:
    tier = """item [1]:
        class = "IntervalTier"
        name = "A"
        intervals: size = 1
        intervals [1]:
            xmin = 1.5
            xmax = 3.0
            text = "再见"
    """
    assert read_grid(tier + tier.replace('"A"', '"B"'), 4) == [replace(SECOND, speaker="A"), SECOND]
    with pytest.raises(ValueError, match="intersects"):
        read_grid(tier, 2.0)
    with pytest.raises(ValueError, match="interval count"):
        read_grid(tier.replace("size = 1", "size = 2"), 4.0)


def test_source_hash_mismatch_stops_before_scoring(tmp_path: Path) -> None:
    file = tmp_path / "test.wav"
    file.write_bytes(b"changed input")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(file, "0" * 64)


def test_permutation_is_free_but_merged_speakers_and_lost_tail_cost_errors() -> None:
    swapped = [replace(FIRST, speaker="B"), replace(SECOND, speaker="A")]
    assert mandarin_scores(REF, swapped, 6) == {
        "reference_characters": 4,
        "cer": 0,
        "cpcer": 0,
        "der_0.25": 0,
        "reference_tail_gap_s": 0,
    }
    merged = mandarin_scores(REF, [FIRST, replace(SECOND, speaker="A")], 6)
    assert merged["cer"] == 0
    assert merged["cpcer"] == 1
    assert merged["der_0.25"] == pytest.approx(0.75 / 2)
    missing = mandarin_scores(REF, [FIRST], 6)
    assert missing["reference_tail_gap_s"] == 2
    assert missing["cer"] == 0.5
    assert missing["der_0.25"] == pytest.approx(1.25 / 2)


def test_overlap_counts_both_speakers() -> None:
    other = replace(SECOND, start=0, end=1)
    result = mandarin_scores([FIRST, other], [FIRST], 1.5)
    assert result["der_0.25"] == 0.5


@pytest.mark.parametrize(
    "changes",
    [
        {"speaker": ""},
        {"speaker": None},
        {"text": " "},
        {"start": True},
        {"start": -0.2},
        {"end": 3.051},
        {"end": float("nan")},
        {"start": 1},
    ],
)
def test_invalid_segments_are_rejected(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        read_segments([vars(FIRST) | changes], 3)


def test_time_order_and_tolerance() -> None:
    assert read_segments([vars(SECOND) | {"end": 3.05}], 3) == [SECOND]
    with pytest.raises(ValueError, match="order"):
        read_segments([vars(SECOND), vars(FIRST)], 3)


def test_english_reference_fillers_and_loop_screen() -> None:
    ref = {"A": [ReferenceWord("um", 0, 0.2), ReferenceWord("hello", 0.5, 1)]}
    sample = Meeting("unit", b"wav", 4.0, ref)
    response = {"text": "Hello!", "segments": [vars(replace(FIRST, text="Hello!"))]}
    metrics = score(sample, response)
    assert metrics["verbatim"] == {"reference_words": 2, "wer": 0.5, "cpwer": 0.5}
    assert metrics["no-fillers"] == {"reference_words": 1, "wer": 0, "cpwer": 0}
    assert metrics["reference_tail_gap_s"] == 0
    assert metrics["repetition_screen"] == "no"
    loop = "please wait for the next train " * 3
    result = score(sample, {"text": loop, "segments": [vars(replace(FIRST, text=loop))]})
    assert str(result["repetition_screen"]).startswith("yes")
    with pytest.raises(ValueError, match="differs"):
        score(sample, response | {"text": "Hello, wait"})


async def test_saved_scores_reproduce_gateway_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "R8009_M8018"
    monkeypatch.setitem(CORPUS["alimeeting"][name], "characters", 4)
    monkeypatch.setenv("ASR_BENCH_ROOT", str(tmp_path))
    m = Meeting(name, b"sample", 4, REF)
    body = {"text": "你好，再见。", "model": "paraformer", "segments": [vars(s) for s in REF]}

    @asynccontextmanager
    async def local_gateway(port: int):
        assert port == 50701
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:50701", transport=transport
        ) as client:
            yield client

    monkeypatch.setattr(meetings, "gateway", local_gateway)
    result = await meetings.measure([m], 50701)
    (folder,) = tmp_path.iterdir()
    assert json.loads((folder / "summary.json").read_text()) == result
    assert "你好" not in str(result)
    offline = meetings.read_saved(m, folder)
    assert offline["model"] == "paraformer"
    assert offline["cer"] == offline["cpcer"] == offline["der_0.25"] == 0
    with pytest.raises(ValueError, match="digest"):
        meetings.read_saved(replace(m, audio=b"other"), folder)
    saved = folder / f"{name}.json"
    saved.write_text(json.dumps({"input_sha256": m.sha256, "response": body | {"model": ""}}))
    with pytest.raises(ValueError, match="model"):
        meetings.read_saved(m, folder)
    body["text"] = "你好"
    with pytest.raises(ValueError, match="differs"):
        await meetings.measure([m], 50701)
    (failed,) = [path for path in tmp_path.iterdir() if path != folder]
    assert json.loads((failed / "summary.json").read_text())[name]["failed"] == "ValueError"


async def test_recording_over_the_limit_never_reaches_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(meetings, "gateway", lambda _: pytest.fail("contacted server"))
    with pytest.raises(ValueError, match="18000 seconds"):
        await meetings.measure([Meeting("ES2004b", b"wav", 18000.001, {})], 50701)


async def test_recording_over_one_pass_reaches_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    class ContactedError(Exception):
        pass

    def contacted(port: int) -> None:
        raise ContactedError(port)

    monkeypatch.setattr(meetings, "gateway", contacted)
    with pytest.raises(ContactedError):
        await meetings.measure([Meeting("ES2004b", b"wav", 2345, {})], 50701)


def test_generated_tables_match_documentation() -> None:
    report = (DATA.parents[1] / "BENCHMARKS.md").read_text()
    rendered = [t for t in "\n".join(tables()).split("\n\n") if t.startswith("|")]
    assert len(rendered) == 4
    for table in rendered:
        assert table in report


def test_latency_table_matches_documentation() -> None:
    report = (DATA.parents[1] / "BENCHMARKS.md").read_text()
    assert latency_table() in report
    assert recognition_table() in report


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("input_sha256", "wrong", "mismatched"),
        ("reference_characters", 1, "reference"),
        ("cer", 0.000001, "whole number"),
    ],
)
def test_gateway_text_comparison_requires_matching_references(
    tmp_path: Path, field: str, value: object, reason: str
) -> None:
    data = json.loads((DATA / "http.json").read_text())
    data["meeting_scores"]["cohere-transcribe-2b"]["R8009_M8018"][field] = value
    (tmp_path / "http.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match=reason):
        recognition_table(tmp_path)


@pytest.mark.parametrize(
    ("index", "field", "value", "reason"),
    [
        (0, "model", "qwen3-asr", "reordered"),
        (0, "same_worker", False, "resident"),
        (0, "repeat_s", [1, 1], "three"),
        (0, "duration_s", 0, "positive"),
        (0, "worker_peak_rss_bytes", -1, "positive"),
        (0, "repeat_median_s", 42, "median"),
        (0, "repeat_median_rtf", 42, "RTF"),
        (0, "input_sha256", "unknown", "digest"),
        (1, "input_sha256", "0" * 64, "digest"),
        (1, "duration_s", 7.0, "duration"),
        (4, "input_sha256", "0" * 64, "digest"),
    ],
)
def test_inconsistent_http_evidence(
    tmp_path: Path, index: int, field: str, value: object, reason: str
) -> None:
    data = json.loads((DATA / "http.json").read_text())
    data["latency"][index][field] = value
    (tmp_path / "http.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match=reason):
        latency_table(tmp_path)


@pytest.mark.parametrize("lang", ["mandarin", "english"])
def test_table_rejects_missing_data(tmp_path: Path, lang: str) -> None:
    for name in ("mandarin.csv", "english.csv"):
        shutil.copy(DATA / name, tmp_path)
    file = tmp_path / f"{lang}.csv"
    file.write_text("\n".join(file.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="Incomplete"):
        list(tables(tmp_path))


@pytest.mark.parametrize(
    ("lang", "field", "value"),
    [
        ("mandarin", "ref_speaker_s", "0"),
        ("mandarin", "miss_s", "nan"),
        ("mandarin", "confusion_s", "-1"),
        ("mandarin", "speaker_edits", "-1"),
        ("english", "edits", "-1"),
        ("english", "ref_words", "1000"),
        ("english", "normalization", "unknown"),
    ],
)
def test_invalid_counts_never_produce_a_table(
    tmp_path: Path, lang: str, field: str, value: str
) -> None:
    for name in ("mandarin.csv", "english.csv"):
        shutil.copy(DATA / name, tmp_path)
    file = tmp_path / f"{lang}.csv"
    lines = file.read_text().splitlines()
    row = lines[1].split(",")
    row[lines[0].split(",").index(field)] = value
    lines[1] = ",".join(row)
    file.write_text("\n".join(lines))
    with pytest.raises(ValueError):
        list(tables(tmp_path))
