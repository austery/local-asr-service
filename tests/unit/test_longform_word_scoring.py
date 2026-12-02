"""Model-free tests for the AMI word scoring path."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from benchmarks.ami_reference_words import ReferenceWord, read_reference_words
from benchmarks.score_words import main, score_result
from benchmarks.word_metrics import (
    WordScore,
    concatenated_minimum_permutation_wer,
    normalize_words,
    word_error_rate,
)


@pytest.fixture
def ami_paths(tmp_path: Path) -> tuple[Path, Path]:
    annotations = tmp_path / "annotations"
    resources = annotations / "corpusResources"
    words = annotations / "words"
    references = tmp_path / "references"
    for directory in (resources, words, references):
        directory.mkdir(parents=True, exist_ok=True)

    (resources / "meetings.xml").write_text(
        '<nite:root xmlns:nite="http://nite.sourceforge.net/">'
        '<meeting observation="OTHER"/>'
        '<meeting observation="ES2004a">'
        '<speaker nxt_agent="D" global_name="person4" channel="3"/>'
        '<speaker nxt_agent="B" global_name="person2" channel="1"/>'
        '<speaker nxt_agent="A" global_name="person1" channel="0"/>'
        '<speaker nxt_agent="C" global_name="person3" channel="2"/>'
        "</meeting></nite:root>",
        encoding="utf-8",
    )
    (references / "ES2004a.rttm").write_text(
        "SPEAKER OTHER 1 0 1 <NA> <NA> ignored <NA> <NA>\n"
        + "".join(f"SPEAKER ES2004a 1 0 200 <NA> <NA> person{i} <NA> <NA>\n" for i in range(1, 5)),
        encoding="utf-8",
    )

    rows = {
        "A": '<w starttime="3" endtime="4">again</w>'
        '<w starttime="1" endtime="2">Caf\xe9</w>'
        '<w punc="true" starttime="2" endtime="2">!</w>'
        '<w trunc="true" starttime="2" endtime="3">rep</w>'
        '<vocalsound starttime="2" endtime="3" type="laugh"/>'
        '<disfmarker starttime="2" endtime="2"/>'
        '<w starttime="179.9" endtime="180.1">tail</w>'
        '<w starttime="180" endtime="181">outside</w>',
        "B": '<w starttime="2" endtime="2.5">Hmm</w>',
        "C": "",
        "D": "",
    }
    for channel, content in rows.items():
        (words / f"ES2004a.{channel}.words.xml").write_bytes(
            ('<?xml version="1.0" encoding="ISO-8859-1"?><root>' + content + "</root>").encode(
                "iso-8859-1"
            )
        )
    return annotations, references


def test_ami_words_use_rttm_names_and_original_onsets(ami_paths: tuple[Path, Path]) -> None:
    annotations, references = ami_paths
    rttm = references / "ES2004a.rttm"
    assert read_reference_words(annotations, "ES2004a", rttm, 1, 180) == {
        "person1": [
            ReferenceWord("Caf\xe9", 1, 2),
            ReferenceWord("again", 3, 4),
            ReferenceWord("tail", 179.9, 180.1),
        ],
        "person2": [ReferenceWord("Hmm", 2, 2.5)],
        "person3": [],
        "person4": [],
    }
    assert read_reference_words(annotations, "ES2004a", rttm, 1.5, 3)["person1"] == []


def test_ami_words_reject_a_mismatched_speaker_map(ami_paths: tuple[Path, Path]) -> None:
    annotations, references = ami_paths
    rttm = references / "ES2004a.rttm"
    rttm.write_text(rttm.read_text().replace("person4", "other"), encoding="utf-8")
    with pytest.raises(ValueError, match="mapping does not match RTTM"):
        read_reference_words(annotations, "ES2004a", rttm, 0, 180)


def test_normalization_only_deletes_punctuation_and_lowercases() -> None:
    assert normalize_words("  Don't — RE-do, CAFÉ\t4.0 $x  ") == [
        "dont",
        "redo",
        "café",
        "40",
        "$x",
    ]


def test_no_fillers_removes_exact_tokens_and_ami_spellings() -> None:
    assert normalize_words(
        "UM! Uh, uhm er erm ah eh mm mmm Mm-hmm HMM Uh‑huh "
        "Hm huh Mm-hm Mmm-hmm Um-hmm Uh-hum "
        "drum term human mmmaybe Café ah-ha uh-uh mm-mm",
        "no-fillers",
    ) == ["drum", "term", "human", "mmmaybe", "café", "ahha", "uhuh", "mmmm"]


def test_no_fillers_scores_both_sides_before_alignment() -> None:
    reference = {
        "A": [ReferenceWord("um hello", 0, 1)],
        "B": [ReferenceWord("Mm-hmm", 1, 2)],
    }
    assert word_error_rate(reference, "hello Uhm", "no-fillers") == WordScore(
        0.0, 0, 0, 0, 1, 1, 1, None
    )
    assert concatenated_minimum_permutation_wer(
        reference, {"x": ["hello", "uh-huh"], None: ["hmm"]}, "no-fillers"
    ) == WordScore(0.0, 0, 0, 0, 1, 1, 1, 1)


def test_wer_uses_global_word_onsets_and_counts_edits() -> None:
    reference = {
        "A": [
            ReferenceWord("red", 0, 0.5),
            ReferenceWord("blue", 2, 2.5),
            ReferenceWord("yellow", 4, 4.5),
        ],
        "B": [ReferenceWord("green", 1, 1.5), ReferenceWord("black", 3, 3.5)],
        "silent": [],
    }
    assert word_error_rate(reference, "Red green blue black yellow!") == WordScore(
        0.0, 0, 0, 0, 5, 5, 2, None
    )
    assert word_error_rate(reference, "red green pink black yellow extra") == WordScore(
        0.4, 1, 0, 1, 5, 6, 2, None
    )
    assert word_error_rate(reference, "red blue black") == WordScore(0.4, 0, 2, 0, 5, 3, 2, None)


def test_cpwer_uses_minimum_total_errors_and_scores_unmatched_speakers() -> None:
    reference = {
        "A": [ReferenceWord("a b c", 1, 2)],
        "B": [ReferenceWord("a b d", 0, 1)],
    }
    # A locally prefers x, but assigning x to B saves one error overall.
    hypothesis = {"x": ["a b d"], "y": ["a b k z"], None: ["extra"]}
    result = concatenated_minimum_permutation_wer(reference, hypothesis)
    assert result == WordScore(0.5, 1, 0, 2, 6, 8, 2, 3)
    assert result == concatenated_minimum_permutation_wer(
        reference, {"p": ["a b k z"], "q": ["extra"], "r": ["a b d"]}
    )
    assert concatenated_minimum_permutation_wer(reference, {"y": ["a b c"]}) == WordScore(
        0.5, 0, 3, 0, 6, 3, 2, 1
    )


def test_empty_reference_preserves_insertion_counts() -> None:
    wer = word_error_rate({}, "extra")
    assert wer == WordScore(None, 0, 0, 1, 0, 1, 0, None)
    assert concatenated_minimum_permutation_wer({}, {None: ["extra"]}) == replace(
        wer, hypothesis_speakers=1
    )


@pytest.mark.parametrize("candidate", ["moss", "qwen-sherpa-attribution", "plain", "plain-timed"])
def test_score_cli_writes_only_the_applicable_metrics(
    tmp_path: Path, ami_paths: tuple[Path, Path], candidate: str
) -> None:
    input_path = tmp_path / "results" / candidate / "ami-a-180.json"
    input_path.parent.mkdir(parents=True)
    result: dict[str, object] = {
        "candidate": candidate,
        "recording": "ami-a-180",
        "duration_s": 180,
        "text": "Café hmm again tail",
    }
    if candidate == "moss":
        result["text"] = (
            "[1.00][S02] Café[2.00][2][S01] hmm[2.5][3][S02] again tail[179.9][179.9][S01] extra"
        )
        result["segments"] = [
            {"start": 3, "end": 180, "speaker": "S02", "text": "again tail"},
            {"start": 1, "end": 2, "speaker": "S02", "text": "Café"},
            {"start": 2, "end": 2.5, "speaker": "S01", "text": "hmm"},
        ]
    elif candidate == "qwen-sherpa-attribution":
        result["words"] = [
            {"start": 179.9, "end": 180, "speaker": "0", "text": "tail"},
            {"start": 1, "end": 2, "speaker": "0", "text": "Café"},
            {"start": 2, "end": 2, "speaker": "1", "text": "hmm"},
            {"start": 3, "end": 4, "speaker": "0", "text": "again"},
        ]
    elif candidate == "plain-timed":
        result["segments"] = [{"start": 1, "end": 180, "text": result["text"]}]

    payload = json.dumps(result)
    input_path.write_text(payload, encoding="utf-8")
    annotations, references = ami_paths
    args = [
        "--annotations-root",
        str(annotations),
        "--references-root",
        str(references),
        str(input_path),
    ]
    main(args)
    output_path = input_path.with_suffix(".words.json")
    initial = output_path.read_text(encoding="utf-8")
    scores = json.loads(initial)
    assert scores["reference_meeting"] == "ES2004a"
    assert scores["reference_window_s"] == [0, 180]
    assert scores["wer"]["reference_words"] == 4
    assert scores["wer"]["rate"] == (0.25 if candidate == "moss" else 0.0)
    assert scores["wer_no_fillers"]["reference_words"] == 3
    assert scores["wer_no_fillers"]["rate"] == (1 / 3 if candidate == "moss" else 0.0)
    if candidate.startswith("plain"):
        assert "cpwer" not in scores
        assert "cpwer_no_fillers" not in scores
    else:
        assert scores["cpwer"]["rate"] == 0
        assert scores["cpwer"]["reference_speakers"] == 2
        assert scores["cpwer"]["hypothesis_speakers"] == 2
        assert scores["cpwer_no_fillers"]["rate"] == 0
        assert scores["cpwer_no_fillers"]["reference_speakers"] == 1
        assert scores["cpwer_no_fillers"]["hypothesis_speakers"] == 1

    main(args)
    assert output_path.read_text(encoding="utf-8") == initial
    with pytest.raises(FileExistsError):
        score_result(input_path, annotations, references)
    output_path.write_text('{"old_score": true}', encoding="utf-8")
    main([*args, "--rescore"])
    assert output_path.read_text(encoding="utf-8") == initial
    assert input_path.read_text(encoding="utf-8") == payload


def test_diarization_only_json_is_skipped(tmp_path: Path) -> None:
    path = tmp_path / "ami-a-180.json"
    path.write_text('{"turns": []}', encoding="utf-8")
    assert score_result(path) is None
    assert not path.with_suffix(".words.json").exists()
