"""Model-free tests for WebVTT reference parsing and YouTube result scoring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.ami_reference_words import ReferenceWord
from benchmarks.score_youtube import calculate_scores, main, render_report
from benchmarks.vtt_reference import parse_vtt

VTT = """WEBVTT
Kind: captions
Language: en

NOTE Ignore this block
00:00.000 --> 00:01.000

STYLE
::cue { color: white }

first cue
00:01.000 --> 00:05.000 align:start position:20%
- <v Speaker><c.green>One</c> [applause] two.</v>
- [Guest] Three &amp;

00:00:05.000 --> 00:00:06.000
(upbeat classical music)
- [crosstalk]

00:00:06.000 --> 00:00:08.000
<00:00:06.500>Four (literally).
"""


def test_parse_cues_and_estimate_times() -> None:
    assert parse_vtt("\ufeff" + VTT.replace("\n", "\r\n"), 0, 8) == [
        ReferenceWord("One", 1, 2),
        ReferenceWord("two.", 2, 3),
        ReferenceWord("Three", 3, 4),
        ReferenceWord("&", 4, 5),
        ReferenceWord("Four", 6, 7),
        ReferenceWord("(literally).", 7, 8),
    ]


def test_slice_at_word_onset_without_retiming() -> None:
    assert parse_vtt(VTT, 2, 3.5) == [ReferenceWord("two.", 2, 3), ReferenceWord("Three", 3, 4)]
    assert parse_vtt(VTT, 5, 6) == []


def test_overlapping_cues_are_ordered_by_onset() -> None:
    overlapping = "WEBVTT\n\n00:01.000 --> 00:05.000\nOne four\n\n00:02.000 --> 00:03.000\nTwo"
    assert parse_vtt(overlapping, 0, 6) == [
        ReferenceWord("One", 1, 3),
        ReferenceWord("Two", 2, 3),
        ReferenceWord("four", 3, 5),
    ]


@pytest.mark.parametrize("times", [(0, 0), (1, 0), (-1, 1), (0, float("inf"))])
def test_reject_invalid_window(times: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="Reference window"):
        parse_vtt(VTT, *times)


@pytest.mark.parametrize(
    ("source", "error"),
    [
        ("captions", "WEBVTT header"),
        ("WEBVTT\n\n00:01.000 => 00:02.000\nword", "cue timing"),
        ("WEBVTT\n\n00:02.000 --> 00:01.000\nword", "Non-increasing"),
    ],
)
def test_reject_invalid_cue(source: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        parse_vtt(source, 0, 8)


@pytest.fixture
def captions(tmp_path: Path) -> Path:
    path = tmp_path / "captions.vtt"
    path.write_text("WEBVTT\n\n00:12.000 --> 00:16.000\nOne um two.\n", encoding="utf-8")
    return path


def _save(root: Path, candidate: str, **fields: object) -> Path:
    path = root / candidate / "clip.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"candidate": candidate, "recording": "clip", "duration_s": 4, **fields}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_moss_uses_full_transcript_and_existing_coverage(tmp_path: Path, captions: Path) -> None:
    path = _save(
        tmp_path,
        "moss",
        text="[0.0][S01] One um [1.4] [1.8][S02] two extra [4.0]",
        segments=[{"start": 0, "end": 1.4, "speaker": "S01", "text": "One"}],
    )
    metrics = {**json.loads(path.read_text()), "coverage": 1.01, "hypothesis_speakers": 2}
    path.with_suffix(".metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    scores = calculate_scores(path, captions, 12, 16)
    assert scores["wer"] == {
        "rate": 1 / 3,
        "substitutions": 0,
        "deletions": 0,
        "insertions": 1,
        "reference_words": 3,
        "hypothesis_words": 4,
    }
    no_fillers = scores["wer_no_fillers"]
    assert isinstance(no_fillers, dict) and no_fillers["rate"] == 0.5
    assert scores["reference_speakers"] == 4
    assert scores["hypothesis_speakers"] == 2
    assert scores["coverage"] == 1.01
    assert "cpwer" not in scores and "der" not in scores


@pytest.mark.parametrize("candidate", ["qwen-sherpa-attribution", "whisper-sherpa-attribution"])
def test_attributed_word_diagnostics(tmp_path: Path, captions: Path, candidate: str) -> None:
    path = _save(
        tmp_path,
        candidate,
        text="One um two.",
        words=[
            {"start": 0.1, "end": 1.0, "speaker": "1", "text": "One"},
            {"start": 2.0, "end": 3.0, "speaker": None, "text": "two."},
        ],
        turns=[{"start": 0, "end": 4, "speaker": "2"}],
    )
    scores = calculate_scores(path, captions, 12, 16)
    assert scores["coverage"] == 0.75
    assert scores["hypothesis_speakers"] == 1


def test_paraformer_counts_speakers_from_segments(tmp_path: Path, captions: Path) -> None:
    path = _save(
        tmp_path,
        "funasr-paraformer",
        text="One two",
        segments=[{"start": 0.2, "end": 2.0, "speaker": "Speaker_1", "text": "One two"}],
    )
    scores = calculate_scores(path, captions, 12, 16)
    assert scores["coverage"] == 0.5
    assert scores["hypothesis_speakers"] == 1


def test_text_only_and_issue_99(tmp_path: Path, captions: Path) -> None:
    path = _save(tmp_path, "funasr-sensevoice", text="One two three four. " * 4, turns=[])
    scores = calculate_scores(path, captions, 12, 16)
    assert scores["coverage"] is None
    assert scores["hypothesis_speakers"] is None
    assert str(scores["repetition"]).startswith("yes (")
    assert "n/a / 4" in render_report([scores])


def test_cli_scores_split_part_using_its_caption_offset(tmp_path: Path, captions: Path) -> None:
    path = _save(tmp_path, "funasr-sensevoice", text="One um two.")
    manifest = tmp_path / "corpus.json"
    manifest.write_text(
        json.dumps(
            {
                "reference": {"file": captions.name},
                "recordings": {
                    "split": {
                        "offset_s": 0,
                        "duration_s": 16,
                        "parts": [{"name": "clip", "offset_s": 12, "duration_s": 4}],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    report = tmp_path / "report.md"
    args = ["--manifest", str(manifest), "--report", str(report), str(path)]
    main(args)
    sidecar = path.with_suffix(".words.json")
    scores = json.loads(sidecar.read_text())
    assert scores["reference_window_s"] == [12, 16]
    assert scores["wer"]["rate"] == 0
    assert "| clip | funasr-sensevoice | 0.00% | 0.00% | n/a / 4 |" in report.read_text()
    with pytest.raises(FileExistsError):
        main(args)
    main([*args, "--rescore"])


def test_scorer_rejects_duration_mismatch(tmp_path: Path, captions: Path) -> None:
    path = _save(tmp_path, "funasr-sensevoice", text="One two")
    with pytest.raises(ValueError, match="duration does not match"):
        calculate_scores(path, captions, 0, 3)


def test_report_aggregates_linked_costs_and_keeps_sherpa_separate(
    tmp_path: Path, captions: Path
) -> None:
    path = _save(tmp_path, "moss-linked", text="One um two.")
    base = {"load_s": 0.1, "duration_s": 4, "inference_s": 0.5, "process_peak_rss_bytes": 10**9}
    path.with_suffix(".metrics.json").write_text(json.dumps(base), encoding="utf-8")
    parts = tmp_path / "moss"
    parts.mkdir()
    for part, peak in enumerate((2, 3), 1):
        (parts / f"clip-part{part}.metrics.json").write_text(
            json.dumps({**base, "peak_mlx_bytes": peak * 10**9}), encoding="utf-8"
        )
    sherpa = _save(tmp_path, "sherpa-en-t0.90", turns=[{"end": 3.5, "speaker": "1"}])
    sherpa.with_suffix(".metrics.json").write_text(
        json.dumps(
            {**base, "candidate": "sherpa-en-t0.90", "recording": "clip", "hypothesis_speakers": 1}
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "corpus.json"
    manifest.write_text(
        json.dumps(
            {
                "reference": {"file": captions.name},
                "recordings": {"clip": {"offset_s": 12, "duration_s": 4}},
            }
        ),
        encoding="utf-8",
    )
    report = tmp_path / "report.md"
    main(
        [
            "--manifest",
            str(manifest),
            "--report",
            str(report),
            "--sherpa-result",
            str(sherpa),
            str(path),
        ]
    )
    document = report.read_text()
    assert (
        "| clip | moss-linked | 0.00% | 0.00% | n/a / 4 | n/a | no | 0.375 | 1.00 | 3.00 |"
        in document
    )
    assert "| clip | sherpa-en-t0.90 | n/a | n/a | 1 / 4 | 87.50% | n/a |" in document
