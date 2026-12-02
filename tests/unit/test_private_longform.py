"""Check Round 4 scoring, reporting and speaker linking without running a model."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from benchmarks import private_longform_analysis as analysis
from benchmarks.diarization_metrics import Turn
from benchmarks.funasr_longform_bench import local_snapshot, timed_segments
from benchmarks.link_moss_speakers import join_segments, match_speakers, sample_turns
from benchmarks.longform_en_common import Run, Timing
from benchmarks.longform_guard import run_guarded
from benchmarks.score_words import score_result


def write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_modelscope_cache_accepts_camplus_bin_and_fails_if_missing(tmp_path: Path) -> None:
    model = tmp_path / "iic" / "speaker"
    write_json(
        model / "configuration.json",
        {
            "file_path_metas": {"config": "config.yaml", "init_param": "campplus_cn_common.bin"},
        },
    )
    (model / "config.yaml").touch()
    with pytest.raises(FileNotFoundError, match="init_param"):
        local_snapshot(tmp_path, "iic/speaker")
    (model / "campplus_cn_common.bin").touch()
    assert local_snapshot(tmp_path, "iic/speaker") == str(model)


def test_funasr_attribution_and_reference_free_result(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("benchmarks.longform_en_common.RESULTS_ROOT", tmp_path)
    turns, segments = timed_segments(
        [
            {"speaker": "Speaker 0", "start": 3.0, "end": 11.0, "text": "synthetic term"},
            {"speaker": "Speaker 1", "start": 11.0, "end": 12.0, "text": "outside"},
        ],
        10.0,
    )
    assert turns == [Turn("Speaker_0", 3.0, 10.0)]
    run = Run("funasr-paraformer", "private-test", None, tmp_path / "test.wav", 10, 0)
    run.save(turns, {"text": "synthetic term", "segments": segments}, Timing(1, 2), {})
    metrics = json.loads(run.output_stem.with_suffix(".metrics.json").read_text())
    assert metrics["hypothesis_speakers"] == 1
    assert metrics["reference_available"] is False
    assert metrics["rtf_inference"] == 0.2
    assert "scores" not in metrics
    assert run.output_stem.with_suffix(".rttm").read_text().split()[7] == "Speaker_0"
    with pytest.raises(ValueError, match="referenced AMI"):
        score_result(run.output_stem.with_suffix(".json"))

    sensevoice = Run("funasr-sensevoice", "IS1009a", "IS1009a", tmp_path / "test.wav", 10, 0)
    sensevoice.save([], {"text": "synthetic term"}, Timing(1, 2), {}, score_diarization=False)
    metrics = json.loads(sensevoice.output_stem.with_suffix(".metrics.json").read_text())
    assert metrics["hypothesis_speakers"] is None
    assert metrics["reference_available"] is True
    assert metrics["diarization_available"] is False
    assert "scores" not in metrics


def test_linking_matches_only_similar_speakers_and_offsets_turns() -> None:
    a = np.asarray([1, 0, 0], dtype=np.float32)
    b = np.asarray([0, 1, 0], dtype=np.float32)
    c = np.asarray([0, 0, 1], dtype=np.float32)
    matches = match_speakers({"S1": a, "S2": b}, {"S1": b, "S2": c, "S3": -a})
    assert matches == [("S2", "S1", 1.0)]
    joined = join_segments(
        [
            [{"speaker": "S2", "start": 2.0, "end": 4.0}],
            [
                {"speaker": "S1", "start": 1.0, "end": 3.0},
                {"speaker": "S2", "start": 4.0, "end": 5.0},
            ],
        ],
        5.0,
        {"S1": "part1:S2"},
    )
    assert joined == [
        {"speaker": "part1:S2", "start": 2.0, "end": 4.0},
        {"speaker": "part1:S2", "start": 6.0, "end": 8.0},
        {"speaker": "part2:S2", "start": 9.0, "end": 10.0},
    ]
    clean = Turn("A", 8, 12)
    assert sample_turns([Turn("A", 0, 6), Turn("B", 4, 5), clean, Turn("A", 13, 14)], "A") == [
        clean
    ]


def test_private_metrics_and_three_ranked_windows() -> None:
    assert analysis.repetition("abcdefghijklmn" * 3) == "no"
    assert analysis.repetition("abcdefghijklmno" * 3) == "yes (15 chars)"
    assert analysis.language_counts("Hello I a 世界 don't é") == (2, 2, 2, 1)
    assert analysis.edit_delta(["one"], ["two", "three"]) == 2
    assert analysis.edit_delta([], ["one"]) is None
    left = [{"start": 20 * i, "end": 20 * i + 2, "text": "a b c"} for i in range(4)]
    right = [
        {**row, "text": words}
        for row, words in zip(left, ["x b c", "x y z", "x y c", "a b c"], strict=True)
    ]
    assert analysis.listening_windows(
        analysis.SavedRun("", left, {}), analysis.SavedRun("", right, {}), 80
    ) == [(20, 40), (40, 60), (0, 20)]


def test_report_rerun_keeps_private_payload_out_of_both_outputs(
    tmp_path: Path, monkeypatch
) -> None:
    split = analysis.SPLIT_RECORDING
    names = [*analysis.RECORDINGS, f"{split}-part1", f"{split}-part2"]
    durations = {name: 40 if name.endswith(("part1", "part2")) else 80 for name in names}
    write_json(
        tmp_path / "private-corpus.json",
        {
            "recordings": {
                name: {"duration_s": durations[name], "cut_s": 40, "source": "/private/SECRET.wav"}
                for name in analysis.RECORDINGS
            }
        },
    )
    candidates = analysis.CANDIDATES
    for name in names:
        for candidate in candidates:
            if candidate == "moss" and name == split:
                candidate = "moss-linked"
            stem = tmp_path / "results" / candidate / name
            identity = {"candidate": candidate, "recording": name, "duration_s": durations[name]}
            text = (
                "topsecret left words" if candidate.startswith("moss") else "topsecret right words"
            )
            write_json(
                stem.with_suffix(".json"),
                {
                    **identity,
                    "text": text,
                    "audio": "/private/SECRET.wav",
                    "segments": [{"start": 1, "end": 2, "text": text}],
                },
            )
            write_json(
                stem.with_suffix(".metrics.json"),
                {
                    **identity,
                    "load_s": 1,
                    "inference_s": 2,
                    "process_peak_rss_bytes": 500_000_000,
                    "peak_mlx_bytes": 1_000_000_000,
                    "cut_s": 40,
                    "speakers_before_linking": 4,
                    "hypothesis_speakers": 2,
                    "cosine_threshold": 0.65,
                },
            )
    for name in analysis.RECORDING_IDS:
        for candidate in candidates:
            stem = tmp_path / "results" / candidate / name
            write_json(stem.with_suffix(".metrics.json"), {"scores": []})
            write_json(stem.with_suffix(".words.json"), {"wer": {"rate": 0.25}})
    doc = tmp_path / "doc.md"
    doc.write_text("# Existing report\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["analysis", "--run-root", str(tmp_path), "--doc", str(doc)])
    analysis.main()
    document = doc.read_text()
    doc.write_text(document + "\nLater section.\n", encoding="utf-8")
    analysis.main()
    assert doc.read_text() == document + "\nLater section.\n"
    notes = (tmp_path / "notes" / "moss-vs-funasr.md").read_text()
    assert document.count(analysis.SECTION_START) == 1
    assert "25.0%" in document
    assert "4 part-local labels to 2 linked labels" in document
    assert "00:00.000–00:20.000" in notes
    assert "00:00.000–00:20.000" not in document
    assert all(secret not in document + notes for secret in ("topsecret", "SECRET.wav"))


def test_guard_propagates_owned_exit_code(monkeypatch) -> None:
    monkeypatch.setattr("benchmarks.longform_guard.macos_available_bytes", lambda: 100 * 1024**3)
    assert run_guarded([sys.executable, "-c", "raise SystemExit(7)"], 10, 4) == 7


def test_guard_refuses_to_launch_below_memory_reserve(monkeypatch) -> None:
    monkeypatch.setattr("benchmarks.longform_guard.macos_available_bytes", lambda: 1)
    with patch("benchmarks.longform_guard.subprocess.Popen") as launch:
        with pytest.raises(RuntimeError, match="below reserve"):
            run_guarded([sys.executable], 10, 4)
    launch.assert_not_called()
