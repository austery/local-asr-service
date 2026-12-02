"""Check saved-result attribution and report joins with synthetic evidence."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from benchmarks.ami_reference_words import ReferenceWord
from benchmarks.longform_report import main as report_main
from benchmarks.reattribute_words import main as reattribute_main
from benchmarks.score_words import main as score_main
from benchmarks.sherpa_diarization_bench import main as sherpa_main


def _write(path: Path, data: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("settings", "candidate"),
    [
        ([], "sherpa-en"),
        (["--threshold", "0.8"], "sherpa-en-t0.80"),
        (["--threshold", "0.801"], "sherpa-en-t0.801"),
        (["--num-clusters", "4"], "sherpa-en-oracle-4"),
    ],
)
def test_sherpa_uses_a_distinct_candidate_for_an_explicit_threshold(
    settings: list[str], candidate: str
) -> None:
    with (
        patch("benchmarks.sherpa_diarization_bench.start_run", side_effect=SystemExit(99)) as start,
        pytest.raises(SystemExit, match="99"),
    ):
        sherpa_main(["IS1009a", *settings])
    start.assert_called_once_with(candidate, "IS1009a", None)


@pytest.mark.parametrize(
    "settings",
    [
        ["--threshold", "0"],
        ["--threshold", "nan"],
        ["--threshold", "0.8", "--num-clusters", "4"],
    ],
)
def test_sherpa_rejects_invalid_thresholds_before_starting(settings: list[str]) -> None:
    with (
        patch("benchmarks.sherpa_diarization_bench.start_run", side_effect=SystemExit(99)) as start,
        pytest.raises(SystemExit, match="2"),
    ):
        sherpa_main(["IS1009a", *settings])
    start.assert_not_called()


@pytest.mark.parametrize(
    ("diarizer_name", "diarizer_settings"),
    [
        ("sherpa-en-oracle-4", {"num_clusters": 4}),
        (
            "sherpa-en-t0.80",
            {"num_clusters": -1, "threshold": 0.8, "tuning_recording": "IS1009a"},
        ),
    ],
)
def test_reattribution_scores_with_new_speakers_and_original_timing(
    tmp_path: Path, diarizer_name: str, diarizer_settings: dict[str, object]
) -> None:
    recording = "IS1009a"
    shared = {"recording": recording, "audio": "synthetic.wav", "duration_s": 5}
    asr = {**shared, "candidate": "whisper-sherpa-attribution"}
    diarizer = {**shared, "candidate": diarizer_name}
    results = tmp_path / "results"
    asr_path = _write(
        results / f"{asr['candidate']}/{recording}.json",
        {
            **asr,
            "text": "one two",
            "words": [
                {"text": "one", "start": 0, "end": 1, "speaker": "old"},
                {"text": "two", "start": 4, "end": 5, "speaker": "old"},
            ],
        },
    )
    turns_path = _write(
        results / f"{diarizer['candidate']}/{recording}.json",
        {
            **diarizer,
            "turns": [
                {"start": 0, "end": 2, "speaker": "x"},
                {"start": 3, "end": 5, "speaker": "y"},
            ],
        },
    )
    _write(asr_path.with_suffix(".metrics.json"), {**asr, "load_s": 0, "inference_s": 2})
    der = [{"collar_s": 0.25, "der": 0.1}]
    _write(
        turns_path.with_suffix(".metrics.json"),
        {**diarizer, "inference_s": 25, "scores": der, **diarizer_settings},
    )

    output = results / f"whisper+{diarizer_name}/{recording}.json"
    sidecar = output.with_suffix(".metrics.json")
    _write(sidecar, {"existing_evidence": True})
    with pytest.raises(FileExistsError):
        reattribute_main([str(asr_path), str(turns_path)])
    assert not output.exists()
    assert _read(sidecar) == {"existing_evidence": True}
    sidecar.unlink()

    reattribute_main([str(asr_path), str(turns_path)])
    assert [word["speaker"] for word in _read(output)["words"]] == ["x", "y"]
    metrics = _read(sidecar)
    assert metrics["inference_s"] == 2
    assert metrics["load_s"] == 0
    assert metrics["scores"] == der
    assert metrics["diarizer_source"] == diarizer["candidate"]
    assert {key: metrics[key] for key in diarizer_settings} == diarizer_settings
    with pytest.raises(FileExistsError):
        reattribute_main([str(asr_path), str(turns_path)])

    reference = {"A": [ReferenceWord("one", 0, 1)], "B": [ReferenceWord("two", 4, 5)]}
    with patch("benchmarks.score_words.read_reference_words", return_value=reference):
        score_main([str(output)])
    scores = _read(output.with_suffix(".words.json"))
    assert scores["wer"]["rate"] == scores["cpwer"]["rate"] == 0
    assert scores["wer_no_fillers"]["rate"] == scores["cpwer_no_fillers"]["rate"] == 0


def test_report_joins_scores_by_recording_candidate_and_collar(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    poc = tmp_path / "poc/results"
    current = run_root / "results/whisper+sherpa-en-oracle-4/ES2004b"
    counts = {"reference_speakers": 4, "hypothesis_speakers": 4}
    _write(
        current.with_suffix(".metrics.json"),
        {
            "scores": [
                {"collar_s": 0.0, "der": 0.2, **counts},
                {"collar_s": 0.25, "der": 0.1, **counts},
            ],
            "uem_source": "/reference/test.uem",
            "process_peak_rss_bytes": 2_000_000_000,
        },
    )
    _write(current.with_suffix(".words.json"), {"wer": {"rate": 0}, "cpwer": {"rate": 0.3}})
    _write(
        run_root / "results/word-only/IS1009a.words.json",
        {"wer": {"rate": None, "reference_words": 0}},
    )
    _write(poc / "nemotron-ES2004b.json", {"scores": [{"collar_s": 0, "der": 0.9}]})
    _write(
        poc / "nemotron-ES2004b-whole-r2.json",
        {"uem": "/reference/test.uem", "scores": [{"collar_s": 0, "der": 0.25, **counts}]},
    )
    _write(
        poc.parent / "resource-stop.json",
        {"model": "sortformer", "case": "ES2004b", "cause": "host reserve"},
    )

    report_main(["--run-root", str(run_root), "--poc-results", str(poc)])
    report = _read(run_root / "report.json")["recordings"]
    oracle, nemotron, sortformer = report["ES2004b"]
    assert (oracle["der_025"], oracle["der_0"], oracle["wer"], oracle["cpwer"]) == (
        0.1,
        0.2,
        0,
        0.3,
    )
    assert oracle["peak_rss_gb"] == 2
    assert nemotron["der_0"] == 0.25
    assert nemotron["uem_source"] == "/reference/test.uem"
    assert sortformer["missing"]["der_0"] == "resource stop (host reserve)"
    assert report["IS1009a"][0]["missing"]["wer"] == "no reference words in the scoring window"
    assert "**Oracle run used the true speaker count (4)**" in (run_root / "REPORT.md").read_text()


def test_report_labels_threshold_tuning_and_renders_both_normalizations(tmp_path: Path) -> None:
    candidate = "qwen+sherpa-en-t0.80"
    results = tmp_path / "results" / candidate
    for recording in ("IS1009a", "ES2004b"):
        _write(
            results / f"{recording}.metrics.json",
            {"threshold": 0.8, "num_clusters": -1, "tuning_recording": "IS1009a"},
        )
        _write(
            results / f"{recording}.words.json",
            {
                "wer": {"rate": 0.12},
                "wer_no_fillers": {"rate": 0.10},
                "cpwer": {"rate": 0.23},
                "cpwer_no_fillers": {"rate": 0.20},
            },
        )
    report_main(["--run-root", str(tmp_path), "--poc-results", str(tmp_path / "poc/results")])
    report = _read(tmp_path / "report.json")["recordings"]
    assert report["IS1009a"][0]["threshold"] == 0.8
    assert report["IS1009a"][0]["is_tuning_recording"] is True
    assert report["ES2004b"][0]["is_tuning_recording"] is False
    markdown = (tmp_path / "REPORT.md").read_text()
    assert markdown.count("**tuning recording**") == 1
    assert markdown.count("12.00% | 10.00% | 23.00% | 20.00%") == 2
