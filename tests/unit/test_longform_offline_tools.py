"""Check long-form report joins with synthetic evidence."""

import json
from pathlib import Path

from benchmarks.longform_report import main as report_main


def _write(path: Path, data: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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
