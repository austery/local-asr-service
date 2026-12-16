"""Render the saved long-form English benchmark results. Run no inference."""

from __future__ import annotations

import json
import math
import re
import sys
from argparse import ArgumentParser
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import cast

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.evidence import evidence_root, prepare_evidence_directory  # noqa: E402

RUNTIME_ROOT = evidence_root()
RUN_ROOT = RUNTIME_ROOT / "longform-en-bench"
POC_RESULTS = RUNTIME_ROOT / "nemotron-diarization-poc/results"
HISTORICAL_CANDIDATES = ("nemotron", "sortformer")
ORACLE_COUNT = re.compile(r"-oracle-(\d+)$")
BYTES_PER_GB = 10**9

JsonObject = dict[str, object]
COLUMNS = {
    "candidate": "Candidate",
    "der_025": "DER@0.25",
    "der_0": "DER@0",
    "speakers": "Ref/hyp speakers",
    "wer": "WER (verbatim)",
    "wer_no_fillers": "WER (no-fillers)",
    "cpwer": "cpWER (verbatim)",
    "cpwer_no_fillers": "cpWER (no-fillers)",
    "load_s": "Load s",
    "inference_s": "Inference s",
    "rtf": "RTF",
    "peak_rss_gb": "Peak RSS GB",
    "peak_mlx_gb": "Peak MLX GB",
}
WORD_SCORE_FIELDS = ("wer", "wer_no_fillers", "cpwer", "cpwer_no_fillers")
PERCENT_FIELDS = {"der_025", "der_0", *WORD_SCORE_FIELDS}


def _read_json(path: Path) -> JsonObject:
    value: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _read_sidecars(results: Path, suffix: str) -> dict[tuple[str, str], Path]:
    return {
        (path.name.removesuffix(suffix), path.parent.name): path
        for path in sorted(results.glob(f"*/*{suffix}"))
    }


def _number(value: object) -> int | float | None:
    if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


def _object(value: object) -> JsonObject:
    return cast(JsonObject, value) if isinstance(value, dict) else {}


def _gigabytes(value: object) -> float | None:
    number = _number(value)
    return number / BYTES_PER_GB if number is not None else None


def _oracle_count(candidate: str, metrics: JsonObject) -> int | None:
    clusters = metrics.get("num_clusters")
    if isinstance(clusters, int) and not isinstance(clusters, bool):
        return clusters if clusters > 0 else None
    match = ORACLE_COUNT.search(str(metrics.get("diarizer_source", candidate)))
    return int(match[1]) if match else None


def _notes(metrics: JsonObject, row: JsonObject) -> list[str]:
    notes = []
    if row["is_tuning_recording"]:
        notes.append("**tuning recording**")
    if (count := row["oracle_speaker_count"]) is not None:
        ref = _object(row["speakers"]).get("reference")
        if ref is None:
            notes.append(f"Oracle setting supplied speaker count {count} (reference count n/a)")
        elif count == ref:
            notes.append(f"**Oracle run used the true speaker count ({count})**")
        else:
            notes.append(f"Fixed speaker count {count} supplied (reference count {ref})")
    cap = metrics.get("max_tokens")
    if cap is not None:
        stopped = metrics.get("stopped_at_token_cap")
        cap_status = "status n/a (not recorded)"
        if isinstance(stopped, bool):
            cap_status = "hit" if stopped else "not hit"
        notes.append(f"Token cap {cap} ({cap_status})")
        if "output_tokens" in metrics:
            notes.append(f"Output tokens {metrics['output_tokens']}")
    else:
        notes.append("Token cap n/a (not recorded)")
    if (coverage := _number(metrics.get("coverage"))) is not None:
        notes.append(f"Coverage {coverage:.2%} (last timestamp / audio duration)")
    else:
        notes.append("Coverage n/a (not measured)")
    uem = row["uem_source"]
    notes.append(
        f"UEM {Path(uem).name if uem.startswith('/') else uem}"
        if isinstance(uem, str)
        else "UEM n/a (source not recorded)"
    )
    for key in ("der_scope", "timing_scope", "score_scope"):
        if metrics.get(key):
            notes.append(str(metrics[key]))
    if metrics.get("timeline_valid") is False:
        notes.append("Invalid native timeline")
    return notes


def _row(
    identity: tuple[str, str],
    metrics_path: Path | None,
    words_path: Path | None,
    historical: bool,
    unavailable: str | None,
) -> JsonObject:
    recording, candidate = identity
    metrics = _read_json(metrics_path) if metrics_path else {}
    words = _read_json(words_path) if words_path else {}
    scores = {
        score["collar_s"]: score for score in cast(list[JsonObject], metrics.get("scores", []))
    }
    counts = scores.get(0.0, scores.get(0.25, {}))
    reference = metrics.get("reference_speakers", counts.get("reference_speakers"))
    hypothesis = metrics.get("hypothesis_speakers", counts.get("hypothesis_speakers"))
    row: JsonObject = {
        "candidate": candidate,
        "der_025": _number(scores.get(0.25, {}).get("der")),
        "der_0": _number(scores.get(0.0, {}).get("der")),
        "speakers": {"reference": reference, "hypothesis": hypothesis}
        if reference is not None and hypothesis is not None
        else None,
        **{key: _number(_object(words.get(key)).get("rate")) for key in WORD_SCORE_FIELDS},
        "load_s": _number(metrics.get("load_s")),
        "inference_s": _number(metrics.get("inference_s")),
        "rtf": _number(metrics.get("rtf_inference")),
        "peak_rss_gb": _gigabytes(metrics.get("process_peak_rss_bytes")),
        "peak_mlx_gb": _gigabytes(metrics.get("peak_mlx_bytes")),
        "oracle_speaker_count": _oracle_count(candidate, metrics),
        "threshold": _number(metrics.get("threshold")),
        "is_tuning_recording": recording == metrics.get("tuning_recording"),
        "uem_source": metrics.get("uem_source", metrics.get("uem")),
        "metrics_source": str(metrics_path) if metrics_path else None,
        "word_score_source": str(words_path) if words_path else None,
        "duration_s": metrics.get("duration_s"),
        "coverage": metrics.get("coverage"),
        "max_tokens": metrics.get("max_tokens"),
        "output_tokens": metrics.get("output_tokens"),
        "stopped_at_token_cap": metrics.get("stopped_at_token_cap"),
    }
    missing = {key: unavailable or "metric not recorded" for key in COLUMNS if row[key] is None}
    if not metrics_path and not unavailable:
        missing = dict.fromkeys(missing, "no metrics sidecar")
    if metrics.get("diarization_available") is False:
        for key in ("der_025", "der_0", "speakers", "cpwer", "cpwer_no_fillers"):
            if key in missing:
                missing[key] = "text-only model"
    elif metrics.get("reference_available") is False:
        for key in ("der_025", "der_0", "speakers"):
            if key in missing:
                missing[key] = "no human reference"
    for key in WORD_SCORE_FIELDS:
        if missing.get(key) not in ("metric not recorded", "no metrics sidecar") or unavailable:
            continue
        score = _object(words.get(key))
        if score.get("reference_words") == 0:
            missing[key] = "no reference words in the scoring window"
        elif historical or "segmentation_checkpoint" in metrics:
            missing[key] = "diarization only"
        elif not words_path:
            missing[key] = "no word-score sidecar"
        else:
            missing[key] = "word score not recorded"
    if "peak_mlx_gb" in missing and "segmentation_checkpoint" in metrics:
        missing["peak_mlx_gb"] = "CPU-only diarizer"
    row["missing"] = missing
    row["notes"] = _notes(metrics, row)
    return row


def build_report(
    results: Path, poc_results: Path, recordings: Sequence[str] | None = None
) -> dict[str, list[JsonObject]]:
    metrics = _read_sidecars(results, ".metrics.json")
    words = _read_sidecars(results, ".words.json")
    report: dict[str, list[JsonObject]] = {}
    for recording, candidate in sorted(metrics.keys() | words.keys()):
        if recordings is not None and recording not in recordings:
            continue
        key = recording, candidate
        report.setdefault(recording, []).append(
            _row(
                key,
                metrics.get(key),
                words.get(key),
                historical=False,
                unavailable=None,
            )
        )

    stop_path = poc_results.parent / "resource-stop.json"
    stop = _read_json(stop_path) if stop_path.is_file() else {}
    for recording, rows in report.items():
        for candidate in HISTORICAL_CANDIDATES:
            path = poc_results / f"{candidate}-{recording}.json"
            if (candidate, recording) == ("nemotron", "ES2004b"):
                whole = poc_results / "nemotron-ES2004b-whole-r2.json"
                if whole.is_file():
                    path = whole
            if path.is_file():
                rows.append(
                    _row((recording, candidate), path, None, historical=True, unavailable=None)
                )
                continue
            reason = "no stored PoC result for this recording"
            if (stop.get("model"), stop.get("case")) == (candidate, recording):
                reason = f"resource stop ({stop.get('cause', 'see stop receipt')})"
            row = _row((recording, candidate), None, None, historical=True, unavailable=reason)
            if reason.startswith("resource stop"):
                row["stop_source"] = str(stop_path)
            rows.append(row)
    return report


def _cell(key: str, value: object) -> str:
    if value is None:
        return "n/a"
    if key == "speakers":
        counts = _object(value)
        return f"{counts['reference']} / {counts['hypothesis']}"
    if isinstance(value, int | float):
        return f"{value:.2%}" if key in PERCENT_FIELDS else f"{value:.4f}"
    return str(value)


def _markdown_row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cell.replace("|", r"\|").replace("\n", " ") for cell in cells) + " |"


def render_markdown(report: dict[str, list[JsonObject]]) -> str:
    header = [*COLUMNS.values(), "Notes"]
    lines = [
        "# Long-form English benchmark",
        "",
        "Rates in the tables use percentages for DER, WER and cpWER. "
        "RTF divides inference time by audio duration. Memory uses decimal GB. "
        "The speaker counts come from diarization.",
        "",
        "The no-fillers normalization removes the fixed filler list in `benchmarks/word_metrics.py` "
        "from both transcripts before scoring. Verbatim scores keep these words.",
        "",
        "Each table shows the sidecars available when the report was generated. "
        "See `report.json` for source paths, unrounded metrics and missing-value reasons.",
    ]
    for recording, rows in report.items():
        lines.extend(
            ("", f"## {recording}", "", _markdown_row(header), _markdown_row(["---"] * len(header)))
        )
        for row in rows:
            reasons: dict[str, list[str]] = defaultdict(list)
            for key, reason in cast(dict[str, str], row["missing"]).items():
                reasons[reason].append(COLUMNS[key])
            notes = [
                *cast(list[str], row["notes"]),
                *(f"{', '.join(labels)} n/a ({reason})" for reason, labels in reasons.items()),
            ]
            lines.append(
                _markdown_row([*(_cell(key, row[key]) for key in COLUMNS), ". ".join(notes)])
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--poc-results", type=Path, default=POC_RESULTS)
    parser.add_argument("--recordings", nargs="+", help="Include only these recording IDs")
    args = parser.parse_args(argv)
    report = build_report(args.run_root / "results", args.poc_results, args.recordings)
    if not report:
        parser.error(f"No benchmark sidecars under {args.run_root / 'results'}")
    prepare_evidence_directory(args.run_root)
    payload = json.dumps({"recordings": report}, indent=2, allow_nan=False)
    (args.run_root / "report.json").write_text(payload + "\n", encoding="utf-8")
    (args.run_root / "REPORT.md").write_text(render_markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
