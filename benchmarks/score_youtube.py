"""Score saved Hoover benchmark transcripts against the pinned WebVTT windows."""

from __future__ import annotations

import json
import math
from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from benchmarks.longform_en_common import RESULTS_ROOT
from benchmarks.longform_report import JsonObject, _number, _object, _read_json
from benchmarks.private_longform_analysis import SavedRun, cell, joined_run, repetition, table
from benchmarks.score_words import MOSS_TAG
from benchmarks.vtt_reference import read_reference_words
from benchmarks.word_metrics import NORMALIZATIONS, word_error_rate

REFERENCE_SPEAKERS = 4
DEFAULT_MANIFEST = RESULTS_ROOT.parent / "youtube-corpus.json"


def _rows(data: JsonObject, key: str) -> list[JsonObject] | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"Expected an array of {key} objects in the candidate result")
    return [_object(row) for row in value]


def _speaker_count(rows: list[JsonObject]) -> int:
    return len(
        {
            speaker
            for row in rows
            if isinstance(speaker := row.get("speaker"), str) and speaker.strip()
        }
    )


def _diagnostics(data: JsonObject, metrics: JsonObject, duration: float) -> JsonObject:
    words, segments = _rows(data, "words"), _rows(data, "segments")
    timed = words if words is not None else segments
    ends = [_number(row.get("end")) for row in timed or []]
    coverage = _number(metrics.get("coverage"))
    if coverage is None and timed is not None:
        coverage = max((end for end in ends if end is not None and end >= 0), default=0) / duration

    speakers = _number(metrics.get("hypothesis_speakers"))
    if words is not None and (not words or any("speaker" in row for row in words)):
        # Qwen and Whisper evaluate the labels actually assigned to words.
        speakers = _speaker_count(words)
    elif speakers is None and segments is not None:
        speakers = _speaker_count(_rows(data, "turns") or segments)
    return {
        "hypothesis_speakers": speakers,
        "coverage": coverage,
        "rtf_inference": _number(metrics.get("rtf_inference")),
        "process_peak_rss_bytes": _number(metrics.get("process_peak_rss_bytes")),
        "peak_mlx_bytes": _number(metrics.get("peak_mlx_bytes")),
        "stopped_at_token_cap": metrics.get("stopped_at_token_cap"),
        "num_turns_outside_audio": _number(metrics.get("num_turns_outside_audio")),
        "clipped_word_timestamps": _number(metrics.get("clipped_word_timestamps")),
    }


def calculate_scores(path: Path, vtt: Path, start: float, end: float) -> JsonObject:
    data = _read_json(path)
    candidate, recording = path.parent.name, path.stem
    if (
        data.get("candidate", candidate) != candidate
        or data.get("recording", recording) != recording
    ):
        raise ValueError(f"Candidate or recording does not match path: {path}")
    duration = _number(data.get("duration_s"))
    if duration is None or duration <= 0 or not math.isclose(duration, end - start, abs_tol=1e-6):
        raise ValueError(f"Candidate duration does not match the VTT window: {path}")
    text = data.get("text")
    if not isinstance(text, str):
        raise ValueError(f"Expected transcript text: {path}")
    if candidate.startswith("moss"):
        # Use all generated text, including output outside parsed MOSS segments.
        text = MOSS_TAG.sub(" ", text)

    reference = read_reference_words(vtt, start, end)
    if not reference:
        raise ValueError(f"Reference has no timed words in [{start}, {end}): {vtt}")
    metrics_path = path.with_suffix(".metrics.json")
    metrics = _read_json(metrics_path) if metrics_path.is_file() else {}
    for key in ("candidate", "recording", "duration_s", "audio"):
        if key in metrics and metrics[key] != data.get(key):
            raise ValueError(f"Candidate result and metrics disagree on {key}: {path}")
    scores = {
        "candidate": candidate,
        "recording": recording,
        "reference_vtt": str(vtt),
        "reference_window_s": [start, end],
        "reference_speakers": REFERENCE_SPEAKERS,
        "repetition": repetition(text),
        **_diagnostics(data, metrics, duration),
    }
    for normalization in NORMALIZATIONS:
        suffix = "" if normalization == "verbatim" else "_no_fillers"
        score = asdict(word_error_rate({"captions": reference}, text, normalization))
        if normalization == "verbatim" and not score["reference_words"]:
            raise ValueError(f"Reference has no normalized words in [{start}, {end}): {vtt}")
        # The single word stream supplies no reference speaker labels.
        del score["reference_speakers"], score["hypothesis_speakers"]
        scores[f"wer{suffix}"] = score
    return scores


def _write(path: Path, content: str, *, replace: bool = False) -> None:
    if not replace:
        with path.open("x", encoding="utf-8") as file:
            file.write(content)
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        staged = Path(file.name)
    try:
        staged.write_text(content, encoding="utf-8")
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _window(entry: JsonObject) -> tuple[float, float]:
    offset = _number(entry.get("offset_s"))
    duration = _number(entry.get("duration_s"))
    if offset is None or offset < 0 or duration is None or duration <= 0:
        raise ValueError("Expected a nonnegative caption offset and positive duration")
    return offset, offset + duration


def _recordings(manifest: JsonObject) -> dict[str, JsonObject]:
    entries = _object(manifest["recordings"])
    recordings = {name: _object(entry) for name, entry in entries.items()}
    for entry in list(recordings.values()):
        for part in _rows(entry, "parts") or []:
            name = part["name"]
            if not isinstance(name, str) or name in recordings:
                raise ValueError(f"Invalid or duplicate part name: {name!r}")
            recordings[name] = part
    return recordings


def _linked_cost(path: Path, scores: JsonObject) -> JsonObject:
    metrics = _read_json(path.with_suffix(".metrics.json"))
    parts = [
        SavedRun(
            "", [], _read_json(path.parent.parent / "moss" / f"{path.stem}-part{i}.metrics.json")
        )
        for i in (1, 2)
    ]
    duration = _number(metrics.get("duration_s"))
    if duration is None or duration <= 0:
        raise ValueError(f"Invalid duration in linked MOSS metrics: {path}")
    total = joined_run(SavedRun("", [], metrics), parts, duration)
    keys = ("rtf_inference", "process_peak_rss_bytes", "peak_mlx_bytes")
    return {**scores, **{key: total.number(key) for key in keys}}


def _report_row(scores: JsonObject) -> list[str]:
    rss, mlx = (_number(scores.get(key)) for key in ("process_peak_rss_bytes", "peak_mlx_bytes"))
    return [
        str(scores["recording"]),
        str(scores["candidate"]),
        cell(_number(_object(scores.get("wer")).get("rate")), ".2%"),
        cell(_number(_object(scores.get("wer_no_fillers")).get("rate")), ".2%"),
        f"{cell(_number(scores.get('hypothesis_speakers')), 'g')} / {REFERENCE_SPEAKERS}",
        cell(_number(scores.get("coverage")), ".2%"),
        str(scores.get("repetition", "n/a")),
        cell(_number(scores.get("rtf_inference")), ".3f"),
        cell(rss / 1e9 if rss is not None else None, ".2f"),
        cell(mlx / 1e9 if mlx is not None else None, ".2f"),
    ]


def render_report(scores: Sequence[JsonObject]) -> str:
    metrics = table(
        [
            "Recording",
            "Candidate",
            "WER verbatim",
            "WER no-fillers",
            "Speakers vs 4",
            "Coverage",
            "Repeat (#99)",
            "RTF",
            "Peak process RSS GB",
            "Peak MLX GB",
        ],
        [_report_row(score) for score in scores],
    )
    return (
        "# Hoover Institution Uncommon Knowledge\n\n"
        "[YouTube reference recording](https://www.youtube.com/watch?v=bY3ZMOn9mHQ)\n\n"
        "The uploaded English captions serve as a clean-verbatim word reference. "
        "Both WER columns use the same captions. The no-fillers score removes the frozen "
        "filler list from both sides. Cue word onsets are estimated. "
        "Speaker counts use four panelists as the recording-level reference, also shown for "
        "each part. The full captions also mark a brief narrator excerpt. "
        "Qwen and Whisper count the Sherpa labels assigned to words.\n\n"
        "Coverage uses the last reported timed endpoint divided by the audio duration. "
        "SenseVoice supplies text alone, so its speaker count and coverage are unavailable. "
        "The issue #99 check flags an exact 15–400 character passage repeated three times "
        "after whitespace normalization. The captions support WER. DER and cpWER are unavailable.\n\n"
        "RTF uses inference seconds per audio second. Sherpa is a shared preprocessing stage "
        "and its cost is shown separately. The linked MOSS row sums inference across both "
        "parts and the link step and uses the maximum peak of those serial stages. "
        "RSS and MLX peaks use decimal GB. Listening and adoption review are pending.\n\n"
        f"{metrics}\n"
    )


def _sherpa_score(path: Path) -> JsonObject:
    metrics = _read_json(path.with_suffix(".metrics.json"))
    duration = _number(metrics.get("duration_s"))
    if duration is None or duration <= 0:
        raise ValueError(f"Invalid Sherpa duration: {path}")
    turns = _rows(_read_json(path), "turns") or []
    ends = [_number(turn.get("end")) for turn in turns]
    coverage = max((end for end in ends if end is not None), default=0) / duration
    return {**metrics, "coverage": coverage}


def main(argv: Sequence[str] | None = None) -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--sherpa-result", type=Path, help="Optional diarization-only report row")
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args(argv)

    manifest = _read_json(args.manifest)
    vtt = args.manifest.parent / str(_object(manifest["reference"])["file"])
    recordings = _recordings(manifest)
    report_scores = []
    for path in args.results:
        entry = recordings.get(path.stem)
        if entry is None:
            parser.error(f"No VTT window for {path.stem} in {args.manifest}")
        start, end = _window(entry)
        scores = calculate_scores(path, vtt, start, end)
        output = path.with_suffix(".words.json")
        _write(output, json.dumps(scores, indent=2, allow_nan=False) + "\n", replace=args.rescore)
        print(output)
        if args.report:
            report_scores.append(
                _linked_cost(path, scores) if path.parent.name == "moss-linked" else scores
            )
    if args.report:
        if args.sherpa_result:
            report_scores.append(_sherpa_score(args.sherpa_result))
        _write(args.report, render_report(report_scores), replace=True)
        print(args.report)


if __name__ == "__main__":
    main()
