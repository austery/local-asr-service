"""Write WER and, when speaker attribution exists, cpWER beside candidate JSON."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import cast

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.ami_reference_words import read_reference_words  # noqa: E402
from benchmarks.longform_en_common import (  # noqa: E402
    POC_ROOT,
    RECORDING_IDS,
    REFERENCE_OFFSET_S,
    RESULTS_ROOT,
)
from benchmarks.word_metrics import (  # noqa: E402
    NORMALIZATIONS,
    concatenated_minimum_permutation_wer,
    word_error_rate,
)

ANNOTATIONS_ROOT = RESULTS_ROOT.parent / "ami-manual" / "extracted"
REFERENCES_ROOT = POC_ROOT / "references"
MOSS_TAG = re.compile(r"\[(?:S\d+|\d+(?:\.\d+)?)\]")


def _speaker_streams(rows: list[dict[str, object]]) -> dict[str | None, list[str]]:
    timed: list[tuple[float, str | None, str]] = []
    for row in rows:
        start, text, speaker = row["start"], row["text"], row["speaker"]
        if (
            not isinstance(start, int | float)
            or isinstance(start, bool)
            or not math.isfinite(start)
            or start < 0
            or not isinstance(text, str)
            or (speaker is not None and (not isinstance(speaker, str) or not speaker.strip()))
        ):
            raise ValueError(f"Invalid attributed word or segment: {row}")
        timed.append((start, speaker, text))

    streams: dict[str | None, list[str]] = {}
    for _, speaker, text in sorted(timed, key=lambda row: row[0]):
        streams.setdefault(speaker, []).append(text)
    return streams


def _attributed_rows(data: dict[str, object], candidate: str) -> list[dict[str, object]] | None:
    if "words" in data:
        rows = cast(list[dict[str, object]], data["words"])
        if not rows or any("speaker" in row for row in rows):
            return rows
    if "segments" in data:
        rows = cast(list[dict[str, object]], data["segments"])
        if candidate == "moss" or any("speaker" in row for row in rows):
            return rows
    return None


def score_result(
    path: Path,
    annotations_root: Path = ANNOTATIONS_ROOT,
    references_root: Path = REFERENCES_ROOT,
    *,
    rescore: bool = False,
) -> Path | None:
    """Score an ASR result and replace existing sidecars only when requested."""
    data = cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))
    if "text" not in data:
        return None
    text = data["text"]
    if not isinstance(text, str):
        raise ValueError(f"Expected transcript text in {path}")
    candidate, recording = path.parent.name, path.stem
    if (
        data.get("candidate", candidate) != candidate
        or data.get("recording", recording) != recording
    ):
        raise ValueError(f"Candidate or recording does not match path: {path}")
    duration = data["duration_s"]
    if (
        not isinstance(duration, int | float)
        or isinstance(duration, bool)
        or not math.isfinite(duration)
        or duration <= 0
    ):
        raise ValueError(f"Expected positive recording duration in {path}")

    if recording not in RECORDING_IDS:
        raise ValueError("Word accuracy scoring requires a referenced AMI recording")
    meeting = RECORDING_IDS[recording]
    rttm_path = references_root / f"{meeting}.rttm"
    start, end = REFERENCE_OFFSET_S, REFERENCE_OFFSET_S + duration
    reference = read_reference_words(annotations_root, meeting, rttm_path, start, end)
    if candidate == "moss":
        # WER includes the full generated text, even if timed segment parsing dropped some.
        text = MOSS_TAG.sub(" ", text)
    scores: dict[str, object] = {
        "candidate": candidate,
        "recording": recording,
        "reference_meeting": meeting,
        "reference_window_s": [start, end],
    }
    rows = _attributed_rows(data, candidate)
    streams = _speaker_streams(rows) if rows is not None else None
    for normalization in NORMALIZATIONS:
        suffix = "" if normalization == "verbatim" else "_no_fillers"
        scores[f"wer{suffix}"] = asdict(word_error_rate(reference, text, normalization))
        # cpWER uses the attributed output, which may differ from the full transcript.
        if streams is not None:
            scores[f"cpwer{suffix}"] = asdict(
                concatenated_minimum_permutation_wer(reference, streams, normalization)
            )

    output = path.with_suffix(".words.json")
    payload = json.dumps(scores, indent=2, allow_nan=False) + "\n"
    if rescore:
        fd, name = tempfile.mkstemp(dir=output.parent)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                file.write(payload)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    else:
        with output.open("x", encoding="utf-8") as file:
            file.write(payload)
    return output


def main(argv: Sequence[str] | None = None) -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path, help="Candidate result JSON paths")
    parser.add_argument("--annotations-root", type=Path, default=ANNOTATIONS_ROOT)
    parser.add_argument("--references-root", type=Path, default=REFERENCES_ROOT)
    parser.add_argument("--rescore", action="store_true", help="Replace existing word scores")
    args = parser.parse_args(argv)
    for path in args.results:
        if not args.rescore and path.with_suffix(".words.json").exists():
            print(f"Skipped {path}: word score already exists")
            continue
        result = score_result(
            path, args.annotations_root, args.references_root, rescore=args.rescore
        )
        print(result or f"Skipped {path}: no transcript text")


if __name__ == "__main__":
    main()
