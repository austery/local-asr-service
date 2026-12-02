"""Assign saved ASR words to saved diarization turns without running inference."""

from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TypedDict, cast

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.diarization_metrics import Turn  # noqa: E402
from benchmarks.longform_en_common import _write_json  # noqa: E402
from benchmarks.qwen_sherpa_attribution_bench import SherpaTurn, assign_speaker  # noqa: E402
from src.core.alignment_port import AlignedWord  # noqa: E402

ASR_SUFFIX = "-sherpa-attribution"
ASR_METRICS = (
    "asr_checkpoint",
    "aligner_checkpoint",
    "load_s",
    "asr_load_s",
    "aligner_load_s",
    "inference_s",
    "rtf_inference",
    "process_peak_rss_bytes",
    "peak_mlx_bytes",
    "coverage",
    "output_tokens",
    "max_tokens",
    "stopped_at_token_cap",
)
TURN_METRICS = (
    "scores",
    "reference",
    "reference_offset_s",
    "reference_speakers",
    "hypothesis_speakers",
    "uem_source",
    "uem_intervals_s",
    "num_clusters",
    "threshold",
    "tuning_recording",
)


class SavedWord(TypedDict):
    text: str
    start: float
    end: float


def _read_result(path: Path, expected: dict[str, object]) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or any(data.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Result identity does not match {expected}: {path}")
    return data


def _sidecar(path: Path, identity: dict[str, object]) -> dict[str, object]:
    path = path.with_suffix(".metrics.json")
    return _read_result(path, identity) if path.is_file() else {}


def reattribute_words(asr_path: Path, turns_path: Path, results_root: Path) -> Path:
    asr_candidate, diarizer = asr_path.parent.name, turns_path.parent.name
    recording = asr_path.stem
    asr_id: dict[str, object] = {"candidate": asr_candidate, "recording": recording}
    asr = _read_result(asr_path, asr_id)
    if not isinstance(asr.get("text"), str):
        raise ValueError(f"Expected transcript text: {asr_path}")
    audio = {key: asr[key] for key in ("audio", "duration_s")}
    diarizer_id = {**audio, "candidate": diarizer, "recording": recording}
    diarization = _read_result(turns_path, diarizer_id)
    turns = [Turn(**row) for row in cast(list[SherpaTurn], diarization["turns"])]
    words = [
        assign_speaker(AlignedWord(row["text"], row["start"], row["end"]), turns)
        for row in cast(list[SavedWord], asr["words"])
    ]
    asr_metrics = _sidecar(asr_path, {**asr_id, **audio})
    turn_metrics = _sidecar(turns_path, diarizer_id)
    candidate = f"{asr_candidate.removesuffix(ASR_SUFFIX)}+{diarizer}"
    identity = {**audio, "candidate": candidate, "recording": recording}
    sources = {
        "asr_source": str(asr_path.resolve()),
        "diarizer_source": diarizer,
        "turn_source": str(turns_path.resolve()),
    }
    output = results_root / candidate / f"{recording}.json"
    sidecar = output.with_suffix(".metrics.json")
    for path in (output, sidecar, output.with_suffix(".words.json")):
        if path.exists():
            raise FileExistsError(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(
        output,
        {
            **identity,
            **sources,
            "text": asr["text"],
            "words": [asdict(word) for word in words],
            "turns": diarization["turns"],
        },
    )
    _write_json(
        sidecar,
        {
            **identity,
            **sources,
            **{key: asr_metrics[key] for key in ASR_METRICS if key in asr_metrics},
            **{key: turn_metrics[key] for key in TURN_METRICS if key in turn_metrics},
            "timing_scope": "Saved ASR run, excluding the replacement diarizer",
            "der_scope": "Replacement diarizer turns",
            "attributed_speakers": len({w.speaker for w in words if w.speaker is not None}),
        },
    )
    return output


def main(argv: Sequence[str] | None = None) -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("asr", type=Path, help="Saved Qwen or Whisper result JSON")
    parser.add_argument("turns", type=Path, help="Saved diarizer result JSON")
    parser.add_argument(
        "--results-root", type=Path, help="Output root (default: beside source candidate folders)"
    )
    args = parser.parse_args(argv)
    print(reattribute_words(args.asr, args.turns, args.results_root or args.asr.parent.parent))


if __name__ == "__main__":
    main()
