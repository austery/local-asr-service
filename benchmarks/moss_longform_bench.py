"""Benchmark one whole-recording MOSS transcription and diarization call."""

from __future__ import annotations

import math
import os
import re
import sys
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Protocol, cast

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.diarization_metrics import Turn  # noqa: E402
from benchmarks.longform_en_common import (  # noqa: E402
    Checkpoint,
    Timing,
    recording_parser,
    start_run,
)

MOSS = Checkpoint(
    "OpenMOSS-Team/MOSS-Transcribe-Diarize",
    "704aa4a9c304e8520be88901e0d1960158ef5b15",
)
# Community MLX INT8 conversion of the same model (Apache-2.0).
MOSS_INT8 = Checkpoint(
    "efficient-speech/MOSS-Transcribe-Diarize-MLX-INT8",
    "5f576b1c17e0ef2fcf99ec54da669853f675f0c0",
)
VARIANTS = {"bf16": ("moss", MOSS), "int8": ("moss-int8", MOSS_INT8)}
MAX_TOKENS = 32768
HISTORICAL_EARLY_EOS_TOKENS = 16376
# English prompt from PR #43, with the timed format required by the upstream parser.
ENGLISH_PROMPT = (
    "The spoken language is English. Transcribe the original English speech in English only. "
    "Preserve the original English wording. Do not translate the speech into another language. "
    "Do not translate into Spanish. Do not paraphrase or summarize. "
    "Transcribe the audio into text. Start each segment with the start timestamp and speaker "
    "label ([S01], [S02], [S03], ...), write the corresponding spoken content, and end each "
    "segment with the ending timestamp to clearly mark the segment range. "
    "All segment text must remain in the original English."
)


class MossOutput(Protocol):
    text: str
    segments: list[dict[str, object]]
    generation_tokens: int


class MossModel(Protocol):
    def generate(
        self,
        audio: str,
        *,
        prompt: str,
        max_tokens: int,
        temperature: float,
        prefill_step_size: int,
    ) -> MossOutput: ...


@dataclass(frozen=True)
class MossSegment:
    turn: Turn
    text: str


def speaker_segment(raw: dict[str, object]) -> MossSegment | None:
    # Upstream returns an untagged whole-file fallback if it cannot parse any segment.
    speaker, text = raw.get("speaker_id"), raw.get("text")
    start, end = raw.get("start"), raw.get("end")
    if not isinstance(speaker, str) or re.fullmatch(r"S\d+", speaker) is None:
        return None
    prefix = f"[{speaker}]"
    if not isinstance(text, str) or not text.startswith(prefix):
        return None
    spoken_text = text.removeprefix(prefix).strip()
    if not isinstance(start, int | float) or not isinstance(end, int | float):
        return None
    if not spoken_text or not math.isfinite(start) or not math.isfinite(end):
        return None
    if not 0.0 <= start < end:
        return None
    return MossSegment(Turn(speaker, float(start), float(end)), spoken_text)


def main() -> None:
    parser = recording_parser(__doc__ or "", custom_audio=True)
    parser.add_argument("--variant", choices=VARIANTS, default="bf16")
    args = parser.parse_args()
    candidate, checkpoint = VARIANTS[args.variant]
    run = start_run(candidate, args.recording, args.audio)

    import mlx.core as mx
    from mlx_audio.stt import load

    guard: AbstractContextManager[None] = nullcontext()
    if guard_path := os.environ.get("BENCH_MLX_GUARD_LOG"):
        from benchmarks.diarization_poc import allocation_guard

        budget = round(float(os.environ["BENCH_MAX_MLX_GIB"]) * 1024**3)
        mx.set_memory_limit(budget)
        guard = allocation_guard(mx, Path(guard_path), budget)
    model_path = checkpoint.cached_file().parent
    with guard:
        started = perf_counter()
        model = cast(MossModel, load(model_path))
        mx.synchronize()
        load_s = perf_counter() - started
        started = perf_counter()
        result = model.generate(
            str(run.audio_path),
            prompt=ENGLISH_PROMPT,
            max_tokens=MAX_TOKENS,
            temperature=0.0,
            prefill_step_size=4096,
        )
        mx.synchronize()
        timing = Timing(load_s, perf_counter() - started, mx.get_peak_memory())

    segments = [segment for raw in result.segments if (segment := speaker_segment(raw)) is not None]
    native_turns = [segment.turn for segment in segments]
    turns = [
        Turn(turn.speaker, turn.start, min(turn.end, run.duration_s))
        for turn in native_turns
        if turn.start < run.duration_s
    ]
    last_timestamp_s = max((turn.end for turn in native_turns), default=0.0)
    run.save(
        turns,
        {
            "text": result.text,
            "segments": [{**asdict(s.turn), "text": s.text} for s in segments],
        },
        timing,
        {
            "checkpoint": asdict(checkpoint),
            "prompt": ENGLISH_PROMPT,
            "output_tokens": result.generation_tokens,
            "max_tokens": MAX_TOKENS,
            "stopped_at_token_cap": result.generation_tokens >= MAX_TOKENS,
            "matches_historical_early_eos_token_count": (
                result.generation_tokens == HISTORICAL_EARLY_EOS_TOKENS
            ),
            "last_timestamp_s": last_timestamp_s,
            "coverage": last_timestamp_s / run.duration_s,
            "skipped_segments": len(result.segments) - len(segments),
            "num_turns_outside_audio": sum(t.end > run.duration_s for t in native_turns),
        },
    )


if __name__ == "__main__":
    main()
