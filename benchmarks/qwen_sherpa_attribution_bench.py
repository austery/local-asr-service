"""Benchmark English Qwen ASR and alignment with recording-wide Sherpa speakers."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Protocol, TypedDict, cast

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.diarization_metrics import Turn  # noqa: E402
from benchmarks.longform_en_common import (  # noqa: E402
    RESULTS_ROOT,
    SAMPLE_RATE,
    Checkpoint,
    FloatAudio,
    Run,
    Timing,
    recording_parser,
    start_run,
)
from src.core.alignment_port import AlignedWord, RuntimeAlignmentItem  # noqa: E402
from src.core.model_registry import QWEN3_ASR_MODEL_ID, QWEN3_ASR_MODEL_REVISION  # noqa: E402

ASR = Checkpoint(QWEN3_ASR_MODEL_ID, QWEN3_ASR_MODEL_REVISION)
ALIGNER = Checkpoint(
    "mlx-community/Qwen3-ForcedAligner-0.6B-8bit",
    "0e1a68e91d815300c7c9754b2a7639378b23db15",
)
WINDOW_SECONDS = 60.0
LANGUAGE = "English"
TURN_CANDIDATE = "sherpa-en"


class TextOutput(Protocol):
    text: str


class AsrModel(Protocol):
    def generate(
        self, audio: FloatAudio, *, language: str, chunk_duration: float
    ) -> TextOutput: ...


class AlignmentOutput(Protocol):
    items: Sequence[RuntimeAlignmentItem]


class AlignerModel(Protocol):
    def generate(self, audio: FloatAudio, *, text: str, language: str) -> AlignmentOutput: ...


class SherpaTurn(TypedDict):
    speaker: str
    start: float
    end: float


class SherpaResult(TypedDict):
    candidate: str
    recording: str
    audio: str
    duration_s: float
    turns: list[SherpaTurn]


@dataclass(frozen=True)
class AttributedWord:
    text: str
    start: float
    end: float
    speaker: str | None


def assign_speaker(word: AlignedWord, turns: Sequence[Turn]) -> AttributedWord:
    def rank(turn: Turn) -> tuple[float, float, float, float, str]:
        overlap = max(0.0, min(word.end, turn.end) - max(word.start, turn.start))
        gap = max(0.0, turn.start - word.end, word.start - turn.end)
        return (-overlap, gap, turn.start, turn.end, turn.speaker)

    best = min(turns, key=rank, default=None)
    return AttributedWord(word.text, word.start, word.end, best.speaker if best else None)


def word_scoring_inputs(
    words: Sequence[AttributedWord],
    reference_words_per_speaker: Mapping[str, Sequence[str]],
) -> tuple[dict[str, list[str]], dict[str | None, list[str]]]:
    """Prepare ordered speaker streams for future WER/cpWER scoring.

    Keep speaker labels independent and retain unassigned hypothesis words.
    The eventual scorer must normalize text and choose the cpWER permutation.
    """
    hypothesis: dict[str | None, list[str]] = {}
    for word in words:
        hypothesis.setdefault(word.speaker, []).append(word.text)
    return {
        speaker: list(tokens) for speaker, tokens in reference_words_per_speaker.items()
    }, hypothesis


def sherpa_turns(run: Run, turn_candidate: str = TURN_CANDIDATE) -> tuple[Path, list[Turn]]:
    path = RESULTS_ROOT / turn_candidate / f"{run.recording}.json"
    data = cast(SherpaResult, json.loads(path.read_text(encoding="utf-8")))
    if (
        data["candidate"] != turn_candidate
        or data["recording"] != run.recording
        or data["audio"] != str(run.audio_path)
        or data["duration_s"] != run.duration_s
    ):
        raise ValueError(f"Unexpected Sherpa candidate or recording: {path}")
    return path, [Turn(**turn) for turn in data["turns"]]


def align_window(
    aligner: AlignerModel, audio: FloatAudio, text: str, offset: float, turns: list[Turn]
) -> tuple[list[AttributedWord], int]:
    if not text:
        return [], 0
    duration = len(audio) / SAMPLE_RATE
    result = aligner.generate(audio, text=text, language=LANGUAGE)
    words = []
    clipped = 0
    for item in result.items:
        word = AlignedWord(item.text, float(item.start_time), float(item.end_time))
        clipped += word.end > duration
        global_word = AlignedWord(
            word.text, offset + min(word.start, duration), offset + min(word.end, duration)
        )
        words.append(assign_speaker(global_word, turns))
    return words, clipped


def main() -> None:
    parser = recording_parser(__doc__ or "", custom_audio=True)
    parser.add_argument(
        "--turn-candidate", default=TURN_CANDIDATE, help="Sherpa result folder to attribute from"
    )
    args = parser.parse_args()
    run = start_run("qwen-sherpa-attribution", args.recording, args.audio)
    turn_path, turns = sherpa_turns(run, args.turn_candidate)

    import mlx.core as mx
    from mlx_audio.stt import load
    from mlx_audio.stt.models.qwen3_asr.qwen3_asr import split_audio_into_chunks

    asr_path, aligner_path = ASR.cached_file().parent, ALIGNER.cached_file().parent
    audio = run.read_audio()
    started = perf_counter()
    asr = cast(AsrModel, load(asr_path))
    mx.synchronize()
    asr_load_s = perf_counter() - started
    started = perf_counter()
    aligner = cast(AlignerModel, load(aligner_path))
    mx.synchronize()
    aligner_load_s = perf_counter() - started

    started = perf_counter()
    # Use upstream contiguous low-energy cuts, with no padding at the outer boundary.
    windows = split_audio_into_chunks(
        audio, SAMPLE_RATE, chunk_duration=WINDOW_SECONDS, min_chunk_duration=0.0
    )
    texts: list[str] = []
    words: list[AttributedWord] = []
    clipped_words = 0
    for samples, offset in windows:
        # The outer window is already cut. Do not split it again inside ASR.
        text = asr.generate(
            samples, language=LANGUAGE, chunk_duration=len(samples) / SAMPLE_RATE
        ).text.strip()
        aligned, clipped = align_window(aligner, samples, text, offset, turns)
        texts.append(text)
        words.extend(aligned)
        clipped_words += clipped
    mx.synchronize()
    timing = Timing(asr_load_s + aligner_load_s, perf_counter() - started, mx.get_peak_memory())

    run.save(
        turns,
        {
            "text": " ".join(filter(None, texts)),
            "words": [asdict(word) for word in words],
        },
        timing,
        {
            "asr_checkpoint": asdict(ASR),
            "aligner_checkpoint": asdict(ALIGNER),
            "asr_load_s": asr_load_s,
            "aligner_load_s": aligner_load_s,
            "windowing": "mlx-audio Qwen3-ASR contiguous low-energy cuts (target 60 s)",
            "window_count": len(windows),
            "clipped_word_timestamps": clipped_words,
            "turn_source": str(turn_path),
            "der_scope": "Input Sherpa turns used for attribution",
            "attributed_speakers": len({w.speaker for w in words if w.speaker is not None}),
            "wer": None,
            "cpwer": None,
            "word_score_reason": "No reference words per speaker",
        },
    )


if __name__ == "__main__":
    main()
