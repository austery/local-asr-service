"""Benchmark mlx-audio Whisper word timestamps with recording-wide Sherpa speakers."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Protocol, TypedDict, cast

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.longform_en_common import (  # noqa: E402
    Checkpoint,
    FloatAudio,
    Timing,
    recording_parser,
    start_run,
)
from benchmarks.qwen_sherpa_attribution_bench import (  # noqa: E402
    assign_speaker,
    sherpa_turns,
)
from src.core.alignment_port import AlignedWord  # noqa: E402

ASR = Checkpoint("mlx-community/whisper-large-v3-turbo", "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb")
LANGUAGE = "en"
TASK = "transcribe"
WEIGHTS = "weights.safetensors"
PROCESSOR_FILES = (
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
OPTIONAL_PROCESSOR_FILES = (
    "added_tokens.json",
    "merges.txt",
    "normalizer.json",
    "special_tokens_map.json",
    "vocab.json",
)


class WhisperWord(TypedDict):
    word: str
    start: float
    end: float


class WhisperSegment(TypedDict):
    words: list[WhisperWord]


class WhisperOutput(Protocol):
    text: str
    segments: list[WhisperSegment]


class WhisperModel(Protocol):
    def generate(
        self, audio: FloatAudio, *, language: str, task: str, word_timestamps: bool
    ) -> WhisperOutput: ...


@contextmanager
def _loader_path(snapshot: Path, processor: Path) -> Iterator[Path]:
    """Present pinned MLX weights and local processor files to mlx-audio's loader."""
    missing = [name for name in PROCESSOR_FILES if not (processor / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing Whisper processor files in {processor}: {', '.join(missing)}. "
            "Pass --processor-dir with local openai/whisper-large-v3-turbo processor files."
        )
    if not (snapshot / WEIGHTS).is_file():
        raise FileNotFoundError(snapshot / WEIGHTS)
    if processor == snapshot:
        yield snapshot
        return

    with TemporaryDirectory(prefix="whisper-sherpa-") as directory:
        path = Path(directory)
        files = {name: snapshot / name for name in (ASR.filename, WEIGHTS)}
        for name in (*PROCESSOR_FILES, *OPTIONAL_PROCESSOR_FILES):
            if (source := processor / name).is_file():
                files[name] = source
        for name, source in files.items():
            (path / name).symlink_to(source.resolve(strict=True))
        yield path


def main() -> None:
    parser = recording_parser(__doc__ or "", custom_audio=True)
    parser.add_argument(
        "--turn-candidate", default="sherpa-en", help="Sherpa result folder to attribute from"
    )
    parser.add_argument(
        "--processor-dir",
        type=Path,
        help="Local Whisper large-v3-turbo processor files (defaults to the cached MLX snapshot)",
    )
    args = parser.parse_args()
    run = start_run("whisper-sherpa-attribution", args.recording, args.audio)
    turn_path, turns = sherpa_turns(run, args.turn_candidate)
    snapshot = ASR.cached_file().parent
    processor: Path = args.processor_dir or snapshot

    with _loader_path(snapshot, processor) as model_path:
        import mlx.core as mx
        from mlx_audio.stt import load

        started = perf_counter()
        model = cast(WhisperModel, load(model_path))
        mx.synchronize()
        load_s = perf_counter() - started

    audio = run.read_audio()
    started = perf_counter()
    result = model.generate(audio, language=LANGUAGE, task=TASK, word_timestamps=True)
    words = []
    clipped_words = 0
    for segment in result.segments:
        for word in segment["words"]:
            text = word["word"].strip()
            if not text:
                continue
            start, end = word["start"], word["end"]
            if not all(map(math.isfinite, (start, end))) or not 0 <= start <= end:
                raise ValueError(f"Invalid Whisper word timestamps: {word}")
            clipped_words += end > run.duration_s
            bounded = AlignedWord(text, min(start, run.duration_s), min(end, run.duration_s))
            words.append(assign_speaker(bounded, turns))
    mx.synchronize()
    timing = Timing(load_s, perf_counter() - started, mx.get_peak_memory())

    run.save(
        turns,
        {"text": result.text.strip(), "words": [asdict(word) for word in words]},
        timing,
        {
            "asr_checkpoint": asdict(ASR),
            "asr_load_s": load_s,
            "processor_source": str(processor.resolve()),
            "language": LANGUAGE,
            "task": TASK,
            "word_timestamp_source": "Whisper native",
            "clipped_word_timestamps": clipped_words,
            "turn_source": str(turn_path),
            "der_scope": "Input Sherpa turns used for attribution",
            "attributed_speakers": len({w.speaker for w in words if w.speaker is not None}),
        },
    )


if __name__ == "__main__":
    main()
