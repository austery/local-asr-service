"""Join two saved MOSS parts after matching speaker embeddings across the cut."""

from __future__ import annotations

import math
from argparse import ArgumentParser
from collections.abc import Callable, Mapping
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import cast

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from benchmarks.diarization_metrics import Turn
from benchmarks.longform_en_common import SAMPLE_RATE, Checkpoint, FloatAudio, Timing, start_run
from benchmarks.longform_report import _read_json
from benchmarks.sherpa_diarization_bench import EMBEDDINGS

EMBEDDING = Checkpoint(
    "csukuangfj/speaker-embedding-models",
    "a8055d6daef723a6a4ecf4de233708575bf4994f",
    EMBEDDINGS["en"],
)
MIN_SIMILARITY = 0.65
MIN_SAMPLE_S = 2.0
MAX_SAMPLE_S = 10.0
MAX_SAMPLES = 3


def sample_turns(turns: list[Turn], speaker: str) -> list[Turn]:
    others = [turn for turn in turns if turn.speaker != speaker]
    clean = [
        turn
        for turn in turns
        if turn.speaker == speaker
        and turn.end - turn.start >= MIN_SAMPLE_S
        and not any(turn.start < other.end and other.start < turn.end for other in others)
    ]
    return sorted(clean, key=lambda turn: (turn.start - turn.end, turn.start))[:MAX_SAMPLES]


def unit_vector(vector: FloatAudio) -> FloatAudio:
    length = float(np.linalg.norm(vector))
    if not math.isfinite(length) or length <= 0:
        raise ValueError("Invalid Sherpa speaker embedding")
    return vector / np.float32(length)


def speaker_embeddings(
    audio_path: Path, turns: list[Turn], extract: Callable[[FloatAudio], FloatAudio]
) -> dict[str, FloatAudio]:
    profiles = {}
    with sf.SoundFile(audio_path) as audio:
        if (audio.samplerate, audio.channels) != (SAMPLE_RATE, 1):
            raise ValueError("Expected mono 16 kHz input")
        for speaker in sorted({turn.speaker for turn in turns}):
            vectors = []
            for turn in sample_turns(turns, speaker):
                seconds = min(turn.end - turn.start, MAX_SAMPLE_S)
                start = (turn.start + turn.end - seconds) / 2
                audio.seek(round(start * SAMPLE_RATE))
                samples = cast(
                    FloatAudio, audio.read(round(seconds * SAMPLE_RATE), dtype="float32")
                )
                vectors.append(unit_vector(extract(samples)))
            if vectors:
                profiles[speaker] = unit_vector(np.mean(vectors, axis=0, dtype=np.float32))
    return profiles


def match_speakers(
    first: Mapping[str, FloatAudio], second: Mapping[str, FloatAudio]
) -> list[tuple[str, str, float]]:
    if not first or not second:
        return []
    left, right = sorted(first), sorted(second)
    similarity = np.clip(
        np.stack([first[s] for s in left]) @ np.stack([second[s] for s in right]).T, -1.0, 1.0
    )
    eligible = similarity >= MIN_SIMILARITY
    # Zero-cost pairs can remain unmatched. Maximize eligible link count, then cosine similarity.
    weights = np.where(eligible, min(len(left), len(right)) + similarity, 0.0)
    rows, columns = linear_sum_assignment(weights, maximize=True)
    return [
        (left[i], right[j], float(similarity[i, j]))
        for i, j in zip(rows, columns, strict=True)
        if eligible[i, j]
    ]


def join_segments(
    parts: list[list[dict[str, object]]], cut_s: float, labels: Mapping[str, str]
) -> list[dict[str, object]]:
    return [
        {
            **segment,
            "start": cast(float, segment["start"]) + offset,
            "end": cast(float, segment["end"]) + offset,
            "speaker": f"part1:{speaker}"
            if index == 0
            else labels.get(speaker, f"part2:{speaker}"),
        }
        for index, (part, offset) in enumerate(zip(parts, (0.0, cut_s), strict=True))
        for segment in part
        if (speaker := cast(str, segment["speaker"]))
    ]


def read_part(path: Path, duration_s: float) -> tuple[Path, str, list[dict[str, object]]]:
    data = _read_json(path)
    if (
        data.get("candidate") != "moss"
        or data.get("recording") != path.stem
        or not math.isclose(cast(float, data["duration_s"]), duration_s, abs_tol=1e-6)
    ):
        raise ValueError(f"MOSS part identity or duration mismatch: {path}")
    segments = []
    for row in cast(list[dict[str, object]], data["segments"]):
        start, end = cast(float, row["start"]), min(cast(float, row["end"]), duration_s)
        if 0 <= start < end:
            segments.append({**row, "start": start, "end": end})
    return Path(cast(str, data["audio"])), cast(str, data["text"]), segments


def segment_turns(segments: list[dict[str, object]]) -> list[Turn]:
    return [
        Turn(cast(str, row["speaker"]), cast(float, row["start"]), cast(float, row["end"]))
        for row in segments
    ]


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("recording")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--cut-s", type=float, required=True)
    args = parser.parse_args()
    run = start_run("moss-linked", args.recording, args.audio)
    if not 0 < args.cut_s < run.duration_s:
        parser.error("The cut must be within the whole recording")
    part_paths = [
        run.output_stem.parent.parent / "moss" / f"{args.recording}-part{i}.json" for i in (1, 2)
    ]
    parts = [
        read_part(path, duration)
        for path, duration in zip(
            part_paths, (args.cut_s, run.duration_s - args.cut_s), strict=True
        )
    ]
    turns_by_part = [segment_turns(rows) for _, _, rows in parts]

    import sherpa_onnx as sherpa

    checkpoint = EMBEDDING.cached_file()
    started = perf_counter()
    extractor = sherpa.SpeakerEmbeddingExtractor(
        sherpa.SpeakerEmbeddingExtractorConfig(model=str(checkpoint), num_threads=1, provider="cpu")
    )
    load_s = perf_counter() - started

    def extract(audio: FloatAudio) -> FloatAudio:
        stream = extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio.tolist())
        stream.input_finished()
        if not extractor.is_ready(stream):
            raise ValueError("Sherpa did not receive enough audio for a speaker embedding")
        return np.asarray(extractor.compute(stream), dtype=np.float32)

    started = perf_counter()
    profiles = [
        speaker_embeddings(path, turns, extract)
        for (path, _, _), turns in zip(parts, turns_by_part, strict=True)
    ]
    matches = match_speakers(profiles[0], profiles[1])
    joined = join_segments(
        [rows for _, _, rows in parts],
        args.cut_s,
        {second: f"part1:{first}" for first, second, _ in matches},
    )
    turns = segment_turns(joined)
    counts = [len({turn.speaker for turn in part}) for part in turns_by_part]
    last = max((turn.end for turn in turns), default=0.0)
    run.save(
        turns,
        {"text": "\n".join(text for _, text, _ in parts), "segments": joined},
        Timing(load_s, perf_counter() - started),
        {
            "embedding_checkpoint": asdict(EMBEDDING),
            "sherpa_onnx_version": version("sherpa-onnx"),
            "cut_s": args.cut_s,
            "part_speaker_counts": counts,
            "speakers_before_linking": sum(counts),
            "speakers_with_embeddings_by_part": [len(part) for part in profiles],
            "links": matches,
            "cosine_threshold": MIN_SIMILARITY,
            "last_timestamp_s": last,
            "coverage": last / run.duration_s,
        },
    )


if __name__ == "__main__":
    main()
