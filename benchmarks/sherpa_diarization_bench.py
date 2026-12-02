"""Benchmark sherpa-onnx pyannote segmentation with CPU speaker embeddings."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.diarization_metrics import Turn  # noqa: E402
from benchmarks.longform_en_common import (  # noqa: E402
    Checkpoint,
    Timing,
    recording_parser,
    start_run,
)

SEGMENTATION = Checkpoint(
    "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
    "9403a6902bb58e3d5ae8c7e77c3422de279db2e0",
    "model.onnx",
)
EMBEDDINGS = {
    "en": "3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
    "zh-cn": "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
}
DEFAULT_THRESHOLD = 0.5
TUNING_RECORDING = "IS1009a"


def main(argv: Sequence[str] | None = None) -> None:
    parser = recording_parser(__doc__ or "", custom_audio=True)
    parser.add_argument("--embedding", choices=EMBEDDINGS, default="en")
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--num-clusters", type=int, default=-1, help="-1 estimates the count")
    parser.add_argument(
        "--threshold", type=float, help="Clustering threshold for an estimated count (default 0.5)"
    )
    args = parser.parse_args(argv)
    if args.num_threads < 1 or (args.num_clusters != -1 and args.num_clusters < 1):
        parser.error("Use a positive thread count and a positive cluster count or -1")

    candidate = f"sherpa-{args.embedding}"
    threshold = DEFAULT_THRESHOLD if args.threshold is None else args.threshold
    details: dict[str, object] = {}
    if args.num_clusters != -1:
        if args.threshold is not None:
            parser.error("--threshold requires an estimated speaker count")
        candidate += f"-oracle-{args.num_clusters}"
    elif args.threshold is not None:
        if not math.isfinite(threshold) or threshold <= 0:
            parser.error("--threshold must be finite and positive")
        tag = f"{threshold:.2f}"
        candidate += f"-t{tag if float(tag) == threshold else threshold}"
        details = {"threshold": threshold, "tuning_recording": TUNING_RECORDING}
    # Keep the legacy candidate name for ASR benchmark callers that use the default turns.
    run = start_run(candidate, args.recording, args.audio)

    import sherpa_onnx as sherpa

    embedding = Checkpoint(
        "csukuangfj/speaker-embedding-models",
        "a8055d6daef723a6a4ecf4de233708575bf4994f",
        EMBEDDINGS[args.embedding],
    )
    config = sherpa.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(SEGMENTATION.cached_file()), window_shift_ratio=0.1
            ),
            num_threads=args.num_threads,
        ),
        embedding=sherpa.SpeakerEmbeddingExtractorConfig(
            model=str(embedding.cached_file()), num_threads=args.num_threads
        ),
        clustering=sherpa.FastClusteringConfig(num_clusters=args.num_clusters, threshold=threshold),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    audio = run.read_audio()
    started = perf_counter()
    diarizer = sherpa.OfflineSpeakerDiarization(config)
    load_s = perf_counter() - started
    started = perf_counter()
    segments = diarizer.process(audio).sort_by_start_time()
    inference_s = perf_counter() - started

    native_turns = [Turn(str(s.speaker), float(s.start), float(s.end)) for s in segments]
    turns = [
        Turn(t.speaker, t.start, min(t.end, run.duration_s))
        for t in native_turns
        if t.start < run.duration_s
    ]
    run.save(
        turns,
        {},
        Timing(load_s, inference_s),
        {
            **details,
            "segmentation_checkpoint": asdict(SEGMENTATION),
            "embedding_checkpoint": asdict(embedding),
            "num_threads": args.num_threads,
            "num_clusters": args.num_clusters,
            "num_turns_outside_audio": sum(t.end > run.duration_s for t in native_turns),
        },
    )


if __name__ == "__main__":
    main()
