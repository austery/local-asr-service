"""Benchmark the gateway's FunASR engines directly with cached ModelScope files."""

from __future__ import annotations

import math
import re
from dataclasses import asdict
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from benchmarks.diarization_metrics import Turn
from benchmarks.longform_en_common import Timing, recording_parser, start_run
from benchmarks.longform_report import _object, _read_json
from src.core.factory import create_engine_for_spec
from src.core.model_registry import lookup

CANDIDATES = {"paraformer": "funasr-paraformer", "sensevoice-small": "funasr-sensevoice"}


def local_snapshot(root: Path, repo: str) -> str:
    """Use FunASR's resolved ModelScope repo ID and never fall through to a download."""
    if re.fullmatch(r"[\w-]+/[\w.-]+", repo) is None or repo.endswith(("/.", "/..")):
        raise ValueError(f"Invalid ModelScope repository ID: {repo}")
    path = root / repo
    files = _object(_read_json(path / "configuration.json").get("file_path_metas"))
    for key in ("config", "init_param"):
        filename = files.get(key)
        if not isinstance(filename, str) or not (path / filename).is_file():
            raise FileNotFoundError(f"Missing cached ModelScope {key}: {path}")
    return str(path)


def timed_segments(rows: object, duration_s: float) -> tuple[list[Turn], list[dict[str, object]]]:
    if rows is None:
        return [], []
    if not isinstance(rows, list):
        raise ValueError("Expected FunASR JSON segments")
    turns: list[Turn] = []
    segments: list[dict[str, object]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a FunASR segment object")
        start, end, speaker, text = (row[key] for key in ("start", "end", "speaker", "text"))
        if (
            not isinstance(start, int | float)
            or not isinstance(end, int | float)
            or not math.isfinite(start)
            or not math.isfinite(end)
            or not isinstance(speaker, str)
            or not speaker.strip()
            or not isinstance(text, str)
        ):
            raise ValueError("Invalid FunASR segment")
        bounded_end = min(end, duration_s)
        if not 0 <= start < bounded_end:
            continue
        turn = Turn("_".join(speaker.split()), start, bounded_end)
        turns.append(turn)
        segments.append({**asdict(turn), "text": text})
    return turns, segments


def main() -> None:
    parser = recording_parser(__doc__ or "", custom_audio=True)
    parser.add_argument("--model", choices=CANDIDATES, required=True)
    args = parser.parse_args()
    run = start_run(CANDIDATES[args.model], args.recording, args.audio)

    import torch
    from modelscope.utils.file_utils import get_model_cache_root

    spec = lookup(args.model)
    engine = create_engine_for_spec(spec)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cache_root = Path(get_model_cache_root())
    loaded_repos: dict[str, str] = {}

    def resolve_cached_model(repo: str, *_args: object, **_kwargs: object) -> str:
        path = local_snapshot(cache_root, repo)
        loaded_repos[repo] = path
        return path

    downloader = import_module("funasr.download.download_model_from_hub")
    with patch.object(downloader, "get_or_download_model_dir", resolve_cached_model):
        started = perf_counter()
        engine.load()
        if device == "mps":
            torch.mps.synchronize()
        load_s = perf_counter() - started
        started = perf_counter()
        result = engine.transcribe_file(str(run.audio_path), language="en", output_format="json")
        if device == "mps":
            torch.mps.synchronize()
        inference_s = perf_counter() - started

    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        raise ValueError("Expected FunASR JSON with transcript text")
    has_speakers = spec.capabilities.diarization
    turns, segments = timed_segments(
        result.get("segments") if has_speakers else None, run.duration_s
    )
    output: dict[str, object] = {"text": result["text"]}
    last_timestamp = max((turn.end for turn in turns), default=0.0) if has_speakers else None
    if has_speakers:
        output["segments"] = segments
    run.save(
        turns,
        output,
        Timing(load_s, inference_s),
        {
            "alias": spec.alias,
            "model_id": spec.model_id,
            "modelscope_snapshots": loaded_repos,
            "device": device,
            "funasr_version": version("funasr"),
            "torch_version": version("torch"),
            "last_timestamp_s": last_timestamp,
            "coverage": last_timestamp / run.duration_s if last_timestamp is not None else None,
        },
        score_diarization=has_speakers,
    )


if __name__ == "__main__":
    main()
