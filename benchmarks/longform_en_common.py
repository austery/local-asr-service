"""Shared inputs, resource checks and output format for offline long-form benchmarks."""

from __future__ import annotations

import json
import os
import re
import resource
import subprocess
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from benchmarks.diarization_metrics import Turn, read_rttm, read_uem, score_turns
from benchmarks.evidence import evidence_root, prepare_evidence_directory

_RUNTIME_ROOT = evidence_root()
POC_ROOT = _RUNTIME_ROOT / "nemotron-diarization-poc"
RESULTS_ROOT = _RUNTIME_ROOT / "longform-en-bench/results"
RECORDING_IDS = {
    "ES2004a": "ES2004a",
    "IS1009a": "IS1009a",
    "ES2004b": "ES2004b",
    "ami-a-180": "ES2004a",
}
SAMPLE_RATE = 16000
REFERENCE_OFFSET_S = 0.0
# Override with BENCH_MIN_AVAILABLE_GIB for light CPU-only candidates such as sherpa-onnx.
MIN_AVAILABLE_BYTES = int(float(os.environ.get("BENCH_MIN_AVAILABLE_GIB", "20")) * 1024**3)
FloatAudio = NDArray[np.float32]


@dataclass(frozen=True)
class Checkpoint:
    repo_id: str
    revision: str
    filename: str = "config.json"

    def cached_file(self) -> Path:
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                repo_id=self.repo_id,
                revision=self.revision,
                filename=self.filename,
                local_files_only=True,
            )
        )


@dataclass(frozen=True)
class Timing:
    load_s: float
    inference_s: float
    peak_mlx_bytes: int | None = None


@dataclass(frozen=True)
class Run:
    candidate: str
    recording: str
    reference_id: str | None
    audio_path: Path
    duration_s: float
    available_bytes: int

    @property
    def output_stem(self) -> Path:
        return RESULTS_ROOT / self.candidate / self.recording

    def read_audio(self) -> FloatAudio:
        audio, _ = sf.read(self.audio_path, dtype="float32")
        return cast(FloatAudio, audio)

    def save(
        self,
        turns: list[Turn],
        output: dict[str, object],
        timing: Timing,
        details: dict[str, object],
        *,
        score_diarization: bool = True,
    ) -> None:
        stem = self.output_stem
        prepare_evidence_directory(stem.parent)
        identity = {
            "candidate": self.candidate,
            "recording": self.recording,
            "audio": str(self.audio_path),
            "duration_s": self.duration_s,
        }
        # Keep inference evidence even if the reference or scoring fails.
        _write_json(
            stem.with_suffix(".json"),
            {
                **identity,
                **output,
                "turns": [asdict(turn) for turn in turns],
            },
        )
        with stem.with_suffix(".rttm").open("x", encoding="utf-8") as rttm:
            for turn in turns:
                rttm.write(
                    f"SPEAKER {self.reference_id or self.recording} 1 {turn.start:.9f} "
                    f"{turn.end - turn.start:.9f} <NA> <NA> {turn.speaker} <NA> <NA>\n"
                )

        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # Bytes on macOS.
        metrics = {
            **identity,
            **asdict(timing),
            **details,
            "rtf_inference": timing.inference_s / self.duration_s,
            "process_peak_rss_bytes": peak_rss,
            "available_memory_before_run_bytes": self.available_bytes,
            "hypothesis_speakers": len({turn.speaker for turn in turns})
            if score_diarization
            else None,
            "reference_available": self.reference_id is not None,
            "diarization_available": score_diarization,
        }
        if self.reference_id is not None and score_diarization:
            metrics.update(self.diarization_scores(turns, self.reference_id))
        metrics_path = stem.with_suffix(".metrics.json")
        _write_json(metrics_path, metrics)
        print(metrics_path)

    def diarization_scores(self, turns: list[Turn], reference_id: str) -> dict[str, object]:
        reference_path = POC_ROOT / "references" / f"{reference_id}.rttm"
        uem_path = reference_path.with_suffix(".uem")
        reference = read_rttm(reference_path, reference_id, self.duration_s, REFERENCE_OFFSET_S)
        if reference_id == "IS1009a" and not uem_path.is_file():
            regions = [(0.0, self.duration_s)]
            uem_source = "full recording (no IS1009a UEM in the PoC corpus)"
        else:
            regions = read_uem(uem_path, reference_id, self.duration_s, REFERENCE_OFFSET_S)
            uem_source = str(uem_path)
        scores = [
            asdict(score_turns(reference, turns, self.duration_s, collar, regions))
            for collar in (0.25, 0.0)
        ]
        return {
            "reference": str(reference_path),
            "reference_offset_s": REFERENCE_OFFSET_S,
            "uem_source": uem_source,
            "uem_intervals_s": regions,
            "reference_speakers": len({turn.speaker for turn in reference}),
            "scores": scores,
        }


def _write_json(path: Path, data: dict[str, object]) -> None:
    content = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf-8") as file:
        file.write(content + "\n")


def macos_available_bytes() -> int:
    stats = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    page_size = re.search(r"page size of (\d+) bytes", stats)
    pages = dict(re.findall(r"^Pages (free|inactive|speculative):\s+(\d+)\.$", stats, re.M))
    if page_size is None or len(pages) != 3:
        raise RuntimeError("Could not read page size and free, inactive and speculative pages")
    return int(page_size[1]) * sum(int(count) for count in pages.values())


def start_run(candidate: str, recording: str, audio_path: Path | None = None) -> Run:
    if audio_path is None:
        reference_id = RECORDING_IDS[recording]
        audio_path = POC_ROOT / "media" / f"{recording}.wav"
    else:
        if (
            recording in RECORDING_IDS
            or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", recording) is None
        ):
            raise ValueError("Custom audio requires a new recording ID of letters, digits, _ or -")
        reference_id = None
    os.environ["HF_HUB_OFFLINE"] = "1"
    available = macos_available_bytes()
    if available < MIN_AVAILABLE_BYTES:
        raise SystemExit(
            f"Refusing to start: {available / 1024**3:.2f} GiB available; "
            f"need {MIN_AVAILABLE_BYTES / 1024**3:g} GiB"
        )
    info = sf.info(audio_path)
    if info.samplerate != SAMPLE_RATE or info.channels != 1 or info.frames <= 0:
        raise ValueError(f"Expected nonempty mono 16 kHz audio: {audio_path}")
    run = Run(
        candidate,
        recording,
        reference_id,
        audio_path,
        info.frames / SAMPLE_RATE,
        available,
    )
    for suffix in (".json", ".rttm", ".metrics.json"):
        path = run.output_stem.with_suffix(suffix)
        if path.exists():
            raise FileExistsError(path)
    return run


def recording_parser(description: str, *, custom_audio: bool = False) -> ArgumentParser:
    parser = ArgumentParser(description=description)
    if custom_audio:
        parser.add_argument("recording", help="AMI recording ID, or a new ID with --audio")
        parser.add_argument("--audio", type=Path, help="Unreferenced mono 16 kHz WAV")
    else:
        parser.add_argument(
            "recording", choices=RECORDING_IDS, help="AMI recording or 180 s smoke clip"
        )
    return parser
