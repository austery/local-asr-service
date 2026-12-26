"""Measure one cached start and three resident requests on an isolated Mac."""

import argparse
import asyncio
import hashlib
import io
import json
import statistics
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import httpx
import psutil

from examples.corpus import alimeeting, ami
from examples.demo import SCRIPTS, synthesize
from examples.gateway import LOCAL_MODELS, gateway, instance_url, transcribe
from examples.meeting_metrics import segment_bounds

INTERVAL_S = 0.25
SAMPLES = {"zh": "zh", "en": "en", "R8009_M8018": "zh", "ES2004a": "en"}


def sample_audio(sample: str, model: str, root: Path | None) -> tuple[bytes, float]:
    if model not in LOCAL_MODELS or (
        model != "qwen3-asr" and (model == "paraformer") != (SAMPLES[sample] == "zh")
    ):
        raise ValueError("Choose Paraformer for Mandarin, MOSS for English or Qwen for either.")
    if sample in SCRIPTS:
        if root is not None:
            raise ValueError("Only a meeting sample takes --root.")
        audio = synthesize(SCRIPTS[sample])
        with wave.open(io.BytesIO(audio)) as source:
            return audio, source.getnframes() / source.getframerate()
    if root is None:
        raise ValueError("A meeting sample needs --root pointing to the verified corpus.")
    meeting = (alimeeting if SAMPLES[sample] == "zh" else ami)(root, sample)
    return meeting.audio, meeting.duration


def check_server(server: psutil.Process, port: int) -> None:
    if (
        not server.is_running()
        or Path(server.cwd()).resolve() != Path(__file__).resolve().parents[1]
        or server.cmdline()[-2:] != ["-m", "src.main"]
        or not any(
            c.status == psutil.CONN_LISTEN and c.laddr == ("127.0.0.1", port)
            for c in server.net_connections(kind="tcp4")
        )
    ):
        raise ValueError("Use this checkout's loopback server and its Uvicorn process ID.")


def worker(server: psutil.Process) -> psutil.Process | None:
    children = []
    for child in server.children():
        try:
            if any("spawn_main(" in arg for arg in child.cmdline()):
                children.append(child)
        except psutil.NoSuchProcess:
            continue
    if len(children) > 1:
        raise ValueError("Multiple model processes. Stop the measurement.")
    return children[0] if children else None


@dataclass
class Probe:
    server: psutil.Process
    resident: psutil.Process | None = None
    peak: int = 0
    samples: int = 0

    def observe(self) -> None:
        current = worker(self.server)
        if self.resident is not None and current != self.resident:
            raise ValueError("The model process changed during the measurement.")
        if current is not None:
            self.resident = current
            self.peak = max(self.peak, current.memory_info().rss)
            self.samples += 1

    async def watch(self) -> None:
        while True:
            self.observe()
            await asyncio.sleep(INTERVAL_S)


def timing_status(segments: object, duration: float) -> str:
    if not isinstance(segments, list) or not segments:
        return "absent"
    previous = 0.0
    for segment in segments:
        if not isinstance(segment, dict):
            return "invalid"
        try:
            previous, _ = segment_bounds(segment, previous, duration)
        except ValueError:
            return "invalid"
    return "in bounds"


async def measure(
    port: int, server_pid: int, sample: str, model: str, root: Path | None
) -> dict[str, object]:
    instance_url(port)
    if server_pid <= 0:
        raise ValueError("Use a positive server PID.")
    server = psutil.Process(server_pid)
    check_server(server, port)
    audio, duration = sample_audio(sample, model, root)
    times: list[float] = []
    timestamps: list[str] = []
    probe = Probe(server)
    async with gateway(port) as client:
        if worker(server) is not None:
            raise ValueError("A model is resident. Wait for the worker to exit and retry.")
        async with asyncio.TaskGroup() as tasks:
            monitor = tasks.create_task(probe.watch())
            try:
                for _ in range(4):
                    check_server(server, port)
                    start = time.perf_counter()
                    result = await transcribe(client, audio, model, SAMPLES[sample], "verbose_json")
                    times.append(time.perf_counter() - start)
                    probe.observe()
                    if probe.resident is None:
                        raise ValueError("Could not verify a resident model after transcription.")
                    timestamps.append(timing_status(json.loads(result).get("segments"), duration))
            finally:
                monitor.cancel()
    median = statistics.median(times[1:])
    return {
        "sample": sample,
        "input_sha256": hashlib.sha256(audio).hexdigest(),
        "model": model,
        "language": SAMPLES[sample],
        "duration_s": duration,
        "first_s": times[0],
        "repeat_s": times[1:],
        "repeat_median_s": median,
        "repeat_median_rtf": median / duration,
        "segment_timing": timestamps,
        "rss_interval_s": INTERVAL_S,
        "worker_peak_rss_bytes": probe.peak,
        "rss_samples": probe.samples,
        "same_worker": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--server-pid", required=True, type=int, help="Uvicorn server PID")
    parser.add_argument("--sample", required=True, choices=list(SAMPLES))
    parser.add_argument("--model", required=True, choices=sorted(LOCAL_MODELS))
    parser.add_argument("--root", type=Path, help="Corpus root for meeting audio only")
    args = parser.parse_args()
    try:
        result = asyncio.run(
            measure(args.port, args.server_pid, args.sample, args.model, args.root)
        )
        print(json.dumps(result, allow_nan=False, indent=2))
    except ExceptionGroup as exc:
        parser.exit(1, f"Measurement failed: {exc.exceptions[0]}\n")
    except (OSError, ValueError, httpx.HTTPError, psutil.Error, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Measurement failed: {exc}\n")


if __name__ == "__main__":
    main()
