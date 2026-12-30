"""Bounded ffmpeg and ffprobe calls shared by admission and audio chunking."""

import math
import signal
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_PROBE_TIMEOUT_SECONDS = 30.0
_FFMPEG_BASE_TIMEOUT_SECONDS = 60.0
_FFMPEG_TIMEOUT_PER_AUDIO_SECOND = 0.25
_NORMALIZATION_FALLBACK_TIMEOUT_SECONDS = 1800.0


class AudioDurationProbeError(RuntimeError):
    """ffprobe ran but did not return a valid duration."""


class AudioToolTimeoutError(RuntimeError):
    """A media tool exceeded its time limit."""


def _ffmpeg_timeout(duration_seconds: float) -> float:
    if not math.isfinite(duration_seconds) or duration_seconds < 0:
        raise ValueError("Audio duration must be finite and non-negative.")
    return _FFMPEG_BASE_TIMEOUT_SECONDS + _FFMPEG_TIMEOUT_PER_AUDIO_SECOND * duration_seconds


@contextmanager
def media_tool_ends_with_process() -> Iterator[None]:
    """Make SIGTERM stop a running media tool too.

    The default action ends only this process. The tool would then keep writing for minutes.
    SystemExit makes subprocess.run kill and reap the tool first.
    """
    if threading.current_thread() is not threading.main_thread():
        yield  # Python handles signals only in the main thread. The worker decodes there.
        return

    def stop(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


# Keep the subprocess options and timeout cleanup in one place.
def _run_media_tool(  # noqa: PLR0913
    command: list[str],
    *,
    step: str,
    timeout: float,
    audio_path: str | None = None,
    output_path: str | None = None,
    stdout: int = subprocess.DEVNULL,
    stderr: int = subprocess.PIPE,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    output = Path(output_path) if output_path is not None else None
    original = output.stat() if output is not None and output.exists() else None
    try:
        return subprocess.run(
            command, stdout=stdout, stderr=stderr, check=check, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        # subprocess.run kills and reaps the child before raising.
        if output is not None and output.exists():
            current = output.stat()
            if original is None or current != original or current.st_mtime_ns != original.st_mtime_ns:
                output.unlink()
        name = Path(audio_path or command[0]).name
        raise AudioToolTimeoutError(f"{step} timed out after {timeout:g} s for {name}") from None


def probe_audio_duration(audio_path: str) -> float:
    """Read the uploaded file duration with the bounded ffprobe call."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        audio_path,
    ]

    try:
        result = _run_media_tool(
            cmd,
            step="Audio duration probe",
            timeout=_PROBE_TIMEOUT_SECONDS,
            audio_path=audio_path,
            stdout=subprocess.PIPE,
        )
        duration = float(result.stdout.strip())
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("Audio duration must be finite and non-negative.")
        return duration
    except (subprocess.CalledProcessError, ValueError) as e:
        raise AudioDurationProbeError(f"Failed to get audio duration: {e}") from e
