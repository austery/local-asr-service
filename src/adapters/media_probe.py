"""Bounded ffmpeg and ffprobe calls shared by admission and audio chunking."""

import math
import signal
import subprocess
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


def _run_and_end_with_process(
    command: list[str], *, stdout: int, stderr: int, check: bool, timeout: float,
) -> subprocess.CompletedProcess[str]:
    """subprocess.run for the main thread, whose tool also stops when SIGTERM ends this process.

    The default action ends only this process, and the tool would keep writing for minutes. A signal
    that arrives while the tool starts waits until there is a process to stop. Blocking it would not
    help, because the system can then deliver it to another thread.
    """
    process: subprocess.Popen[str] | None = None
    ending = False

    def stop(signum: int, _frame: object) -> None:
        nonlocal ending
        ending = True
        if process is not None:
            raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        # A tool can quote raw bytes from the file. That must not hide its exit status.
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, text=True, errors="replace")
        if ending:
            raise SystemExit(128 + signal.SIGTERM)
        output, error = process.communicate(timeout=timeout)
    except BaseException:
        if process is not None:
            with process:
                process.kill()
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
    if ending:
        raise SystemExit(128 + signal.SIGTERM)
    if check and process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command, output, error)
    return subprocess.CompletedProcess(command, process.returncode, output, error)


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
    end_with_process: bool = False,
) -> subprocess.CompletedProcess[str]:
    output = Path(output_path) if output_path is not None else None
    original = output.stat() if output is not None and output.exists() else None
    try:
        if end_with_process:
            return _run_and_end_with_process(command, stdout=stdout, stderr=stderr, check=check, timeout=timeout)
        return subprocess.run(
            command, stdout=stdout, stderr=stderr, check=check, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        # Both ways to run a tool kill and reap the child before raising.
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
