"""Supervise one offline benchmark command and stop only its owned process group."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
from contextlib import suppress
from time import monotonic, sleep

import psutil

from benchmarks.diarization_poc import termination_request
from benchmarks.longform_en_common import MIN_AVAILABLE_BYTES, macos_available_bytes


def stop_child(child: subprocess.Popen[bytes]) -> None:
    with suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def run_guarded(command: list[str], timeout_s: int, rss_gib: int) -> int:
    free = macos_available_bytes()
    if free < MIN_AVAILABLE_BYTES:
        raise RuntimeError(f"Available memory {free} bytes below reserve {MIN_AVAILABLE_BYTES}")
    peak_rss = 0
    with termination_request() as requested:
        child = subprocess.Popen(command, start_new_session=True)
        started = monotonic()
        try:
            while (status := child.poll()) is None:
                if requested.is_set():
                    raise SystemExit(128 + signal.SIGTERM)
                free = min(free, macos_available_bytes())
                if free < MIN_AVAILABLE_BYTES:
                    raise MemoryError(f"Available memory {free} bytes below {MIN_AVAILABLE_BYTES}")
                if monotonic() - started > timeout_s:
                    raise TimeoutError(f"Owned benchmark exceeded {timeout_s}s")
                with suppress(psutil.NoSuchProcess, psutil.ZombieProcess):
                    peak_rss = max(peak_rss, psutil.Process(child.pid).memory_info().rss)
                if peak_rss > rss_gib * 1024**3:
                    raise MemoryError(f"Sampled RSS {peak_rss} bytes exceeded {rss_gib} GiB")
                sleep(1)
            return status if status >= 0 else 128 - status
        except BaseException:
            stop_child(child)
            raise
        finally:
            print(f"Guard observed minimum available bytes {free} and peak process RSS {peak_rss}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-s", type=int, required=True)
    parser.add_argument("--rss-gib", type=int, required=True)
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    if min(args.timeout_s, args.rss_gib) <= 0:
        parser.error("Use positive deadline and memory limits")
    raise SystemExit(run_guarded(args.command, args.timeout_s, args.rss_gib))


if __name__ == "__main__":
    main()
