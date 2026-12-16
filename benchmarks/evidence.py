"""Resolve private output directories for local benchmarks."""

import os
from pathlib import Path


def evidence_root() -> Path:
    override = os.environ.get("ASR_BENCH_ROOT")
    return Path(override).expanduser() if override else Path.home() / "asr-bench-runs"


def prepare_evidence_directory(path: Path) -> None:
    resolved = path.resolve()
    directories = (resolved, *resolved.parents)
    if any((directory / ".git").exists() for directory in directories):
        raise ValueError(f"Benchmark outputs must be outside Git worktrees: {path}")
    for directory in reversed(directories):
        if not directory.is_dir():
            directory.mkdir(mode=0o700, exist_ok=True)
