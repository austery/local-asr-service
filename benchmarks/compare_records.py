"""Compare local benchmark records with this checkout's configuration."""

import argparse
import json
import os
import sys
from collections.abc import Iterator
from contextlib import suppress
from http import HTTPStatus
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.evidence import evidence_root
from src.core.base_engine import OUTPUT_FORMATS
from src.core.model_registry import is_registered, lookup
from src.services.run_records import MONTHLY_NAME, RunConfiguration, record_directory, record_file

_PARTS = ("model", "prompt", "runtime", "design")
_HASHES = ("run.config_id", *(f"run.config.{part}" for part in _PARTS))
_ANSWERS = ("reusable", "only the commit differs", "rerun", "unknown")
type _Group = tuple[str, str, str | None, str | None, bool | None]


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _group(attrs: dict[str, object]) -> _Group | None:
    audio = _text(attrs.get("input.sha256"))
    model = _text(attrs.get("gen_ai.response.model")) or _text(attrs.get("gen_ai.request.model"))
    if audio is None or model is None:
        return None
    language = _text(attrs.get("asr.language"))
    output = _text(attrs.get("asr.output.format"))
    timestamp = attrs.get("asr.output.with_timestamp")
    return audio, model, language, output if output in OUTPUT_FORMATS else None, (
        timestamp if isinstance(timestamp, bool) else None
    )


def compare(
    stored: dict[str, object], current: dict[str, str], old_commit: str | None, commit: str | None,
) -> tuple[str, str]:
    """Return the reuse decision and its detail for one stored run."""
    status = stored.get("http.response.status_code")
    if "error.type" in stored or type(status) is not int or not HTTPStatus.OK <= status < HTTPStatus.MULTIPLE_CHOICES:
        return "unknown", "run did not succeed"
    group = _group(stored)
    if (group is None or None in group or not old_commit or not commit
            or any(not _text(stored.get(key)) or not _text(current.get(key)) for key in _HASHES)):
        return "unknown", "missing comparison values"
    differences = [part for part in _PARTS if stored[f"run.config.{part}"] != current[f"run.config.{part}"]]
    if differences or stored["run.config_id"] != current["run.config_id"]:
        return "rerun", ", ".join(differences) or "config_id"
    dirty = old_commit.endswith("-dirty") or commit.endswith("-dirty")
    if old_commit != commit or dirty:
        git_range = f"{old_commit.removesuffix('-dirty')}..{commit.removesuffix('-dirty')}"
        return "only the commit differs", git_range + (" (and local changes)" if dirty else "")
    return "reusable", ""


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def _records(directory: int) -> Iterator[object]:
    with os.scandir(directory) as entries:
        for entry in sorted(entries, key=lambda entry: entry.name):
            if not MONTHLY_NAME.fullmatch(entry.name) or not entry.is_file(follow_symlinks=False):
                continue
            with (
                suppress(FileNotFoundError),
                record_file(directory, entry.name, os.O_RDONLY) as (fd, size),
                os.fdopen(fd, "rb", closefd=False) as stream,
            ):
                for line in iter(lambda: stream.readline(size - stream.tell()), b""):
                    try:
                        yield json.loads(line, parse_constant=_invalid_constant)
                    except (ValueError, RecursionError):
                        yield None


def _current(configuration: RunConfiguration, group: _Group) -> dict[str, str]:
    _, alias, language, output, timestamp = group
    with suppress(ValueError):
        model = lookup(alias)
        if is_registered(model) and language is not None and output is not None and timestamp is not None:
            settings = {"language": language, "format": output, "with_timestamp": timestamp}
            return configuration.configuration(model, settings)
    return {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="Override the benchmark run records directory")
    requested_directory = parser.parse_args(argv).directory
    best: dict[_Group, tuple[int, str, str, str]] = {}
    current: dict[_Group, dict[str, str]] = {}
    skipped = 0
    try:
        path = requested_directory or evidence_root() / "run-records.noindex"
        with record_directory(path.expanduser(), create=False) as directory:
            configuration = RunConfiguration()
            commit = configuration.resource.get("service.version")
            for record in _records(directory):
                if (
                    not isinstance(record, dict)
                    or type(version := record.get("schema_version")) is not int
                    or version != 1
                ):
                    skipped += 1
                    continue
                attrs = record.get("attributes")
                if not isinstance(attrs, dict) or (group := _group(attrs)) is None:
                    skipped += 1
                    continue
                resource = record.get("resource")
                old_commit = _text(resource.get("service.version")) if isinstance(resource, dict) else None
                if group not in current:
                    current[group] = _current(configuration, group)
                answer, detail = compare(attrs, current[group], old_commit, commit)
                run_id = _text(attrs.get("request.client_id")) or _text(attrs.get("request.id"))
                # Records store ISO 8601 timestamps in UTC, so lexical order is chronological.
                timestamp = _text(record.get("timestamp")) or ""
                if answer == "reusable" and not (run_id and timestamp):
                    answer, detail = "unknown", "missing run ID or timestamp"
                priority = -_ANSWERS.index(answer)
                candidate = (priority, timestamp, run_id or "-", detail)
                if group not in best or candidate[:2] > best[group][:2]:
                    best[group] = candidate
    except FileNotFoundError:
        print("Run records directory not found.")
        return 1
    except ValueError:
        print("Run records directory was refused.")
        return 1
    except OSError:
        print("Run records directory could not be read.")
        return 1

    print(f"Current configuration uses this checkout, Python environment and settings. Commit {commit or 'unknown'}.")
    print("Speed and memory comparisons always require rerunning both models on an idle Mac.")
    rows: list[tuple[str, ...]] = [
        ("Audio SHA-256", "Model", "Language", "Format", "Timestamp", "Answer", "Run (ID @ UTC)", "Detail"),
    ]
    for group, (priority, timestamp, run_id, detail) in sorted(best.items(), key=lambda item: tuple(map(str, item[0]))):
        result = (_ANSWERS[-priority], f"{run_id} @ {timestamp or '-'}", detail)
        rows.append(tuple("-" if value is None else str(value) for value in group + result))
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)).rstrip())
    print(f"Skipped {skipped} invalid lines or records with an unsupported schema or missing audio hash or model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
