"""Read-only comparison against synthetic benchmark records."""

import json
from pathlib import Path

import pytest

from benchmarks import compare_records
from src.core.model_registry import lookup
from src.services import run_records

_COMMIT = "a" * 40
_PREVIOUS = "b" * 40
_TIMESTAMP = "2026-12-30T12:00:00+00:00"
_SETTINGS = {"language": "en", "format": "json", "with_timestamp": False}
_CONFIG = {"run.config_id": "group", **{f"run.config.{part}": part for part in ("model", "prompt", "runtime", "design")}}
_RECORD = {
    **_CONFIG,
    "input.sha256": "0" * 64,
    "gen_ai.response.model": "qwen3-asr",
    "asr.language": "en",
    "asr.output.format": "json",
    "asr.output.with_timestamp": False,
    "http.response.status_code": 200,
}


@pytest.mark.parametrize(("old", "current", "answer", "detail"), [
    (_COMMIT, _COMMIT, "reusable", ""),
    (_PREVIOUS, _COMMIT, "only the commit differs", f"{_PREVIOUS}..{_COMMIT}"),
    (_COMMIT + "-dirty", _COMMIT, "only the commit differs", f"{_COMMIT}..{_COMMIT} (and local changes)"),
    (_COMMIT, _COMMIT + "-dirty", "only the commit differs", f"{_COMMIT}..{_COMMIT} (and local changes)"),
    (_COMMIT + "-dirty", _COMMIT + "-dirty", "only the commit differs", f"{_COMMIT}..{_COMMIT} (and local changes)"),
    (None, _COMMIT, "unknown", "missing comparison values"),
    (_COMMIT, None, "unknown", "missing comparison values"),
])
def test_commit_decisions(old: str | None, current: str | None, answer: str, detail: str) -> None:
    assert compare_records.compare(_RECORD, _CONFIG, old, current) == (answer, detail)


def test_rerun_names_changed_parts() -> None:
    current = _CONFIG | {"run.config_id": "different", "run.config.prompt": "new", "run.config.design": "new"}
    assert compare_records.compare(_RECORD, current, _PREVIOUS, _COMMIT) == ("rerun", "prompt, design")


@pytest.mark.parametrize("status", [500, None, 200])
def test_failed_runs_are_never_reusable(status: int | None) -> None:
    failed = _RECORD | {"http.response.status_code": status}
    if status == 200:
        failed["error.type"] = "internal"
    assert compare_records.compare(failed, _CONFIG, _COMMIT, _COMMIT) == ("unknown", "run did not succeed")


@pytest.mark.parametrize("key", ["run.config_id", "run.config.model"])
def test_missing_hash_on_either_side_is_unknown(key: str) -> None:
    stored = _RECORD.copy()
    del stored[key]
    current = _CONFIG.copy()
    del current[key]
    assert compare_records.compare(stored, _CONFIG, _COMMIT, _COMMIT)[0] == "unknown"
    assert compare_records.compare(_RECORD, current, _COMMIT, _COMMIT)[0] == "unknown"


def test_missing_directory_is_not_created(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "missing.noindex"
    assert compare_records.main([str(path)]) == 1
    assert not path.exists()
    assert "directory not found" in capsys.readouterr().out


@pytest.mark.parametrize(("name", "message"), [
    ("refused", "Run records directory was refused."),
    ("file.noindex", "Run records directory could not be read."),
])
def test_does_not_raise_for_a_refused_or_unreadable_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, message: str,
) -> None:
    path = tmp_path / name
    path.touch()
    assert compare_records.main([str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [message]
    assert captured.err == ""


def test_comparison_reports_best_run_per_group_and_preserves_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("ASR_BENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(run_records, "_command", lambda executable, *args: _COMMIT if executable == "git" else "chip")
    configuration = run_records.RunConfiguration().configuration(lookup("qwen3-asr"), _SETTINGS)
    matching = _RECORD | configuration
    changed = matching | {"run.config.design": "changed", "run.config_id": "changed"}
    other = changed | {"input.sha256": "1" * 64}
    failed = matching | {"input.sha256": "2" * 64, "error.type": "internal", "http.response.status_code": 500}
    older = matching | {"input.sha256": "3" * 64}
    distinct_option = matching | {"asr.output.with_timestamp": True}

    def line(attrs: dict[str, object], commit: str = _COMMIT) -> str:
        return json.dumps({
            "schema_version": 1, "timestamp": _TIMESTAMP, "resource": {"service.version": commit},
            "attributes": {"request.id": "gateway-id", **attrs},
        })

    directory = tmp_path / "run-records.noindex"
    directory.mkdir(mode=0o750)
    file = directory / "runs-2026-12.jsonl"
    file.write_text("\n".join([
        line(matching), line(changed), line(matching, _PREVIOUS), line(other), line(failed),
        line(older, _PREVIOUS), line(distinct_option), "{torn", "[]",
        line({"input.sha256": "missing model"}), line({"gen_ai.response.model": "qwen3-asr"}),
        line(matching | {"asr.inference_s": float("nan")}),
    ]) + "\n")
    file.chmod(0o640)
    before = [(item.stat().st_mode, item.stat().st_mtime_ns) for item in (directory, file)]
    assert compare_records.main([]) == 0
    assert [(item.stat().st_mode, item.stat().st_mtime_ns) for item in (directory, file)] == before
    assert list(directory.iterdir()) == [file]
    output = capsys.readouterr().out
    assert _COMMIT in output and "idle Mac" in output and "Skipped 5" in output
    rows = {row.split()[0]: row for row in output.splitlines() if row and row[0] in "0123"}
    assert sum(row.startswith("0" * 64) for row in output.splitlines()) == 2
    assert any("False" in row and "reusable" in row for row in output.splitlines() if row.startswith("0" * 64))
    assert "rerun" in rows["1" * 64] and "design" in rows["1" * 64]
    assert "unknown" in rows["2" * 64]
    assert "only the commit differs" in rows["3" * 64]
    assert f"gateway-id @ {_TIMESTAMP}" in output


def test_reports_latest_run_with_the_best_answer_and_skips_other_schemas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(run_records, "_command", lambda executable, *args: _COMMIT if executable == "git" else "chip")
    configuration = run_records.RunConfiguration().configuration(lookup("qwen3-asr"), _SETTINGS)
    newest = {
        "schema_version": 1, "timestamp": _TIMESTAMP, "resource": {"service.version": _COMMIT},
        "attributes": _RECORD | configuration | {"request.id": "gateway-id", "request.client_id": "newest-client"},
    }
    older = newest | {
        "timestamp": "2026-12-29T12:00:00+00:00",
        "attributes": _RECORD | configuration | {"request.id": "older-gateway"},
    }
    later = newest | {
        "timestamp": "2026-12-31T12:00:00+00:00",
        "attributes": _RECORD | configuration | {"request.id": "later-gateway"},
    }
    different_commit = later | {"resource": {"service.version": _PREVIOUS}}
    unidentified = newest | {"attributes": _RECORD | configuration | {"input.sha256": "1" * 64}}
    no_version = later.copy()
    del no_version["schema_version"]
    directory = tmp_path / "run-records.noindex"
    directory.mkdir()
    unsupported = [later | {"schema_version": version} for version in (2, True, 1.0, "1")]
    lines = [older, newest, older, different_commit, unidentified, no_version, *unsupported]
    (directory / "runs-2026-12.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n")
    assert compare_records.main([str(directory)]) == 0
    output = capsys.readouterr().out
    row, = (line for line in output.splitlines() if line.startswith("0" * 64))
    assert "reusable" in row and f"newest-client @ {_TIMESTAMP}" in row
    assert all(request_id not in row for request_id in ("gateway-id", "older-gateway", "later-gateway"))
    row, = (line for line in output.splitlines() if line.startswith("1" * 64))
    assert "unknown" in row and "missing run ID or timestamp" in row
    assert "Skipped 5" in output
