"""Model-free checks of record storage, process fingerprints, and the benchmark runner."""

import ast
import hashlib
import json
import os
import re
import shutil
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from benchmarks import run
from src.core.model_registry import lookup
from src.services import run_records
from src.services.run_records import RunRecord, RunRecorder

_ROOT = Path(__file__).resolve().parents[2]
_DECEMBER = datetime(2026, 12, 31, 23, 59, tzinfo=UTC)
_JANUARY = datetime(2027, 1, 1, tzinfo=UTC)


@pytest.fixture
def december(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_records, "datetime", SimpleNamespace(now=lambda tz: _DECEMBER))


def test_private_modes_and_utc_rollover(tmp_path: Path) -> None:
    path = tmp_path / "records.noindex"
    path.mkdir(mode=0o755)
    first = path / "runs-2026-12.jsonl"
    first.touch()
    first.chmod(0o644)
    recorder = RunRecorder(path, 12)
    recorder.write(_DECEMBER, {"test": 1})
    recorder.write(_JANUARY, {"test": 2})
    assert stat.S_IMODE(path.stat().st_mode) == 0o700
    assert {item.name for item in path.iterdir()} == {"runs-2026-12.jsonl", "runs-2027-01.jsonl"}
    for index, monthly in enumerate(sorted(path.iterdir()), 1):
        assert stat.S_IMODE(monthly.stat().st_mode) == 0o600
        assert json.loads(monthly.read_bytes())["attributes"]["test"] == index


@pytest.mark.parametrize("unsafe", ["symlink", "name", "checkout"])
def test_refuses_unsafe_directories(tmp_path: Path, unsafe: str) -> None:
    path = tmp_path / "records.noindex"
    if unsafe == "symlink":
        target = tmp_path / "target"
        target.mkdir()
        path.symlink_to(target, target_is_directory=True)
    if unsafe == "name":
        path = tmp_path / "records"
    if unsafe == "checkout":
        (tmp_path / ".git").write_text("gitdir: nowhere\n")
    with pytest.raises((ValueError, OSError)):
        RunRecorder(path, 12)
    assert not path.exists() or not list(path.iterdir())


@pytest.mark.parametrize("unsafe", ["symlink", "fifo", "directory"])
def test_refuses_unsafe_monthly_file(tmp_path: Path, unsafe: str) -> None:
    path = tmp_path / "records.noindex"
    recorder = RunRecorder(path, 12)
    monthly = path / "runs-2026-12.jsonl"
    target = tmp_path / "sentinel.txt"
    target.write_text("unmodified")
    if unsafe == "symlink":
        monthly.symlink_to(target)
    elif unsafe == "fifo":
        os.mkfifo(monthly)
    else:
        monthly.mkdir()
    with pytest.raises(OSError):
        recorder.write(_DECEMBER, {"test": 1})
    assert target.read_text() == "unmodified"


def test_torn_line_keeps_next_append_readable(tmp_path: Path) -> None:
    path = tmp_path / "records.noindex"
    recorder = RunRecorder(path, 12)
    monthly = path / "runs-2026-12.jsonl"
    monthly.write_bytes(b'{"torn":')
    recorder.write(_DECEMBER, {"test": 1})
    first, second = monthly.read_bytes().splitlines()
    assert first == b'{"torn":'
    assert json.loads(second)["attributes"]["test"] == 1


def test_short_append_is_a_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = RunRecorder(tmp_path / "records.noindex", 12)
    write = os.write
    calls = []

    def short_write(fd: int, line: bytes) -> int:
        calls.append(line)
        return write(fd, line[:-1])

    monkeypatch.setattr(os, "write", short_write)
    with pytest.raises(OSError, match="Short run record write"):
        recorder.write(_DECEMBER, {"test": 1})
    assert len(calls) == 1


def test_prune_only_old_owned_monthly_files(tmp_path: Path, december: None) -> None:
    path = tmp_path / "records.noindex"
    path.mkdir()
    names = {
        "runs-2025-12.jsonl", "runs-2026-12.jsonl", "runs-2025-11.jsonl.bak",
        "prefix-runs-2025-11.jsonl", "runs-2025-1.jsonl", "runs-2025-00.jsonl",
    }
    for name in names | {"runs-2025-11.jsonl"}:
        (path / name).touch()
    link = path / "runs-2025-10.jsonl"
    link.symlink_to(path / "runs-2025-12.jsonl")
    folder = path / "runs-2025-09.jsonl"
    folder.mkdir()
    RunRecorder(path, 12)
    assert {item.name for item in path.iterdir()} == names | {link.name, folder.name}
    assert link.is_symlink()
    assert folder.is_dir()


def test_source_parts_ignore_comments_and_separate_prompt_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "src"
    (source / "core").mkdir(parents=True)
    shutil.copytree(_ROOT / "src/adapters", source / "adapters", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("mlx_engine.py", "funasr_engine.py", "base_engine.py"):
        shutil.copyfile(_ROOT / "src/core" / name, source / "core" / name)
    engine = source / "core/mlx_engine.py"
    original = engine.read_text()
    monkeypatch.setattr(run_records, "_ROOT", tmp_path)
    monkeypatch.setattr(run_records, "_command", lambda *args: "fixed process fact")
    model = lookup("moss-transcribe-diarize")
    settings = {"language": "en", "format": "json", "with_timestamp": False}

    def snapshot(code: str) -> dict[str, str]:
        engine.write_text(code)
        return RunRecorder(tmp_path / "records.noindex", 12).configuration(model, settings)

    base = snapshot(original)
    for name, language in (("_MOSS_ENGLISH_PROMPT", "en"), ("_MOSS_MANDARIN_PROMPT", "zh")):
        assignment = next(
            node for node in ast.parse(original).body if isinstance(node, ast.Assign) and
            isinstance(node.targets[0], ast.Name) and node.targets[0].id == name
        )
        text = ast.literal_eval(assignment.value)
        assert text.strip()
        recorder = RunRecorder(tmp_path / "records.noindex", 12)
        assert recorder.prompts[language] == text
        for_language = settings | {"language": language}
        qwen_language = {"en": "English", "zh": "Chinese"}[language]
        canonical = json.dumps([text, for_language, qwen_language], sort_keys=True, separators=(",", ":")).encode()
        assert recorder.configuration(model, for_language)["run.config.prompt"] == hashlib.sha256(canonical).hexdigest()

    assert snapshot(original + "\n# A comment.\n") == base
    prompt = snapshot(original.replace("The spoken language is English.", "Listen for English."))
    assert {key for key in base if prompt[key] != base[key]} == {"run.config.prompt", "run.config_id"}
    design = snapshot(original + "\nCHANGED_CODE = 1\n")
    assert {key for key in base if design[key] != base[key]} == {"run.config.design", "run.config_id"}
    missing_prompt = snapshot(original.replace("_MOSS_ENGLISH_PROMPT =", "_RENAMED_PROMPT ="))
    assert "run.config.prompt" not in missing_prompt and "run.config_id" not in missing_prompt
    (source / "core/base_engine.py").unlink()
    missing_design = snapshot(original)
    assert "run.config.design" not in missing_design and "run.config_id" not in missing_design


def test_language_mapping_changes_only_prompt_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = RunRecorder(tmp_path / "records.noindex", 12)
    model = lookup("qwen3-asr")
    settings = {"language": "zh", "format": "json", "with_timestamp": False}
    before = recorder.configuration(model, settings)
    monkeypatch.setattr(run_records, "normalize_qwen3_language", lambda language: "Mandarin")

    after = recorder.configuration(model, settings)

    assert set(before) == set(after)
    assert {key for key in before if before[key] != after[key]} == {"run.config.prompt", "run.config_id"}


@pytest.mark.parametrize("setting", [
    "MAX_AUDIO_DURATION_MINUTES", "SILENCE_THRESHOLD_SEC", "SILENCE_NOISE_DB", "AUDIO_SAMPLE_RATE", "AUDIO_BITRATE",
])
def test_chunking_setting_changes_only_design_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str,
) -> None:
    recorder = RunRecorder(tmp_path / "records.noindex", 12)
    model = lookup("qwen3-asr")
    settings = {"language": "auto", "format": "json", "with_timestamp": False}
    before = recorder.configuration(model, settings)
    value = getattr(run_records.config, setting)
    monkeypatch.setattr(run_records.config, setting, value + 1 if isinstance(value, int | float) else "1" + value)

    after = recorder.configuration(model, settings)

    assert set(before) == set(after)
    assert {key for key in before if before[key] != after[key]} == {"run.config.design", "run.config_id"}


@pytest.mark.parametrize(("alias", "engine", "adapter"), [
    ("qwen3-asr", "mlx", "moss_output.py"),
    ("paraformer", "funasr", "media_probe.py"),
])
def test_adapter_edit_changes_only_design_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias: str, engine: str, adapter: str,
) -> None:
    source = tmp_path / "src"
    (source / "core").mkdir(parents=True)
    shutil.copytree(_ROOT / "src/adapters", source / "adapters", ignore=shutil.ignore_patterns("__pycache__"))
    for name in (f"{engine}_engine.py", "base_engine.py"):
        shutil.copyfile(_ROOT / "src/core" / name, source / "core" / name)
    monkeypatch.setattr(run_records, "_ROOT", tmp_path)
    monkeypatch.setattr(run_records, "_command", lambda *args: "fixed process fact")
    monkeypatch.setattr(run_records, "_paraformer_identity", lambda: {"synthetic": ("digest", 1)})
    records = tmp_path / "records.noindex"
    model = lookup(alias)
    settings = {"language": "auto", "format": "json", "with_timestamp": False}
    before = RunRecorder(records, 12).configuration(model, settings)

    path = source / "adapters" / adapter
    path.write_text(path.read_text() + "\nCHANGED_CODE = 1\n")
    after = RunRecorder(records, 12).configuration(model, settings)

    assert set(before) == set(after)
    assert {key for key in before if before[key] != after[key]} == {"run.config.design", "run.config_id"}


def test_missing_paraformer_index_omits_only_affected_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODELSCOPE_CACHE", str(tmp_path / "missing"))
    recorder = RunRecorder(tmp_path / "records.noindex", 12)
    attrs = recorder.configuration(lookup("paraformer"), {"language": "auto", "format": "json"})
    assert set(attrs) == {"run.config.design", "run.config.prompt", "run.config.runtime"}


@pytest.mark.parametrize(("client_id", "kind", "repeat"), [
    ("plain_1", "production", None), ("bench.run.case", "benchmark", None),
    ("bench.run.3.2", "benchmark", 2), ("bench.run.3.-2", "benchmark", None),
    ("x" * 64, "production", None), ("x" * 65, "production", None),
])
def test_client_id_bounds_and_benchmark_fields(
    tmp_path: Path, client_id: str, kind: str, repeat: int | None,
) -> None:
    directory = tmp_path / "records.noindex"
    RunRecord(client_id, "request").finish(RunRecorder(directory, 12), 413)
    attrs = json.loads(next(directory.iterdir()).read_text())["attributes"]
    assert attrs["run.kind"] == kind
    assert attrs.get("request.client_id") == (client_id if len(client_id) <= 64 else None)
    assert attrs.get("run.repeat") == repeat
    assert attrs.get("run.id") == ("run" if repeat is not None else None)


@pytest.mark.parametrize("compare", [False, True])
def test_benchmark_sends_ids_and_copies_its_records_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], compare: bool,
) -> None:
    source = tmp_path / "records.noindex"
    recorder = RunRecorder(source, 12)
    evidence = tmp_path / "evidence"
    monkeypatch.setenv("ASR_BENCH_ROOT", str(evidence))
    monkeypatch.setattr(run, "RUN_RECORDS_DIR", source)
    monkeypatch.setattr(run, "get_server_info", lambda url: {})
    monkeypatch.setattr(run, "get_registered_models", lambda url: [{"alias": "paraformer"}, {"alias": "qwen3-asr"}])
    monkeypatch.setattr(run, "get_audio_duration", lambda path: 1.0)
    samples = [tmp_path / name for name in ("a.wav", "b.wav")]
    for path in samples:
        path.write_bytes(b"fake wav")
    monkeypatch.setattr(run, "SAMPLES_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run.py", "--compare" if compare else "--all"])
    client_ids = []
    recorder.write(_DECEMBER, {"run.id": "someone-else"})
    with (source / "runs-2026-12.jsonl").open("ab") as file:
        file.write(b"\xfftorn")
    (source / "runs-2025-01.jsonl.bak").write_bytes(b"ignored")
    (source / "runs-2026-11.jsonl").symlink_to(source / "runs-2026-12.jsonl")

    def post(url, *, headers, **kwargs):
        assert url.endswith("/v1/audio/transcriptions")
        client_id = headers["X-Client-Request-ID"]
        client_ids.append(client_id)
        count = len(client_ids)
        status = 500 if count == (3 if compare else 2) else 200
        record = RunRecord(client_id, "request")
        record.attributes["http.response.status_code"] = status
        recorder.write(_DECEMBER if count == 1 else _JANUARY, record.attributes)
        return SimpleNamespace(status_code=status, text="synthetic", json=lambda: {"text": "synthetic"})

    monkeypatch.setattr(requests, "post", post)
    run.main()
    expected = ["1.1", "1.2", "2.1"] if compare else ["1.1", "2.1"]
    assert re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{6}", run._RUN_ID)
    assert client_ids == [f"bench.{run._RUN_ID}.{suffix}" for suffix in expected]
    copies = sorted((evidence / "run-records.noindex").iterdir())
    assert [file.name for file in copies] == ["runs-2026-12.jsonl", "runs-2027-01.jsonl"]
    assert all(stat.S_IMODE(file.stat().st_mode) == 0o600 for file in copies)
    attrs = [json.loads(line)["attributes"] for file in copies for line in file.read_bytes().splitlines()]
    assert [item["request.client_id"] for item in attrs] == client_ids
    assert attrs[-1]["http.response.status_code"] == 500
    assert capsys.readouterr().out.count(f"Copied {len(expected)} run records.") == 1


def test_benchmark_continues_without_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setenv("ASR_BENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(run, "RUN_RECORDS_DIR", tmp_path / "missing.noindex")
    run._copy_run_records()
    assert capsys.readouterr().out == "No run records found.\n"
    assert not (tmp_path / "run-records.noindex").exists()


def test_benchmark_reports_copy_failure_inside_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "records.noindex"
    RunRecorder(source, 12).write(_DECEMBER, {"run.id": run._RUN_ID})
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    monkeypatch.setenv("ASR_BENCH_ROOT", str(checkout))
    monkeypatch.setattr(run, "RUN_RECORDS_DIR", source)

    run._copy_run_records()

    assert capsys.readouterr().out == "Run record copy failed (ValueError).\n"
    assert not (checkout / "run-records.noindex").exists()
