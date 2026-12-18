"""Model-free logging acceptance in fresh interpreter and spawn processes."""

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_STARTUP_TIMEOUT = 20


def _run_probe(
    tmp_path: Path, log_file: str | None, mode: str = "server", *, import_only: bool = False,
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(tmp_path), str(_ROOT))),
        "PYTHON_DOTENV_DISABLED": "1",
        "LOG_LEVEL": "WARNING" if mode == "worker" else "INFO",
        "LOG_PROBE": mode,
        "PORT": "0",
    }
    env.pop("LOG_FILE", None)
    if log_file is not None:
        env["LOG_FILE"] = log_file

    if import_only:
        command = [sys.executable, "-c", """
from pathlib import Path
import os
from fastapi.testclient import TestClient
from src.main import app

path = Path(os.environ["LOG_FILE"])
assert not path.parent.exists()
with TestClient(app) as client:
    assert client.get("/health").status_code == 200
assert not path.parent.exists()
"""]
    else:
        shutil.copyfile(_ROOT / "tests/helpers/logging_probe.py", tmp_path / "sitecustomize.py")
        command = [sys.executable, "-m", "src.main"]
    return subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True,
        timeout=_STARTUP_TIMEOUT, check=False,
    )


def test_import_and_test_client_never_open_log_file(tmp_path: Path) -> None:
    result = _run_probe(tmp_path, "logs/service.log", import_only=True)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize("log_file", [None, "   "])
def test_file_logging_is_off_when_unset_or_blank(tmp_path: Path, log_file: str | None) -> None:
    result = _run_probe(tmp_path, log_file)
    assert result.returncode == 0, result.stderr
    # Terminal output stays as it was: Uvicorn writes errors to stderr and access lines to stdout.
    assert result.stderr.count("parent app café") == 1
    assert result.stderr.count("probe ASGI failure") == 1
    assert result.stdout.count("/probe-access-line") == 1
    assert {path.name for path in tmp_path.iterdir()} <= {"sitecustomize.py", "__pycache__"}


def test_parent_captures_app_and_uvicorn_without_duplication(tmp_path: Path) -> None:
    result = _run_probe(tmp_path, "logs/service.log")
    assert result.returncode == 0, result.stderr
    log_file = tmp_path / "logs/service.log"
    content = log_file.read_text(encoding="utf-8")
    for output in (content, result.stderr):
        assert output.count("parent app café") == 1
        assert output.count("probe ASGI failure") == 1
        assert output.count("Traceback (most recent call last):") == 1
        assert output.count("RuntimeError: probe traceback marker") == 1
    assert "/probe-access-line" not in content
    assert result.stdout.count("/probe-access-line") == 1
    assert stat.S_IMODE(log_file.stat().st_mode) == 0o600


@pytest.mark.parametrize("blocked", [False, True])
def test_spawned_worker_keeps_its_own_logs_and_returns_results(
    tmp_path: Path, blocked: bool,
) -> None:
    worker_log = tmp_path / "logs/service.worker.log"
    if blocked:
        worker_log.mkdir(parents=True)

    result = _run_probe(tmp_path, "logs/service.log", "worker")
    assert result.returncode == 0, result.stderr
    parent_log = tmp_path / "logs/service.saved"
    assert "fake engine warning" not in parent_log.read_text(encoding="utf-8")
    assert "fake engine info" not in result.stderr
    assert result.stderr.count("fake engine warning") == 1
    assert any(
        line.startswith("[worker] ") and line.endswith("WARNING fake engine warning")
        for line in result.stderr.splitlines()
    )
    if blocked:
        assert "Cannot open worker log file" in result.stderr
        assert "service.worker.log" in result.stderr
    else:
        content = worker_log.read_text(encoding="utf-8")
        assert content.count("fake engine warning") == 1
        assert content.startswith("[worker] ")
        assert "fake engine info" not in content
        assert "parent app café" not in content
        assert stat.S_IMODE(worker_log.stat().st_mode) == 0o600


def test_rotation_preserves_owner_only_modes_and_limits_backups(tmp_path: Path) -> None:
    log_file = tmp_path / "service.log"
    log_file.touch(mode=0o644)
    log_file.chmod(0o644)

    result = _run_probe(tmp_path, log_file.name, "rotate")
    assert result.returncode == 0, result.stderr
    backups = sorted(tmp_path.glob("service.log.*"))
    assert [path.name for path in backups] == [f"service.log.{i}" for i in range(1, 6)]
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in [log_file, *backups])
    assert "rotation record 15 " in log_file.read_text(encoding="utf-8")
    assert "rotation record 14 " in backups[0].read_text(encoding="utf-8")


def test_unopenable_parent_log_stops_startup(tmp_path: Path) -> None:
    (tmp_path / "service.log").mkdir()
    result = _run_probe(tmp_path, "service.log")
    assert result.returncode != 0
    assert "Cannot open LOG_FILE" in result.stderr
    assert "service.log" in result.stderr
    assert "parent app café" not in result.stderr
