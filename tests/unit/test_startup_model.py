import json
import logging
import os
import subprocess
import sys
from collections.abc import Iterator
from importlib import reload
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import State

_PARAFORMER_MODEL_ID = "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
_QWEN_MODEL_ID = "mlx-community/Qwen3-ASR-1.7B-8bit"


@pytest.fixture
def service_constructor(monkeypatch: pytest.MonkeyPatch) -> Iterator[MagicMock]:
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    with patch("src.main.TranscriptionService", autospec=True) as constructor:
        yield constructor


@pytest.fixture
def client(service_constructor: MagicMock, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.main import app

    monkeypatch.setattr(app, "state", State())
    return TestClient(app)


def _set_startup_settings(
    monkeypatch: pytest.MonkeyPatch, *, model_id: str | None = None, legacy_engine: str | None = None,
) -> None:
    engine_type = legacy_engine or "funasr"
    deprecated_settings = ("ENGINE_TYPE",) if legacy_engine else ()
    monkeypatch.setattr("src.config.MODEL_ID", model_id)
    monkeypatch.setattr("src.config.FUNASR_MODEL_ID", _PARAFORMER_MODEL_ID)
    monkeypatch.setattr("src.config.MLX_MODEL_ID", _QWEN_MODEL_ID)
    for module in ("src.config", "src.main"):
        monkeypatch.setattr(f"{module}.ENGINE_TYPE", engine_type)
        monkeypatch.setattr(f"{module}.DEPRECATED_STARTUP_SETTINGS", deprecated_settings)


def _deprecation_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage() for record in caplog.records
        if record.name == "local_asr.main" and record.levelno == logging.WARNING
        and "deprecated" in record.getMessage().lower()
    ]


@pytest.mark.parametrize(("model_id", "expected_model"), [
    ("qwen3-asr", _QWEN_MODEL_ID),
    (_QWEN_MODEL_ID, _QWEN_MODEL_ID),
    # Not in the registry: the engine comes from the path prefix.
    ("mlx-community/whisper-large-v3", "mlx-community/whisper-large-v3"),
])
def test_mlx_startup_health(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, model_id: str, expected_model: str,
) -> None:
    _set_startup_settings(monkeypatch, model_id=model_id)
    with client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "engine_type": "mlx", "model": expected_model}


def test_qwen_alias_reaches_service_as_mlx_and_full_id(
    client: TestClient, service_constructor: MagicMock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_startup_settings(monkeypatch, model_id="qwen3-asr")
    with client:
        service_constructor.assert_called_once()
        assert service_constructor.call_args.kwargs["engine_type"] == "mlx"
        assert service_constructor.call_args.kwargs["model_id"] == _QWEN_MODEL_ID


def test_qwen_alias_logs_resolved_engine_and_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    _set_startup_settings(monkeypatch, model_id="qwen3-asr")
    with caplog.at_level(logging.INFO, logger="local_asr.main"), client:
        pass

    assert "📋 Engine type: mlx" in caplog.messages
    assert f"📋 Model ID: {_QWEN_MODEL_ID}" in caplog.messages


def test_legacy_mlx_setting_starts_qwen_and_warns_once(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    _set_startup_settings(monkeypatch, legacy_engine="mlx")
    with client:
        assert client.get("/health").json() == {
            "status": "healthy", "engine_type": "mlx", "model": _QWEN_MODEL_ID,
        }

    [warning] = _deprecation_warnings(caplog)
    assert "ENGINE_TYPE" in warning
    assert "removed in the next release" in warning
    assert "MODEL_ID=qwen3-asr" in warning


@pytest.mark.parametrize(("settings", "expected_model", "deprecated_settings"), [
    pytest.param({"MODEL_ID": "qwen3-asr"}, _QWEN_MODEL_ID, (), id="model-id-only"),
    pytest.param(
        {"ENGINE_TYPE": "mlx"}, _QWEN_MODEL_ID, ("ENGINE_TYPE",), id="engine-only",
    ),
    pytest.param(
        {
            "ENGINE_TYPE": "mlx",
            "FUNASR_MODEL_ID": _PARAFORMER_MODEL_ID,
            "MLX_MODEL_ID": _QWEN_MODEL_ID,
        },
        _QWEN_MODEL_ID,
        ("ENGINE_TYPE", "FUNASR_MODEL_ID", "MLX_MODEL_ID"),
        id="all-legacy-settings",
    ),
    pytest.param(
        {"ENGINE_TYPE": "mlx", "MLX_MODEL_ID": "mlx-community/whisper-large-v3"},
        "mlx-community/whisper-large-v3",
        ("ENGINE_TYPE", "MLX_MODEL_ID"),
        id="legacy-mlx-model-override",
    ),
])
def test_startup_model_from_environment_in_fresh_process(
    settings: dict[str, str], expected_model: str, deprecated_settings: tuple[str, ...],
) -> None:
    result = subprocess.run(
        [sys.executable, "-B", "-c", """
import logging
from unittest.mock import patch

from fastapi.testclient import TestClient
from src.main import app

logging.basicConfig(format="%(levelname)s:%(name)s:%(message)s", force=True)
with patch("src.main.TranscriptionService", autospec=True), TestClient(app) as client:
    response = client.get("/health")
    response.raise_for_status()
    print(response.text)
"""],
        cwd=Path(__file__).resolve().parents[2],
        env={"PYTHON_DOTENV_DISABLED": "1", **settings},
        capture_output=True, text=True, timeout=20, check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "status": "healthy", "engine_type": "mlx", "model": expected_model,
    }, result.stderr
    warnings = [
        line for line in result.stderr.splitlines()
        if line.startswith("WARNING:local_asr.main:") and "deprecated" in line
    ]
    if deprecated_settings:
        assert len(warnings) == 1, result.stderr
        for name in deprecated_settings:
            assert name in warnings[0], result.stderr
    else:
        assert not warnings, result.stderr


def test_model_id_takes_precedence_over_legacy_engine(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_startup_settings(monkeypatch, model_id="paraformer", legacy_engine="mlx")
    with client:
        assert client.get("/health").json() == {
            "status": "healthy", "engine_type": "funasr", "model": _PARAFORMER_MODEL_ID,
        }


def test_unset_startup_settings_default_to_paraformer_without_deprecation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    _set_startup_settings(monkeypatch)
    with client:
        assert client.get("/health").json() == {
            "status": "healthy", "engine_type": "funasr", "model": _PARAFORMER_MODEL_ID,
        }

    assert not _deprecation_warnings(caplog)


def test_unresolvable_model_uses_legacy_engine_without_suggesting_a_replacement(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    model_id = "unresolvable-model"
    _set_startup_settings(monkeypatch, model_id=model_id, legacy_engine="mlx")
    with client:
        assert client.get("/health").json() == {
            "status": "healthy", "engine_type": "mlx", "model": model_id,
        }

    [warning] = _deprecation_warnings(caplog)
    assert "ENGINE_TYPE" in warning
    assert "MODEL_ID=" not in warning


@pytest.mark.parametrize(("funasr_model_id", "expected"), [
    (_PARAFORMER_MODEL_ID, ("ENGINE_TYPE", "FUNASR_MODEL_ID", "MLX_MODEL_ID")),
    ("", ("ENGINE_TYPE", "MLX_MODEL_ID")),
])
def test_deprecated_startup_settings_list_only_nonempty_environment_values(
    funasr_model_id: str, expected: tuple[str, ...],
) -> None:
    with patch.dict(os.environ, {"PYTHON_DOTENV_DISABLED": "1"}):
        from src import config

        with (
            patch.dict(os.environ, {
                "ENGINE_TYPE": "mlx",
                "FUNASR_MODEL_ID": funasr_model_id,
                "MLX_MODEL_ID": _QWEN_MODEL_ID,
                "MODEL_ID": "paraformer",
            }),
            patch.dict(vars(config)),
            patch("dotenv.load_dotenv"),
        ):
            settings = reload(config).DEPRECATED_STARTUP_SETTINGS
            assert settings == expected
