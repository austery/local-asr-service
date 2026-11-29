"""Tests for the static import report in scripts/graph_baseline.py."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/graph_baseline.py"


def test_reports_runtime_dependencies_and_consumers(tmp_path: Path) -> None:
    spec = spec_from_file_location("graph_baseline", SCRIPT)
    assert spec is not None and spec.loader is not None
    baseline = module_from_spec(spec)
    spec.loader.exec_module(baseline)

    files = {
        "src/__init__.py": "",
        "src/main.py": "import src.services.transcription\n",
        "src/services/__init__.py": "",
        "src/services/transcription.py": (
            "from ..core import engine\nfrom ..workers import model_worker\n"
        ),
        "src/workers/__init__.py": "",
        "src/workers/model_worker.py": (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    import src.unused\n"
            "else:\n"
            "    from src.core.engine import run\n"
            "\n"
            "def run_job():\n"
            "    import src.core.support\n"
        ),
        "src/core/__init__.py": "",
        "src/core/engine.py": "from . import support\n\ndef run():\n    pass\n",
        "src/core/support.py": "",
        "src/unused.py": "",
        "tests/test_consumer.py": "from src.core import engine, support\nimport src.unused\n",
        "tests/test_types.py": (
            "import typing\nif typing.TYPE_CHECKING:\n    from src.core.engine import run\n"
        ),
        "tests/test_other.py": "import pathlib\n",
        "scripts/inspect_graph.py": "from src.core import engine\n",
    }
    for name, contents in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")

    runtime, type_checking = baseline.build_graph(tmp_path)
    metrics = baseline.directory_metrics(runtime, type_checking)
    assert metrics["src"] == {
        "files": 3,
        "fan_in": 0,
        "fan_out": 1,
        "external_files_to_check": 0,
        "type_checking_edges": 0,
    }
    assert metrics["src/core"] == {
        "files": 3,
        "fan_in": 2,
        "fan_out": 0,
        "external_files_to_check": 3,
        "type_checking_edges": 0,
    }
    assert metrics["src/workers"] == {
        "files": 2,
        "fan_in": 1,
        "fan_out": 2,
        "external_files_to_check": 2,
        "type_checking_edges": 1,
    }
    assert runtime["src/core/engine.py"] == {"src/core/__init__.py", "src/core/support.py"}
    assert runtime["tests/test_types.py"] == set()
    assert type_checking["tests/test_types.py"] == {"src/core/engine.py"}
    assert baseline.unreachable_from_production(runtime) == {"src/unused.py"}
    core_files = {path for path in runtime if path.startswith("src/core/")}
    assert baseline.consumer_counts(runtime, type_checking, core_files) == {
        "tests": 2,
        "scripts": 1,
        "benchmarks": 0,
        "examples": 0,
    }

    report = baseline.render_markdown(runtime, type_checking)
    assert "| `src/workers/` | 2 | 1 | 2 | 2 | 1 |" in report
    assert "| `src/core/` | 2 | 1 | 0 | 0 |" in report
    assert report.endswith("## Unreachable from production entries\n\n- `src/unused.py`")
