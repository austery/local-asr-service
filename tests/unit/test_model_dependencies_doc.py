"""Keep the model dependency table aligned with the registry and the upstream check."""

import re
from pathlib import Path
from typing import NamedTuple, cast
from unittest.mock import patch

from funasr.download.name_maps_from_hub import name_maps_ms

from scripts import upstream_ab as ab
from src.core import model_registry
from src.core.funasr_engine import FunASREngine

DOC = Path(__file__).resolve().parents[2] / "docs" / "agents" / "model-dependencies.md"
ROW = re.compile(r"\| `([^`]+)` \| ([^|]+) \| `([^`]+)`[^|]* \| `([^`]+)` \| [^|]+ \|")


class Dependency(NamedTuple):
    model_id: str
    source: str
    alias: str
    runtime: str


def documented_models() -> list[Dependency]:
    """Read the "Models in use" table. Fail on a row that does not parse."""
    section = DOC.read_text(encoding="utf-8").split("## Models in use", 1)[1].split("\n## ", 1)[0]
    _header, _separator, *rows = [line for line in section.splitlines() if "|" in line]
    models: list[Dependency] = []
    for row in rows:
        match = ROW.fullmatch(row)
        assert match, f"Unparsable table row: {row}"
        models.append(Dependency(*match.groups()))
    return sorted(models)


def funasr_model_ids(model_id: str) -> list[str]:
    """Return every model the production engine asks FunASR to load."""
    with patch("src.core.funasr_engine.AutoModel") as auto_model:
        FunASREngine(model_id, device="cpu").load()
    kwargs = cast(dict[str, object], auto_model.call_args.kwargs)
    names = [str(value) for key, value in kwargs.items() if key == "model" or key.endswith("_model")]
    return [name_maps_ms.get(name, name) for name in names]


def registry_models() -> list[Dependency]:
    """Return what the local registry models load, with FunASR's auxiliary models."""
    models: list[Dependency] = []
    for spec in model_registry.list_all():
        if spec.engine_type == "funasr":
            for model_id in funasr_model_ids(spec.model_id):
                models.append(Dependency(model_id, "ModelScope", spec.alias, "funasr"))
        elif spec.engine_type == "mlx":
            models.append(Dependency(spec.model_id, "Hugging Face", spec.alias, "mlx-audio"))
        else:
            raise AssertionError(f"Unknown engine type: {spec.engine_type}")
    return sorted(models)


def checked_models() -> list[tuple[str, str]]:
    """Run the check offline and return the ID and source of each model it covers."""

    def offline(url: str) -> object:
        raise OSError(url)

    manifest = cast(ab.ModelManifest, ab.read_json(ab.MANIFEST))
    rows = ab.check_upstream(
        manifest, ab.registry_pins(model_registry), ab.ROOT / "uv.lock", offline
    )
    models: list[tuple[str, str]] = []
    for row in rows:
        name = str(row["name"])
        if row["kind"] == "ms":
            models.append((manifest["models"][name]["modelscope_id"], "ModelScope"))
        elif row["kind"] == "hf":
            models.append((name, "Hugging Face"))
    return sorted(models)


def test_table_matches_the_registry() -> None:
    assert documented_models() == registry_models()


def test_check_covers_exactly_the_listed_models() -> None:
    assert checked_models() == [(row.model_id, row.source) for row in documented_models()]
