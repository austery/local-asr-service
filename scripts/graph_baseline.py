"""Report local Python imports without executing repository code.

Count each explicit import edge once per importer and target, including imports
inside functions. Count edges in ``if TYPE_CHECKING:`` or ``if typing.TYPE_CHECKING:``
bodies separately, by importing directory. Exclude those edges from runtime fan-in,
fan-out, and closure. A pair imported in both contexts counts in both sets.

Fan-in and fan-out count distinct files across a group boundary within src/.
External files to check count distinct direct and indirect importers outside the
group within src/. Only production reachability adds implicit parent package
initializers. Dynamic loads and non-import connections are outside the graph.
"""

import argparse
import ast
from collections import defaultdict
from pathlib import Path

CONSUMER_DIRS = ("tests", "scripts", "benchmarks", "examples")
ENTRY_FILES = {"src/main.py", "src/workers/model_worker.py"}

Edges = dict[str, set[str]]


def _module_name(path: str) -> str:
    parts = Path(path).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imported_names(node: ast.Import | ast.ImportFrom, package: str) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]

    base = node.module or ""
    if node.level:
        parts = package.split(".") if package else []
        if node.level > len(parts):
            return []
        prefix = parts[: len(parts) - node.level + 1]
        base = ".".join([*prefix, base] if base else prefix)

    # A from-import can load the base module and name a submodule of that base.
    return [base, *(f"{base}.{alias.name}" for alias in node.names if alias.name != "*")]


def _is_type_checking(node: ast.expr) -> bool:
    match node:
        case (
            ast.Name(id="TYPE_CHECKING")
            | ast.Attribute(value=ast.Name(id="typing"), attr="TYPE_CHECKING")
        ):
            return True
    return False


def _module_edges(tree: ast.Module, package: str) -> tuple[set[str], set[str]]:
    runtime: set[str] = set()
    type_checking: set[str] = set()
    pending: list[tuple[ast.AST, bool]] = [(tree, False)]
    while pending:
        node, type_only = pending.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            edges = type_checking if type_only else runtime
            edges.update(_imported_names(node, package))
        elif isinstance(node, ast.If) and _is_type_checking(node.test):
            pending.extend((child, True) for child in node.body)
            pending.extend((child, type_only) for child in node.orelse)
        else:
            pending.extend((child, type_only) for child in ast.iter_child_nodes(node))
    return runtime, type_checking


def build_graph(root: Path) -> tuple[Edges, Edges]:
    """Return runtime and TYPE_CHECKING graphs with src/ files as targets."""
    files = sorted(
        path.relative_to(root).as_posix()
        for area in ("src", *CONSUMER_DIRS)
        for path in (root / area).rglob("*.py")
        if path.is_file()
    )
    source = [path for path in files if path.startswith("src/")]
    modules = {_module_name(path): path for path in source}
    if len(modules) != len(source):
        raise ValueError("Multiple source files resolve to the same module")

    runtime: Edges = {}
    type_checking: Edges = {}
    for path in files:
        module = _module_name(path)
        package = module if Path(path).name == "__init__.py" else module.rpartition(".")[0]
        tree = ast.parse((root / path).read_bytes(), filename=path)
        imports, type_imports = _module_edges(tree, package)
        runtime[path] = {modules[name] for name in imports & modules.keys()} - {path}
        type_checking[path] = {modules[name] for name in type_imports & modules.keys()} - {path}
    return runtime, type_checking


def _closure(starts: set[str], graph: Edges) -> set[str]:
    seen = set(starts)
    pending = list(starts)
    while pending:
        targets = graph[pending.pop()] - seen
        seen.update(targets)
        pending.extend(targets)
    return seen


def _source_groups(graph: Edges) -> Edges:
    groups: Edges = defaultdict(set)
    for path in graph:
        if path.startswith("src/"):
            groups[Path(path).parent.as_posix()].add(path)
    return groups


def directory_metrics(runtime: Edges, type_checking: Edges) -> dict[str, dict[str, int]]:
    """Measure the group of Python files directly in each src/ directory."""
    forward = {path: targets for path, targets in runtime.items() if path.startswith("src/")}
    backward: Edges = {path: set() for path in forward}
    for path, targets in forward.items():
        for target in targets:
            backward[target].add(path)

    return {
        directory: {
            "files": len(members),
            "fan_in": len(set().union(*(backward[path] for path in members)) - members),
            "fan_out": len(set().union(*(forward[path] for path in members)) - members),
            "external_files_to_check": len(_closure(members, backward) - members),
            "type_checking_edges": sum(len(type_checking[path]) for path in members),
        }
        for directory, members in sorted(_source_groups(forward).items())
    }


def consumer_counts(runtime: Edges, type_checking: Edges, members: set[str]) -> dict[str, int]:
    """Count distinct consumer files with any explicit import into members."""
    counts = dict.fromkeys(CONSUMER_DIRS, 0)
    for path, targets in runtime.items():
        area = path.split("/", 1)[0]
        if area in counts and (targets | type_checking[path]) & members:
            counts[area] += 1
    return counts


def unreachable_from_production(runtime: Edges) -> set[str]:
    """List src/ files outside the static reach of the two production entries."""
    sources = {path for path in runtime if path.startswith("src/")}
    if missing := ENTRY_FILES - sources:
        raise ValueError(f"Missing production entries: {', '.join(sorted(missing))}")

    expanded = {}
    for path in sources:
        initializers = {(parent / "__init__.py").as_posix() for parent in Path(path).parents}
        expanded[path] = runtime[path] | ((initializers & sources) - {path})
    return sources - _closure(ENTRY_FILES, expanded)


def render_markdown(runtime: Edges, type_checking: Edges) -> str:
    metrics = directory_metrics(runtime, type_checking)
    sources = {path for path in runtime if path.startswith("src/")}
    runtime_edge_count = sum(len(runtime[path]) for path in sources)
    type_edge_count = sum(len(type_checking[path]) for path in sources)
    lines = [
        "# Local ASR Service import graph baseline",
        "",
        f"{len(sources)} Python files in `src/`, {runtime_edge_count} runtime import edges, "
        f"and {type_edge_count} `TYPE_CHECKING` edges.",
        "",
        "| Source directory | Files | Fan-in | Fan-out | External files to check | "
        "`TYPE_CHECKING` edges |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for directory, counts in metrics.items():
        lines.append(
            f"| `{directory}/` | {counts['files']} | {counts['fan_in']} | {counts['fan_out']} | "
            f"{counts['external_files_to_check']} | {counts['type_checking_edges']} |"
        )

    lines.extend(
        [
            "",
            "## Consumers",
            "",
            "Counts are distinct Python files with an explicit import into each group, "
            "including `TYPE_CHECKING` imports.",
            "",
            "| Source group | " + " | ".join(f"`{area}/`" for area in CONSUMER_DIRS) + " |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    groups = {"All `src/`": sources}
    for directory, members in sorted(_source_groups(runtime).items()):
        groups[f"`{directory}/`"] = members
    for label, members in groups.items():
        counts = consumer_counts(runtime, type_checking, members)
        lines.append(
            f"| {label} | " + " | ".join(str(counts[area]) for area in CONSUMER_DIRS) + " |"
        )

    lines.extend(["", "## Unreachable from production entries", ""])
    lines.extend(f"- `{path}`" for path in sorted(unreachable_from_production(runtime)))
    return "\n".join(lines).rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Checkout to scan (defaults to the checkout containing this script)",
    )
    args = parser.parse_args()
    print(render_markdown(*build_graph(args.root.resolve())))


if __name__ == "__main__":
    main()
