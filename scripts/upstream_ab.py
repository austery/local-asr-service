"""Check upstream metadata and compare local ASR runtimes in isolated subprocesses."""

from __future__ import annotations

import argparse
import base64
import ctypes
import errno
import hashlib
import json
import math
import os
import platform
import random
import re
import resource
import shlex
import socket
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
import traceback
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from http import HTTPStatus
from importlib.metadata import distribution, distributions
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Literal, TypedDict, cast
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "agents"
MANIFEST = DATA / "model-manifest.json"
CLIPS = DATA / "upstream-ab-clips.json"
THRESHOLDS = DATA / "upstream-ab-thresholds.json"
DEFAULT_PORT = 50700
PACKAGE_MODELS = {
    "funasr": ("paraformer",),
    "mlx-audio": ("qwen3-asr",),
    "mlx": ("qwen3-asr",),
    "mlx-metal": ("qwen3-asr",),
}
MS_MODELS = {
    "paraformer": ("seaco", "vad", "punc", "speaker"),
}
MS_MODEL_KEYS = tuple(dict.fromkeys(key for keys in MS_MODELS.values() for key in keys))
ALIASES = (*MS_MODELS, *PACKAGE_MODELS["mlx-audio"])
MS_REVISION = "master"
FINAL_STAGE = 3
TAIL_GAP_SECONDS = 3.0
TAIL_REGRESSION_SECONDS = 1.0
SHA = re.compile(r"[0-9a-f]{40}", re.I)
SHA256 = re.compile(r"[0-9a-f]{64}", re.I)
REPO = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)
Fetch = Callable[[str], object]
Kind = Literal["ms", "hf", "pkg"]
Verdict = Literal["PASS", "REVIEW", "FAIL", "BASELINE_INVALID"]
SEVERITY: tuple[Verdict, ...] = ("PASS", "REVIEW", "FAIL", "BASELINE_INVALID")

VERSION = re.compile(
    r"v?(?:(\d+)!)?(\d+(?:\.\d+)*)"
    r"(?:[-_.]?(a|b|c|rc|alpha|beta|pre|preview)[-_.]?(\d+)?)?"
    r"(?:(?:-(\d+)|[-_.]?(post|rev|r)[-_.]?(\d+)?))?"
    r"(?:[-_.]?(dev)[-_.]?(\d+)?)?"
    r"(?:\+([a-z\d]+(?:[-_.][a-z\d]+)*))?",
    re.I | re.ASCII,
)
PRE_STAGE = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2, "pre": 2, "preview": 2}


class FileMetadata(TypedDict):
    path: str
    size: int
    sha256: str | None
    commit: str | None


class ModelFiles(TypedDict):
    modelscope_id: str
    files: list[FileMetadata]


class ModelManifest(TypedDict):
    recorded_at: str
    source_revision: str
    models: dict[str, ModelFiles]


class FileChange(TypedDict):
    path: str
    change: Literal["added", "removed", "changed"]
    classification: Literal["weights/config", "docs-only"]
    baseline: FileMetadata | None
    upstream: FileMetadata | None


class ClipEntry(TypedDict):
    file: str
    sha256: str
    duration_seconds: float
    purpose: str


@dataclass(frozen=True)
class Clip:
    file: str
    path: str
    sha256: str
    duration_seconds: float
    language: str


@dataclass(frozen=True)
class Candidate:
    kind: Kind
    name: str
    revision: str


@dataclass(frozen=True)
class Thresholds:
    cer_change: float
    rtf_ratio: float
    rss_ratio: float
    timestamp_tolerance_seconds: float
    load_ratio: float = 2.0
    load_abs_increase_s: float = 2.0


@dataclass
class Decision:
    verdict: Verdict = "PASS"
    reasons: list[str] = field(default_factory=list)


@dataclass
class Structure:
    segments: int = 0
    speakers: int = 0
    tail_gap_seconds: float | None = None
    problems: list[str] = field(default_factory=list)


@dataclass
class ClipResult:
    seconds: float
    rtf: float
    output: dict[str, object]


@dataclass
class RunnerResult:
    loaded: bool = False
    load_seconds: float | None = None
    peak_rss_bytes: int | None = None
    error: str | None = None
    packages: dict[str, str] = field(default_factory=dict)
    snapshots: dict[str, dict[str, str]] = field(default_factory=dict)
    clips: dict[str, ClipResult] = field(default_factory=dict)
    python: str | None = None
    proof: dict[str, object] | None = None


@dataclass(frozen=True)
class ModelRun:
    alias: str
    clips: list[Clip]
    repositories: dict[str, str]
    hf_revision: str | None = None
    proof_packages: tuple[str, ...] = ()


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def modelscope_manifest_files(files: list[FileMetadata]) -> list[FileMetadata]:
    return [row for row in files if Path(row["path"]).name != ".gitattributes"]


def generate_manifest(provenance: Path) -> ModelManifest:
    data = cast(dict[str, object], read_json(provenance))
    models = cast(dict[str, dict[str, object]], data["models"])
    return {
        "recorded_at": str(data["collected_at_utc"]),
        "source_revision": MS_REVISION,
        "models": {
            key: {
                "modelscope_id": str(models[key]["modelscope_id"]),
                "files": modelscope_manifest_files(
                    [
                        {
                            "path": str(row["path"]),
                            "size": int(cast(int, row["size"])),
                            "sha256": cast(str, row["sha256"]),
                            "commit": cast(str | None, row["modelscope_file_commit"]),
                        }
                        for row in cast(list[dict[str, object]], models[key]["files"])
                    ]
                ),
            }
            for key in MS_MODEL_KEYS
        },
    }


def docs_only(path: str) -> bool:
    file = Path(path.lower())
    return (
        file.name.startswith(("readme", "license"))
        or file.name in {".gitattributes", ".gitignore"}
        or file.suffix
        in {
            ".md",
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".svg",
            ".webp",
            ".wav",
            ".mp3",
            ".flac",
            ".ogg",
        }
        or file.parent.name in {"example", "examples"}
    )


def diff_manifest(baseline: list[FileMetadata], upstream: list[FileMetadata]) -> list[FileChange]:
    old = {row["path"]: row for row in baseline}
    new = {row["path"]: row for row in upstream}
    changes: list[FileChange] = []
    for path in sorted(old.keys() | new.keys()):
        before, after = old.get(path), new.get(path)
        change: Literal["added", "removed", "changed"]
        if before is None:
            change = "added"
        elif after is None:
            change = "removed"
        elif any(
            before[key] is not None and after[key] is not None and before[key] != after[key]
            for key in ("size", "sha256", "commit")
        ):
            change = "changed"
        else:
            continue
        changes.append(
            {
                "path": path,
                "change": change,
                "baseline": before,
                "upstream": after,
                "classification": "docs-only" if docs_only(path) else "weights/config",
            }
        )
    return changes


def registry_pins(registry: ModuleType | SimpleNamespace) -> dict[str, str]:
    return dict(registry._MODEL_REVISIONS)


def locked_version(lock: Path, name: str) -> str:
    with lock.open("rb") as stream:
        packages = tomllib.load(stream)["package"]
    versions = {row["version"] for row in packages if row["name"] == name}
    if len(versions) != 1:
        raise ValueError(f"Expected one locked version for {name}, found {sorted(versions)}")
    return versions.pop()


def version_key(version: str) -> tuple:
    """Order normal PEP 440 forms without depending on packaging."""
    match = VERSION.fullmatch(version.strip().lower())
    if match is None:
        raise ValueError(f"Unsupported release version: {version}")
    epoch, release, pre, pre_number, post_hyphen, post, post_number, dev, dev_number, local = (
        match.groups()
    )
    components = [int(part) for part in release.split(".")]
    while components and components[-1] == 0:
        components.pop()
    has_post = post_hyphen is not None or post is not None
    if pre:
        pre_stage = PRE_STAGE[pre]
    else:
        pre_stage = -1 if dev and not has_post else FINAL_STAGE
    return (
        int(epoch or 0),
        tuple(components),
        pre_stage,
        int(pre_number or 0),
        int(post_hyphen or post_number or 0) if has_post else -1,
        int(dev_number or 0) if dev else math.inf,
        tuple((1, int(part)) if part.isdigit() else (0, part) for part in re.split(r"[-_.]", local))
        if local
        else (),
    )


def fetch_json(url: str) -> object:
    request = Request(
        url, headers={"Accept": "application/json", "User-Agent": "local-asr-upstream-ab/1"}
    )
    with urlopen(request, timeout=20) as response:
        return json.load(response)


def ms_files(fetch: Fetch, repo: str, revision: str) -> list[FileMetadata]:
    query = urlencode({"Revision": revision, "Recursive": "True"})
    url = f"https://modelscope.cn/api/v1/models/{quote(repo, safe='/')}/repo/files?{query}"
    reply = cast(dict[str, object], fetch(url))
    if reply.get("Code") != HTTPStatus.OK:
        raise ValueError(f"ModelScope metadata error (code {reply.get('Code')})")
    data = cast(dict[str, list[dict[str, object]]], reply["Data"])
    rows: list[FileMetadata] = []
    for row in data["Files"]:
        if row["Type"] != "blob":
            continue
        path, size = row["Path"], row["Size"]
        if not isinstance(path, str) or type(size) is not int or size < 0:
            raise ValueError("Invalid ModelScope file path or size")
        sha, commit = row.get("Sha256"), row.get("Revision")
        rows.append(
            {
                "path": path,
                "size": size,
                "sha256": sha.lower() if isinstance(sha, str) and SHA256.fullmatch(sha) else None,
                "commit": commit.lower() if isinstance(commit, str) and commit else None,
            }
        )
    if not rows or len({r["path"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate ModelScope file list")
    return rows


def check_ms(fetch: Fetch, key: str, model: ModelFiles, revision: str) -> dict[str, object]:
    files = modelscope_manifest_files(ms_files(fetch, model["modelscope_id"], revision))
    changes = diff_manifest(modelscope_manifest_files(model["files"]), files)
    unknown_hashes = [row["path"] for row in files if row["sha256"] is None]
    if any(change["classification"] == "weights/config" for change in changes):
        return {
            "status": "candidate",
            "spec": f"ms:{key}@{revision}",
            "changes": changes,
            "unavailable_sha256": unknown_hashes,
        }
    return {
        "status": "docs-only" if changes else "unchanged",
        "changes": changes,
        "unavailable_sha256": unknown_hashes,
    }


def check_hf(fetch: Fetch, repo: str, pin: str) -> dict[str, object]:
    url = f"https://huggingface.co/api/models/{quote(repo, safe='/')}/revision/main"
    data = cast(dict[str, object], fetch(url))
    commit = data["sha"]
    if not isinstance(commit, str) or not SHA.fullmatch(commit):
        raise ValueError("HF API did not return a full main commit")
    row: dict[str, object] = {
        "pin": pin,
        "main": commit,
        "main_commit_date": data.get("lastModified"),
    }
    if pin.lower() != commit.lower():
        row.update(status="candidate", spec=f"hf:{repo}@{commit}")
    else:
        row["status"] = "unchanged"
    return row


def check_package(fetch: Fetch, lock: Path, name: str) -> dict[str, object]:
    locked = locked_version(lock, name)
    data = cast(
        dict[str, dict[str, list[dict[str, object]]]], fetch(f"https://pypi.org/pypi/{name}/json")
    )
    releases = data["releases"]
    latest = max(
        (
            version
            for version, files in releases.items()
            if any(not file["yanked"] for file in files)
        ),
        key=version_key,
    )
    row: dict[str, object] = {"locked": locked, "latest_non_yanked": latest}
    if version_key(latest) > version_key(locked):
        row.update(status="candidate", spec=f"pkg:{name}=={latest}")
    else:
        row["status"] = "unchanged" if version_key(latest) == version_key(locked) else "lock-ahead"
    return row


def check_item(
    kind: Kind, name: str, inspect: Callable[[], dict[str, object]]
) -> dict[str, object]:
    try:
        return {"kind": kind, "name": name, **inspect()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {
            "kind": kind,
            "name": name,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }


def check_upstream(
    manifest: ModelManifest, pins: dict[str, str], lock: Path, fetch: Fetch
) -> list[dict[str, object]]:
    rows = [
        check_item("ms", key, partial(check_ms, fetch, key, model, manifest["source_revision"]))
        for key, model in manifest["models"].items()
        if key in MS_MODEL_KEYS
    ]
    rows.extend(
        check_item("hf", repo, partial(check_hf, fetch, repo, pin)) for repo, pin in pins.items()
    )
    rows.extend(
        check_item("pkg", name, partial(check_package, fetch, lock, name))
        for name in PACKAGE_MODELS
    )
    return rows


def check_markdown(rows: list[dict[str, object]]) -> str:
    lines = ["# Upstream changes", ""]
    for row in rows:
        line = f"- `{row['kind']}:{row['name']}` **{row['status']}**"
        if "spec" in row:
            line += f" · `ab --candidate {shlex.quote(str(row['spec']))}`"
        for key in ("pin", "main", "main_commit_date", "locked", "latest_non_yanked", "error"):
            if row.get(key):
                line += f" · {key} `{row[key]}`"
        lines.append(line)
        for change in cast(list[FileChange], row.get("changes", [])):
            lines.append(f"  - {change['change']} `{change['path']}` ({change['classification']})")
    return "\n".join(lines) + "\n"


def parse_candidate(spec: str, models: dict[str, ModelFiles]) -> Candidate:
    kind, _, target = spec.partition(":")
    if kind == "pkg":
        name, _, version = target.partition("==")
        if name in PACKAGE_MODELS and VERSION.fullmatch(version):
            return Candidate("pkg", name, version)
    if kind == "ms":
        name, separator, revision = target.partition("@")
        if not separator:
            revision = MS_REVISION
        matches = [
            key for key, model in models.items()
            if key in MS_MODEL_KEYS and name in {key, model["modelscope_id"]}
        ]
        if (
            matches
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", revision)
            and not SHA.fullmatch(revision)
        ):
            return Candidate("ms", matches[0], revision)
    if kind == "hf":
        name, _, revision = target.partition("@")
        if (
            REPO.fullmatch(name)
            and not {".", ".."}.intersection(name.split("/"))
            and SHA.fullmatch(revision)
        ):
            return Candidate("hf", name, revision.lower())
    raise ValueError(f"Invalid candidate {spec!r}. See ab --help for supported forms.")


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_clips(entries: list[ClipEntry], directories: list[Path], only: list[str]) -> list[Clip]:
    names = {entry["file"] for entry in entries}
    if not entries or len(names) != len(entries):
        raise ValueError("Expected a nonempty clip manifest with unique file names")
    if unknown := sorted(set(only) - names):
        raise ValueError(f"Unknown clips: {', '.join(unknown)}")
    verified: list[Clip] = []
    errors: list[str] = []
    for entry in entries:
        name, duration = entry["file"], entry["duration_seconds"]
        if only and name not in only:
            continue
        if (
            not re.fullmatch(r"(?:zh|en)-[\w.-]+\.wav", name)
            or not math.isfinite(duration)
            or duration <= 0
        ):
            raise ValueError(f"Invalid clip name or duration for {name!r}")
        matches = [directory / name for directory in directories if (directory / name).is_file()]
        if not matches:
            errors.append(f"Missing clip: {name}")
            continue
        path = matches[0].resolve()
        if sha256_file(path) != entry["sha256"]:
            errors.append(f"SHA-256 mismatch: {path}")
            continue
        verified.append(Clip(name, str(path), entry["sha256"], duration, name.split("-")[0]))
    if errors:
        raise ValueError("\n".join(errors))
    return verified


def edit_distance(left: Sequence[str], right: Sequence[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def text_change(baseline: str, candidate: str) -> dict[str, float]:
    def words(text: str) -> list[str]:
        return "".join(
            c for c in text.lower() if not unicodedata.category(c).startswith("P")
        ).split()

    left_words, right_words = words(baseline), words(candidate)
    left_chars, right_chars = "".join(left_words), "".join(right_words)
    return {
        "cer_change": edit_distance(left_chars, right_chars) / max(1, len(left_chars)),
        "wer_change": edit_distance(left_words, right_words) / max(1, len(left_words)),
    }


def valid_interval(start: object, end: object, limit: float, previous_start: float) -> bool:
    return (
        type(start) in (int, float)
        and type(end) in (int, float)
        and previous_start <= start <= end <= limit
    )


def inspect_structure(
    output: dict[str, object],
    duration: float,
    timestamps: bool,
    speakers: bool,
    tolerance: float,
) -> Structure:
    result = Structure()
    text = output.get("text")
    if not isinstance(text, str):
        result.problems.append("missing or invalid text")
    segments = output.get("segments")
    if not isinstance(segments, list) or not segments:
        if timestamps or speakers or segments not in (None, []):
            result.problems.append("missing or invalid segments")
        return result
    result.segments = len(segments)
    labels: set[str] = set()
    previous_start = 0.0
    last_end: float | None = None
    for index, segment in enumerate(segments, 1):
        if not isinstance(segment, dict):
            result.problems.append(f"segment {index}: invalid segment")
            continue
        start, end, label = segment.get("start"), segment.get("end"), segment.get("speaker")
        if timestamps or "start" in segment or "end" in segment:
            if not valid_interval(start, end, duration + tolerance, previous_start):
                result.problems.append(f"segment {index}: missing or invalid timestamps")
            else:
                previous_start = float(start)
                last_end = max(last_end or 0.0, float(end))
        if isinstance(label, str) and label.strip():
            labels.add(label)
        elif speakers:
            result.problems.append(f"segment {index}: missing speaker")
    result.speakers = len(labels)
    result.tail_gap_seconds = None if last_end is None else duration - last_end
    return result


def threshold_decision(
    baseline: Structure,
    candidate: Structure,
    changes: dict[str, float],
    ratios: dict[str, float] | None,
    thresholds: Thresholds,
) -> Decision:
    if baseline.problems:
        return Decision("BASELINE_INVALID", baseline.problems)
    if candidate.problems:
        return Decision("FAIL", candidate.problems)
    reasons = []
    if changes["cer_change"] > thresholds.cer_change:
        reasons.append(
            f"CER change {changes['cer_change']:.2%} exceeds {thresholds.cer_change:.2%}"
        )
    if baseline.speakers != candidate.speakers:
        reasons.append(f"speaker count changed from {baseline.speakers} to {candidate.speakers}")
    performance = (("rtf_ratio", thresholds.rtf_ratio), ("rss_ratio", thresholds.rss_ratio))
    if ratios is not None:
        for name, limit in performance:
            if ratios[name] > limit:
                reasons.append(f"{name} {ratios[name]:.3f} exceeds {limit:.3f}")
    return Decision("REVIEW", reasons) if reasons else Decision()


def select_models(
    candidates: list[Candidate],
    requested: list[str],
    manifest: ModelManifest,
    clips: list[Clip],
) -> list[ModelRun]:
    from src.core.model_registry import lookup

    repo_to_alias = {lookup(alias).model_id: alias for alias in PACKAGE_MODELS["mlx-audio"]}
    affected: dict[Candidate, tuple[str, ...]] = {}
    for candidate in candidates:
        if candidate.kind == "ms":
            aliases = tuple(alias for alias, keys in MS_MODELS.items() if candidate.name in keys)
        elif candidate.kind == "hf":
            alias = repo_to_alias.get(candidate.name)
            aliases = (alias,) if alias else ()
        else:
            aliases = PACKAGE_MODELS[candidate.name]
        if not aliases:
            raise ValueError(f"No supported model uses {candidate.name}")
        affected[candidate] = aliases

    selected = requested or [
        alias for alias in ALIASES if any(alias in v for v in affected.values())
    ]
    for candidate, aliases in affected.items():
        if set(selected).isdisjoint(aliases):
            raise ValueError(f"--models excludes every model affected by {candidate.name}")

    runs = []
    for alias in dict.fromkeys(selected):
        repositories = {
            manifest["models"][key]["modelscope_id"]: "ms" for key in MS_MODELS.get(alias, ())
        }
        model_id = lookup(alias).model_id
        if not repositories:
            repositories[model_id] = "hf"
        revision = next(
            (c.revision for c in candidates if c.kind == "hf" and c.name == model_id), None
        )
        runs.append(ModelRun(alias, clips, repositories, revision))
    return runs


def ensure_service_stopped(ports: Sequence[int]) -> None:
    for port in dict.fromkeys(ports):
        try:
            connection = socket.create_connection(("127.0.0.1", port), timeout=1)
        except OSError as exc:
            if exc.errno != errno.ECONNREFUSED:
                raise RuntimeError(
                    f"Cannot establish that 127.0.0.1:{port} is idle: {exc}"
                ) from exc
        else:
            connection.close()
            raise RuntimeError(
                f"A service is listening on 127.0.0.1:{port}. Stop it before the A/B."
            )


def primary_checkout() -> Path:
    git_directory = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=ROOT,
        text=True,
    ).strip()
    return Path(git_directory).parent


def configured_port(python: Path, checkout: Path) -> int:
    # Use the same config and dotenv precedence as the service in this checkout.
    value = subprocess.check_output(
        [
            str(python),
            "-IB",
            "-c",
            "import sys; sys.path.insert(0, '.'); from src.config import PORT; print(PORT)",
        ],
        cwd=checkout,
        text=True,
    )
    port = int(value)
    if not 0 < port < 2**16:
        raise ValueError(f"Invalid configured service port: {port}")
    return port


@dataclass(frozen=True)
class CacheRoots:
    ms: Path
    hf: Path

    def model(self, kind: str, repo: str) -> Path:
        if kind == "ms":
            return self.ms / "models" / repo.replace(".", "___")
        return self.hf / f"models--{repo.replace('/', '--')}"


def cache_locations(runs: list[ModelRun], home: Path) -> dict[str, Path]:
    main = CacheRoots(home / ".cache/modelscope/hub", home / ".cache/huggingface/hub")
    return {
        repo: main.model(kind, repo)
        for run in runs
        if run.clips
        for repo, kind in run.repositories.items()
    }


def tree_paths(root: Path) -> list[Path]:
    paths = [root]
    if not root.is_symlink() and root.is_dir():
        for child in sorted(root.iterdir()):
            paths.extend(tree_paths(child))
    return paths


def cache_inventory(locations: dict[str, Path]) -> dict[str, object]:
    inventory: dict[str, object] = {}
    for repo, root in locations.items():
        entries: list[dict[str, object]] = []
        for path in tree_paths(root):
            try:
                info = path.lstat()
            except FileNotFoundError:
                entries.append({"path": str(path), "missing": True})
                continue
            entry: dict[str, object] = {
                "path": str(path),
                "size": info.st_size,
                "mtime_ns": info.st_mtime_ns,
            }
            if stat.S_ISLNK(info.st_mode):
                entry["link"] = os.readlink(path)
            entries.append(entry)
        inventory[repo] = entries
    return inventory


def validate_tree(root: Path) -> list[Path]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Missing model directory or model root is a symlink: {root}")
    root = root.resolve()
    paths = tree_paths(root)
    for path in paths:
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            # HF snapshots point to sibling blobs using relative links.
            if Path(os.readlink(path)).is_absolute() or not path.resolve().is_relative_to(root):
                raise ValueError(f"Model cache link escapes its tree: {path}")
            if not path.is_file():
                raise ValueError(f"Model cache link has no regular file target: {path}")
        elif not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            raise ValueError(f"Unsupported cache entry: {path}")
    return paths


def clone_tree(source: Path, target: Path) -> None:
    if sys.platform != "darwin":
        raise RuntimeError("Model cache cloning requires macOS APFS clonefile support")
    paths = validate_tree(source)
    source = source.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    # macOS cp -c silently copies across volumes. clonefile fails instead.
    clonefile = ctypes.CDLL(None, use_errno=True).clonefile
    clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    clonefile.restype = ctypes.c_int
    for src in paths:
        dst = target / src.relative_to(source)
        if src.is_symlink():
            dst.symlink_to(os.readlink(src))
        elif src.is_dir():
            dst.mkdir()
        elif clonefile(os.fsencode(src), os.fsencode(dst), 0) != 0:
            reason = os.strerror(ctypes.get_errno())
            raise OSError(
                f"APFS clone failed for {src} -> {dst}: {reason}. Use an output volume that supports cloning."
            )
    validate_tree(target)


@dataclass(frozen=True)
class Side:
    work: Path
    records: Path
    python: Path

    @property
    def cache(self) -> CacheRoots:
        return CacheRoots(self.work / "modelscope", self.work / "hf" / "hub")

    def environment(self, *, offline: bool) -> dict[str, str]:
        env = os.environ.copy()
        home = self.work / "home"
        temp = self.work / "tmp"
        for path in (home, temp, self.cache.ms, self.cache.hf):
            path.mkdir(parents=True, exist_ok=True)
        env.update(
            {
                "HOME": str(home),
                "TMPDIR": str(temp),
                "XDG_CACHE_HOME": str(self.work / "xdg-cache"),
                "XDG_CONFIG_HOME": str(self.work / "xdg-config"),
                "XDG_DATA_HOME": str(self.work / "xdg-data"),
                "MODELSCOPE_CACHE": str(self.cache.ms),
                "MODELSCOPE_INDEX_FILE": "ast_indexer",
                "MODELSCOPE_PLUGINS_FILE": str(self.cache.ms / "plugins"),
                "HF_HOME": str(self.cache.hf.parent),
                "HF_HUB_CACHE": str(self.cache.hf),
                "HUGGINGFACE_HUB_CACHE": str(self.cache.hf),
                "HF_ASSETS_CACHE": str(self.cache.hf.parent / "assets"),
                "HF_XET_CACHE": str(self.cache.hf.parent / "xet"),
                "HF_MODULES_CACHE": str(self.cache.hf.parent / "modules"),
                "HF_TOKEN_PATH": str(self.cache.hf.parent / "token"),
                "HF_HUB_OFFLINE": "1" if offline else "0",
                "TRANSFORMERS_OFFLINE": "1" if offline else "0",
                "TRANSFORMERS_CACHE": str(self.cache.hf),
                "TORCH_HOME": str(self.work / "torch"),
                "TORCH_EXTENSIONS_DIR": str(self.work / "torch-extensions"),
                "TRITON_CACHE_DIR": str(self.work / "triton"),
                "UV_CACHE_DIR": str(self.work / "uv-cache"),
                "UV_LINK_MODE": "copy",
                "PYTHONPATH": str(ROOT),
                "PYTHONHASHSEED": "0",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
            }
        )
        env.pop("PYTHONHOME", None)
        env.pop("__PYVENV_LAUNCHER__", None)
        return env


def overridden_requirements(requirements: str, overrides: dict[str, str]) -> str:
    replaced: set[str] = set()
    lines = []
    for line in requirements.splitlines():
        match = re.match(r"^([a-z0-9-]+)(?:\[[^\]]+\])?==([^;\s]+)", line)
        if match and (name := match[1]) in overrides:
            start, end = match.span(2)
            line = line[:start] + overrides[name] + line[end:]
            replaced.add(name)
        lines.append(line)
    if missing := overrides.keys() - replaced:
        raise ValueError(f"No exported requirement for {', '.join(sorted(missing))}")
    return "\n".join(lines) + "\n"


def build_venv(side: Side, baseline_python: Path, overrides: dict[str, str]) -> Side:
    log_path = side.records / "packages.log"
    env = side.environment(offline=False)
    venv = side.work / "venv"
    requirements = side.work / "requirements.txt"
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            ["uv", "venv", "--no-python-downloads", "--python", str(baseline_python), str(venv)],
            cwd=side.work,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
        export = subprocess.run(
            ["uv", "export", "--frozen", "--no-hashes", "--no-emit-project", "--no-dev"],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            check=True,
        )
        requirements.write_text(overridden_requirements(export.stdout, overrides), encoding="utf-8")
        python = venv / "bin" / "python"
        subprocess.run(
            ["uv", "pip", "install", "--python", str(python), "-r", str(requirements)],
            cwd=side.work,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return Side(side.work, side.records, python)


class Download(TypedDict):
    kind: Literal["ms", "hf"]
    repo: str
    revision: str


def runtime_cache() -> CacheRoots:
    work = Path.cwd()
    cache = CacheRoots(work / "modelscope", work / "hf" / "hub")
    for name, path in (("MODELSCOPE_CACHE", cache.ms), ("HF_HUB_CACHE", cache.hf)):
        if os.environ.get(name) != str(path) or path.resolve(strict=True) != path:
            raise ValueError(f"{name} must be inside the isolated runner directory")
    return cache


def prepare_downloads(downloads: list[Download]) -> None:
    cache = runtime_cache()
    for download in downloads:
        repo, revision = download["repo"], download["revision"]
        if download["kind"] == "ms":
            from modelscope.hub.snapshot_download import snapshot_download as ms_snapshot

            directory = ms_snapshot(repo, revision=revision, cache_dir=cache.ms / "models")
        else:
            from huggingface_hub import snapshot_download as hf_snapshot

            directory = hf_snapshot(repo, revision=revision, cache_dir=cache.hf)
        root = cache.model(download["kind"], repo)
        path = Path(directory).resolve(strict=True)
        if download["kind"] == "hf" and path != root / "snapshots" / revision:
            raise ValueError(f"HF returned an unexpected snapshot for {repo}: {path}")
        if download["kind"] == "ms" and path != root:
            raise ValueError(f"ModelScope returned an unexpected directory for {repo}: {path}")
        validate_tree(root)


def run_child(side: Side, phase: str, request: Path, log_path: Path, *, offline: bool) -> int:
    with log_path.open("w", encoding="utf-8") as log:
        return subprocess.run(
            [str(side.python), "-sB", str(Path(__file__).resolve()), phase, str(request)],
            cwd=side.work,
            env=side.environment(offline=offline),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def stage_caches(side: Side, locations: dict[str, Path], overrides: list[Download]) -> None:
    fresh = {row["repo"] for row in overrides if row["kind"] == "ms"}
    for repo, source in locations.items():
        kind = "hf" if source.name.startswith("models--") else "ms"
        if repo not in fresh:
            clone_tree(source, side.cache.model(kind, repo))
    if overrides:
        request = side.work / "downloads.json"
        write_json(request, overrides)
        log = side.records / "downloads.log"
        if run_child(side, "_download", request, log, offline=False):
            raise RuntimeError(f"Model snapshot download failed. See {log}")


def offline_snapshots(run: ModelRun) -> dict[str, Path]:
    """Keep the engine's alias and load path. Restrict its hub calls to the staged model."""
    resolved: dict[str, Path] = {}
    cache = runtime_cache()

    def remember(repo: str, kind: str, loaded: str) -> str:
        path = Path(loaded).resolve(strict=True)
        root = cache.model(kind, repo)
        if root.resolve(strict=True) != root or not path.is_relative_to(root):
            raise ValueError(f"Resolved model outside the isolated cache: {path}")
        resolved[repo] = path
        return loaded

    if run.alias in MS_MODELS:
        from importlib import import_module

        hub = import_module("modelscope.hub.snapshot_download")
        original_ms = hub.snapshot_download

        def ms_snapshot(repo: str, **kwargs: object) -> str:
            if run.repositories.get(repo) != "ms":
                raise ValueError(f"Unexpected ModelScope model: {repo}")
            kwargs.update(cache_dir=cache.ms / "models", local_files_only=True)
            return remember(repo, "ms", original_ms(repo, **kwargs))

        hub.snapshot_download = ms_snapshot
    else:
        import huggingface_hub

        original_hf = huggingface_hub.snapshot_download

        def hf_snapshot(repo_id: str, **kwargs: object) -> str:
            if run.repositories.get(repo_id) != "hf":
                raise ValueError(f"Unexpected Hugging Face model: {repo_id}")
            kwargs.update(cache_dir=cache.hf, local_files_only=True)
            if run.hf_revision:
                kwargs["revision"] = run.hf_revision
            loaded = remember(repo_id, "hf", original_hf(repo_id, **kwargs))
            expected = cache.model("hf", repo_id) / "snapshots" / (run.hf_revision or "main")
            if run.hf_revision and resolved[repo_id] != expected:
                raise ValueError(f"Loaded Hugging Face snapshot does not match {run.hf_revision}")
            return loaded

        huggingface_hub.snapshot_download = hf_snapshot
    return resolved


def seed_runtime(alias: str) -> Callable[[], None]:
    random.seed(0)
    if alias in MS_MODELS:
        import numpy
        import torch

        if not torch.backends.mps.is_available():
            raise RuntimeError("FunASR A/B requires PyTorch MPS")
        numpy.random.seed(0)
        torch.manual_seed(0)
        return torch.mps.synchronize

    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    mx.random.seed(0)
    return mx.synchronize


def snapshot_hashes(run: ModelRun, resolved: dict[str, Path]) -> dict[str, dict[str, str]]:
    cache = runtime_cache()
    for repo in resolved:
        validate_tree(cache.model(run.repositories[repo], repo))
    return {
        str(directory): {
            path.relative_to(directory).as_posix(): sha256_file(path)
            for path in tree_paths(directory)
            if path.is_file()
        }
        for directory in resolved.values()
    }


def package_proof(name: str) -> dict[str, object]:
    installed = distribution(name)
    spec = find_spec(name.replace("-", "_"))
    origin = Path(spec.origin).resolve() if spec and spec.origin else None
    prefix = Path(sys.prefix).resolve()
    changed = []
    verified_import = False
    checked = 0
    for entry in installed.files or []:
        if entry.hash is None:
            continue
        checked += 1
        file = Path(entry.locate()).resolve()
        if not file.is_relative_to(prefix):
            changed.append(str(entry))
            continue
        verified_import |= file == origin
        try:
            with file.open("rb") as stream:
                digest = hashlib.file_digest(stream, entry.hash.mode).digest()
            actual = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
        except OSError:
            actual = ""
        if actual != entry.hash.value:
            changed.append(str(entry))
    return dict(version=installed.version, imported_from=str(origin), prefix=str(prefix),
                own_environment=bool(verified_import and origin and origin.is_relative_to(prefix)),
                files=checked, changed_files=changed)


def run_engine(model: ModelRun, record: Path) -> int:
    from src.core.factory import create_engine_for_spec
    from src.core.model_registry import lookup

    result = RunnerResult(packages={d.metadata["Name"]: d.version for d in distributions()},
                          python=platform.python_version())
    try:
        if model.proof_packages:
            proofs = {name: package_proof(name) for name in model.proof_packages}
            result.proof = next(iter(proofs.values())) if len(proofs) == 1 else proofs
            checkpoint_runner(record, result)
        for clip in model.clips:
            if sha256_file(Path(clip.path)) != clip.sha256:
                raise ValueError(f"SHA-256 changed since preflight: {clip.file}")
        resolved = offline_snapshots(model)
        synchronize = seed_runtime(model.alias)
        engine = create_engine_for_spec(lookup(model.alias))
        started = time.perf_counter()
        engine.load()
        synchronize()
        result.load_seconds = time.perf_counter() - started
        result.loaded = True
        if resolved.keys() != model.repositories.keys():
            raise ValueError(
                f"Expected to resolve {sorted(model.repositories)}, got {sorted(resolved)}"
            )
        checkpoint_runner(record, result)

        def transcribe(clip: Clip) -> dict[str, object]:
            output = engine.transcribe_file(clip.path, language=clip.language, output_format="json")
            synchronize()
            if not isinstance(output, dict):
                raise ValueError(f"{clip.file} did not return a JSON object")
            return output

        transcribe(model.clips[0])
        for clip in model.clips:
            started = time.perf_counter()
            output = transcribe(clip)
            seconds = time.perf_counter() - started
            # Validate raw JSON before adding it to the checkpoint.
            json.dumps(output, allow_nan=False)
            result.clips[clip.file] = ClipResult(seconds, seconds / clip.duration_seconds, output)
            # Capture inference peak before streaming model files to compute hashes.
            result.peak_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            checkpoint_runner(record, result)
        result.snapshots = snapshot_hashes(model, resolved)
    except Exception as exc:
        traceback.print_exc()
        result.error = f"{type(exc).__name__}: {exc}"
    checkpoint_runner(record, result)
    return int(result.error is not None)


def checkpoint_runner(record: Path, result: RunnerResult) -> None:
    temporary = record.with_suffix(".tmp")
    write_json(temporary, asdict(result))
    temporary.replace(record)


def execute_model(side: Side, run: ModelRun) -> RunnerResult:
    directory = side.records / run.alias
    directory.mkdir()
    request, record, log = (directory / name for name in ("input.json", "raw.json", "runner.log"))
    write_json(request, asdict(run))
    code = run_child(side, "_run", request, log, offline=True)
    if not record.exists():
        return RunnerResult(error=f"Runner exited with code {code}. See {log}")
    data = cast(dict[str, object], read_json(record))
    clips = cast(dict[str, dict[str, object]], data.pop("clips"))
    result = RunnerResult(**data, clips={key: ClipResult(**value) for key, value in clips.items()})
    if code and result.error is None:
        result.error = f"Runner exited with code {code}. See {log}"
    return result


def clip_comparison(  # noqa: PLR0913
    item: Clip,
    run: ModelRun,
    base: RunnerResult,
    candidate: RunnerResult,
    thresholds: Thresholds,
    *, accuracy_only: bool = False,
) -> dict[str, object]:
    from src.core.model_registry import lookup

    capability = lookup(run.alias).capabilities
    old, new = base.clips[item.file], candidate.clips[item.file]
    structures = [
        inspect_structure(
            record.output,
            item.duration_seconds,
            capability.timestamp,
            capability.diarization,
            thresholds.timestamp_tolerance_seconds,
        )
        for record in (old, new)
    ]
    changes = text_change(str(old.output.get("text", "")), str(new.output.get("text", "")))
    ratios = None if accuracy_only else {
        "rtf_ratio": new.rtf / old.rtf,
        "rss_ratio": cast(int, candidate.peak_rss_bytes) / cast(int, base.peak_rss_bytes),
    }
    old_tail, new_tail = (shape.tail_gap_seconds for shape in structures)
    tail_regression = (
        old_tail is not None
        and new_tail is not None
        and new_tail > TAIL_GAP_SECONDS
        and new_tail - old_tail > TAIL_REGRESSION_SECONDS
    )
    decision = threshold_decision(*structures, changes, ratios, thresholds)
    return {
        "clip": item.file,
        **asdict(decision),
        **changes,
        **(ratios or {}),
        "baseline_rtf": old.rtf,
        "candidate_rtf": new.rtf,
        "baseline_structure": asdict(structures[0]),
        "candidate_structure": asdict(structures[1]),
        "possible_tail_loss": tail_regression,
    }


def runner_problem(
    result: RunnerResult, run: ModelRun, side: str, *, accuracy_only: bool = False
) -> list[str]:
    if result.error or not result.loaded or (not accuracy_only and not result.peak_rss_bytes):
        return [f"{side}: {result.error or 'runner did not complete'}"]
    return [
        f"{side}: missing or invalid timing for {clip.file}"
        for clip in run.clips
        if clip.file not in result.clips or (not accuracy_only and result.clips[clip.file].rtf <= 0)
    ]


def worst(verdicts: Sequence[Verdict]) -> Verdict:
    return max(verdicts, key=SEVERITY.index, default="PASS")


def runner_summary(result: RunnerResult) -> dict[str, object]:
    return {
        "loaded": result.loaded,
        "load_seconds": result.load_seconds,
        "peak_rss_bytes": result.peak_rss_bytes,
        "error": result.error,
        "snapshots": list(result.snapshots),
    }


def load_review_reason(
    baseline: float | None, candidate: float | None, thresholds: Thresholds
) -> str | None:
    if candidate is None:
        return None
    # With a missing or zero baseline, use the candidate time as the upper bound on the increase.
    increase = candidate - (baseline or 0.0)
    if increase <= thresholds.load_abs_increase_s:
        return None
    if baseline is None or baseline == 0:
        baseline_time = "unavailable" if baseline is None else f"{baseline:.3f} s"
        increase_label = "possible increase" if baseline is None else "increase"
        return (
            f"Model load: baseline {baseline_time}, candidate {candidate:.3f} s, "
            f"ratio unavailable, {increase_label} {increase:.3f} s"
        )
    ratio = candidate / baseline
    if ratio > thresholds.load_ratio:
        return (
            f"Model load: baseline {baseline:.3f} s, candidate {candidate:.3f} s, "
            f"ratio {ratio:.3f}×, increase {increase:.3f} s"
        )
    return None


def model_comparison(  # noqa: PLR0913
    run: ModelRun,
    all_clips: list[Clip],
    baseline: RunnerResult,
    candidate: RunnerResult,
    thresholds: Thresholds,
    *, accuracy_only: bool = False,
) -> dict[str, object]:
    skipped = [
        {"clip": clip.file, "reason": "Clip was not selected for this model"}
        for clip in all_clips
        if clip not in run.clips
    ]
    rows: list[dict[str, object]] = []
    row: dict[str, object] = {"model": run.alias, "skipped": skipped, "clips": rows}
    row.update(baseline=runner_summary(baseline), candidate=runner_summary(candidate))
    if not run.clips:
        return {**row, **asdict(Decision("REVIEW", ["No compatible clips were run"]))}

    base_issues = runner_problem(baseline, run, "baseline", accuracy_only=accuracy_only)
    candidate_issues = runner_problem(candidate, run, "candidate", accuracy_only=accuracy_only)
    if accuracy_only or (baseline.peak_rss_bytes and candidate.peak_rss_bytes):
        rows.extend(
            clip_comparison(clip, run, baseline, candidate, thresholds, accuracy_only=accuracy_only)
            for clip in run.clips
            if clip.file in baseline.clips
            and clip.file in candidate.clips
            and (accuracy_only or (
                baseline.clips[clip.file].rtf > 0 and candidate.clips[clip.file].rtf > 0
            ))
        )
    verdicts = [cast(Verdict, item["verdict"]) for item in rows]
    if base_issues:
        verdicts.append("BASELINE_INVALID")
    elif candidate_issues:
        verdicts.append("FAIL")
    reasons = (
        base_issues
        + candidate_issues
        + [
            f"{item['clip']}: {reason}"
            for item in rows
            for reason in cast(list[str], item["reasons"])
        ]
    )
    if not accuracy_only:
        load_reason = load_review_reason(baseline.load_seconds, candidate.load_seconds, thresholds)
        if load_reason:
            verdicts.append("REVIEW")
            reasons.append(load_reason)
    decision = Decision(worst(verdicts), reasons)
    return {**row, **asdict(decision)}


def ab_markdown(report: dict[str, object]) -> str:  # noqa: C901
    lines = [
        "# Real-audio upstream A/B",
        "",
        f"**{report['verdict']}**",
        "",
        f"Main cache inventories identical: {report['main_cache_unchanged']}",
        "",
        "CER and WER measure text change between two machine outputs.",
        "WER is most informative for English. Each runner warms up once on its first clip.",
        "",
    ]
    accuracy_only = report.get("mode") == "accuracy-only"
    if accuracy_only:
        lines[2] = f"**{report['verdict']} (accuracy only, speed and memory not judged)**"
        lines.extend(["Mode: accuracy-only", 'Performance: not judged', ""])
    if error := report.get("error"):
        lines.extend([str(error), ""])
    for row in cast(list[dict[str, object]], report["models"]):
        lines.extend([f"## {row['model']} · {row['verdict']}", ""])
        for side in ("baseline", "candidate"):
            if not accuracy_only and (summary := cast(dict[str, object] | None, row.get(side))):
                seconds = summary["load_seconds"]
                load = "unavailable" if seconds is None else f"{seconds} s"
                lines.append(
                    f"- {side} loaded {summary['loaded']} · load {load}"
                    f" · peak RSS {summary['peak_rss_bytes']} bytes"
                )
        for reason in cast(list[str], row["reasons"]):
            lines.append(f"- {reason}")
        for skip in cast(list[dict[str, str]], row["skipped"]):
            lines.append(f"- Skipped `{skip['clip']}` · {skip['reason']}")
        for clip in cast(list[dict[str, object]], row["clips"]):
            performance = ""
            if not accuracy_only:
                performance = f" · RTF ×{clip['rtf_ratio']:.3f} · RSS ×{clip['rss_ratio']:.3f}"
            lines.append(
                f"- `{clip['clip']}` **{clip['verdict']}** · CER change {clip['cer_change']:.2%}"
                f" · WER change {clip['wer_change']:.2%}{performance}"
            )
            for side in ("baseline", "candidate"):
                shape = cast(dict[str, object], clip[f"{side}_structure"])
                lines.append(
                    f"  - {side} · {shape['speakers']} speakers · {shape['segments']} segments"
                    f" · tail gap {shape['tail_gap_seconds']} s"
                )
            if clip["possible_tail_loss"]:
                lines.append("  - Candidate ends over 1 s earlier and leaves a tail gap over 3 s.")
        lines.append("")
    return "\n".join(lines) + "\n"


def selected_downloads(
    candidates: list[Candidate],
    manifest: ModelManifest,
    locations: dict[str, Path],
) -> list[Download]:
    rows: list[Download] = []
    for candidate in candidates:
        if candidate.kind == "pkg":
            continue
        repo = (
            manifest["models"][candidate.name]["modelscope_id"]
            if candidate.kind == "ms"
            else candidate.name
        )
        if repo in locations:
            rows.append({"kind": candidate.kind, "repo": repo, "revision": candidate.revision})
    return rows


@dataclass(frozen=True)
class AbInputs:
    baseline_python: Path
    ports: tuple[int, ...]
    out: Path
    clips: list[Clip]
    runs: list[ModelRun]
    candidates: list[Candidate]
    manifest: ModelManifest
    thresholds: Thresholds
    accuracy_only: bool = False


def execute_side(side: Side, inputs: AbInputs, *, candidate: bool) -> dict[str, RunnerResult]:
    results = {}
    for run in inputs.runs:
        if run.clips:
            ensure_service_stopped(inputs.ports)
            results[run.alias] = execute_model(
                side, run if candidate else replace(run, hf_revision=None)
            )
    return results


def perform_ab(
    inputs: AbInputs, work: Path, locations: dict[str, Path]
) -> tuple[list[dict[str, object]], Decision]:
    baseline = Side(work / "baseline", inputs.out / "baseline", inputs.baseline_python)
    candidate = Side(work / "candidate", inputs.out / "candidate", inputs.baseline_python)
    before, after = {}, {}
    for side in (baseline, candidate):
        side.records.mkdir()
        side.work.mkdir()
    stage = "baseline cache setup"
    try:
        stage_caches(baseline, locations, [])
        stage = "baseline runners"
        before = execute_side(baseline, inputs, candidate=False)
        stage = "candidate setup or runners"
        if locations:
            overrides = {c.name: c.revision for c in inputs.candidates if c.kind == "pkg"}
            if overrides:
                candidate = build_venv(candidate, inputs.baseline_python, overrides)
            downloads = selected_downloads(inputs.candidates, inputs.manifest, locations)
            stage_caches(candidate, locations, downloads)
            after = execute_side(candidate, inputs, candidate=True)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        verdict = "BASELINE_INVALID" if stage.startswith("baseline") else "FAIL"
        problem = Decision(verdict, [f"{stage}: {exc}"])
    else:
        problem = Decision()
    rows = [
        model_comparison(
            run,
            inputs.clips,
            before.get(run.alias, RunnerResult()),
            after.get(run.alias, RunnerResult()),
            inputs.thresholds,
            accuracy_only=inputs.accuracy_only,
        )
        for run in inputs.runs
    ]
    return rows, problem


def run_ab(inputs: AbInputs) -> Verdict:
    ensure_service_stopped(inputs.ports)
    locations = cache_locations(inputs.runs, Path.home())
    before = cache_inventory(locations)
    write_json(inputs.out / "main-cache-before.json", before)
    try:
        with tempfile.TemporaryDirectory(prefix="work-", dir=inputs.out) as directory:
            rows, problem = perform_ab(inputs, Path(directory), locations)
    finally:
        after = cache_inventory(locations)
        write_json(inputs.out / "main-cache-after.json", after)
    unchanged = before == after
    verdicts = [problem.verdict, *(cast(Verdict, row["verdict"]) for row in rows)]
    if not unchanged:
        verdicts.append("FAIL")
        problem.reasons.append("Main cache path, size or mtime changed during the run")
    verdict = worst(verdicts)
    report = {
        "verdict": verdict,
        "error": "\n".join(problem.reasons),
        "models": rows,
        "main_cache_unchanged": unchanged,
        "thresholds": asdict(inputs.thresholds),
        "candidates": [asdict(candidate) for candidate in inputs.candidates],
        "baseline_python": str(inputs.baseline_python),
    }
    if inputs.accuracy_only:
        report.update(mode="accuracy-only", performance="not judged")
    (inputs.out / "report.md").write_text(ab_markdown(report), encoding="utf-8")
    temporary = inputs.out / "report.tmp"
    write_json(temporary, report)
    temporary.replace(inputs.out / "report.json")
    print(inputs.out / "report.json", inputs.out / "report.md", sep="\n")
    return verdict


def output_directory(path: Path | None) -> Path:
    if path is None:
        return Path(tempfile.mkdtemp(prefix="upstream-ab-")).resolve()
    path = path.resolve()
    cache_roots = [Path.home() / ".cache" / hub for hub in ("modelscope", "huggingface")]
    if any(path.is_relative_to(root.resolve()) for root in cache_roots):
        raise ValueError(f"Output directory overlaps a main model cache: {path}")
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Output directory must be empty: {path}")
    return path


def ab_command(args: argparse.Namespace) -> int:
    manifest = cast(ModelManifest, read_json(MANIFEST))
    candidates = [parse_candidate(spec, manifest["models"]) for spec in args.candidate]
    if len({(c.kind, c.name) for c in candidates}) != len(candidates):
        raise ValueError("Specify each model or package override only once")
    entries = cast(dict[str, list[ClipEntry]], read_json(args.clip_manifest))
    clips = verify_clips(entries["clips"], args.clips, args.only)
    runs = select_models(candidates, args.models or [], manifest, clips)
    primary = primary_checkout()
    python = (args.baseline_python or primary / ".venv/bin/python").absolute()
    if not python.is_file():
        raise ValueError(f"Baseline interpreter is missing: {python}. Supply --baseline-python.")
    ports = ()
    if not args.accuracy_only:
        ports = (DEFAULT_PORT, configured_port(python, primary), configured_port(python, ROOT))
    packages = tuple(c.name for c in candidates if c.kind == "pkg")
    runs = [replace(run, proof_packages=packages) for run in runs]
    thresholds = Thresholds(**cast(dict[str, float], read_json(THRESHOLDS)))
    inputs = AbInputs(
        python, ports, output_directory(args.out), clips, runs, candidates, manifest, thresholds,
        accuracy_only=args.accuracy_only,
    )
    verdict = run_ab(inputs)
    return {"PASS": 0, "REVIEW": 1, "FAIL": 2, "BASELINE_INVALID": 2}[verdict]


def check_command(out: Path | None) -> int:
    from src.core import model_registry

    directory = output_directory(out)
    manifest = cast(ModelManifest, read_json(MANIFEST))
    rows = check_upstream(manifest, registry_pins(model_registry), ROOT / "uv.lock", fetch_json)
    write_json(
        directory / "check.json", {"checked_at": datetime.now(UTC).isoformat(), "items": rows}
    )
    markdown = check_markdown(rows)
    (directory / "check.md").write_text(markdown, encoding="utf-8")
    for row in rows:
        if "spec" in row:
            print(f"{row['name']}: ab --candidate {shlex.quote(str(row['spec']))}")
    print(directory / "check.json", directory / "check.md", sep="\n")
    return int(any(row["status"] == "error" for row in rows))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    if argv[:1] == ["_download"]:
        prepare_downloads(cast(list[Download], read_json(Path(argv[1]))))
        return 0
    if argv[:1] == ["_run"]:
        request = Path(argv[1])
        data = cast(dict[str, object], read_json(request))
        clips = [Clip(**row) for row in cast(list[dict[str, object]], data.pop("clips"))]
        return run_engine(ModelRun(**data, clips=clips), request.with_name("raw.json"))

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check", help="Compare recorded models, HF pins and locked packages with upstream"
    )
    check.add_argument(
        "--out", type=Path, help="Empty report directory (default: a new temp directory)"
    )
    ab = commands.add_parser(
        "ab", help="Run sequential baseline and candidate real-audio inference"
    )
    ab.add_argument(
        "--candidate",
        action="append",
        required=True,
        metavar="SPEC",
        help=(
            "Repeatable: ms:<key or ModelScope ID>[@<branch-or-tag>] (default master), "
            "hf:<repo>@<40-hex commit>, pkg:<name>==<version>."
        ),
    )
    ab.add_argument("--clips", action="append", required=True, type=Path, metavar="DIR")
    ab.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="CLIPNAME",
        help="Repeat to select clips by name",
    )
    ab.add_argument(
        "--clip-manifest",
        type=Path,
        default=CLIPS,
        help="Use an alternate approved SHA-256 clip list",
    )
    ab.add_argument(
        "--models",
        nargs="+",
        choices=ALIASES,
        metavar="ALIAS",
        help=f"Override model selection: {', '.join(ALIASES)}",
    )
    ab.add_argument("--accuracy-only", action="store_true", help="Skip port and performance gates")
    ab.add_argument(
        "--baseline-python", type=Path, help="Default: the primary checkout's .venv/bin/python"
    )
    ab.add_argument(
        "--out", type=Path, required=True, help="Empty report directory on the APFS cache volume"
    )
    generate = commands.add_parser(
        "manifest-from-provenance", help="Generate the committed ModelScope manifest"
    )
    generate.add_argument("path", type=Path)
    generate.add_argument(
        "--out", type=Path, help="Write to this path (default: print JSON to stdout)"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            return check_command(args.out)
        if args.command == "ab":
            return ab_command(args)
        data = generate_manifest(args.path)
        if args.out:
            write_json(args.out, data)
        else:
            print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"upstream_ab: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
