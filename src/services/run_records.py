"""Private, best-effort transcription run records."""

import ast
import hashlib
import json
import logging
import os
import platform
import re
import stat
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from http import HTTPStatus
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import BinaryIO

from src import config
from src.core.model_registry import (
    MOSS_ENGLISH,
    MOSS_MODEL_ALIAS,
    ModelSpec,
    is_registered,
    lookup,
    model_revision_for,
    moss_policy,
    normalize_qwen3_language,
)
from src.services.job_metrics import JobMetrics

_ROOT = Path(__file__).resolve().parents[2]
_LOG = logging.getLogger(__name__)
MONTHLY_NAME = re.compile(r"runs-([0-9]{4})-(0[1-9]|1[0-2])\.jsonl")
_CLIENT_ID = re.compile(r"[a-zA-Z0-9._-]{1,64}")
_BENCH_ID = re.compile(r"bench\.([^.]+)\.[^.]+\.([0-9]+)")
_PROMPTS = {"_MOSS_ENGLISH_PROMPT": "en", "_MOSS_MANDARIN_PROMPT": "zh"}
_COMPONENTS = {
    "speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch": "model.pt",
    "speech_fsmn_vad_zh-cn-16k-common-pytorch": "model.pt",
    "punc_ct-transformer_cn-en-common-vocab471067-large": "model.pt",
    "speech_campplus_sv_zh-cn_16k-common": "campplus_cn_common.bin",
}


def _hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def hash_upload(file: BinaryIO) -> str:
    file.seek(0)
    digest = hashlib.sha256()
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _command(*args: str) -> str:
    return subprocess.check_output(
        args, cwd=_ROOT, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        timeout=5 if args[0] == "git" else 1, stderr=subprocess.DEVNULL, text=True,
    ).strip()


def _source_parts(root: Path, engine: str, prompts: dict[str, str]) -> Iterator[str]:
    adapters = root / "src/adapters"
    engine_file = root / f"src/core/{engine}_engine.py"
    paths = [adapters / "audio_chunking.py", adapters / "media_probe.py"]
    if engine == "mlx":
        paths = sorted(path for path in adapters.iterdir() if path.suffix == ".py")
    for path in [engine_file, root / "src/core/base_engine.py", *paths]:
        tree = ast.parse(path.read_bytes())
        if path == engine_file and engine == "mlx":
            for node in tree.body:
                if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
                    continue
                language = _PROMPTS.get(node.targets[0].id)
                if language and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    prompts[language] = node.value.value
                    node.value = ast.Constant("")
        yield ast.dump(tree)


def _paraformer_identity() -> dict[str, tuple[str, int]]:
    cache = Path(os.getenv("MODELSCOPE_CACHE", "~/.cache/modelscope/hub")).expanduser() / "models/iic"
    return {
        name: (hashlib.sha256((cache / name / ".msc").read_bytes()).hexdigest(),
               (cache / name / weight).stat().st_size)
        for name, weight in _COMPONENTS.items()
    }


@contextmanager
def record_directory(path: Path, *, create: bool = True) -> Iterator[int]:
    resolved = path.resolve()
    if not path.name.endswith(".noindex") or any(
        os.path.lexists(parent / ".git") for parent in (resolved, *resolved.parents)
    ):
        raise ValueError("Invalid run record directory")
    if create:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if os.fstat(fd).st_uid != os.getuid():
            raise PermissionError("Run record directory has another owner")
        if create:
            os.fchmod(fd, 0o700)
        yield fd
    finally:
        os.close(fd)


@contextmanager
def record_file(directory: int, name: str, flags: int) -> Iterator[tuple[int, int]]:
    fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=directory)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise OSError("Run record file must be an owned regular file")
        yield fd, info.st_size
    finally:
        os.close(fd)


def append_record(directory: int, name: str, line: bytes) -> None:
    with record_file(directory, name, os.O_RDWR | os.O_APPEND | os.O_CREAT) as (fd, size):
        os.fchmod(fd, 0o600)
        if size and os.pread(fd, 1, size - 1) != b"\n":
            line = b"\n" + line
        if os.write(fd, line) != len(line):
            raise OSError("Short run record write")


def _prune(directory: int, now: datetime, retention: int) -> None:
    cutoff = now.year * 12 + now.month - retention
    for name in os.listdir(directory):
        match = MONTHLY_NAME.fullmatch(name)
        if not match or int(match[1]) * 12 + int(match[2]) >= cutoff:
            continue
        with suppress(FileNotFoundError):
            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid():
                os.unlink(name, dir_fd=directory)


class RunConfiguration:
    def __init__(self) -> None:
        self.resource = {"service.name": "local-asr-service"}
        self.runtime = {"asr.runtime.python": platform.python_version()}
        with suppress(OSError, subprocess.SubprocessError, UnicodeError):
            if commit := _command("git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"):
                self.resource["service.version"] = commit
        with suppress(OSError, subprocess.SubprocessError, UnicodeError):
            if chip := _command("sysctl", "-n", "machdep.cpu.brand_string"):
                self.runtime["asr.runtime.hardware"] = chip
        for package in ("mlx", "mlx_audio", "funasr", "torch"):
            with suppress(PackageNotFoundError):
                self.runtime[f"asr.runtime.{package}"] = version(package)
        self.prompts: dict[str, str] = {}
        self.design: dict[str, list[str]] = {}
        for engine in ("mlx", "funasr"):
            with suppress(OSError, ValueError, SyntaxError):
                self.design[engine] = list(_source_parts(_ROOT, engine, self.prompts))

    def configuration(self, model: ModelSpec, settings: dict[str, object]) -> dict[str, str]:
        parts = {"runtime": _hash(self.runtime)}
        revision = model_revision_for(model.model_id)
        with suppress(OSError):
            identity = _paraformer_identity() if model.alias == "paraformer" else revision
            parts["model"] = _hash([model.model_id, identity])
        moss = model.alias == MOSS_MODEL_ALIAS
        language = settings.get("language")
        if "format" in settings and language is not None and (not moss or len(self.prompts) == len(_PROMPTS)):
            with suppress(KeyError, ValueError):
                prompt = ""
                if moss:
                    prompt = self.prompts["en" if moss_policy(language) == MOSS_ENGLISH else "zh"]
                parts["prompt"] = _hash([prompt, settings, normalize_qwen3_language(language)])
        with suppress(KeyError, ValueError):
            parts["design"] = _hash([
                self.design[model.engine_type], config.MAX_AUDIO_DURATION_MINUTES,
                config.SILENCE_THRESHOLD_SEC, config.SILENCE_NOISE_DB,
                config.AUDIO_SAMPLE_RATE, config.AUDIO_BITRATE, repr(moss_policy(language)) if moss else "",
            ])
        result = {f"run.config.{name}": part for name, part in parts.items()}
        if parts.keys() >= {"model", "prompt", "runtime", "design"}:
            result["run.config_id"] = _hash(parts)
        if revision is not None:
            result["asr.model.revision"] = revision
        return result


class RunRecorder(RunConfiguration):
    def __init__(self, path: Path, retention: str | int) -> None:
        months = int(retention)
        if months < 1:
            raise ValueError("Run record retention must be positive")
        self.path = path.expanduser()
        with record_directory(self.path) as directory:
            _prune(directory, datetime.now(UTC), months)
        super().__init__()

    def write(self, end: datetime, attributes: dict[str, object]) -> None:
        line = json.dumps({
            "timestamp": end.isoformat(), "event_name": "asr.job", "schema_version": 1,
            "resource": self.resource, "attributes": self.runtime | attributes,
        }, allow_nan=False).encode() + b"\n"
        with record_directory(self.path) as directory:
            append_record(directory, f"runs-{end:%Y-%m}.jsonl", line)


class RunRecord:
    def __init__(self, client_id: str, request_id: str) -> None:
        self.started = time.monotonic()
        self.metrics = JobMetrics()
        self.attributes: dict[str, object] = {"run.kind": "production", "request.id": request_id}
        self.settings: dict[str, object] = {}
        self.model: ModelSpec | None = None
        self.executed: ModelSpec | None = None
        self.output: dict[str, object] = {}
        self.warned = False
        if _CLIENT_ID.fullmatch(client_id):
            self.attributes["request.client_id"] = client_id
            if client_id.startswith("bench."):
                self.attributes["run.kind"] = "benchmark"
            if match := _BENCH_ID.fullmatch(client_id):
                self.attributes.update({"run.id": match[1], "run.repeat": int(match[2])})

    @contextmanager
    def guard(self) -> Iterator[None]:
        try:
            yield
        except Exception as exc:
            if not self.warned:
                _LOG.warning("Run record failed (%s)", type(exc).__name__)
                self.warned = True

    def note_request(self, model: str | None, spec: ModelSpec | None, language: str, timestamp: bool) -> None:
        if spec is not None and is_registered(spec):
            self.model = spec
            self.attributes["gen_ai.request.model"] = spec.alias
        elif model == "whisper-1":
            self.attributes["gen_ai.request.model"] = model
        self.settings["with_timestamp"] = timestamp
        with suppress(ValueError):
            normalize_qwen3_language(language)
            self.attributes["asr.language"] = self.settings["language"] = language.strip().lower()

    def note_output(self, model: str, text: str, **metrics: object) -> None:
        attributes: dict[str, object] = {
            "output.sha256": hashlib.sha256(text.encode()).hexdigest(), "asr.output.chars": len(text),
        }
        with suppress(ValueError):
            spec = lookup(model)
            if is_registered(spec):
                self.executed = spec
                attributes["gen_ai.response.model"] = spec.alias
        self.output = attributes | metrics

    def finish(self, recorder: RunRecorder, status: int | None) -> None:
        end = datetime.now(UTC)
        self.attributes["run.duration_s"] = time.monotonic() - self.started
        if status is not None:
            self.attributes["http.response.status_code"] = status
            if status >= HTTPStatus.BAD_REQUEST:
                self.attributes.setdefault("error.type", str(status))
            else:
                self.attributes.update(self.output)
                self.model = self.executed or self.model
        else:
            self.attributes.setdefault("error.type", "internal")
        self.attributes.update(self.metrics.values)
        if self.model is not None:
            with self.guard():
                self.attributes.update(recorder.configuration(self.model, self.settings))
        recorder.write(end, self.attributes)
