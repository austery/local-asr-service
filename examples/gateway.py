"""Client for a dedicated local gateway. Never auto-select a running instance."""

import json
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

import httpx

from benchmarks.evidence import evidence_root, prepare_evidence_directory

DEFAULT_SERVICE_PORT = 50700
MAX_PORT = 65535
TEXT_MODELS = frozenset({"qwen3-asr", "cohere-transcribe-2b"})
SPEAKER_MODELS = {"zh": "paraformer", "en": "moss-transcribe-diarize"}
LOCAL_MODELS = TEXT_MODELS.union(SPEAKER_MODELS.values())


def choose_model(language: str, model: str | None) -> str:
    default = SPEAKER_MODELS[language]
    if model is None:
        return default
    if model == default or model in TEXT_MODELS:
        return model
    raise ValueError(f"Choose {default}, qwen3-asr or cohere-transcribe-2b for {language}.")


def private_run(prefix: str) -> Path:
    root = evidence_root().resolve()
    prepare_evidence_directory(root)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def instance_url(port: int) -> str:
    if not 1 <= port <= MAX_PORT or port == DEFAULT_SERVICE_PORT:
        raise ValueError("Choose a dedicated test port other than 50700, for example 50701.")
    return f"http://127.0.0.1:{port}"


def object_body(response: httpx.Response) -> dict[str, object]:
    response.raise_for_status()
    value = response.json()
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object from the gateway.")
    return cast(dict[str, object], value)


@asynccontextmanager
async def gateway(port: int) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        base_url=instance_url(port), trust_env=False, follow_redirects=False, timeout=1200
    ) as client:
        health = object_body(await client.get("/health", timeout=5))
        current = object_body(await client.get("/v1/models/current", timeout=5))
        if health.get("status") != "healthy" or current.get("queue_size") != 0:
            raise ValueError("Expected a healthy, idle test instance. Check the port and queue.")
        yield client


async def transcribe(
    client: httpx.AsyncClient, audio: bytes, model: str, language: str, fmt: str
) -> str:
    if model not in LOCAL_MODELS:
        raise ValueError("Choose a supported local demo model.")
    response = await client.post(
        "/v1/audio/transcriptions",
        data={"model": model, "language": language, "response_format": fmt},
        files={"file": ("sample.wav", audio, "audio/wav")},
    )
    response.raise_for_status()
    if fmt in {"srt", "vtt"}:
        header = "WEBVTT\n\n" if fmt == "vtt" else "1\n"
        if not response.text.startswith(header) or " --> " not in response.text:
            raise ValueError(f"Expected nonempty {fmt.upper()} cues.")
        return response.text
    obj = object_body(response)
    text = obj.get("text")
    if obj.get("model") != model or not isinstance(text, str) or not text.strip():
        raise ValueError(f"Empty transcript or unexpected model for {model}.")
    if fmt == "text":
        return text
    return json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
