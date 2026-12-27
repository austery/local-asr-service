"""Public examples run without a model, provider, speaker device or open socket."""

import io
import json
import subprocess
import sys
import wave
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from examples import demo, gateway


def _voice(command: list[str], **options: object) -> None:
    assert command[0] == "say" and options["check"]
    with wave.open(command[command.index("-o") + 1], "wb") as out:
        out.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        out.writeframes(bytes(32_000))


def _client(transport: httpx.MockTransport) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url="http://127.0.0.1:50701", transport=transport)


def test_demo_combines_voices_with_silence_and_removes_parts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parts = []

    def synth(command: list[str], **kwargs: object) -> None:
        parts.append(Path(command[command.index("-o") + 1]))
        _voice(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", synth)
    with wave.open(io.BytesIO(demo.synthesize(demo.SCRIPTS["zh"]))) as wav:
        assert wav.getparams()[:3] == (1, 2, 16_000)
        assert wav.getnframes() == 4 * 16_000 + 3 * 8_000
    assert len(parts) == 4 and not any(part.exists() for part in parts)


@pytest.mark.parametrize("port", [0, 50700, 65536])
async def test_default_or_invalid_port_never_contacts_a_server(port: int) -> None:
    with patch.object(httpx, "AsyncClient") as client, pytest.raises(ValueError, match="dedicated"):
        await demo.run(port, "both", False)
    client.assert_not_called()


async def test_demo_requires_an_idle_test_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(demo, "private_run", lambda _: pytest.fail("started a demo"))
    get = AsyncMock(
        side_effect=[
            httpx.Response(
                200, json={"status": "healthy"}, request=httpx.Request("GET", "http://local")
            ),
            httpx.Response(
                200, json={"queue_size": 1}, request=httpx.Request("GET", "http://local")
            ),
        ]
    )
    with patch.object(httpx, "AsyncClient") as factory:
        client = factory.return_value.__aenter__.return_value
        client.get = get
        with pytest.raises(ValueError, match="idle"):
            await demo.run(50701, "both", False)
        assert factory.call_args.kwargs["base_url"] == "http://127.0.0.1:50701"
        assert factory.call_args.kwargs["trust_env"] is False
        assert factory.call_args.kwargs["follow_redirects"] is False
        client.post.assert_not_called()


async def test_demo_private_outputs_and_request_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ASR_BENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(subprocess, "run", _voice)
    calls = []

    def serve(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "127.0.0.1"
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/v1/models/current":
            return httpx.Response(200, json={"queue_size": 0})
        assert request.url.path == "/v1/audio/transcriptions"
        assert b"RIFF" in request.content
        model = "paraformer" if b"paraformer" in request.content else "qwen3-asr"
        calls.append(model)
        if b"\r\nsrt\r\n" in request.content:
            return httpx.Response(200, text="1\n00:00:00,000 --> 00:00:01,000\nhello\n")
        segment = {"start": 0, "end": 1, "speaker": "A", "text": "hello"}
        segments = [segment] if model == "paraformer" else []
        return httpx.Response(200, json={"model": model, "text": "hello", "segments": segments})

    for _ in range(2):
        with patch.object(httpx, "AsyncClient", return_value=_client(httpx.MockTransport(serve))):
            await demo.run(50701, "both", True)
    assert calls == (["paraformer"] * 6 + ["qwen3-asr"] * 5) * 2
    outputs = list(tmp_path.glob("demo-*"))
    assert len(outputs) == 2
    for directory in outputs:
        assert directory.stat().st_mode & 0o077 == 0
        assert (directory / "zh.srt").read_text().startswith("1\n")
        assert (directory / "en.txt").read_text() == "hello"
        assert not list(directory.glob("*.wav"))
        assert json.loads((directory / "zh.json").read_text())["model"] == "paraformer"
        timing = json.loads((directory / "zh.timing.json").read_text())
        assert len(timing["repeat_s"]) == 3
        assert timing["repeat_median_rtf"] == timing["repeat_median_s"] / 5.5


async def test_mandarin_demo_needs_timed_speakers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", _voice)
    body = {"model": "paraformer", "text": "hello", "segments": []}
    async with _client(httpx.MockTransport(lambda _: httpx.Response(200, json=body))) as client:
        with pytest.raises(ValueError, match="timed speaker"):
            await demo.demonstrate(client, tmp_path, "zh", True)
    assert not (tmp_path / "zh.timing.json").exists()


@pytest.mark.parametrize("status", [200, 422])
def test_english_subtitles_use_the_server_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    monkeypatch.setenv("ASR_BENCH_ROOT", str(tmp_path))
    monkeypatch.setattr(subprocess, "run", _voice)
    monkeypatch.setattr(
        sys, "argv", ["demo", "--port", "50701", "--language", "en", "--english-srt"]
    )
    cue = "1\n00:00:00,200 --> 00:00:00,850\nHello!\n\n"
    formats = []

    def serve(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/v1/models/current":
            return httpx.Response(200, json={"queue_size": 0})
        assert b"qwen3-asr" in request.content
        fmt = next(
            k for k in ("verbose_json", "text", "srt") if f"\r\n{k}\r\n".encode() in request.content
        )
        formats.append(fmt)
        if fmt == "srt":
            return httpx.Response(status, text=cue if status == 200 else "No timestamps")
        return httpx.Response(200, json={"model": "qwen3-asr", "text": "Hello!"})

    with patch.object(httpx, "AsyncClient", return_value=_client(httpx.MockTransport(serve))):
        if status == 200:
            demo.main()
        else:
            with pytest.raises(SystemExit) as error:
                demo.main()
            assert error.value.code == 1
    assert formats == ["verbose_json", "text", "srt"]
    (directory,) = tmp_path.glob("demo-*")
    assert (directory / "en.txt").read_text() == "Hello!"
    assert json.loads((directory / "en.json").read_text())["model"] == "qwen3-asr"
    if status == 200:
        assert (directory / "en.srt").read_text() == cue
    else:
        assert not (directory / "en.srt").exists()


def test_english_subtitles_require_english_input(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys, "argv", ["demo", "--port", "50701", "--language", "zh", "--english-srt"]
    )
    with patch.object(httpx, "AsyncClient") as client, pytest.raises(SystemExit) as error:
        demo.main()
    assert error.value.code == 2
    client.assert_not_called()


def test_demo_rejects_output_in_a_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".git").touch()
    monkeypatch.setenv("ASR_BENCH_ROOT", str(tmp_path / "results"))
    with pytest.raises(ValueError, match="outside Git"):
        gateway.private_run("demo-")
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("status", [307, 503])
async def test_gateway_never_retries_or_follows_redirects(status: int) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, headers={"Location": "https://invalid.example/"})

    async with _client(httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await gateway.transcribe(client, b"audio", "paraformer", "zh", "verbose_json")
        with pytest.raises(ValueError, match="local"):
            await gateway.transcribe(client, b"audio", "deepgram-nova-3-diarize", "en", "text")
    assert len(calls) == 1


@pytest.mark.parametrize(
    "body", [{"model": "other", "text": "x"}, {"model": "paraformer", "text": ""}]
)
async def test_gateway_rejects_bad_transcription(body: dict[str, str]) -> None:
    async with _client(httpx.MockTransport(lambda _: httpx.Response(200, json=body))) as client:
        with pytest.raises(ValueError, match="unexpected model"):
            await gateway.transcribe(client, b"audio", "paraformer", "zh", "text")
