"""No sockets, live process inspection, voice commands or models."""

import hashlib
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import psutil
import pytest

from examples import latency


def _process() -> MagicMock:
    server = MagicMock()
    server.is_running.return_value = True
    server.cwd.return_value = str(Path(latency.__file__).resolve().parents[1])
    server.cmdline.return_value = ["python", "-m", "src.main"]
    server.net_connections.return_value = [
        SimpleNamespace(status=psutil.CONN_LISTEN, laddr=("127.0.0.1", 50701))
    ]
    return server


def test_measurement_requires_this_checkout_and_socket() -> None:
    server = _process()
    latency.check_server(server, 50701)
    with pytest.raises(ValueError, match="loopback"):
        latency.check_server(server, 50702)
    server.cwd.return_value = "/"
    with pytest.raises(ValueError, match="checkout"):
        latency.check_server(server, 50701)
    server = _process()
    server.cmdline.return_value = ["python", "-m", "different.app"]
    with pytest.raises(ValueError, match="Uvicorn"):
        latency.check_server(server, 50701)


@pytest.mark.parametrize("replacement", [None, "different"])
def test_rss_probe_ignores_tracker_and_rejects_worker_changes(replacement: str | None) -> None:
    server = _process()
    tracker, original, other = MagicMock(), MagicMock(), MagicMock()
    tracker.cmdline.return_value = [
        "python",
        "-c",
        "from multiprocessing.resource_tracker import main",
    ]
    for child in (original, other):
        child.cmdline.return_value = ["python", "-c", "spawn_main(pipe_handle=1)"]
    original.memory_info.side_effect = [SimpleNamespace(rss=rss) for rss in (18, 12)]
    server.children.return_value = [tracker]
    probe = latency.Probe(server)
    probe.observe()
    assert probe.resident is None
    server.children.return_value = [tracker, original]
    probe.observe()
    probe.observe()
    assert probe.resident is original
    assert probe.peak == 18
    assert probe.samples == 2
    server.children.return_value = [tracker, other] if replacement else [tracker]
    with pytest.raises(ValueError, match="changed"):
        probe.observe()
    server.children.return_value = [original, other]
    with pytest.raises(ValueError, match="Multiple"):
        probe.observe()


def test_latency_sample_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(latency, "synthesize", lambda _: pytest.fail("unexpected voice command"))
    for name, model in (
        ("zh", "moss-transcribe-diarize"),
        ("ES2004a", "paraformer"),
        ("en", "deepgram-nova-3-diarize"),
    ):
        with pytest.raises(ValueError, match="Choose"):
            latency.sample_audio(name, model, None)
    with pytest.raises(ValueError, match="needs"):
        latency.sample_audio("R8009_M8018", "qwen3-asr", None)
    with pytest.raises(ValueError, match="Only"):
        latency.sample_audio("zh", "paraformer", Path("."))


def test_missing_and_out_of_bounds_timings_are_visible() -> None:
    assert latency.timing_status([], 5) == "absent"
    assert latency.timing_status([{"start": 0, "end": 5}], 5) == "in bounds"
    assert latency.timing_status([{"start": 0, "end": 5.051}], 5) == "invalid"
    assert latency.timing_status([{"start": True, "end": 1}], 5) == "invalid"


async def test_latency_has_one_load_and_three_repeats(monkeypatch: pytest.MonkeyPatch) -> None:
    server, resident = _process(), MagicMock()
    resident.memory_info.return_value = SimpleNamespace(rss=4096)
    calls = []

    def respond(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        assert b"audio bytes" in req.content
        return httpx.Response(200, json={"model": "qwen3-asr", "text": "private", "segments": []})

    @asynccontextmanager
    async def fake(port: int):
        assert port == 50701
        async with httpx.AsyncClient(
            base_url="http://local", transport=httpx.MockTransport(respond)
        ) as client:
            yield client

    monkeypatch.setattr(latency, "gateway", fake)
    monkeypatch.setattr(latency.psutil, "Process", lambda _: server)
    monkeypatch.setattr(latency, "worker", lambda _: resident if calls else None)

    event_loop_thread = threading.current_thread()

    def prepare_sample(name: str, model: str, root: Path | None) -> tuple[bytes, float]:
        assert threading.current_thread() is not event_loop_thread
        assert (name, model, root) == ("en", "qwen3-asr", None)
        return b"audio bytes", 20

    monkeypatch.setattr(latency, "sample_audio", prepare_sample)
    clock = MagicMock()
    clock.perf_counter.side_effect = (0, 11, 12, 15, 16, 20, 21, 23)
    monkeypatch.setattr(latency, "time", clock)
    result = await latency.measure(50701, 1, "en", "qwen3-asr", None)
    assert "private" not in str(result)
    assert result["input_sha256"] == hashlib.sha256(b"audio bytes").hexdigest()
    assert result["first_s"] == 11
    assert result["repeat_s"] == [3, 4, 2]
    assert result["repeat_median_s"] == 3
    assert result["repeat_median_rtf"] == 0.15
    assert result["segment_timing"] == ["absent"] * 4
    assert result["worker_peak_rss_bytes"] == 4096
    assert result["same_worker"] is True
    with pytest.raises(ValueError, match="resident"):
        await latency.measure(50701, 1, "en", "qwen3-asr", None)
    assert len(calls) == 4
