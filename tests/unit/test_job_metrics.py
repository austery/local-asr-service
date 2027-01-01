"""Model-free coverage of opt-in job measurements and their lifetime."""

import asyncio
import logging
import queue
from io import BytesIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import UploadFile

from src.adapters.audio_chunking import AudioChunk
from src.core.model_registry import lookup
from src.services import job_metrics, transcription
from src.services.job_metrics import JobMetrics
from src.services.worker_session import WorkerSession
from src.workers import model_worker
from src.workers.model_worker import WorkerJob
from src.workers.transport import WorkerConfig
from tests.helpers.worker_transport import WorkerHarness


@pytest.mark.parametrize("message", [
    pytest.param(("METRICS",), id="short"),
    pytest.param(("METRICS", "job", {}, False), id="long"),
    pytest.param(("METRICS", 123, {}), id="uid"),
    pytest.param(("METRICS", "job", []), id="payload"),
    pytest.param(["METRICS", "job", {"asr.inference_s": 1}], id="list"),
    pytest.param(("METRICS", "job", {"unknown": 1}), id="name"),
    pytest.param(("METRICS", "job", {"asr.inference_s": True}), id="bool"),
    pytest.param(("METRICS", "job", {"asr.inference_s": float("nan")}), id="nan"),
    pytest.param(("METRICS", "job", {"asr.memory.peak_bytes": -1}), id="negative"),
    pytest.param(("METRICS", "job", {"asr.inference_s": "PRIVATE_PATH"}), id="text"),
    pytest.param(("METRICS", "job", {"asr.memory.method": "PRIVATE_PATH"}), id="method"),
])
async def test_malformed_metrics_are_dropped(message: object) -> None:
    harness = WorkerHarness()
    session = WorkerSession(harness.factory)
    await session.start(WorkerConfig("mlx", "fake", 0))
    try:
        metrics = JobMetrics(queued_at=0)
        result = session.enqueue(WorkerJob("job", "fake.wav", {}), metrics)
        transport = harness.transports[0]
        transport.messages.put(message)
        transport.messages.put(("RESULT", "job", "ok"))
        assert await asyncio.wait_for(result, 1) == "ok"
        assert metrics.values == {}
        assert session.alive
        assert session._metrics == {}
    finally:
        await session.close()


async def test_metrics_for_unknown_and_cancelled_waiters_are_dropped() -> None:
    session = WorkerSession(WorkerHarness().factory)
    await session.start(WorkerConfig("mlx", "fake", 0))
    try:
        metrics = JobMetrics(queued_at=0)
        future = session.enqueue(WorkerJob("cancelled", "fake.wav", {}), metrics)
        forgotten = asyncio.Event()
        future.add_done_callback(lambda _: forgotten.set())
        future.cancel()
        session._deliver(("METRICS", "cancelled", {"asr.inference_s": 2.0}))
        await forgotten.wait()
        session._deliver(("METRICS", "cancelled", {}))
        session._deliver(("METRICS", "unknown", {"asr.inference_s": 3.0}))
        assert metrics.values == {}
        assert session._metrics == {}
        assert list(session._sent) == ["cancelled"]
        session._deliver(("RESULT", "cancelled", "late"))
        assert session.alive and not session._sent
    finally:
        await session.close()


def test_first_start_marker_clamps_queue_time(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Mock(side_effect=[5.0, 10.0])
    monkeypatch.setattr(job_metrics, "monotonic", clock)
    metrics = JobMetrics({"asr.load_s": 4.0}, queued_at=2.0)
    metrics.receive({})
    metrics.receive({})
    assert metrics.values["asr.queue_s"] == 0
    clock.assert_called_once_with()


def _run_worker(
    monkeypatch: pytest.MonkeyPatch, engine: object, jobs: list[object], engine_type: str = "funasr",
    results: queue.Queue | None = None,
) -> list[object]:
    monkeypatch.setattr(model_worker, "create_engine", Mock(return_value=engine))
    monkeypatch.setattr(model_worker, "LOG_FILE", None)
    monkeypatch.setattr(logging, "basicConfig", Mock())
    job_queue: queue.Queue = queue.Queue()
    out = results if results is not None else queue.Queue()
    for job in [*jobs, None]:
        job_queue.put(job)
    with pytest.raises(SystemExit) as exited:
        model_worker.run_worker(job_queue, out, engine_type, "fake", 0)
    assert exited.value.code == 0
    return list(out.queue)


def test_worker_messages_are_unchanged_without_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    old_job = SimpleNamespace(uid="legacy", temp_file_path="fake.wav", params={}, job_kind="transcribe")
    engine = Mock(transcribe_file=Mock(return_value="ok"))
    messages = _run_worker(monkeypatch, engine, [WorkerJob("default", "fake.wav", {}), old_job])
    assert messages == [("READY", None), ("RESULT", "default", "ok"), ("RESULT", "legacy", "ok")]


@pytest.mark.parametrize(("platform", "expected"), [("darwin", 4), ("linux", 4096), ("darwin", 0)])
def test_funasr_rss_units_and_process_job_count(
    monkeypatch: pytest.MonkeyPatch, platform: str, expected: int,
) -> None:
    monkeypatch.setattr(model_worker, "sys", SimpleNamespace(platform=platform, exit=model_worker.sys.exit))
    rss = Mock(return_value=SimpleNamespace(ru_maxrss=4 if expected else 0))
    monkeypatch.setattr(model_worker.resource, "getrusage", rss)
    monkeypatch.setattr(model_worker, "monotonic", Mock(side_effect=[10.0, 12.5]))
    engine = Mock(transcribe_file=Mock(side_effect=["ok", ValueError("engine failed")]))
    messages = _run_worker(monkeypatch, engine, [
        WorkerJob("first", "fake.wav", {}), WorkerJob("recorded", "fake.wav", {}, collect_metrics=True),
    ])
    metrics = {"asr.inference_s": 2.5}
    if expected:
        metrics.update({
            "asr.memory.peak_bytes": expected, "asr.memory.method": "process_peak_rss", "asr.memory.process_jobs": 2,
        })
    assert messages == [
        ("READY", None), ("RESULT", "first", "ok"), ("METRICS", "recorded", {}),
        ("METRICS", "recorded", metrics), ("ERROR", "recorded", "internal", "engine failed"),
    ]
    rss.assert_called_once_with(model_worker.resource.RUSAGE_SELF)


def test_failing_memory_reader_preserves_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_worker.resource, "getrusage", Mock(side_effect=RuntimeError("counter failed")))
    monkeypatch.setattr(model_worker, "monotonic", Mock(side_effect=[10.0, 12.0]))
    engine = Mock(transcribe_file=Mock(return_value="ok"))
    messages = _run_worker(monkeypatch, engine, [WorkerJob("job", "fake.wav", {}, collect_metrics=True)])
    assert messages == [
        ("READY", None), ("METRICS", "job", {}),
        ("METRICS", "job", {"asr.inference_s": 2.0}), ("RESULT", "job", "ok"),
    ]


def test_failing_metrics_send_preserves_result(monkeypatch: pytest.MonkeyPatch) -> None:
    class ResultQueue(queue.Queue):
        def put(self, item: tuple[object, ...], *args: object, **kwargs: object) -> None:
            if item[0] == "METRICS":
                raise OSError("metric send failed")
            super().put(item)

    engine = Mock(transcribe_file=Mock(return_value="ok"))
    assert _run_worker(monkeypatch, engine, [WorkerJob("job", "fake.wav", {}, collect_metrics=True)],
                       results=ResultQueue()) == [("READY", None), ("RESULT", "job", "ok")]


def test_mlx_keeps_largest_chunk_peak_and_resets_for_next_job(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from src.core import mlx_engine

    engine = mlx_engine.MlxAudioEngine()
    engine.model = object()
    monkeypatch.setattr(engine, "load", Mock())
    monkeypatch.setattr(engine, "release", Mock())
    file_paths = [str(tmp_path / name) for name in ("first.wav", "piece.wav", "next.wav", "failed-counter.wav")]
    first, piece, next_file, failed_counter = [AudioChunk(path, 0.0) for path in file_paths]
    monkeypatch.setattr(engine.chunking_service, "process_audio_with_offsets", Mock(side_effect=[
        [first, piece], [next_file], [failed_counter],
    ]))
    generate = Mock(side_effect=[SimpleNamespace(text=text) for text in ("one", "two", "next", "counter failed")])
    read_peak = Mock(side_effect=[42, 9, 5, RuntimeError("cannot read peak")])
    monkeypatch.setattr(mlx_engine, "generate_transcription", generate)
    monkeypatch.setattr(mlx_engine, "mx", SimpleNamespace(get_peak_memory=read_peak))
    monkeypatch.setattr(model_worker, "monotonic", Mock(side_effect=[0.0, 1.0, 1.0, 2.0, 2.0, 3.0]))
    jobs = [WorkerJob(uid, part.path, {"language": "en"}, collect_metrics=True)
            for uid, part in [("first", first), ("next", next_file), ("failed-counter", failed_counter)]]
    messages = _run_worker(monkeypatch, engine, jobs, engine_type="mlx")
    measured = [values for tag, _, values in messages[1:] if tag == "METRICS" and values]
    assert measured == [
        {"asr.inference_s": 1.0, "asr.memory.peak_bytes": 42, "asr.memory.method": "mlx_peak_per_job"},
        {"asr.inference_s": 1.0, "asr.memory.peak_bytes": 5, "asr.memory.method": "mlx_peak_per_job"},
        {"asr.inference_s": 1.0},
    ]
    assert [message[2] for message in messages if message[0] == "RESULT"] == ["one two", "next", "counter failed"]
    assert len(generate.call_args_list) == len(file_paths)
    for invocation, audio, index in zip(generate.call_args_list, file_paths, (0, 1, 0, 0), strict=True):
        assert invocation.args == ()
        options = invocation.kwargs.copy()
        output_path = Path(options.pop("output_path"))
        assert output_path.parent.parent == tmp_path and output_path.name == f"transcript_{index}"
        assert options == {"model": engine.model, "audio": audio, "format": "txt", "verbose": False,
                           "language": "English"}


def test_moss_keeps_largest_peak_across_tail_confirmation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from src.adapters.audio_chunking import DecodedAudioTail
    from src.core import mlx_engine
    from src.core.model_registry import MOSS_MODEL_ID
    from tests.unit.test_moss_mandarin import FakeMlx, _result

    engine = mlx_engine.MlxAudioEngine(MOSS_MODEL_ID)
    engine.model = object()
    engine.job_peak_memory = 0
    mx = FakeMlx()
    monkeypatch.setattr(mx, "get_peak_memory", Mock(side_effect=[42, 9]), raising=False)
    monkeypatch.setattr(mlx_engine, "mx", mx)
    monkeypatch.setattr(engine.chunking_service, "get_audio_duration", Mock(return_value=260.0))
    monkeypatch.setattr(mlx_engine, "decode_audio_tail", Mock(return_value=DecodedAudioTail(220.0, 220.0)))
    generate = Mock(side_effect=[_result((215.0, 220.0, "S01", "你好。")), _result((175.0, 180.0, "S01", "你好。"))])
    monkeypatch.setattr(mlx_engine, "generate_transcription", generate)

    engine.transcribe_file(str(tmp_path / "upload.wav"), "zh")

    assert generate.call_count == 2
    assert engine.job_peak_memory == 42


def test_cohere_keeps_largest_peak_across_chunks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from src.core import mlx_engine
    from src.core.model_registry import COHERE_2B_MODEL_ID

    engine = mlx_engine.MlxAudioEngine(COHERE_2B_MODEL_ID)
    engine.model = object()
    engine.job_peak_memory = 0
    upload = str(tmp_path / "upload.wav")
    chunks = [AudioChunk(upload, 0.0), AudioChunk(str(tmp_path / "second.wav"), 30.0)]
    monkeypatch.setattr(engine.chunking_service, "process_audio_with_offsets", Mock(return_value=chunks))
    monkeypatch.setattr(engine.chunking_service, "get_audio_duration", Mock(return_value=2.0))
    generate = Mock(side_effect=[SimpleNamespace(text="First."), SimpleNamespace(text="Second.")])
    monkeypatch.setattr(mlx_engine, "generate_transcription", generate)
    monkeypatch.setattr(mlx_engine, "mx", SimpleNamespace(get_peak_memory=Mock(side_effect=[42, 9])))

    engine.transcribe_file(upload, "en")

    assert generate.call_count == 2
    assert engine.job_peak_memory == 42


def _upload() -> UploadFile:
    return UploadFile(file=BytesIO(b"synthetic"), filename="fake.wav")


@pytest.mark.parametrize("recording", [False, True], ids=["off", "on"])
async def test_submit_sets_collect_metrics(monkeypatch: pytest.MonkeyPatch, recording: bool) -> None:
    harness = WorkerHarness()
    service = harness.service()
    monkeypatch.setattr(transcription, "_recordable_duration", lambda _: None)
    submit_options = {"metrics": JobMetrics()} if recording else {}
    try:
        async with asyncio.TaskGroup() as tasks:
            submitted = tasks.create_task(service.submit(_upload(), {}, "job", **submit_options))
            transport = await harness.next_transport()
            job = await transport.next_job()
            assert isinstance(job, WorkerJob)
            assert job.collect_metrics is recording
            transport.messages.put(("RESULT", job.uid, "ok"))
            await asyncio.wait_for(submitted, 1)
    finally:
        await service.stop_worker()


@pytest.mark.parametrize("switch", [False, True])
async def test_load_is_attributed_only_to_the_job_that_started_or_switched(
    monkeypatch: pytest.MonkeyPatch, switch: bool,
) -> None:
    harness = WorkerHarness()
    service = harness.service()
    session = service._session
    if switch:
        await session.start(WorkerConfig("funasr", lookup("paraformer").model_id, 60))
    model = lookup("qwen3-asr" if switch else "paraformer")
    loading = asyncio.Event()
    release = asyncio.Event()
    second_entered = asyncio.Event()
    now = 10.0

    def clock() -> float:
        if now == 12.0:
            second_entered.set()
        return now

    start = session.start
    close = session.close

    async def hold_start(config: WorkerConfig) -> None:
        loading.set()
        await release.wait()
        await start(config)

    async def measure_close(*, model_switch: bool = False) -> None:
        nonlocal now
        if model_switch:
            now = 11.0
        await close(model_switch=model_switch)

    monkeypatch.setattr(session, "start", hold_start)
    monkeypatch.setattr(session, "close", measure_close)
    monkeypatch.setattr(transcription, "monotonic", clock)
    monkeypatch.setattr(job_metrics, "monotonic", clock)
    monkeypatch.setattr(transcription, "_recordable_duration", lambda _: None)
    first_metrics, second_metrics = JobMetrics(), JobMetrics()
    try:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(service.submit(_upload(), {}, "first", model, metrics=first_metrics))
            await asyncio.wait_for(loading.wait(), 1)
            now = 12.0
            tasks.create_task(service.submit(_upload(), {}, "waiting", model, metrics=second_metrics))
            await asyncio.wait_for(second_entered.wait(), 1)
            now = 15.0
            release.set()
            await harness.next_transport()
            if switch:
                await harness.next_transport()
            transport = harness.transports[-1]
            assert [(await transport.next_job()).uid for _ in range(2)] == ["first", "waiting"]
            session._deliver(("METRICS", "first", {}))
            session._deliver(("RESULT", "first", "ok"))
            now = 19.0
            session._deliver(("METRICS", "waiting", {}))
            session._deliver(("RESULT", "waiting", "ok"))
        assert first_metrics.values == {"asr.load_s": 5.0, "asr.queue_s": 0.0}
        assert second_metrics.values == {"asr.queue_s": 7.0}
    finally:
        await service.stop_worker()


async def test_failed_start_retains_load_time(monkeypatch: pytest.MonkeyPatch) -> None:
    harness = WorkerHarness()
    harness.configure = lambda transport: setattr(transport, "start_error", RuntimeError("start failed"))
    service = harness.service()
    monkeypatch.setattr(transcription, "monotonic", Mock(side_effect=[1.0, 2.0, 5.0]))
    monkeypatch.setattr(transcription, "_recordable_duration", lambda _: None)
    metrics = JobMetrics()
    try:
        with pytest.raises(RuntimeError, match="start failed"):
            await service.submit(_upload(), {}, "failed", metrics=metrics)
        assert metrics.values == {"asr.load_s": 3.0}
        assert service._session._metrics == {}
    finally:
        await service.stop_worker()


@pytest.mark.parametrize("cancel", [False, True])
async def test_blocking_probe_does_not_delay_submission_or_completion(
    monkeypatch: pytest.MonkeyPatch, cancel: bool,
) -> None:
    harness = WorkerHarness()
    service = harness.service()
    loop = asyncio.get_running_loop()
    probing = asyncio.Event()
    released = Event()
    paths: list[str] = []

    def probe(path: str) -> float:
        paths.append(path)
        loop.call_soon_threadsafe(probing.set)
        assert released.wait(5)
        return 9.0

    monkeypatch.setattr(transcription, "probe_audio_duration", probe)
    metrics = JobMetrics()
    try:
        async with asyncio.TaskGroup() as tasks:
            first = tasks.create_task(service.submit(_upload(), {}, "first", metrics=metrics))
            try:
                await asyncio.wait_for(probing.wait(), 1)
                transport = await harness.next_transport()
                second = tasks.create_task(service.submit(_upload(), {}, "second"))
                assert [(await transport.next_job()).uid for _ in range(2)] == ["first", "second"]
                if cancel:
                    first.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(first, 1)
                else:
                    transport.messages.put(("RESULT", "first", "first result"))
                    assert (await asyncio.wait_for(first, 1)).payload == "first result"
                transport.messages.put(("RESULT", "second", "second result"))
                assert (await asyncio.wait_for(second, 1)).payload == "second result"
                assert "input.duration_s" not in metrics.values
                assert not Path(paths[0]).exists()
            finally:
                released.set()
    finally:
        await service.stop_worker()


@pytest.mark.parametrize("duration", [None, 6.0])
async def test_completed_probe_records_only_readable_duration_on_engine_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, duration: float | None,
) -> None:
    loop = asyncio.get_running_loop()
    finished = asyncio.Event()
    probe = Mock(side_effect=ValueError("PRIVATE_PROBE_PATH")) if duration is None else Mock(return_value=duration)
    monkeypatch.setattr(transcription, "probe_audio_duration", probe)
    run_in_executor = loop.run_in_executor

    def observe(executor, callback, *args):
        future = run_in_executor(executor, callback, *args)
        if callback is transcription._recordable_duration:
            future.add_done_callback(lambda _: finished.set())
        return future

    monkeypatch.setattr(loop, "run_in_executor", observe)
    harness = WorkerHarness()
    service = harness.service()
    metrics = JobMetrics()
    try:
        async with asyncio.TaskGroup() as tasks:
            async def fail() -> None:
                with pytest.raises(RuntimeError, match="engine failed"):
                    await service.submit(_upload(), {}, "job", metrics=metrics)

            worker = tasks.create_task(fail())
            transport = await harness.next_transport()
            await asyncio.wait_for(finished.wait(), 1)
            transport.messages.put(("ERROR", "job", "internal", "engine failed"))
            await asyncio.wait_for(worker, 1)
        probe.assert_called_once()
        assert "PRIVATE_PROBE_PATH" not in caplog.text
        assert ("input.duration_s" in metrics.values) is (duration is not None)
        assert metrics.values.get("input.duration_s") == duration
    finally:
        await service.stop_worker()
