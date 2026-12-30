"""Exercise HTTP and actual admission together with an event-controlled worker."""

import asyncio
import queue
import wave
from contextlib import suppress
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
from fastapi import FastAPI, UploadFile
from httpx import ASGITransport, AsyncClient, Response

from src.api.routes import router
from src.core.base_engine import TranscriptionInputError
from src.core.model_registry import (
    MOSS_MODEL_ALIAS,
    MOSS_MODEL_ID,
    QWEN3_ASR_MODEL_ID,
    ModelSpec,
    lookup,
)
from src.main import log_requests
from src.services.execution import ExecutionResult
from src.services.transcription import TranscriptionService
from src.services.worker_session import WorkerSession
from src.workers.model_worker import WorkerJob
from src.workers.transport import WorkerAlarmError, WorkerConfig
from tests.helpers.worker_transport import FakeTransport, WorkerHarness

NO_TIMESTAMP_MODEL = "iic/test-model-without-timestamps"


@dataclass
class WorkerControl:
    starting: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    admitted: asyncio.Event = field(default_factory=asyncio.Event)
    jobs: list[tuple[str, WorkerJob]] = field(default_factory=list)
    started_models: list[str] = field(default_factory=list)
    fail_start: bool = False


class ControlledService(TranscriptionService):
    """Replace only worker transport; retain routing, validation, enqueue, and cleanup."""

    def __init__(self, spec: ModelSpec, control: WorkerControl) -> None:
        self.control = control
        super().__init__(spec.engine_type, spec.model_id, initial_model_spec=spec,
                         worker_session=WorkerSession(self._make_transport))

    async def submit(
        self, file: UploadFile, params: dict[str, object], request_id: str = "unknown",
        model_spec: ModelSpec | None = None,
    ) -> ExecutionResult:
        if request_id != "switch":
            self.control.admitted.set()
        return await super().submit(file, params, request_id, model_spec)

    def _make_transport(self, config: WorkerConfig) -> FakeTransport:
        control = self.control

        class ControlledTransport(FakeTransport):
            def start(self) -> None:
                self.running = True
                control.started_models.append(self.config.model_id)
                control.starting.set()

            def receive(self) -> object:
                if self.ready and control.release.is_set():
                    self.ready = False
                    if control.fail_start:
                        control.fail_start = False
                        return ("LOAD_ERROR", "controlled startup failure")
                    return ("READY", None)
                return super().receive()

        transport = ControlledTransport(config)
        transport.on_send = lambda job: self._deliver(transport, job)
        return transport

    def _deliver(self, transport: FakeTransport, job: WorkerJob) -> None:
        assert self.current_model_spec is not None
        self.control.jobs.append((self.current_model_spec.alias, job))
        payload = (
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\ncontrolled result\n"
            if job.params.get("output_format") == "vtt" else {"text": "controlled result"}
        )
        transport.messages.put(("RESULT", job.uid, payload))


def _app(service: TranscriptionService) -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    app.state.service = service
    app.state.model_id = "startup-fallback"
    app.state.engine_type = "funasr"
    return app


async def _post_transcription(client: AsyncClient, model: str = "paraformer") -> Response:
    return await client.post(
        "/v1/audio/transcriptions", data={"model": model},
        files={"file": ("request.wav", b"audio", "audio/wav")},
    )


async def test_queue_full_returns_retry_after() -> None:
    harness = WorkerHarness()
    service = harness.service(capacity=1)
    async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
        try:
            async with asyncio.TaskGroup() as requests:
                first = requests.create_task(_post_transcription(client))
                transport = await harness.next_transport()
                job = await transport.next_job()
                assert service.queue_size == service.max_queue_size == 1
                response = await asyncio.wait_for(_post_transcription(client), 1)
                assert response.status_code == 503
                assert response.headers["Retry-After"] == "5"
                assert response.json() == {"detail": "Server is busy (Queue Full). Please try again later."}
                assert transport.jobs.empty()
                transport.messages.put(("RESULT", job.uid, "completed"))
                assert (await asyncio.wait_for(first, 1)).status_code == 200
        finally:
            await service.stop_worker()


@pytest.mark.parametrize("wire_kind", ["future_kind", None], ids=["unknown-kind", "legacy-frame"])
async def test_unclassified_worker_error_is_sanitized(wire_kind: str | None) -> None:
    harness = WorkerHarness()
    service = harness.service()
    async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
        try:
            async with asyncio.TaskGroup() as requests:
                pending = requests.create_task(_post_transcription(client))
                transport = await harness.next_transport()
                job = await transport.next_job()
                message = "Worker failed at /private/model"
                if wire_kind is None:
                    transport.messages.put(("ERROR", job.uid, message))
                else:
                    transport.messages.put(("ERROR", job.uid, wire_kind, message))
                response = await asyncio.wait_for(pending, 1)
            assert service.model_loaded
            assert not transport.closed
        finally:
            await service.stop_worker()
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error occurred. (Request ID: unknown)"}
    assert message not in response.text
    assert "Retry-After" not in response.headers


@pytest.mark.parametrize(("outcome", "status"), [
    ("switch", 503),
    ("idle", 503),
    ("crash", 500),
    ("shutdown", 500),
    ("inference_error", 500),
])
async def test_pending_request_reports_worker_failure(outcome: str, status: int) -> None:
    harness = WorkerHarness()
    service = harness.service()
    async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
        try:
            async with asyncio.TaskGroup() as requests:
                pending = requests.create_task(_post_transcription(client))
                first = await harness.next_transport()
                job = await first.next_job()
                if outcome == "switch":
                    switch = requests.create_task(_post_transcription(client, "qwen3-asr"))
                    replacement = await harness.next_transport()
                    new_job = await replacement.next_job()
                    assert first.closed
                    replacement.messages.put(("RESULT", new_job.uid, "switched"))
                    assert (await asyncio.wait_for(switch, 1)).status_code == 200
                elif outcome == "idle":
                    first.messages.put(("IDLE_EXIT", None))
                elif outcome == "crash":
                    first.running = False
                elif outcome == "shutdown":
                    await service.stop_worker()
                else:
                    first.messages.put(("ERROR", job.uid, "internal", "Worker exited while idle"))
                response = await asyncio.wait_for(pending, 1)
        finally:
            await service.stop_worker()

    assert response.status_code == status
    if status == 503:
        assert response.headers["Retry-After"] == "5"
        assert response.json() == {"detail": "Worker temporarily unavailable. Please try again later."}
    else:
        assert "Retry-After" not in response.headers


@pytest.mark.parametrize("next_model", ["paraformer", "qwen3-asr"], ids=["restart", "switch"])
@pytest.mark.parametrize("idle", [True, False], ids=["idle-exit", "crash"])
async def test_next_request_observes_worker_death_before_reader_gets_exit(
    idle: bool, next_model: str,
) -> None:
    harness = WorkerHarness()
    service = harness.service()
    async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
        try:
            async with asyncio.TaskGroup() as requests:
                pending = requests.create_task(_post_transcription(client))
                first = await harness.next_transport()
                await first.next_job()
                checked_liveness = asyncio.Event()
                release_result = asyncio.Event()
                receive = first.receive

                def dead() -> bool:
                    checked_liveness.set()
                    return False

                def delayed_receive() -> object:
                    if not release_result.is_set():
                        raise queue.Empty
                    return receive()

                with (
                    patch.object(first, "is_alive", side_effect=dead),
                    patch.object(first, "receive", side_effect=delayed_receive),
                ):
                    first.running = False
                    if idle:
                        first.messages.put(("IDLE_EXIT", None))
                    next_request = requests.create_task(_post_transcription(client, next_model))
                    await asyncio.wait_for(checked_liveness.wait(), 1)
                    # Disposal has begun while the exit frame is still hidden.
                    release_result.set()
                    replacement = await harness.next_transport()
                    job = await replacement.next_job()
                    assert first.closed
                    replacement.messages.put(("RESULT", job.uid, "recovered"))
                    assert (await asyncio.wait_for(next_request, 1)).status_code == 200
                    assert replacement.jobs.empty()
                    response = await asyncio.wait_for(pending, 1)
        finally:
            await service.stop_worker()

    assert response.status_code == (503 if idle else 500)
    assert response.headers.get("Retry-After") == ("5" if idle else None)


@pytest.mark.parametrize("failure", ["start", "load"])
async def test_worker_startup_failure_returns_500(failure: str) -> None:
    harness = WorkerHarness()

    def configure(transport: FakeTransport) -> None:
        if failure == "start":
            transport.start_error = RuntimeError("process start failed")
        else:
            transport.ready = False
            transport.messages.put(("LOAD_ERROR", "failed at /private/model"))

    harness.configure = configure
    service = harness.service()
    try:
        async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
            response = await asyncio.wait_for(_post_transcription(client), 1)
        assert response.status_code == 500
        assert "Retry-After" not in response.headers
        assert harness.transports[0].closed
    finally:
        await service.stop_worker()


@pytest.mark.asyncio
async def test_retired_models_cannot_interrupt_in_flight_paraformer() -> None:
    retired_models = (
        "apple-speech",
        "apple-speech:speechTranscriber",
        "sensevoice-small",
        "iic/SenseVoiceSmall",
        "deepgram-nova-3-diarize",
        "nova-3",
    )
    harness = WorkerHarness()

    def configure(transport: FakeTransport) -> None:
        if harness.transports:
            # Let an unintended switch complete so the test can report its effects.
            transport.on_send = lambda job: transport.messages.put(("RESULT", job.uid, {"text": "unexpected switch"}))

    harness.configure = configure
    spec = lookup("paraformer")
    service = harness.service(spec)
    await service.start_worker()
    held: asyncio.Task[Response] | None = None
    try:
        async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
            async def post(model: str) -> Response:
                return await client.post(
                    "/v1/audio/transcriptions", data={"model": model, "language": "auto"},
                    files={"file": ("request.wav", b"audio", "audio/wav")},
                )

            held = asyncio.create_task(post("paraformer"))
            transport = await harness.next_transport()
            job = await transport.next_job()
            assert not held.done()

            with patch.object(service, "submit", wraps=service.submit) as submit:
                responses = {model: await asyncio.wait_for(post(model), timeout=2) for model in retired_models}

            assert {model: response.status_code for model, response in responses.items()} == dict.fromkeys(
                retired_models, 400,
            )
            for model, response in responses.items():
                detail = response.json()["detail"]
                assert f"Model '{model}' was retired" in detail
                assert "paraformer" in detail and "qwen3-asr" in detail
            submit.assert_not_called()
            assert harness.transports == [transport]
            assert transport.running and not transport.closed
            assert transport.jobs.empty()
            assert not held.done()

            transport.messages.put(("RESULT", job.uid, {"text": "held result"}))
            response = await asyncio.wait_for(held, timeout=1)
            assert response.status_code == 200
            assert response.json()["text"] == "held result"
            assert response.json()["model"] == "paraformer"
            assert service.current_model_spec == spec
    finally:
        if held is not None:
            held.cancel()
            with suppress(asyncio.CancelledError):
                await held
        await service.stop_worker()


def _wav(duration_ms: int) -> bytes:
    audio = BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 1, 1000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x80" * duration_ms)
    return audio.getvalue()


async def test_moss_deadline_returns_504_and_queued_jobs_return_503() -> None:
    harness = WorkerHarness()
    service = harness.service()
    app = _app(service)
    app.middleware("http")(log_requests)
    await service.start_worker()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            async def transcribe() -> Response:
                return await client.post(
                    "/v1/audio/transcriptions", data={"model": MOSS_MODEL_ALIAS, "language": "en"},
                    files={"file": ("request.wav", _wav(1_000), "audio/wav")},
                )

            async with asyncio.TaskGroup() as requests:
                running = requests.create_task(transcribe())
                transport = await harness.next_transport()
                first = await transport.next_job()
                queued = requests.create_task(transcribe())
                second = await transport.next_job()
                uploads = [Path(job.temp_file_path) for job in (first, second)]
                assert all(path.is_file() for path in uploads)
                # A SIGALRM can leave the split workspace behind without running worker finally blocks.
                scratch = uploads[0].parent / "moss_output_interrupted"
                part = scratch / "part_interrupted"
                part.mkdir(parents=True)
                for output in (scratch / "decoded.wav", part / "part.wav", part / "transcript.json"):
                    output.write_bytes(b"interrupted")
                assert service.queue_size == 2

                with patch.object(transport, "receive", side_effect=WorkerAlarmError("SIGALRM")):
                    deadline, unavailable = await asyncio.wait_for(asyncio.gather(running, queued), 2)
                assert deadline.status_code == 504
                assert "Retry-After" not in deadline.headers
                assert deadline.json() == {
                    "detail": "Transcription exceeded its time limit and was stopped. The same file is likely to time out again.",
                }
                assert unavailable.status_code == 503
                assert unavailable.headers["Retry-After"] == "5"
                assert unavailable.json() == {"detail": "Worker temporarily unavailable. Please try again later."}
                assert all(not path.parent.exists() for path in uploads)
                assert service.queue_size == 0

                fresh = requests.create_task(transcribe())
                replacement = await harness.next_transport()
                assert transport.closed and replacement is not transport
                job = await replacement.next_job()
                replacement.messages.put(("RESULT", job.uid, "recovered"))
                response = await asyncio.wait_for(fresh, 2)
                assert response.status_code == 200
                assert response.json()["text"] == "recovered"
                assert response.json()["model"] == MOSS_MODEL_ALIAS
                assert replacement.jobs.empty()
                assert not Path(job.temp_file_path).parent.exists()
                assert service.queue_size == 0
    finally:
        await service.stop_worker()


@pytest.mark.asyncio
async def test_service_rejects_an_unknown_moss_format_before_starting_a_worker() -> None:
    """The route rejects this value first, so call the service directly."""
    harness = WorkerHarness()
    service = harness.service()
    upload = UploadFile(file=BytesIO(_wav(1_000)), filename="conversation.wav")
    with (
        patch("src.services.execution.probe_audio_duration") as probe,
        pytest.raises(TranscriptionInputError, match="Unsupported output format 'ass'"),
    ):
        await asyncio.wait_for(
            service.submit(upload, {"language": "en", "output_format": "ass"}, model_spec=lookup(MOSS_MODEL_ALIAS)),
            timeout=2,
        )
    probe.assert_not_called()
    assert harness.transports == []


@pytest.mark.asyncio
async def test_rejected_moss_requests_cannot_interrupt_in_flight_paraformer() -> None:
    """Regression for the PR #107 audit: a rejected MOSS request must not switch the model."""
    rejected = {
        "over 30 minutes": ({"language": "en", "response_format": "verbose_json"}, _wav(1_800_001), 422),
        "unreadable audio": ({"language": "en", "response_format": "verbose_json"}, b"bad audio", 400),
        "non-English": ({"language": "auto", "response_format": "verbose_json"}, _wav(1_000), 400),
        "unsupported format": ({"language": "en", "response_format": "ass"}, _wav(1_000), 400),
    }
    harness = WorkerHarness()

    def configure(transport: FakeTransport) -> None:
        if harness.transports:
            transport.on_send = lambda job: transport.messages.put(("RESULT", job.uid, {"text": "unexpected switch"}))

    harness.configure = configure
    spec = lookup("paraformer")
    service = harness.service(spec)
    await service.start_worker()
    held: asyncio.Task[Response] | None = None
    try:
        async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
            held = asyncio.create_task(client.post(
                "/v1/audio/transcriptions", data={"model": "paraformer", "language": "auto"},
                files={"file": ("request.wav", b"audio", "audio/wav")},
            ))
            transport = await harness.next_transport()
            job = await transport.next_job()

            for name, (data, audio, status) in rejected.items():
                response = await asyncio.wait_for(client.post(
                    "/v1/audio/transcriptions", data={"model": "moss-transcribe-diarize", **data},
                    files={"file": ("conversation.wav", audio, "audio/wav")},
                ), timeout=5)
                assert response.status_code == status, name

            assert harness.transports == [transport]
            assert transport.running and not transport.closed
            assert transport.jobs.empty()
            assert not held.done()

            transport.messages.put(("RESULT", job.uid, {"text": "held result"}))
            response = await asyncio.wait_for(held, timeout=1)
            assert response.status_code == 200
            assert response.json()["model"] == "paraformer"
            assert service.current_model_spec == spec
    finally:
        if held is not None:
            held.cancel()
            with suppress(asyncio.CancelledError):
                await held
        await service.stop_worker()


@pytest.mark.parametrize(
    ("model", "idle_exit", "startup_alias"),
    [
        (None, True, None),
        ("", True, "qwen3-asr"),
        ("whisper-1", True, "qwen3-asr"),
        ("whisper-1", False, "qwen3-asr"),
    ],
)
async def test_passthrough_starts_configured_model_after_moss_exit(
    model: str | None, idle_exit: bool, startup_alias: str | None,
) -> None:
    harness = WorkerHarness()

    def configure(transport: FakeTransport) -> None:
        transport.on_send = lambda job: transport.messages.put(("RESULT", job.uid, {"text": "result"}))

    harness.configure = configure
    startup_spec = lookup(startup_alias) if startup_alias is not None else None
    startup_id = startup_spec.model_id if startup_spec is not None else "custom-startup-model"
    engine_type = startup_spec.engine_type if startup_spec is not None else "funasr"
    service = TranscriptionService(
        engine_type, startup_id, initial_model_spec=startup_spec,
        worker_session=WorkerSession(harness.factory),
    )
    await service.start_worker()
    try:
        async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
            response = await asyncio.wait_for(client.post(
                "/v1/audio/transcriptions", data={"model": MOSS_MODEL_ALIAS, "language": "en"},
                files={"file": ("request.wav", _wav(1_000), "audio/wav")},
            ), timeout=5)
            assert response.status_code == 200
            [moss_transport] = harness.transports
            assert moss_transport.config.model_id == MOSS_MODEL_ID
            assert service.model_loaded

            if idle_exit:
                moss_transport.messages.put(("IDLE_EXIT", None))
            else:
                moss_transport.running = False
            async with asyncio.timeout(2):
                while service.model_loaded:
                    await asyncio.sleep(0.01)
            assert service.current_model_spec == lookup(MOSS_MODEL_ALIAS)

            data = {} if model is None else {"model": model}
            response = await asyncio.wait_for(client.post(
                "/v1/audio/transcriptions", data=data,
                files={"file": ("request.wav", b"audio", "audio/wav")},
            ), timeout=2)
            assert response.status_code == 200
            assert response.json()["model"] == (startup_alias or startup_id)
            _, startup_transport = harness.transports
            assert moss_transport.closed
            assert startup_transport.config.model_id == startup_id
            assert startup_transport.config.engine_type == engine_type
            assert service.current_model_spec == startup_spec
    finally:
        await service.stop_worker()


async def test_cancelled_moss_probe_finishes_before_upload_cleanup() -> None:
    harness = WorkerHarness()
    service = harness.service()
    loop = asyncio.get_running_loop()
    probe_started: asyncio.Future[Path] = loop.create_future()
    release_probe = Event()
    probe_finished = asyncio.Event()
    audio = b"probe input"

    def probe(audio_path: str) -> float:
        upload = Path(audio_path)
        loop.call_soon_threadsafe(probe_started.set_result, upload)
        try:
            assert release_probe.wait(timeout=5)
            assert upload.read_bytes() == audio
            return 1.0
        finally:
            loop.call_soon_threadsafe(probe_finished.set)

    with patch("src.services.execution.probe_audio_duration", side_effect=probe):
        request = asyncio.create_task(service.submit(
            UploadFile(file=BytesIO(audio), filename="request.wav"),
            {"language": "en"}, "cancelled-probe", lookup(MOSS_MODEL_ALIAS),
        ))
        try:
            upload = await asyncio.wait_for(asyncio.shield(probe_started), timeout=2)
            request.cancel()
            await asyncio.sleep(0)
            assert upload.exists()
            assert not request.done()

            release_probe.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(request, timeout=2)
            assert probe_finished.is_set()
            assert not upload.parent.exists()
            assert service.queue_size == 0
            assert harness.transports == []
        finally:
            release_probe.set()
            request.cancel()
            with suppress(asyncio.CancelledError):
                await request
            if probe_started.done():
                await asyncio.wait_for(probe_finished.wait(), timeout=2)
            await service.stop_worker()


async def _switch_and_request(
    old: str, new: str, data: dict[str, str], *, fail_start: bool = False,
) -> tuple[Response, WorkerControl]:
    control = WorkerControl(fail_start=fail_start)
    service = ControlledService(lookup(old), control)
    switch = asyncio.create_task(service.submit(
        UploadFile(file=BytesIO(b"audio"), filename="switch.wav"), {}, "switch", lookup(new),
    ))
    request: asyncio.Task[Response] | None = None
    entered: asyncio.Task[bool] | None = None
    try:
        await asyncio.wait_for(control.starting.wait(), timeout=1)
        async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
            request = asyncio.create_task(client.post(
                "/v1/audio/transcriptions", data=data,
                files={"file": ("request.wav", b"audio", "audio/wav")},
            ))
            entered = asyncio.create_task(control.admitted.wait())
            # On the old implementation invalid requests could fail in the route
            # before reaching submit. Observe either outcome without timing sleeps.
            done, _ = await asyncio.wait({request, entered}, timeout=1, return_when=asyncio.FIRST_COMPLETED)
            assert done, "Request never reached admission or returned an HTTP error"
            control.release.set()
            response = await asyncio.wait_for(request, timeout=1)
        if fail_start:
            with pytest.raises(RuntimeError, match="controlled startup failure"):
                await switch
        else:
            try:
                await switch
            except RuntimeError as exc:
                # A later explicit switch still terminates the old generation.
                assert "terminated" in str(exc) and data.get("model") == "qwen3-asr"
        assert service.queue_size == 0
        assert all(not Path(job.temp_file_path).parent.exists() for _, job in control.jobs)
        return response, control
    finally:
        control.release.set()
        for task in (switch, request, entered):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError, RuntimeError):
                    await task
        await service.stop_worker()


@pytest.mark.asyncio
@pytest.mark.parametrize("placeholder", ["", "whisper-1"])
async def test_response_reports_the_model_selected_after_switch(placeholder: str) -> None:
    response, control = await _switch_and_request(
        "paraformer", "qwen3-asr", {"model": placeholder},
    )
    assert response.status_code == 200
    assert response.json()["model"] == "qwen3-asr"
    assert control.jobs[-1][0] == "qwen3-asr"


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [{"with_timestamp": "true"}, {"output_format": "srt"}])
async def test_new_model_without_timestamps_rejects_before_inference(data: dict[str, str]) -> None:
    response, control = await _switch_and_request("paraformer", NO_TIMESTAMP_MODEL, data)
    assert response.status_code == 400
    assert NO_TIMESTAMP_MODEL in response.json()["detail"]
    assert [job.uid for _, job in control.jobs] == ["switch"]


@pytest.mark.asyncio
async def test_new_model_with_timestamps_accepts_previously_unsupported_request() -> None:
    response, control = await _switch_and_request(
        NO_TIMESTAMP_MODEL, "paraformer", {"with_timestamp": "true"},
    )
    assert response.status_code == 200
    assert response.json()["model"] == "paraformer"
    assert control.jobs[-1][0] == "paraformer"


@pytest.mark.asyncio
async def test_failed_switch_uses_prior_selection_for_passthrough() -> None:
    response, control = await _switch_and_request(
        "paraformer", NO_TIMESTAMP_MODEL, {"with_timestamp": "true"}, fail_start=True,
    )
    assert response.status_code == 200
    assert response.json()["model"] == "paraformer"
    assert [model for model, _ in control.jobs] == ["paraformer"]


@pytest.mark.asyncio
async def test_explicit_selection_is_stable_while_waiting_for_another_switch() -> None:
    response, control = await _switch_and_request(
        "paraformer", NO_TIMESTAMP_MODEL, {"model": "qwen3-asr"},
    )
    assert response.status_code == 200
    assert response.json()["model"] == "qwen3-asr"
    assert [model for model, _ in control.jobs] == [NO_TIMESTAMP_MODEL, "qwen3-asr"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("alias", "params"), [
    (NO_TIMESTAMP_MODEL, {"output_format": "srt"}),
    ("mlx-community/custom", {"with_timestamp": True}),
])
async def test_explicit_invalid_request_never_waits_for_worker(
    alias: str, params: dict[str, object],
) -> None:
    control = WorkerControl()
    service = ControlledService(lookup("paraformer"), control)
    async with service._spawn_lock:
        with pytest.raises(TranscriptionInputError):
            await asyncio.wait_for(service.submit(
                UploadFile(file=BytesIO(b"audio"), filename="request.wav"), params,
                "invalid", lookup(alias),
            ), timeout=1)
    assert not control.starting.is_set()
    assert control.jobs == []


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["jp", "uk"])
@pytest.mark.parametrize(("startup_model", "requested_model"), [
    ("paraformer", "qwen3-asr"),
    ("paraformer", QWEN3_ASR_MODEL_ID),
    ("qwen3-asr", None),
    ("qwen3-asr", "whisper-1"),
    ("paraformer", "mlx-community/custom-Qwen3-ASR"),
])
async def test_qwen_language_is_rejected_before_startup_or_enqueue(
    startup_model: str, requested_model: str | None, language: str,
) -> None:
    control = WorkerControl()
    control.release.set()
    service = ControlledService(lookup(startup_model), control)
    data = {"language": language}
    if requested_model is not None:
        data["model"] = requested_model
    try:
        with patch("src.api.routes.ALLOW_CUSTOM_MODELS", True):
            async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
                response = await client.post(
                    "/v1/audio/transcriptions", data=data,
                    files={"file": ("request.wav", b"audio", "audio/wav")},
                )
        assert (response.status_code, control.starting.is_set(), control.jobs) == (400, False, [])
        assert f"Unsupported Qwen3-ASR language: {language}" in response.json()["detail"]
    finally:
        await service.stop_worker()


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "language"), [
    ("paraformer", "jp"),
    ("qwen3-asr", "auto"),
    ("qwen3-asr", " yue "),
    ("qwen3-asr", "Japanese"),
    ("qwen3-asr", "ja"),
])
async def test_model_language_allowed_by_precheck(model: str, language: str) -> None:
    control = WorkerControl()
    control.release.set()
    service = ControlledService(lookup("paraformer"), control)
    try:
        async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
            response = await client.post(
                "/v1/audio/transcriptions", data={"model": model, "language": language},
                files={"file": ("request.wav", b"audio", "audio/wav")},
            )
        assert response.status_code == 200
        [(selected, job)] = control.jobs
        assert selected == model
        assert job.params["language"] == language
    finally:
        await service.stop_worker()


@pytest.mark.asyncio
async def test_custom_model_returns_its_full_path_identity() -> None:
    control = WorkerControl()
    control.release.set()
    service = ControlledService(lookup("paraformer"), control)
    with patch("src.api.routes.ALLOW_CUSTOM_MODELS", True):
        async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
            response = await client.post(
                "/v1/audio/transcriptions", data={"model": "mlx-community/custom"},
                files={"file": ("request.wav", b"audio", "audio/wav")},
            )
    assert response.status_code == 200
    assert response.json()["model"] == "mlx-community/custom"
    await service.stop_worker()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", [
    "mlx-community/whisper-large-v3", "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
])
@pytest.mark.parametrize(("response_format", "output_format", "with_timestamp"), [
    ("srt", "srt", False), ("vtt", "vtt", False), ("text", "txt", True),
])
async def test_custom_model_family_accepts_timed_output(
    model_id: str, response_format: str, output_format: str, with_timestamp: bool,
) -> None:
    control = WorkerControl()
    control.release.set()
    service = ControlledService(lookup("paraformer"), control)
    try:
        with patch("src.api.routes.ALLOW_CUSTOM_MODELS", True):
            async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
                response = await client.post(
                    "/v1/audio/transcriptions",
                    data={
                        "model": model_id, "response_format": response_format, "with_timestamp": str(with_timestamp),
                    },
                    files={"file": ("request.wav", b"audio", "audio/wav")},
                )
        assert response.status_code == 200, response.text
        assert control.started_models == [model_id]
        [(selected, job)] = control.jobs
        assert selected == model_id
        assert job.params["output_format"] == output_format
        assert job.params["with_timestamp"] is with_timestamp
    finally:
        await service.stop_worker()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", ["mlx-community/parakeet-tdt-0.6b-v2", "mlx-community/custom"])
async def test_custom_model_without_timestamps_rejects_srt_before_startup(model_id: str) -> None:
    control = WorkerControl()
    control.release.set()
    service = ControlledService(lookup("paraformer"), control)
    try:
        with patch("src.api.routes.ALLOW_CUSTOM_MODELS", True):
            async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
                response = await client.post(
                    "/v1/audio/transcriptions", data={"model": model_id, "response_format": "srt"},
                    files={"file": ("request.wav", b"audio", "audio/wav")},
                )
        assert response.status_code == 400
        assert "SRT format requires timestamp support" in response.json()["detail"]
        assert not control.starting.is_set()
        assert control.jobs == []
    finally:
        await service.stop_worker()


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [
    "mlx-community/custom", "iic/custom", "someone/funasr-custom", "iic/SenseVoiceLarge",
])
async def test_custom_model_path_is_rejected_by_default_without_starting_a_worker(model: str) -> None:
    control = WorkerControl()
    control.release.set()
    service = ControlledService(lookup("paraformer"), control)
    async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
        response = await client.post(
            "/v1/audio/transcriptions", data={"model": model},
            files={"file": ("request.wav", b"audio", "audio/wav")},
        )
    assert response.status_code == 400
    assert "Custom model paths are disabled" in response.json()["detail"]
    assert not control.admitted.is_set()
    assert not control.starting.is_set()
    assert control.jobs == []


@pytest.mark.asyncio
async def test_registered_model_id_and_custom_startup_model_stay_requestable_by_default() -> None:
    control = WorkerControl()
    control.release.set()
    service = ControlledService(lookup("paraformer"), control)
    app = _app(service)
    app.state.model_id = "mlx-community/startup-custom"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for model, reported in (
            ("mlx-community/Qwen3-ASR-1.7B-8bit", "qwen3-asr"),
            ("mlx-community/startup-custom", "mlx-community/startup-custom"),
        ):
            response = await client.post(
                "/v1/audio/transcriptions", data={"model": model},
                files={"file": ("request.wav", b"audio", "audio/wav")},
            )
            assert response.status_code == 200
            assert response.json()["model"] == reported
    await service.stop_worker()


@pytest.mark.asyncio
async def test_completion_identity_survives_a_later_runtime_change() -> None:
    class LaterSwitchService(ControlledService):
        def _deliver(self, transport: FakeTransport, job: WorkerJob) -> None:
            super()._deliver(transport, job)
            self._current_model_spec = lookup("paraformer")

    control = WorkerControl()
    control.release.set()
    service = LaterSwitchService(lookup("paraformer"), control)
    async with AsyncClient(transport=ASGITransport(app=_app(service)), base_url="http://test") as client:
        response = await client.post(
            "/v1/audio/transcriptions", data={"model": "qwen3-asr"},
            files={"file": ("request.wav", b"audio", "audio/wav")},
        )
    assert service.current_model_spec == lookup("paraformer")
    assert response.status_code == 200
    assert response.json()["model"] == "qwen3-asr"
    await service.stop_worker()
