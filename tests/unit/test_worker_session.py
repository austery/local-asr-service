"""Worker-session Interface under controlled transport failure and cancellation."""

import asyncio
import logging
import queue
import signal
import threading
from unittest.mock import MagicMock, patch

import pytest

from src.core.base_engine import ErrorKind, get_error_kind
from src.services.worker_session import WorkerRemoteError, WorkerSession, WorkerUnavailableError
from src.workers.model_worker import WorkerJob
from src.workers.transport import ProcessTransport, WorkerAlarmError, WorkerConfig, WorkerTransport
from tests.helpers.worker_transport import FakeTransport, WorkerHarness

CONFIG = WorkerConfig("funasr", "test", 0)
OTHER = WorkerConfig("mlx", "other", 0)


class TerminalTransport(FakeTransport):
    def receive(self) -> object:
        message = super().receive()
        if isinstance(message, Exception):
            raise message
        return message


@pytest.mark.parametrize("previous", ["none", "result", "error", "cancelled"])
async def test_alarm_follows_sent_jobs_after_completion_or_cancellation(
    previous: str, caplog: pytest.LogCaptureFixture,
) -> None:
    transport = TerminalTransport(CONFIG)
    session = WorkerSession(lambda _: transport)
    await session.start(CONFIG)
    try:
        first = session.enqueue(WorkerJob("first", "a.wav", {}))
        second = session.enqueue(WorkerJob("second", "b.wav", {}))
        third = session.enqueue(WorkerJob("third", "c.wav", {}))

        if previous == "result":
            transport.messages.put(("RESULT", "first", "completed"))
            assert await asyncio.wait_for(first, 1) == "completed"
        elif previous == "error":
            transport.messages.put(("ERROR", "first", "invalid_input", "bad input"))
            with pytest.raises(WorkerRemoteError, match="bad input"):
                await asyncio.wait_for(first, 1)
        elif previous == "cancelled":
            first.cancel()
            await asyncio.sleep(0)  # Run the callback that forgets the waiter.
            assert session.pending_count == 2

        transport.messages.put(WorkerAlarmError("worker received SIGALRM"))
        waiters = [first, second, third] if previous == "none" else [second, third]
        errors = await asyncio.wait_for(asyncio.gather(*waiters, return_exceptions=True), 1)
        expected = [ErrorKind.WORKER_UNAVAILABLE] * len(waiters)
        if previous != "cancelled":
            expected[0] = ErrorKind.DEADLINE_EXCEEDED
        assert all(isinstance(error, RuntimeError) for error in errors)
        assert [get_error_kind(error) for error in errors] == expected
        timed_out = "second" if previous in {"result", "error"} else "first"
        assert any(
            record.levelno == logging.ERROR and f"[{timed_out}]" in record.getMessage()
            for record in caplog.records
        )
        assert session.pending_count == 0
    finally:
        await session.close()


async def test_non_alarm_channel_failure_is_internal_for_all_waiters() -> None:
    transport = TerminalTransport(CONFIG)
    session = WorkerSession(lambda _: transport)
    await session.start(CONFIG)
    try:
        first = session.enqueue(WorkerJob("first", "a.wav", {}))
        second = session.enqueue(WorkerJob("second", "b.wav", {}))
        transport.messages.put(RuntimeError("channel failure"))
        errors = await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 1)
        assert [type(error) for error in errors] == [RuntimeError, RuntimeError]
        assert [get_error_kind(error) for error in errors] == [ErrorKind.INTERNAL, ErrorKind.INTERNAL]
    finally:
        await session.close()


async def test_failed_disposal_log_omits_malformed_message_and_close_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    marker = "malformed-result-transcript-marker"
    close_marker = "transport-close-marker"
    transport = FakeTransport(CONFIG)
    session = WorkerSession(lambda _: transport)

    def fail_close() -> None:
        raise OSError(close_marker)

    await session.start(CONFIG)
    try:
        reader = session._reader
        assert reader is not None
        pending = session.enqueue(WorkerJob("running", "a.wav", {}))
        with patch.object(transport, "close", side_effect=fail_close):
            transport.messages.put(("RESULT", marker))
            with pytest.raises(RuntimeError, match=marker):
                await asyncio.wait_for(pending, 1)
            await asyncio.wait_for(reader, 1)
    finally:
        await session.close()

    output = caplog.text
    assert "Worker disposal failed; retaining transport" in output
    assert "builtins.OSError" in output
    assert "builtins.RuntimeError" in output
    assert "test_worker_session.py:" in output
    assert "in fail_close" in output
    assert "worker_session.py:" in output
    assert "in _deliver" in output
    assert marker not in output
    assert close_marker not in output


async def test_failed_send_does_not_take_deadline_attribution() -> None:
    transport = TerminalTransport(CONFIG)
    session = WorkerSession(lambda _: transport)
    await session.start(CONFIG)
    try:
        with patch.object(transport, "send", side_effect=RuntimeError("send failed")):
            with pytest.raises(RuntimeError, match="send failed"):
                session.enqueue(WorkerJob("unsent", "a.wav", {}))
        assert session.pending_count == 0
        running = session.enqueue(WorkerJob("running", "b.wav", {}))
        transport.messages.put(WorkerAlarmError("worker received SIGALRM"))
        with pytest.raises(WorkerRemoteError) as failure:
            await asyncio.wait_for(running, 1)
        assert failure.value.kind is ErrorKind.DEADLINE_EXCEEDED
    finally:
        await session.close()


@pytest.mark.parametrize("exit_code", [-signal.SIGALRM, -signal.SIGSEGV, None], ids=["alarm", "segfault", "no-exit"])
def test_channel_eof_waits_for_exit_status_after_delivering_frames(exit_code: int | None) -> None:
    process = MagicMock(pid=None, exitcode=None)
    with patch("src.workers.transport.multiprocessing.Process", return_value=process):
        transport = ProcessTransport(CONFIG)
    frame = ("RESULT", "complete", "text")
    eof = EOFError()
    try:
        with patch.object(transport._results, "get", side_effect=[frame, eof]):
            transport._receive_messages()
        with patch("src.workers.transport.monotonic", return_value=0) as clock:
            assert transport.receive() == frame
            with pytest.raises(queue.Empty):
                transport.receive()
            clock.return_value = 0.99
            with pytest.raises(queue.Empty):
                transport.receive()
            process.exitcode = exit_code
            if exit_code is None:
                clock.return_value = 1.0
            expected = WorkerAlarmError if exit_code == -signal.SIGALRM else RuntimeError
            with pytest.raises(expected) as failure:
                transport.receive()
            assert failure.type is expected
            assert failure.value.__cause__ is eof
    finally:
        transport.close()


@pytest.mark.parametrize(
    ("config", "eof_consumed"),
    [(CONFIG, True), (OTHER, True), (OTHER, False)],
    ids=["restart", "switch", "switch-before-eof-consumed"],
)
async def test_replacement_waits_for_alarm_classification(config: WorkerConfig, eof_consumed: bool) -> None:
    process = MagicMock(pid=None, exitcode=None)
    process.is_alive.return_value = True
    with patch("src.workers.transport.multiprocessing.Process", return_value=process):
        transport = ProcessTransport(CONFIG)
    replacement = FakeTransport(config)
    transports = iter((transport, replacement))
    session = WorkerSession(lambda _: next(transports))
    frames: queue.Queue[tuple[str, None] | EOFError] = queue.Queue()
    frames.put(("READY", None))
    release_reader = asyncio.Event()
    read_results = session._read_results

    def next_frame() -> object:
        frame = frames.get(timeout=1)
        if isinstance(frame, EOFError):
            raise frame
        return frame

    async def read_when_released(source: WorkerTransport) -> None:
        await release_reader.wait()
        await read_results(source)

    async def replace() -> None:
        if config != CONFIG:
            await session.close(model_switch=True)
        await session.start(config)

    try:
        with (
            patch.object(transport._results, "get", side_effect=next_frame),
            patch.object(session, "_read_results", side_effect=read_when_released),
        ):
            await session.start(CONFIG)
            running = session.enqueue(WorkerJob("running", "a.wav", {}))
            frames.put(EOFError())
            # The transport thread queues EOF while session polling is held back.
            receiver = transport._receive_thread
            assert receiver is not None
            await asyncio.to_thread(receiver.join, 1)
            assert not receiver.is_alive()
        if eof_consumed:
            with pytest.raises(queue.Empty):
                transport.receive()
        assert process.exitcode is None
        assert process.is_alive()

        async with asyncio.timeout(1):
            replacement_checked = asyncio.Event()
            is_alive = transport.is_alive

            def check_liveness() -> bool:
                replacement_checked.set()
                return is_alive()

            with patch.object(transport, "is_alive", side_effect=check_liveness):
                starting = asyncio.create_task(replace())
                try:
                    await replacement_checked.wait()
                    replacement_started_early = replacement.running
                    job_finished_early = running.done()
                    process.close.assert_not_called()
                finally:
                    process.exitcode = -signal.SIGALRM
                    process.is_alive.return_value = False
                    release_reader.set()
                    await starting

            with pytest.raises(WorkerRemoteError) as failure:
                await running
            assert failure.value.kind is ErrorKind.DEADLINE_EXCEEDED
            assert not replacement_started_early
            assert not job_finished_early
        process.close.assert_called_once()
        assert replacement.running
    finally:
        await session.close()


@pytest.mark.parametrize("message", [("LOAD_ERROR", "bad model"), ("WRONG", None), "garbage"])
async def test_startup_message_failure_disposes_and_allows_retry(message: object) -> None:
    harness = WorkerHarness()

    def configure(transport: FakeTransport) -> None:
        transport.ready = False
        transport.messages.put(message)

    harness.configure = configure
    session = WorkerSession(harness.factory)
    with pytest.raises(RuntimeError, match="model|startup"):
        await session.start(CONFIG)
    assert harness.transports[0].closed
    assert not session.alive
    harness.configure = None
    await session.start(CONFIG)
    assert session.alive
    await session.close()


@pytest.mark.parametrize("failure", ["timeout", "death", "cancel", "start"])
async def test_incomplete_startup_reclaims_transport(failure: str) -> None:
    harness = WorkerHarness()
    harness.configure = lambda t: setattr(t, "ready", False)
    session = WorkerSession(harness.factory, startup_timeout=0.03)
    start = asyncio.create_task(session.start(CONFIG))
    transport = await harness.next_transport()
    if failure == "death":
        transport.running = False
    elif failure == "cancel":
        start.cancel()
    elif failure == "start":
        # start() throwing after partial initialization has the same disposal path.
        start.cancel()
        with pytest.raises(asyncio.CancelledError):
            await start
        harness.configure = lambda t: setattr(t, "start_error", RuntimeError("start failed"))
        start = asyncio.create_task(session.start(CONFIG))
    expected = asyncio.CancelledError if failure == "cancel" else RuntimeError
    with pytest.raises(expected):
        await asyncio.wait_for(start, 1)
    assert all(t.closed for t in harness.transports)
    assert not session.alive
    await session.close()


async def test_restart_does_not_wait_forever_for_a_silent_dead_worker() -> None:
    harness = WorkerHarness()
    session = WorkerSession(harness.factory)
    await session.start(CONFIG)
    old = session.enqueue(WorkerJob("old", "a.wav", {}))
    transport = harness.transports[0]
    silent = True

    def receive() -> object:
        if silent:
            raise queue.Empty
        raise RuntimeError("channel closed")

    with (
        patch("src.services.worker_session._EXIT_REASON_TIMEOUT_SECONDS", 0.05),
        patch.object(transport, "receive", side_effect=receive),
    ):
        transport.running = False
        restart = asyncio.create_task(session.start(CONFIG))
        done, _ = await asyncio.wait({restart}, timeout=1)
        silent = False  # Lets an unbounded wait finish, so a regression fails instead of hanging.
        await restart
    assert done
    with pytest.raises(RuntimeError, match="terminated") as caught:
        await old
    assert caught.type is RuntimeError
    assert transport.closed
    await session.close()


async def test_replacement_stops_old_reader_before_new_handshake() -> None:
    harness = WorkerHarness()
    session = WorkerSession(harness.factory)
    await session.start(CONFIG)
    old = session.enqueue(WorkerJob("old", "a.wav", {}))
    await session.start(OTHER)
    with pytest.raises(WorkerUnavailableError, match="terminated"):
        await old
    transport = harness.transports[-1]
    new = session.enqueue(WorkerJob("new", "b.wav", {}))
    # A late message in the old transport cannot steal/resolve new completions.
    harness.transports[0].messages.put(("RESULT", "new", "stale"))
    transport.messages.put(("RESULT", "new", "fresh"))
    assert await asyncio.wait_for(new, 1) == "fresh"
    await session.close()


@pytest.mark.parametrize("message", [
    ("ERROR", "job", "legacy"),
    ("ERROR", "job", "invalid_input", "typed"),
    ("RESULT", "job", "success"),
])
async def test_completion_types_and_capacity_release(message: tuple[str, ...]) -> None:
    harness = WorkerHarness()
    session = WorkerSession(harness.factory)
    await session.start(CONFIG)
    future = session.enqueue(WorkerJob("job", "a.wav", {}))
    assert session.pending_count == 1
    harness.transports[0].messages.put(message)
    if message[0] == "RESULT":
        assert await asyncio.wait_for(future, 1) == "success"
    else:
        with pytest.raises(RuntimeError) as caught:
            await asyncio.wait_for(future, 1)
        if len(message) == 4:
            assert isinstance(caught.value, WorkerRemoteError)
            assert caught.value.kind is ErrorKind.INVALID_INPUT
    assert session.pending_count == 0
    await session.close()


@pytest.mark.parametrize("message", [("RESULT",), ("UNKNOWN", "job", "payload"), ("IDLE_EXIT", None)])
async def test_terminal_message_fails_all_pending(message: object) -> None:
    harness = WorkerHarness()
    session = WorkerSession(harness.factory)
    await session.start(CONFIG)
    futures = [session.enqueue(WorkerJob(str(i), "a.wav", {})) for i in range(2)]
    harness.transports[0].messages.put(message)
    for future in futures:
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(future, 1)
    assert session.pending_count == 0
    await session.close()
    assert harness.transports[0].closed


async def test_cancel_releases_slot_and_duplicate_does_not_replace_original() -> None:
    harness = WorkerHarness()
    session = WorkerSession(harness.factory)
    await session.start(CONFIG)
    first = session.enqueue(WorkerJob("same", "a.wav", {}))
    with pytest.raises(RuntimeError, match="Duplicate"):
        session.enqueue(WorkerJob("same", "b.wav", {}))
    assert not first.done()
    first.cancel()
    assert first.cancelled()
    assert session.pending_count == 0
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError, match="Duplicate"):
        session.enqueue(WorkerJob("same", "c.wav", {}))
    await session.close()


async def test_cancelled_shutdown_waits_for_disposal_before_replacement() -> None:
    entered = threading.Event()
    release = threading.Event()
    harness = WorkerHarness()
    session = WorkerSession(harness.factory)
    await session.start(CONFIG)
    transport = harness.transports[0]
    original_close = transport.close

    def slow_close() -> None:
        entered.set()
        assert release.wait(2), "test did not release cleanup"
        original_close()

    with patch.object(transport, "close", side_effect=slow_close):
        close = asyncio.create_task(session.close())
        assert await asyncio.to_thread(entered.wait, 1)
        close.cancel()
        close.cancel()  # repeated cancellation must not abandon the cleanup task
        replacement = asyncio.create_task(session.start(OTHER))
        try:
            assert len(harness.transports) == 1
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(close, 1)
            await asyncio.wait_for(replacement, 1)
        finally:
            release.set()
    assert transport.closed
    assert len(harness.transports) == 2
    await session.close()


async def test_failed_disposal_blocks_replacement_until_retry_succeeds() -> None:
    harness = WorkerHarness()
    session = WorkerSession(harness.factory)
    await session.start(CONFIG)
    transport = harness.transports[0]
    with patch.object(transport, "close", side_effect=RuntimeError("still alive")):
        with pytest.raises(RuntimeError, match="still alive"):
            await session.start(OTHER)
        assert len(harness.transports) == 1
        assert not session.alive
    await session.start(OTHER)
    assert transport.closed
    await session.close()


@pytest.mark.parametrize("survives_kill", [False, True])
def test_process_transport_checks_liveness_after_each_timed_join(survives_kill: bool) -> None:
    process = MagicMock()
    process.pid = 123
    process.is_alive.return_value = True
    if not survives_kill:
        process.kill.side_effect = lambda: setattr(process.is_alive, "return_value", False)
    with patch("src.workers.transport.multiprocessing.Process", return_value=process):
        transport = ProcessTransport(CONFIG)
    try:
        if survives_kill:
            with pytest.raises(RuntimeError, match="survived SIGKILL"):
                transport.close()
            process.close.assert_not_called()
            process.is_alive.return_value = False
        else:
            transport.close()
        process.terminate.assert_called_once()
        process.kill.assert_called_once()
        assert process.join.call_count == 3
    finally:
        transport.close()


async def test_cancelled_close_waiting_for_startup_still_disposes_started_worker() -> None:
    harness = WorkerHarness()
    harness.configure = lambda t: setattr(t, "ready", False)
    session = WorkerSession(harness.factory)
    startup = asyncio.create_task(session.start(CONFIG))
    transport = await harness.next_transport()
    close = asyncio.create_task(session.close())
    # Yield once so close has entered its lifetime wait before cancellation.
    await asyncio.sleep(0)
    close.cancel()
    transport.messages.put(("READY", None))
    await asyncio.wait_for(startup, 1)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(close, 1)
    assert transport.closed
    assert not session.alive
