"""Exercise the upgrade command with synthetic artifacts and fake process groups."""

import argparse
import hashlib
import json
import shutil
import signal
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import upgrade_test as upgrade
from scripts.upgrade_scoring import InputError, Row

OLD, NEW = "1.4.29", "1.5.0"
CLIP = "zh-synthetic.wav"
TEXT = "Synthetic interview text. Never print this passage."
SEG = dict(start=0, end=10, speaker="Speaker 1", text=TEXT)


def dump(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def read(path: Path) -> dict:
    return json.loads(path.read_text())


@dataclass
class Window:
    directory: Path
    registry: Row

    @property
    def main(self) -> Path:
        return self.directory / "main"

    @property
    def control(self) -> Path:
        return self.directory / "control"

    @property
    def out(self) -> Path:
        return self.directory / "report"

    def report(self, *, control: bool = True) -> tuple[int, dict]:
        self.out.mkdir(exist_ok=True, mode=0o700)
        result = upgrade.score(self.main, self.control if control else None, self.directory,
                               self.out, self.registry)
        assert TEXT not in (self.out / "report.json").read_text()
        assert TEXT not in (self.out / "report.md").read_text()
        return result, read(self.out / "report.json")

    def raw(self, folder: Path, side: str) -> Path:
        return upgrade.artifact(folder, side, "raw")

    def step(self, folder: Path, target: str, *, mode: str = "normal") -> None:
        names = [clip["file"] for clip in self.registry["recordings"]]
        dump(folder / "report.json", dict(verdict="PASS", mode=mode, main_cache_unchanged=True,
                                         performance="not judged" if mode == "accuracy-only" else "judged",
                                         candidates=[dict(kind="pkg", name="funasr", revision=target)],
                                         models=[dict(model="paraformer", clips=[dict(clip=name) for name in names])]))
        for side, version in zip(upgrade.SIDES, (OLD, target), strict=True):
            folder_side = folder / side
            dump(upgrade.artifact(folder, side, "input"),
                 dict(alias="paraformer", clips=self.registry["recordings"]))
            dump(self.raw(folder, side), dict(error=None, python="3.12.15", packages={"FunASR": version, "torch": "2"},
                                             proof=dict(version=version, files=12, changed_files=[],
                                                        prefix=str(folder_side), own_environment=True,
                                                        imported_from=str(folder_side / "lib/funasr/__init__.py")),
                                             clips={name: dict(rtf=0.1, output=dict(text=TEXT, segments=[SEG])) for name in names}))


@pytest.fixture
def window(tmp_path: Path) -> Window:
    audio = tmp_path / "audio" / CLIP
    audio.parent.mkdir()
    audio.write_bytes(b"synthetic audio placeholder")
    ref = tmp_path / "refs/ref.json"
    dump(ref, [SEG])
    clip = dict(file=CLIP, sha256=hashlib.sha256(audio.read_bytes()).hexdigest(), duration_seconds=40,
                reference="ref.json", reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),
                judge=["cer", "cpcer", "der", "speakers", "missed"])
    w = Window(tmp_path, dict(recordings=[clip], sizes={"small": [CLIP]}, variations=[]))
    w.step(w.main, NEW)
    w.step(w.control, OLD)
    return w


def rows_for(report: dict, rule: str) -> list[dict]:
    return [row for row in report["rules"] if row["rule"] == rule]


def test_clean_and_legacy_replays(window: Window) -> None:
    assert window.report()[0] == 0
    for step in (window.main, window.control):
        for side in upgrade.SIDES:
            path = window.raw(step, side)
            raw = read(path)
            del raw["proof"]
            del raw["python"]
            dump(path, raw)
    status, report = window.report()
    assert status == 1
    assert {r["verdict"] for r in rows_for(report, "proof")} == {"REVIEW"}
    assert {r["verdict"] for r in rows_for(report, "cer")} == {"PASS"}


@pytest.mark.parametrize("mode", ["missing", "cut", "reused"])
def test_missing_or_interrupted_control(window: Window, mode: str) -> None:
    if mode == "missing":
        shutil.rmtree(window.control)
    elif mode == "cut":
        (window.control / "report.json").unlink()
    else:
        window.control.rename(window.directory / "unused")
        window.control.symlink_to(window.main, target_is_directory=True)
    assert window.report()[0] == 1


def test_recorded_variation_or_review(window: Window) -> None:
    assert window.report(control=False)[0] == 1
    clip, = window.registry["recordings"]
    metric = dict(ref_n=len(upgrade.scoring.normalize(TEXT)), errors=0, cp_errors=0, der=0,
                  speakers=1, omissions=[])
    entry = dict(package="funasr", date="2027-01-01", python="3.12.15",
                 packages={"funasr": OLD, "torch": "2"}, recordings={CLIP: dict(clip)},
                 runs={CLIP: [metric, metric]})
    window.registry["variations"] = [entry]
    status, report = window.report(control=False)
    assert status == 0
    assert rows_for(report, "cer")[0]["source"] == "recorded 2027-01-01 (entry 1)"
    entry["recordings"] = {}
    status, report = window.report(control=False)
    assert status == 1
    assert rows_for(report, "cer")[0]["reason"] == f"no recorded variation for {OLD}, run again with --control"


@pytest.mark.parametrize(("step", "side", "want"), [("main", "baseline", 1), ("main", "candidate", 2),
                                                     ("control", "baseline", 1), ("control", "candidate", 1)])
@pytest.mark.parametrize("fault", ["lost", "error", "empty"])
def test_completeness(window: Window, step: str, side: str, want: int, fault: str) -> None:
    path = window.raw(getattr(window, step), side)
    raw = read(path)
    if fault == "lost":
        del raw["clips"][CLIP]
    elif fault == "error":
        raw["error"] = TEXT
    else:
        raw["clips"][CLIP]["output"]["segments"] = []
    dump(path, raw)
    status, report = window.report()
    assert status == want
    assert rows_for(report, "complete")[0]["verdict"] == upgrade.SEVERITY[want]


@pytest.mark.parametrize(("fault", "want"), [("version", 2), ("changed", 2), ("foreign", 2),
                                           ("zero-files", 2), ("missing", 1), ("extra", 1), ("shared", 1),
                                           ("unknown-clip", 1), ("nan", 1), ("duplicate", 1)])
def test_bad_evidence(window: Window, fault: str, want: int) -> None:
    path = window.raw(window.main, "candidate")
    raw = read(path)
    if fault == "version":
        raw["packages"]["FunASR"] = OLD
    elif fault == "changed":
        raw["proof"]["changed_files"] = [TEXT]
    elif fault == "foreign":
        raw["proof"]["imported_from"] = "/elsewhere/funasr/__init__.py"
    elif fault == "zero-files":
        raw["proof"]["files"] = 0
    elif fault == "missing":
        del raw["proof"]
    elif fault == "extra":
        raw["packages"]["extra"] = "3"
    elif fault == "shared":
        raw["packages"]["torch"] = "3"
    elif fault == "unknown-clip":
        raw["clips"]["zh-extra.wav"] = raw["clips"][CLIP]
    elif fault == "nan":
        raw["clips"][CLIP]["output"]["segments"][0]["start"] = float("nan")
    dump(path, raw)
    if fault == "duplicate":
        path.write_text(path.read_text().replace('"error": null', '"error": null, "error": null'))
    assert window.report()[0] == want


@pytest.mark.parametrize(("verdict", "status"), [("REVIEW", 1), ("FAIL", 2), ("BASELINE_INVALID", 1), (None, 1)])
@pytest.mark.parametrize("step", ["main", "control"])
def test_upstream_verdict(window: Window, verdict: str | None, status: int, step: str) -> None:
    path = getattr(window, step) / "report.json"
    if verdict is None:
        path.unlink()
    else:
        dump(path, dict(read(path), verdict=verdict, error=TEXT))
    assert window.report()[0] == status


@pytest.mark.parametrize("path", [f"audio/{CLIP}", "refs/ref.json"])
def test_changed_hash(window: Window, path: str) -> None:
    (window.directory / path).write_text(TEXT)
    status, report = window.report()
    assert status == 1
    assert "Changed" in rows_for(report, "input")[0]["reason"]


def test_input_key_order_and_selection(window: Window) -> None:
    path = upgrade.artifact(window.main, "candidate", "input")
    input_ = read(path)
    path.write_text(json.dumps(input_, sort_keys=True))
    assert window.report()[0] == 0
    input_["clips"][0]["sha256"] = "0" * 64
    dump(path, input_)
    assert window.report()[0] == 1


def test_nothing_judged(window: Window) -> None:
    window.registry["recordings"][0]["judge"] = []
    assert window.report()[0] == 1


def test_accuracy_report_and_mode_disagreement(window: Window) -> None:
    window.step(window.main, NEW, mode="accuracy-only")
    assert window.report()[0] == 1
    window.step(window.control, OLD, mode="accuracy-only")
    status, report = window.report()
    assert status == 0
    assert report["performance"] == "not judged"
    assert report["verdict_label"] == "PASS (accuracy only, speed and memory not judged)"
    assert all("rtf" not in item for item in report["recordings"])


def run_args(window: Window, out: Path) -> argparse.Namespace:
    return argparse.Namespace(target=f"pkg:funasr=={NEW}", limit=55, out=out, size="small",
                              list=None, data=window.directory, control=True, accuracy_only=False, go=False)


def fake_host(window: Window, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(upgrade.ab, "primary_checkout", lambda: window.directory)
    monkeypatch.setattr(upgrade, "check_host", lambda *_: ([], []))
    real = subprocess.check_output

    def metadata(args: list[str], **kw: object) -> str:
        if args[1] == "-IB":
            return json.dumps(["3.12.15", {"funasr": OLD, "torch": "2"}])
        return real(args, **kw)

    monkeypatch.setattr(subprocess, "check_output", metadata)


def test_dry_run_and_refusal(window: Window, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_host(window, monkeypatch)
    args = run_args(window, window.out)
    monkeypatch.setattr(upgrade, "run_steps", lambda *_: pytest.fail("Dry run launched a step"))
    assert upgrade.run(args, window.registry) == 1
    assert not args.out.exists()
    for target in ("pkg:mlx==1.2.3", "hf:foo/bar", "ms:paraformer", "pkg:funasr==invalid"):
        args.target = target
        with pytest.raises(InputError, match="Paraformer only"):
            upgrade.run(args, window.registry)


def test_run_scores_steps_and_requires_fresh_output(window: Window, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_host(window, monkeypatch)
    args = run_args(window, window.out)
    args.go = True
    calls = []

    def fake_execute(log: Path, command: list[str], _deadline: float) -> int:
        target = command[command.index("--candidate") + 1].split("==")[1]
        folder = Path(command[command.index("--out") + 1])
        assert log == args.out / f"{folder.name}.log"
        calls.append(target)
        window.step(folder, target)
        return 0

    monkeypatch.setattr(upgrade, "execute", fake_execute)
    assert upgrade.run(args, window.registry) == 0
    assert read(args.out / "report.json")["verdict"] == "PASS"
    assert calls == [NEW, OLD]
    with pytest.raises(InputError, match="empty"):
        upgrade.run(args, window.registry)
    assert calls == [NEW, OLD]


@pytest.mark.parametrize("target", [OLD, f"v{OLD}.0"])
def test_run_refuses_installed_version(window: Window, monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    fake_host(window, monkeypatch)
    args = run_args(window, window.out)
    args.go, args.target = True, f"pkg:funasr=={target}"
    monkeypatch.setattr(upgrade, "run_steps", lambda *_: pytest.fail("Launched a same-version main step"))
    with pytest.raises(InputError, match="installed baseline version"):
        upgrade.run(args, window.registry)
    assert not args.out.exists()


def test_score_same_version_main_needs_review(window: Window) -> None:
    window.step(window.main, OLD)
    status, report = window.report()
    assert status == 1
    assert rows_for(report, "version")[0]["verdict"] == "REVIEW"
    assert rows_for(report, "cer")[0]["verdict"] == "PASS"


def test_owned_group_escalates_on_timeout(window: Window, monkeypatch: pytest.MonkeyPatch) -> None:
    observed = []
    fake_time = iter(range(0, 1000, 5))
    monkeypatch.setattr(upgrade.time, "monotonic", lambda: next(fake_time))
    monkeypatch.setattr(upgrade.time, "sleep", lambda _: None)

    def fake_kill(pid: int, sig: int) -> None:
        assert pid == 123
        if sig:
            observed.append(sig)
        if signal.SIGKILL in observed and not sig:
            raise ProcessLookupError

    def spawn(*args: object, **kw: object) -> SimpleNamespace:
        assert kw["start_new_session"] is True
        assert kw["stdout"].name == str(window.directory / "process.log")
        assert kw["stderr"] == subprocess.STDOUT
        return SimpleNamespace(pid=123, poll=lambda: None, wait=wait)

    def wait(*, timeout: float) -> None:
        assert timeout == 0
        raise subprocess.TimeoutExpired(sys.executable, timeout)

    monkeypatch.setattr(upgrade.os, "killpg", fake_kill)
    monkeypatch.setattr(upgrade.subprocess, "Popen", spawn)
    with pytest.raises(subprocess.TimeoutExpired):
        upgrade.execute(window.directory / "process.log", [sys.executable], 0)
    assert observed == [signal.SIGINT, signal.SIGTERM, signal.SIGKILL]


def test_output_requires_empty_directory_outside_worktrees(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="outside every Git worktree"):
        upgrade.private_out(upgrade.ab.ROOT / "new-upgrade-output")
    out = tmp_path / "report"
    upgrade.private_out(out, create=True)
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    out.chmod(0o755)
    upgrade.private_out(out, create=True)
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    (out / "previous.log").touch()
    with pytest.raises(InputError, match="empty"):
        upgrade.private_out(out)


@pytest.mark.parametrize("step", ["main", "control"])
def test_score_output_cannot_be_inside_input(window: Window, monkeypatch: pytest.MonkeyPatch, step: str) -> None:
    registry = window.directory / "registry.json"
    dump(registry, window.registry)
    monkeypatch.setattr(upgrade, "DATA", registry)
    out = getattr(window, step) / "nested" / "report"
    args = ["score", "--main", str(window.main), "--control", str(window.control),
            "--data", str(window.directory), "--out", str(out)]
    assert upgrade.main(args) == 3
    assert not out.exists()


def test_unreferenced_list_clip_reports_upstream_counts(window: Window) -> None:
    audio = window.directory / "audio/zh-extra.wav"
    audio.write_bytes(b"fake clip")
    clip = {"file": audio.name, "sha256": upgrade.ab.sha256_file(audio), "duration_seconds": 40}
    for side in upgrade.SIDES:
        path = upgrade.artifact(window.main, side, "input")
        request = read(path)
        request["clips"].append(clip)
        dump(path, request)
        path = window.raw(window.main, side)
        raw = read(path)
        raw["clips"][audio.name] = raw["clips"][CLIP]
        dump(path, raw)
    path = window.main / "report.json"
    stats = dict(clip=audio.name, cer_change=0.02, wer_change=0.03,
                 baseline_structure={"speakers": 1}, candidate_structure={"speakers": 2})
    dump(path, dict(read(path), models=[dict(model="paraformer", clips=[dict(clip=CLIP), stats])]))
    status, report = window.report()
    assert status == 0
    (item,) = [item for item in report["recordings"] if "cer_change" in item]
    assert item == dict(file=audio.name, run="main", reference="no reference", cer_change=0.02,
                        wer_change=0.03, baseline_speakers=1, candidate_speakers=2)


def test_same_named_list_clip_must_keep_registry_hash(window: Window) -> None:
    clip = dict(window.registry["recordings"][0], sha256="0" * 64)
    with pytest.raises(InputError, match="Committed clip hash"):
        upgrade.selection([clip], window.registry)


@pytest.mark.parametrize("accuracy", [False, True])
def test_host_blockers_and_accuracy_notes(window: Window, monkeypatch: pytest.MonkeyPatch, accuracy: bool) -> None:
    def probe(ports: list[int]) -> None:
        assert ports == [50700]
        raise RuntimeError("port occupied")

    def fake_command(command: list[str], **_: object) -> str:
        if command[0] == "ps":
            return ("44444 1 /splash serve-native\n44445 1 node transcription.entrypoint\n"
                    "44446 1 /bin/claude --print task\n44447 1 /bin/ollama serve\n"
                    "44448 1 python upstream_ab.py ab\n44449 1 /bin/Runner.Worker\n")
        return ("page size of 16384 bytes\nPages free: 1048576.\n"
                "Pages inactive: 0.\nPages speculative: 0.\n")

    monkeypatch.setattr(upgrade.ab, "configured_port", lambda *_: 50700)
    monkeypatch.setattr(upgrade.ab, "ensure_service_stopped", probe)
    monkeypatch.setattr(upgrade.subprocess, "check_output", fake_command)
    monkeypatch.setattr(upgrade.shutil, "disk_usage", lambda _: SimpleNamespace(free=15 * upgrade.GIB))
    blockers, notes = upgrade.check_host(Path("python"), window.directory, window.out, accuracy)
    for name in ("Splash", "model server", "other A/B", "CI job"):
        assert any(name in item for item in blockers)
    for name in ("50700", "agent job", "PureSubs"):
        assert any(name in item for item in (notes if accuracy else blockers))
        assert not any(name in item for item in (blockers if accuracy else notes))


def test_nonfinite_unused_metadata_and_unreadable_json(window: Window) -> None:
    path = window.raw(window.main, "candidate")
    raw = read(path)
    raw["unused"] = float("nan")
    dump(path, raw)
    assert window.report()[0] == 1
    path.write_text('{"packages":')
    assert window.report()[0] == 1


@pytest.mark.parametrize("exc", [KeyboardInterrupt, RuntimeError])
def test_group_cleanup_on_wait_exception(window: Window, monkeypatch: pytest.MonkeyPatch,
                                         exc: type[BaseException]) -> None:
    stopped = []

    def wait(*, timeout: float) -> None:
        assert timeout > 0
        raise exc

    process = SimpleNamespace(wait=wait)
    monkeypatch.setattr(upgrade.subprocess, "Popen", lambda *_a, **_kw: process)
    monkeypatch.setattr(upgrade, "stop_group", stopped.append)
    with pytest.raises(exc):
        upgrade.execute(window.directory / "process.log", [sys.executable], upgrade.time.monotonic() + 60)
    assert stopped == [process]


@pytest.mark.parametrize(("pages", "disk", "reason"), [
    (1048575, 15, "memory"), (1048576, 14, "disk"), (1048576, 15, None),
])
def test_resource_minimums(window: Window, monkeypatch: pytest.MonkeyPatch,
                           pages: int, disk: int, reason: str | None) -> None:
    monkeypatch.setattr(upgrade.ab, "configured_port", lambda *_: 50700)
    monkeypatch.setattr(upgrade.ab, "ensure_service_stopped", lambda _: None)
    monkeypatch.setattr(upgrade.subprocess, "check_output", lambda cmd, **_:
                        "" if cmd[0] == "ps" else
                        f"page size of 16384 bytes\nPages free: {pages}.\n"
                        "Pages inactive: 0.\nPages speculative: 0.\n")
    monkeypatch.setattr(upgrade.shutil, "disk_usage", lambda _: SimpleNamespace(free=disk * upgrade.GIB))
    blockers, notes = upgrade.check_host(Path("python"), window.directory, window.out, False)
    assert not notes
    if reason:
        assert len(blockers) == 1 and reason in blockers[0]
    else:
        assert not blockers


def test_report_redacts_unexpected_mode_and_package_label(window: Window) -> None:
    path = window.main / "report.json"
    dump(path, dict(read(path), mode=TEXT))
    assert window.report()[0] == 1
    window.step(window.main, NEW)
    path = window.raw(window.main, "baseline")
    dump(path, dict(read(path), packages={"funasr": TEXT}))
    assert window.report(control=False)[0] == 1


@pytest.mark.parametrize("fault", [None, "hash", "duration", "duplicate", "missing"])
def test_control_selection_compares_recording_identity(window: Window, fault: str | None) -> None:
    extra = "zh-second.wav"
    shutil.copyfile(window.directory / "audio" / CLIP, window.directory / "audio" / extra)
    window.registry["recordings"].append(dict(window.registry["recordings"][0], file=extra))
    window.step(window.main, NEW)
    window.step(window.control, OLD)
    for side in upgrade.SIDES:
        path = upgrade.artifact(window.control, side, "input")
        request = read(path)
        clips = request["clips"]
        clips.reverse()
        if fault == "hash":
            clips[0]["sha256"] = "0" * 64
        elif fault == "duration":
            clips[0]["duration_seconds"] += 1
        elif fault == "duplicate":
            clips.append(clips[0])
        elif fault == "missing":
            clips.pop()
        dump(path, request)
    status, report = window.report()
    assert status == (1 if fault else 0)
    assert len(rows_for(report, "input")) == (1 if fault else 0)


@pytest.mark.parametrize("kind", ["silence", "no reference"])
def test_pass_needs_a_cer_recording(window: Window, kind: str) -> None:
    clip, = window.registry["recordings"]
    if kind == "silence":
        clip.update(judge=["silence"], silence={"start": 15, "end": 30})
    else:
        window.registry["recordings"] = []
        path = window.main / "report.json"
        report = read(path)
        report["models"][0]["clips"][0].update(
            cer_change=0, wer_change=0, baseline_structure={"speakers": 1},
            candidate_structure={"speakers": 1},
        )
        dump(path, report)
    status, report = window.report(control=kind == "silence")
    assert status == 1
    assert rows_for(report, "reference")[0]["verdict"] == "REVIEW"
    assert all(row["verdict"] == "PASS" for row in report["rules"] if row["rule"] != "reference")


def test_run_interruption_keeps_review_report(window: Window, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_host(window, monkeypatch)
    args = run_args(window, window.out)
    args.go = True
    calls = []

    def cut(log: Path, command: list[str], _deadline: float) -> int:
        calls.append(log)
        folder = Path(command[command.index("--out") + 1])
        window.step(folder, NEW)
        (folder / "report.json").unlink()
        raise subprocess.TimeoutExpired(command, 0)

    monkeypatch.setattr(upgrade, "execute", cut)
    assert upgrade.run(args, window.registry) == 1
    assert calls == [args.out / "main.log"]
    report = read(args.out / "report.json")
    assert report["verdict"] == "REVIEW"
    assert rows_for(report, "complete")[0]["verdict"] == "REVIEW"
    assert TEXT not in (args.out / "report.md").read_text()


@pytest.mark.parametrize("field", ["packages", "python"])
def test_control_environment_must_match_main(window: Window, field: str) -> None:
    for side in upgrade.SIDES:
        path = window.raw(window.control, side)
        raw = read(path)
        raw[field] = raw["packages"] | {"torch": "3"} if field == "packages" else "3.12.16"
        dump(path, raw)
    status, report = window.report()
    assert status == 1
    assert [row["rule"] for row in report["rules"] if row["verdict"] != "PASS"] == ["control"]


def test_group_of_zombies_counts_as_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_kill(_pid: int, sig: int) -> None:
        if not sig:
            raise PermissionError

    monkeypatch.setattr(upgrade.os, "killpg", fake_kill)
    upgrade.stop_group(SimpleNamespace(pid=123, poll=lambda: 0))
