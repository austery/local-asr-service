"""Run or replay the Paraformer package upgrade test."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Never, cast

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import upgrade_scoring as scoring
from scripts import upstream_ab as ab
from scripts.upgrade_scoring import Evidence, InputError, Row, load, number, obj, require, rows

DATA = ab.DATA / "upgrade-test-data.json"
SIDES = ("baseline", "candidate")
ERRORS = (*scoring.ERRORS, RuntimeError, subprocess.SubprocessError)
HEAVY = {
    "Splash": r"/splash serve-native",
    "PureSubs transcription worker": r"transcription\.entrypoint",
    "PureSubs content worker": r"content-generation\.entrypoint",
    "model server": r"mlx_lm|llama-server|ollama (serve|runner)|vllm|whisper-server|LM Studio.*(server|worker)",
    "other A/B run": r"upstream_ab\.py ab\b|upgrade_test\.py run\b",
    "agent job": r"(^|/)(codex|agy|gemini)\b.* (exec|-p|--print)( |$)|(^|/)claude\b.* (-p|--print)( |$)",
    "CI job": r"Runner\.Worker",
}
GIB = 1 << 30
SEVERITY = ("PASS", "REVIEW", "FAIL")
MODES = ("normal", "accuracy-only")


def error_reason(exc: BaseException) -> str:
    return str(exc) if isinstance(exc, InputError) else type(exc).__name__


def version(value: object) -> str:
    require(isinstance(value, str) and ab.VERSION.fullmatch(value), "Invalid FunASR version")
    return cast(str, value)


def ancestor(path: Path) -> Path:
    return next(p for p in (path, *path.parents) if p.is_dir())


def private_out(path: Path, *, create: bool = False, inputs: tuple[Path, ...] = ()) -> Path:
    path = path.resolve()
    require(
        not any(path.is_relative_to(p.resolve()) for p in inputs), "Output is inside an input step"
    )
    outside = not any((p / ".git").exists() for p in (path, *path.parents))
    require(outside, "Output must be outside every Git worktree")
    empty = not path.exists() or (path.is_dir() and not any(path.iterdir()))
    require(empty, "Output must be empty")
    if create:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.chmod(0o700)
    return path


def clip_key(item: Row) -> tuple[str, str, float]:
    name, sha = item["file"], item["sha256"]
    file_ok = isinstance(name, str) and re.fullmatch(r"(?:zh|en)-[\w.-]+\.wav", name)
    require(file_ok and isinstance(sha, str) and ab.SHA256.fullmatch(sha), "Invalid clip identity")
    duration = number(item["duration_seconds"])
    require(duration > 0, "Invalid clip duration")
    return cast(str, name), cast(str, sha), duration


def selection(items: object, registry: Row) -> list[Row]:
    approved = rows(registry["recordings"])
    committed = {r["file"]: r for r in approved}
    require(len(committed) == len(approved), "Duplicate recording in upgrade-test data")
    clips = []
    for item in rows(items):
        name, sha, duration = clip_key(item)
        known = committed.get(name)
        if known:
            require(known["sha256"] == sha, f"Committed clip hash differs for {name}")
            require(known["duration_seconds"] == duration, "Committed clip duration differs")
        clips.append(known or dict(file=name, sha256=sha, duration_seconds=duration))
    require(clips and len({r["file"] for r in clips}) == len(clips), "Empty or duplicate selection")
    return clips


def inputs(directory: Path, clips: list[Row]) -> dict[str, list[scoring.Segment]]:
    refs = {}
    for clip in clips:
        name = str(clip["file"])
        digest = ab.sha256_file(directory / "audio" / name)
        require(digest == clip["sha256"], f"Changed audio hash for {name}")
        if "reference" in clip:
            content = (directory / "refs" / str(clip["reference"])).read_bytes()
            require(
                hashlib.sha256(content).hexdigest() == clip["reference_sha256"],
                f"Changed reference hash for {name}",
            )
            refs[name] = scoring.segments(load(content))
    return refs


@dataclass
class Report:
    mode: str = "normal"
    baseline: str = "unknown"
    target: str = "unknown"
    notes: list[str] = field(default_factory=list)
    rules: list[Row] = field(default_factory=list)
    recordings: list[Row] = field(default_factory=list)

    def review(self, name: str, label: str, reason: str) -> None:
        self.rules.append(scoring.rule(name, label, "REVIEW", reason))

    def finish(self, out: Path | None) -> int:
        status = max((SEVERITY.index(str(r["verdict"])) for r in self.rules), default=1)
        verdict = SEVERITY[status]
        accuracy = self.mode == "accuracy-only"
        label = f"{verdict} (accuracy only, speed and memory not judged)" if accuracy else verdict
        limits = ["HTTP is not checked."]
        if accuracy:
            limits.append("Speed and memory are not judged.")
        title = f"{self.mode} · FunASR {self.baseline} → {self.target}"
        lines = [f"# {label}", "", title, "", *limits, *dict.fromkeys(self.notes)]
        lines += table(self.rules, "rule clip verdict d v source reason")
        headings = "file run reference cer cpcer der speakers omitted_s cer_change wer_change"
        headings += " baseline_speakers candidate_speakers"
        lines += table(self.recordings, headings, details=False)
        text = "\n".join(lines)
        if out:
            (out / "report.md").write_text(text + "\n", encoding="utf-8")
            data = dict(vars(self), verdict=verdict, verdict_label=label, limits=limits)
            data["performance"] = "not judged" if accuracy else "judged"
            ab.write_json(out / "report.json", data)
        print(label if out else text)
        return status


def table(entries: list[Row], headings: str, *, details: bool = True) -> list[str]:
    columns = headings.split()
    header = [*columns, "details"] if details else columns
    lines = [[], header, ["---"] * len(header)]
    for row in entries:
        cells = [str(row.get(key, "")) for key in columns]
        if details:
            rest = {key: val for key, val in row.items() if key not in columns}
            cells.append(json.dumps(rest) if rest else "")
        lines.append(cells)
    return ["| " + " | ".join(cells) + " |" if cells else "" for cells in lines]


def artifact(folder: Path, side: str, name: str) -> Path:
    return folder / side / "paraformer" / f"{name}.json"


@dataclass
class Step:
    summary: Row
    request: list[Row]
    sides: tuple[Row, Row]
    intact: bool

    @classmethod
    def read(cls, folder: Path, report: Report, label: str) -> "Step":
        intact = True

        def read(path: Path, item: str) -> Row:
            nonlocal intact
            try:
                return obj(load(path))
            except ERRORS as exc:
                intact = False
                reason = f"{item}: {error_reason(exc)}. Recover the artifacts or rerun."
                report.review("input", label, reason)
                return {}

        summary = read(folder / "report.json", "upstream report")
        base, new = [read(artifact(folder, side, "input"), f"{side} input") for side in SIDES]
        if not base or base != new or base.get("alias", "paraformer") != "paraformer":
            intact = False
            report.review("input", label, "Side inputs differ or are missing. Verify and rerun.")
        baseline, candidate = [read(artifact(folder, s, "raw"), f"{s} results") for s in SIDES]
        return cls(summary, rows(base.get("clips", [])), (baseline, candidate), intact)


def upstream_target(summary: Row) -> str:
    candidates = rows(summary["candidates"])
    require(len(candidates) == 1, "Expected a single FunASR package")
    item = candidates[0]
    require((item["kind"], item["name"]) == ("pkg", "funasr"), "Expected a FunASR package")
    return version(item["revision"])


def read_side(
    raw: Row, clips: list[Row], refs: dict[str, list[scoring.Segment]], report: Report, label: str
) -> tuple[dict[str, Row], bool]:
    found, scores = obj(raw.get("clips", {})), {}
    if found.keys() - {c["file"] for c in clips}:
        report.review("input", label, "Remove results outside the selection and rerun.")
    broken = raw.get("error", True) is not None
    for clip in clips:
        name = str(clip["file"])
        try:
            require(name in found, "Missing recording")
            item = obj(found[name])
            hyp = scoring.segments(obj(item["output"])["segments"])
            end = number(clip["duration_seconds"]) + 0.05
            require(all(s["end"] <= end for s in hyp), "Segment exceeds recording bounds")
            details: Row = {"reference": "no reference"}
            if name in refs:
                scores[name] = scoring.score_clip(refs[name], hyp, clip)
                details = dict(scores[name])
            if report.mode != "accuracy-only":
                details["rtf"] = number(item["rtf"])
            report.recordings.append(dict(details, file=name, run=label))
        except ERRORS as exc:
            broken = True
            report.review("recording", name, f"{label}: {error_reason(exc)}. Rerun the recording.")
    return scores, broken


def upstream_rule(summary: Row, label: str, report: Report, clips: list[Row]) -> None:
    verdict, cache = summary.get("verdict"), summary.get("main_cache_unchanged")
    if cache is False:
        verdict = "FAIL"
    elif verdict not in SEVERITY or (verdict == "PASS" and cache is not True):
        verdict = "REVIEW"
    reason = "Resolve the upstream A/B evidence and rerun."
    report.rules.append(scoring.rule("upstream_ab", label, str(verdict), reason))
    if not summary:
        return
    accuracy = summary.get("performance") == "not judged"
    mode = summary.get("mode", "normal")
    require(mode == report.mode and (mode == "accuracy-only") == accuracy, "Step mode differs")
    expected = {c["file"]: c for c in clips}
    models = rows(summary.get("models", []))
    if not models and verdict != "PASS":
        return
    require(
        len(models) == 1 and models[0]["model"] == "paraformer", "Unexpected upstream model report"
    )
    comparisons = rows(models[0]["clips"])
    found = {r["clip"] for r in comparisons}
    require(
        len(found) == len(comparisons) and found <= expected.keys(),
        "Duplicate or unselected upstream recording",
    )
    require(
        verdict != "PASS" or found == expected.keys(),
        "PASS report is missing recording comparisons",
    )
    for item in comparisons:
        name = item["clip"]
        if "reference" not in expected[name]:
            details = {k: number(item[k]) for k in ("cer_change", "wer_change")}
            for side in SIDES:
                details[f"{side}_speakers"] = number(obj(item[f"{side}_structure"])["speakers"])
            report.recordings.append(
                dict(file=name, run=label, reference="no reference", **details)
            )


def score_step(
    step: Step, clips: list[Row], refs: dict[str, list[scoring.Segment]], report: Report, label: str
) -> tuple[list[dict[str, Row]], list[bool]]:
    runs, broken = [], []
    try:
        upstream_rule(step.summary, label, report, clips)
        actual = sorted(map(clip_key, step.request))
        require(actual == sorted(map(clip_key, clips)), "Step input differs from the selection")
        if step.summary:
            target = report.target if label == "main" else report.baseline
            require(upstream_target(step.summary) == target, "Step package target differs")
    except ERRORS as exc:
        report.review("input", label, f"{error_reason(exc)}. Verify inputs and rerun.")
    for side, raw in zip(SIDES, step.sides, strict=True):
        role = f"{label} {side}"
        data, bad = read_side(raw, clips, refs, report, role)
        runs.append(data)
        broken.append(bad)
        candidate = role == "main candidate"
        expected = report.target if candidate else report.baseline
        report.rules.append(scoring.proof_rule(raw, expected, candidate, role))
    report.rules.append(scoring.package_rule(*step.sides, label))
    return runs, broken


def score(  # noqa: PLR0913
    main: Path,
    control: Path | None,
    data: Path,
    out: Path | None,
    registry: Row,
    *,
    prepared: tuple[Report, list[Row]] | None = None,
) -> int:
    report = prepared[0] if prepared else Report()
    try:
        step = Step.read(main, report, "main")
        raw = step.sides[0]
        base = Evidence(scoring.package_versions(raw.get("packages", {})), raw.get("python"))
        if not prepared:
            if base.packages:
                report.baseline = version(base.packages.get("funasr"))
            if step.summary:
                report.target = upstream_target(step.summary)
                mode = step.summary.get("mode", "normal")
                require(mode in MODES, "Unknown A/B mode")
                report.mode = str(mode)
        versions = (report.baseline, report.target)
        if "unknown" not in versions and len(set(map(ab.version_key, versions))) == 1:
            report.review("version", "main", "Use different FunASR versions for main.")
        clips = prepared[1] if prepared else selection(step.request, registry)
        refs = inputs(data, clips)
        runs, breaks = score_step(step, clips, refs, report, "main")
        complete = step.intact and not breaks[0]
        if control:
            require(
                control.resolve() != main.resolve(), "The main step cannot also be its own control"
            )
            old = Step.read(control, report, "control")
            selected = [c for c in clips if c["file"] in refs]
            old_runs, old_breaks = score_step(old, selected, refs, report, "control")
            runs.extend(old_runs)
            complete &= old.intact and not any(old_breaks)
            pins = scoring.package_versions(old.sides[0].get("packages", {}))
            if pins != base.packages or any(
                side.get("python") != base.python for side in old.sides
            ):
                report.review(
                    "control", "all", "Match the control environment to the main baseline."
                )
        verdict = ("FAIL" if breaks[1] else "PASS") if complete else "REVIEW"
        report.rules.append(
            scoring.rule("complete", "all", verdict, "Rerun interrupted, missing or broken steps.")
        )
        report.rules.extend(scoring.judge(clips, runs, registry, base))
    except (*ERRORS, KeyboardInterrupt) as exc:
        report.review("input", "all", f"{error_reason(exc)}. Verify inputs and rerun.")
    return report.finish(out)


def check_host(
    python: Path, primary: Path, out: Path, accuracy: bool
) -> tuple[list[str], list[str]]:
    blockers: list[str] = []
    notes: list[str] = []
    ports = {ab.configured_port(python, root) for root in (primary, ab.ROOT)}
    for port in ports | {ab.DEFAULT_PORT}:
        try:
            ab.ensure_service_stopped([port])
        except RuntimeError:
            (notes if accuracy else blockers).append(
                f"Port {port} is in use or could not be checked."
            )
    ps = subprocess.check_output(["ps", "-axo", "pid=,ppid=,command="], text=True)
    processes = [line.split(None, 2) for line in ps.splitlines()]
    parents = {int(pid): int(ppid) for pid, ppid, _ in processes}
    own, pid = set(), os.getpid()
    while pid in parents and pid not in own:
        own.add(pid)
        pid = parents[pid]
    for pid_text, _, command in processes:
        if int(pid_text) in own:
            continue
        for name, pattern in HEAVY.items():
            if re.search(pattern, command):
                dest = notes if accuracy and name.startswith(("PureSubs", "agent")) else blockers
                dest.append(f"{name} is running (pid {int(pid_text)}).")
    vm = subprocess.check_output(["vm_stat"], text=True)
    page = re.search(r"page size of (\d+)", vm)
    require(page, "Could not read the host memory counters")
    values = dict(re.findall(r"^(Pages [a-z]+):\s+(\d+)", vm, re.M))
    free = sum(int(values[k]) for k in ("Pages free", "Pages inactive", "Pages speculative"))
    if int(cast(re.Match[str], page)[1]) * free < 16 * GIB:
        blockers.append("At least 16 GiB of available memory is required.")
    if shutil.disk_usage(ancestor(out)).free < 15 * GIB:
        blockers.append("At least 15 GiB of free disk space is required.")
    return blockers, notes


def stop_group(process: subprocess.Popen[bytes]) -> None:
    for sig, grace in ((signal.SIGINT, 30), (signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        try:
            os.killpg(process.pid, sig)
            end = time.monotonic() + grace
            while time.monotonic() < end:
                process.poll()
                os.killpg(process.pid, 0)
                time.sleep(0.1)
        # macOS raises PermissionError when only zombies are left in the group.
        except (ProcessLookupError, PermissionError):
            process.poll()
            return
    raise InputError("The A/B process group did not exit")


def execute(log_path: Path, command: list[str], deadline: float) -> int:
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command, cwd=ab.ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            return process.wait(timeout=max(0, deadline - time.monotonic()))
        finally:
            stop_group(process)


def interrupt(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def run_steps(
    args: argparse.Namespace,
    out: Path,
    steps: list[tuple[str, str, list[Row]]],
    python: Path,
    report: Report,
) -> None:
    deadline = time.monotonic() + args.limit * 60
    handler = signal.signal(signal.SIGTERM, interrupt)
    try:
        for label, target, clips in steps:
            blockers, notes = check_host(python, python.parents[2], out, args.accuracy_only)
            report.notes.extend(notes + blockers)
            require(not blockers and clips and time.monotonic() < deadline, "Step could not start")
            manifest = out / f"{label}-clips.json"
            entries = [dict(c, purpose="Paraformer upgrade test") for c in clips]
            ab.write_json(manifest, {"clips": entries})
            folder = out / label
            command = [sys.executable, "-B", str(ab.ROOT / "scripts/upstream_ab.py"), "ab"]
            command += ["--candidate", f"pkg:funasr=={target}", "--out", str(folder)]
            command += [
                "--clips",
                str(args.data.resolve() / "audio"),
                "--clip-manifest",
                str(manifest),
            ]
            command += ["--baseline-python", str(python)]
            if args.accuracy_only:
                command.append("--accuracy-only")
            code = execute(out / f"{label}.log", command, deadline)
            ended = code in (0, 1, 2) and (folder / "report.json").is_file()
            require(ended, "Step did not finish writing its upstream report")
    except (*ERRORS, KeyboardInterrupt) as exc:
        report.review("complete", "run", f"{error_reason(exc)}. Start again in a fresh directory.")
    finally:
        signal.signal(signal.SIGTERM, handler)


def print_plan(
    steps: list[tuple[str, str, list[Row]]],
    refs: dict[str, list[scoring.Segment]],
    registry: Row,
    base: Evidence,
) -> None:
    baseline = base.packages["funasr"]
    controlled = any(label == "control" for label, _, _ in steps)
    for label, target_version, selected in steps:
        # Measured on 2027-01-01: 176 minutes of audio per side took 21 minutes.
        minutes = 2 + 0.11 * sum(number(c["duration_seconds"]) for c in selected) / 60
        change = f"FunASR {baseline} → {target_version}"
        print(f"{label}: {change}, {len(selected)} recordings, about {minutes:.0f} minutes.")
    for clip in steps[0][2]:
        if clip.get("judge"):
            segments = refs.get(str(clip["file"]), [])
            ref_n = sum(len(scoring.normalize(s["text"])) for s in segments)
            source = "control" if controlled else scoring.recorded(registry, base, clip, ref_n)[1]
            print(f"{clip['file']}: {source}")


def run(args: argparse.Namespace, registry: Row) -> int:
    target = args.target.removeprefix("pkg:funasr==")
    valid = target != args.target and ab.VERSION.fullmatch(target)
    require(valid, "Paraformer only. Use pkg:funasr==VERSION.")
    require(math.isfinite(args.limit * 60) and args.limit > 0, "Invalid time limit")
    out = private_out(args.out)
    sizes = obj(registry["sizes"])
    approved = rows(registry["recordings"])
    if args.list:
        items = obj(load(args.list))["clips"]
    else:
        names = cast(list[str], sizes[args.size])
        items = [c for c in approved if c["file"] in names]
    clips = selection(items, registry)
    input_problem = None
    try:
        refs = inputs(args.data, clips)
    except ERRORS as exc:
        refs = {}
        input_problem = f"{error_reason(exc)}. Verify benchmark input files."
    primary = ab.primary_checkout()
    python = primary / ".venv/bin/python"
    code = (
        "import json,platform,importlib.metadata as m; "
        "print(json.dumps([platform.python_version(), {d.metadata['Name']:d.version for d in m.distributions()}]))"
    )
    py, packages = json.loads(subprocess.check_output([str(python), "-IB", "-c", code], text=True))
    require(
        isinstance(py, str) and py.startswith("3.12."),
        "The primary environment must use Python 3.12",
    )
    base = Evidence(scoring.package_versions(packages), py)
    baseline = version(base.packages.get("funasr"))
    different = ab.version_key(target) != ab.version_key(baseline)
    require(different, "Target is already the installed baseline version")
    blockers, notes = check_host(python, primary, out, args.accuracy_only)
    if input_problem:
        blockers.append(input_problem)
    report = Report(MODES[args.accuracy_only], baseline, target, notes)
    steps = [("main", target, clips)]
    control = None
    if args.control:
        steps.append(("control", baseline, [c for c in clips if "reference" in c]))
        control = out / "control"
    print_plan(steps, refs, registry, base)
    print(*notes, *blockers, sep="\n")
    print(f"{report.mode}, {args.limit:g}-minute limit. HTTP is not checked.")
    if not args.go or blockers:
        print("Refused." if blockers else "Dry run. No A/B started and no output created.")
        return 3 if blockers else 1
    private_out(out, create=True)
    run_steps(args, out, steps, python, report)
    return score(out / "main", control, args.data, out, registry, prepared=(report, clips))


class Parser(argparse.ArgumentParser):
    def error(self, _message: str) -> Never:
        self.exit(3, "Refused: invalid command arguments. See --help.\n")


def main(argv: list[str] | None = None) -> int:
    parser = Parser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start, replay = commands.add_parser("run"), commands.add_parser("score")
    start.add_argument("target")
    group = start.add_mutually_exclusive_group(required=True)
    group.add_argument("--size", choices=["small", "medium"])
    group.add_argument("--list", type=Path)
    replay.add_argument("--main", type=Path, required=True)
    start.add_argument("--control", action="store_true")
    replay.add_argument("--control", type=Path)
    start.add_argument("--accuracy-only", action="store_true")
    start.add_argument("--go", action="store_true")
    start.add_argument("--limit", type=float, default=55)
    for sub in (start, replay):
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=sub is start)
    args = parser.parse_args(argv)
    try:
        registry = obj(load(DATA))
        if args.command == "run":
            return run(args, registry)
        steps = tuple(p for p in (args.main, args.control) if p)
        out = private_out(args.out, create=True, inputs=steps) if args.out else None
        return score(args.main, args.control, args.data, out, registry)
    except (*ERRORS, KeyboardInterrupt) as exc:
        print(f"Refused: {error_reason(exc)}.")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
