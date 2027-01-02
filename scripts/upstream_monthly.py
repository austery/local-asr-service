"""Run the monthly metadata check against a clean export of origin/main."""

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tarfile
from collections.abc import Callable
from contextlib import suppress
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO, cast

REPO = "austery/local-asr-service"
TIMEOUT = 300
type Result = subprocess.CompletedProcess[bytes]
type Runner = Callable[[list[str], Path, dict[str, str], int], Result]
type Run = Callable[[list[str], Path], Result]
type Row = dict[str, object]


def run_command(args: list[str], cwd: Path, env: dict[str, str], timeout: int) -> Result:
    pipe = subprocess.PIPE
    with subprocess.Popen(
        args, cwd=cwd, env=env, start_new_session=True, stdout=pipe, stderr=pipe
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except BaseException:
            # uv and Git may have children that still own the export or the pipes.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            raise
        return subprocess.CompletedProcess(args, process.returncode, stdout, stderr)


def records(value: object) -> list[Row]:
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError("Expected a list of objects")
    return cast(list[Row], value)


def field(row: Row, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid {key}")
    return value


def code(value: str) -> str:
    line = " ".join(value.splitlines())
    runs = re.findall(r"`+", line)
    if not runs:
        return f"`{line}`"
    fence = "`" * (max(map(len, runs)) + 1)
    return f"{fence} {line} {fence}"


def candidate(row: Row, kind: str, label: str) -> str:
    command = code(f"ab --candidate {shlex.quote(field(row, 'spec'))}")
    line = f"- {label} · {command}"
    if kind == "pkg":
        line += f" · {code(field(row, 'locked'))} → {code(field(row, 'latest_non_yanked'))}"
    elif kind == "hf":
        line += f" · {code(field(row, 'pin'))} → {code(field(row, 'main'))}"
        commit_date = (
            field(row, "main_commit_date") if row.get("main_commit_date") else "date unavailable"
        )
        line += f" ({code(commit_date)})"
    for change in records(row.get("changes", [])):
        if field(change, "classification") == "weights/config":
            line += f"\n  - {code(field(change, 'path'))} (weights/config)"
    return line + "\n  - Do we need it:\n  - Code it touches:\n  - Row of the upgrade table:"


def report_bodies(report: Path, sha: str) -> tuple[str, list[str]]:
    data: object = json.loads((report / "check.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a check report object")
    checked_at = code(field(data, "checked_at"))
    candidates: list[str] = []
    errors: list[str] = []
    for row in records(data.get("items")):
        kind = field(row, "kind")
        label = code(f"{kind}:{field(row, 'name')}")
        match field(row, "status"):
            case "candidate":
                candidates.append(candidate(row, kind, label))
            case "error":
                errors.append(f"- {label} · {code(field(row, 'error'))}")
            case "unchanged" | "docs-only" | "lock-ahead":
                pass
            case _:
                raise ValueError("Unknown check status")
    if not candidates:
        return "", errors
    body = (
        f"Checked {code(sha[:12])} at {checked_at}.\n\n"
        + "\n".join(candidates)
        + "\n\nUse the [upgrade table](https://github.com/austery/local-asr-service/blob/main/"
        "docs/agents/benchmark-playbook.md#upgrades-of-runtime-packages-and-weights). "
        "Stop the service for an A/B if the selected row calls for a stopped-service run. "
        "Run the A/B after Lei approves.\n\n"
        "This issue lists upstream metadata only. Decision policy: "
        "docs/SPEC-010-Dependency-Management-And-Dependabot.md §5a; "
        "procedure: docs/agents/upstream-ab.md."
    )
    return body, errors


def check(run: Run, root: Path, work: Path, destination: Path, log: TextIO) -> tuple[str, str]:
    archive, export, report = work / "main.tar", work / "export", work / "report"
    candidates = ""
    errors: list[str] = []
    stage, status = "fetch", "unavailable"
    try:
        run(["git", "fetch", "origin", "main"], root).check_returncode()
        stage = "resolve origin/main"
        revision = run(["git", "rev-parse", "--verify", "refs/remotes/origin/main"], root)
        revision.check_returncode()
        sha = revision.stdout.decode().strip()
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", sha):
            raise ValueError("Expected a Git commit SHA")
        stage = "archive"
        archive_args = ["git", "archive", "--format=tar", "--output", str(archive), sha]
        run(archive_args, root).check_returncode()
        stage = "extract archive"
        with tarfile.open(archive) as tar:
            tar.extractall(export, filter="data")
        stage = "check"
        cmd = ["uv", "run", "--no-project", "python", "scripts/upstream_ab.py", "check", "--out"]
        result = run([*cmd, str(report)], export)
        status = str(result.returncode)
        stage = "check" if result.returncode else "report"
        candidates, errors = report_bodies(report, sha)
        if not (report / "check.md").read_text(encoding="utf-8").strip():
            raise ValueError("Empty check.md")
        for extension in (".json", ".md"):
            shutil.copyfile(report / f"check{extension}", destination.with_suffix(extension))
        if not result.returncode and not errors:
            return candidates, ""
        stage = "check"
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as exc:
        print(f"{stage}: {exc}", file=log, flush=True)
        if isinstance(exc, subprocess.CalledProcessError):
            status = str(exc.returncode)
        elif isinstance(exc, subprocess.TimeoutExpired):
            status = "unavailable (timeout)"
    heading = f"Failed stage: {stage}. Exit status: {status}."
    details = "\n".join(errors)
    return candidates, f"{heading}\n\n{details}\n\nThe full log is on the Mac."


def publish(run: Run, title: str, body: str, body_file: Path, dry_run: bool) -> None:
    repo = ["--repo", REPO]
    cwd = body_file.parent
    list_args = ["gh", "issue", "list", "--state", "open", "--limit", "1000", "--json", "title"]
    listing = run([*list_args, *repo], cwd)
    listing.check_returncode()
    titles = {field(row, "title") for row in records(json.loads(listing.stdout))}
    if title in titles:
        return
    if dry_run:
        print(title, body, sep="\n\n")
    else:
        body_file.write_text(body + "\n", encoding="utf-8")
        create = ["gh", "issue", "create", "--title", title, "--body-file", str(body_file)]
        run([*create, *repo], cwd).check_returncode()


def main(
    argv: list[str] | None = None, *, runner: Runner = run_command, today: date | None = None
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    home = Path.home()
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    log_dir: Path = args.log_dir or home / "Library/Logs/local-asr-service/upstream-check"
    dry_run: bool = args.dry_run
    day = (today or date.today()).isoformat()
    log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    destination = log_dir / day
    log_path = destination.with_suffix(".log")
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    path = env.get("PATH") or os.defpath
    env["PATH"] = os.pathsep.join((path, "/opt/homebrew/bin", "/usr/local/bin"))
    with (
        TemporaryDirectory(prefix="upstream-monthly-") as temporary,
        log_path.open("a", encoding="utf-8", errors="replace") as log,
    ):

        def run(command: list[str], cwd: Path) -> Result:
            stamp = datetime.now().astimezone().isoformat(timespec="seconds")
            print(f"[{stamp}] {shlex.join(command)}", file=log, flush=True)
            try:
                result = runner(command, cwd, env, TIMEOUT)
            except subprocess.TimeoutExpired as exc:
                partial = b"\n".join((exc.stdout or b"", exc.stderr or b""))
                print(partial.decode(errors="replace"), file=log, flush=True)
                raise
            output = b"\n".join((result.stdout, result.stderr)).decode(errors="replace")
            print(f"Exit status: {result.returncode}\n{output}", file=log, flush=True)
            return result

        work = Path(temporary).resolve()
        candidates, failure = check(run, root, work, destination, log)
        ok = not failure
        private_paths = (log_path.resolve(), log_path.absolute(), work, Path(temporary))
        issues = (("Upstream candidates", candidates), ("Upstream check failed", failure))
        for title, body in issues:
            if not body:
                continue
            for private_path in (*private_paths, home.resolve(), home):
                body = body.replace(str(private_path), "<redacted>")
            try:
                publish(run, f"{title} {day[:7]}", body, work / "issue.md", dry_run)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                print(f"{title}: {exc}", file=log, flush=True)
                ok = False
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
