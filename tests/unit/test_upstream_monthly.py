"""Exercise the scheduled check with fake commands and a local Git origin."""

import json
import os
import subprocess
import sys
import tarfile
from datetime import date
from pathlib import Path

import pytest

from scripts import upstream_monthly as monthly

DAY = date(2026, 12, 1)
SHA = "abcdef123456" + "0" * 28
CHECKED_AT = "2026-12-01T14:00:00+00:00"
CANDIDATES = "Upstream candidates 2026-12"
FAILURE = "Upstream check failed 2026-12"
LIST = [
    "gh",
    "issue",
    "list",
    "--state",
    "open",
    "--limit",
    "1000",
    "--json",
    "title",
    "--repo",
    "austery/local-asr-service",
]
CHECK = ["uv", "run", "--no-project", "python", "scripts/upstream_ab.py", "check", "--out"]
PACKAGE: dict[str, object] = {
    "kind": "pkg",
    "name": "funasr",
    "status": "candidate",
    "spec": "pkg:funasr==1.4.30",
    "locked": "1.4.29",
    "latest_non_yanked": "1.4.30",
}
HF: dict[str, object] = {
    "kind": "hf",
    "name": "owner/model",
    "status": "candidate",
    "spec": "hf:owner/model@next",
    "pin": "old",
    "main": "next",
    "main_commit_date": "2026-11-30",
}
MS: dict[str, object] = {
    "kind": "ms",
    "name": "vad",
    "status": "candidate",
    "spec": "ms:vad@master",
    "changes": [
        {"path": "weights.bin", "classification": "weights/config"},
        {"path": "config.json", "classification": "weights/config"},
        {"path": "README.md", "classification": "docs-only"},
    ],
}


def write_report(output: Path, items: list[dict[str, object]]) -> None:
    output.mkdir()
    (output / "check.json").write_text(
        json.dumps({"checked_at": CHECKED_AT, "items": items}), encoding="utf-8"
    )
    (output / "check.md").write_text("# Upstream changes\n", encoding="utf-8")


class FakeRun:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.home = tmp_path / "fake-home"
        self.logs = tmp_path / "logs"
        self.root = tmp_path / "launch"
        self.root.mkdir()
        self.work: Path | None = None
        self.items: list[dict[str, object]] = []
        self.error_row = False
        self.faults: dict[str, int] = {}
        self.report_fault = ""
        self.unsafe_archive = False
        self.invalid_listing = False
        self.titles: list[str] = []
        self.events: list[str] = []
        self.issues: list[tuple[str, str]] = []
        monkeypatch.setenv("HOME", str(self.home))
        monkeypatch.setenv("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
        monkeypatch.setattr(monthly, "__file__", str(self.root / "scripts/upstream_monthly.py"))

    def main(self, *args: str, use_default_log_dir: bool = False) -> int:
        if use_default_log_dir:
            argv = list(args)
        else:
            argv = ["--log-dir", str(self.logs), *args]
        status = monthly.main(argv, runner=self.run, today=DAY)
        if self.work is not None:
            assert not self.work.exists()
        return status

    def result(
        self, name: str, args: list[str], stdout: bytes = b"private child stdout"
    ) -> monthly.Result:
        self.events.append(name)
        return subprocess.CompletedProcess(
            args, self.faults.get(name, 0), stdout, b"private child stderr"
        )

    def run(self, args: list[str], cwd: Path, env: dict[str, str], timeout: int) -> monthly.Result:
        assert timeout > 0
        assert env["PATH"] == "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
        match args[:2]:
            case ["git", "fetch"]:
                assert args == ["git", "fetch", "origin", "main"]
                assert cwd == self.root.resolve()
                return self.result("fetch", args)
            case ["git", "rev-parse"]:
                assert args == ["git", "rev-parse", "--verify", "refs/remotes/origin/main"]
                assert cwd == self.root.resolve()
                return self.result("resolve", args, f"{SHA}\n".encode())
            case ["git", "archive"]:
                return self.archive(args, cwd)
            case ["uv", "run"]:
                return self.check(args, cwd)
            case ["gh", "issue"]:
                return self.issue(args, cwd)
            case _:
                pytest.fail(f"Unexpected command {args}")

    def archive(self, args: list[str], cwd: Path) -> monthly.Result:
        assert cwd == self.root.resolve()
        archive = Path(args[4])
        self.work = archive.parent
        assert self.work.stat().st_mode & 0o077 == 0
        assert args == [
            "git",
            "archive",
            "--format=tar",
            "--output",
            str(self.work / "main.tar"),
            SHA,
        ]
        result = self.result("archive", args)
        if result.returncode == 0:
            with tarfile.open(archive, "w") as tar:
                member = "../outside-export" if self.unsafe_archive else "scripts/upstream_ab.py"
                tar.addfile(tarfile.TarInfo(member))
        return result

    def check(self, args: list[str], cwd: Path) -> monthly.Result:
        assert self.work is not None
        output = self.work / "report"
        assert args == [*CHECK, str(output)]
        assert cwd == self.work / "export"
        assert (cwd / "scripts" / "upstream_ab.py").is_file()
        result = self.result("check", args)
        if self.report_fault == "timeout":
            raise subprocess.TimeoutExpired(
                args, 1, output=b"private partial stdout", stderr=b"private partial stderr"
            )
        if self.report_fault == "missing":
            return result
        items = list(self.items)
        if self.error_row:
            items.append(
                {
                    "status": "error",
                    "kind": "hf",
                    "name": "owner/failing",
                    "error": (
                        f"timeout at {self.home}/secret and {self.work}/report; "
                        f"log {self.logs / f'{DAY}.log'}\n``` @escape"
                    ),
                }
            )
        write_report(output, items)
        match self.report_fault:
            case "missing markdown":
                (output / "check.md").unlink()
            case "invalid JSON":
                (output / "check.json").write_text("{", encoding="utf-8")
            case "unknown status":
                rows = [{"kind": "ms", "name": "vad", "status": "renamed"}]
                (output / "check.json").write_text(
                    json.dumps({"checked_at": CHECKED_AT, "items": rows}), encoding="utf-8"
                )
            case "invalid schema":
                (output / "check.json").write_text(
                    json.dumps({"checked_at": CHECKED_AT, "items": [{"status": "candidate"}]}),
                    encoding="utf-8",
                )
        return result

    def issue(self, args: list[str], cwd: Path) -> monthly.Result:
        assert self.work is None or self.work == cwd
        self.work = cwd
        if args[2] == "list":
            assert args == LIST
            rows = [{"title": title} for title in self.titles]
            return self.result(
                "list", args, b"[{}]" if self.invalid_listing else json.dumps(rows).encode()
            )
        title = args[4]
        body = cwd / "issue.md"
        assert args == [
            "gh",
            "issue",
            "create",
            "--title",
            title,
            "--body-file",
            str(body),
            "--repo",
            "austery/local-asr-service",
        ]
        self.issues.append((title, body.read_text(encoding="utf-8")))
        return self.result(title, args)


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeRun:
    return FakeRun(tmp_path, monkeypatch)


def test_candidate_issue_and_reports(fake: FakeRun) -> None:
    fake.items = [PACKAGE, HF, MS]
    fake.titles = [CANDIDATES + " (old)"]
    assert fake.main() == 0
    assert fake.events == ["fetch", "resolve", "archive", "check", "list", CANDIDATES]
    ((title, body),) = fake.issues
    assert title == CANDIDATES
    for text in (
        SHA[:12],
        CHECKED_AT,
        "pkg:funasr",
        "hf:owner/model",
        "ms:vad",
        "ab --candidate pkg:funasr==1.4.30",
        "ab --candidate hf:owner/model@next",
        "ab --candidate ms:vad@master",
        "`1.4.29` → `1.4.30`",
        "`old` → `next` (`2026-11-30`)",
        "`weights.bin` (weights/config)",
        "`config.json` (weights/config)",
        "Stop the service for an A/B if the selected row calls for a stopped-service run.",
        "Run the A/B after Lei approves.",
        "This issue lists upstream metadata only. Decision policy: "
        "docs/SPEC-010-Dependency-Management-And-Dependabot.md §5a; procedure: docs/agents/upstream-ab.md.",
    ):
        assert text in body
    for field in ("Do we need it:", "Code it touches:", "Row of the upgrade table:"):
        assert body.count(field) == 3
    assert body.count("https://github.com/austery/local-asr-service/blob/main/"
                      "docs/agents/benchmark-playbook.md#upgrades-of-runtime-packages-and-weights") == 1
    assert "README.md" not in body
    assert json.loads((fake.logs / f"{DAY}.json").read_text())["items"] == fake.items
    assert (fake.logs / f"{DAY}.md").read_text() == "# Upstream changes\n"


def test_quiet_success_and_default_append_log(
    fake: FakeRun, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.items = [
        {"kind": "ms", "name": "vad", "status": "docs-only"},
        {"kind": "hf", "name": "owner/model", "status": "unchanged"},
        {"kind": "pkg", "name": "mlx", "status": "lock-ahead"},
    ]
    log = fake.home / "Library/Logs/local-asr-service/upstream-check" / f"{DAY}.log"
    log.parent.mkdir(parents=True)
    log.write_text("previous run\n")
    assert fake.main(use_default_log_dir=True) == 0
    assert fake.events == ["fetch", "resolve", "archive", "check"]
    assert capsys.readouterr() == ("", "")
    output = log.read_text()
    assert output.startswith("previous run\n[")
    assert "] git fetch origin main" in output
    assert "private child stdout" in output
    assert "private child stderr" in output


@pytest.mark.parametrize(
    ("command", "fault", "stage", "status"),
    [
        ("fetch", "", "fetch", "7"),
        ("resolve", "", "resolve origin/main", "7"),
        ("archive", "", "archive", "7"),
        ("", "unsafe archive", "extract archive", "unavailable"),
        ("check", "missing", "check", "7"),
        ("check", "", "check", "7"),
        ("", "missing", "report", "0"),
        ("", "missing markdown", "report", "0"),
        ("", "invalid JSON", "report", "0"),
        ("", "invalid schema", "report", "0"),
        ("", "unknown status", "report", "0"),
        ("", "timeout", "check", "unavailable (timeout)"),
        ("", "error row", "check", "0"),
    ],
)
def test_failed_stages(fake: FakeRun, command: str, fault: str, stage: str, status: str) -> None:
    fake.faults[command] = 7
    fake.report_fault = fault
    fake.unsafe_archive = fault == "unsafe archive"
    fake.error_row = fault == "error row"
    assert fake.main() != 0
    ((title, body),) = fake.issues
    assert title == FAILURE
    assert f"Failed stage: {stage}. Exit status: {status}." in body
    assert "The full log is on the Mac." in body
    assert "private" not in body
    assert str(fake.logs) not in body
    assert str(fake.work) not in body
    if fault == "timeout":
        log = (fake.logs / f"{DAY}.log").read_text()
        assert "private partial stdout" in log
        assert "private partial stderr" in log


@pytest.mark.parametrize("first_issue_status", [0, 1])
def test_partial_report_opens_both_issues_and_redacts_paths(
    fake: FakeRun, first_issue_status: int
) -> None:
    fake.items = [PACKAGE]
    fake.error_row = True
    fake.faults = {"check": 1, CANDIDATES: first_issue_status}
    assert fake.main() != 0
    assert fake.events[-4:] == ["list", CANDIDATES, "list", FAILURE]
    assert [title for title, _ in fake.issues] == [CANDIDATES, FAILURE]
    for _, body in fake.issues:
        assert str(fake.home) not in body
        assert str(fake.work) not in body
        assert str(fake.logs) not in body
        assert "private child" not in body
    body = fake.issues[1][1]
    assert "Exit status: 1." in body
    assert (
        "`hf:owner/failing` · ```` timeout at <redacted>/secret and <redacted>/report; "
        "log <redacted> ``` @escape ````" in body
    )
    assert (fake.logs / f"{DAY}.json").exists()
    assert (fake.logs / f"{DAY}.md").exists()


def test_exact_open_duplicate_is_skipped(fake: FakeRun) -> None:
    fake.items = [PACKAGE]
    fake.titles = [CANDIDATES]
    assert fake.main() == 0
    assert fake.events[-1] == "list"
    assert not fake.issues


@pytest.mark.parametrize("invalid_listing", [False, True])
def test_listing_failure_never_creates(fake: FakeRun, invalid_listing: bool) -> None:
    fake.items = [PACKAGE]
    fake.invalid_listing = invalid_listing
    fake.faults["list"] = 0 if invalid_listing else 1
    assert fake.main() != 0
    assert fake.events[-1] == "list"
    assert not fake.issues


def test_create_failure_exits_nonzero(fake: FakeRun) -> None:
    fake.items = [PACKAGE]
    fake.faults[CANDIDATES] = 1
    assert fake.main() != 0
    assert fake.events[-2:] == ["list", CANDIDATES]


def test_dry_run_lists_and_prints_without_creating(
    fake: FakeRun, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.items = [PACKAGE]
    assert fake.main("--dry-run") == 0
    assert fake.events[-1] == "list"
    assert not fake.issues
    output = capsys.readouterr().out
    assert output.startswith(f"{CANDIDATES}\n\n")
    assert "ab --candidate pkg:funasr==1.4.30" in output
    assert str(fake.home) not in output
    assert str(fake.work) not in output


def test_timeout_stops_descendants(tmp_path: Path) -> None:
    lock = tmp_path / "child.lock"
    child = (
        "import fcntl, sys, time\n"
        "with open(sys.argv[1], 'w') as lock:\n"
        "    fcntl.flock(lock, fcntl.LOCK_EX)\n"
        "    print('locked', flush=True)\n"
        "    time.sleep(60)\n"
    )
    parent = "import subprocess, sys; subprocess.run([sys.executable, '-c', *sys.argv[1:]])"
    env = dict(os.environ)
    with pytest.raises(subprocess.TimeoutExpired) as error:
        monthly.run_command([sys.executable, "-c", parent, child, str(lock)], tmp_path, env, 2)
    assert error.value.stdout == b"locked\n"
    probe = "import fcntl, sys; fcntl.flock(open(sys.argv[1]), fcntl.LOCK_EX)"
    result = monthly.run_command([sys.executable, "-c", probe, str(lock)], tmp_path, env, 2)
    assert result.returncode == 0


def test_exports_fetched_origin_main_without_changing_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    origin = tmp_path / "origin"
    launch = tmp_path / "launch"
    origin.mkdir()

    def git(cwd: Path, *args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, check=True, timeout=15
        )
        return result.stdout.decode().strip()

    def snapshot(text: str, parent: str | None = None) -> str:
        (origin / "tracked.txt").write_text(text)
        git(origin, "add", ".")
        tree = git(origin, "write-tree")
        parents = ["-p", parent] if parent else []
        sha = git(
            origin,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit-tree",
            tree,
            *parents,
            "-m",
            text,
        )
        git(origin, "update-ref", "refs/heads/main", sha)
        return sha

    git(origin, "init", "--initial-branch=main")
    (origin / "scripts").mkdir()
    (origin / "scripts/upstream_ab.py").write_text("# metadata fixture\n")
    (origin / ".python-version").write_text("3.12\n")
    initial = snapshot("old")
    git(tmp_path, "clone", "--", str(origin), str(launch))
    upstream = snapshot("from origin/main", initial)
    monkeypatch.setattr(monthly, "__file__", str(launch / "scripts/upstream_monthly.py"))
    (launch / "tracked.txt").write_text("local edit")
    (launch / "untracked.txt").write_text("untracked")
    before = git(launch, "status", "--porcelain=v1")
    exports: list[Path] = []

    def run(args: list[str], cwd: Path, env: dict[str, str], timeout: int) -> monthly.Result:
        if args[0] == "git":
            return monthly.run_command(args, cwd, env, timeout)
        exports.append(cwd)
        report = cwd.parent / "report"
        assert args == [*CHECK, str(report)]
        assert (cwd / "tracked.txt").read_text() == "from origin/main"
        assert (cwd / ".python-version").read_text() == "3.12\n"
        assert not (cwd / "untracked.txt").exists()
        assert not (cwd / ".git").exists()
        write_report(report, [])
        return subprocess.CompletedProcess(args, 0, b"", b"")

    git(launch, "tag", "origin/main", initial)
    assert git(launch, "rev-parse", "refs/remotes/origin/main") == initial
    assert monthly.main(["--log-dir", str(tmp_path / "logs")], runner=run, today=DAY) == 0
    assert git(launch, "rev-parse", "refs/remotes/origin/main") == upstream
    assert git(launch, "rev-parse", "HEAD") == initial
    assert git(launch, "symbolic-ref", "--short", "HEAD") == "main"
    assert git(launch, "status", "--porcelain=v1") == before
    assert (launch / "tracked.txt").read_text() == "local edit"
    assert (launch / "untracked.txt").read_text() == "untracked"
    (export,) = exports
    assert not export.parent.exists()
