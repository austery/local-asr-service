"""Model-free checks for upstream metadata, A/B isolation and verdicts."""

import hashlib
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from urllib.error import URLError

import pytest

from scripts import upstream_ab as ab

THRESHOLDS = ab.Thresholds(0.02, 1.25, 1.25, 0.05)
HASH = "a" * 64
PIN = "a" * 40
OTHER_PIN = "b" * 40


def manifest() -> ab.ModelManifest:
    return {
        "recorded_at": "2026-11-29T00:00:00+00:00",
        "source_revision": "master",
        "models": {
            "vad": {"modelscope_id": "iic/vad", "files": [file("model.pt")]},
            "sensevoice": {"modelscope_id": "iic/SenseVoiceSmall", "files": [file("model.pt")]},
        },
    }


def file(path: str, size: int = 5, sha: str | None = HASH, commit: str = PIN) -> ab.FileMetadata:
    return {"path": path, "size": size, "sha256": sha, "commit": commit}


def test_manifest_diff_classifies_paths_and_uses_available_metadata() -> None:
    baseline = [
        file("README.md"),
        file("model.pt"),
        file("removed.json"),
        file("config.yaml"),
        file("same.bin"),
        file("tokens.json"),
    ]
    upstream = [
        file("README.md", 6),
        file("model.pt", 6),
        file("config.yaml", commit=OTHER_PIN),
        file("same.bin", sha=None),
        file("tokens.json", sha="b" * 64),
        file("examples/sample.wav"),
        file("requirements.txt"),
    ]
    diff = ab.diff_manifest(baseline, upstream)
    assert [(d["path"], d["change"], d["classification"]) for d in diff] == [
        ("README.md", "changed", "docs-only"),
        ("config.yaml", "changed", "weights/config"),
        ("examples/sample.wav", "added", "docs-only"),
        ("model.pt", "changed", "weights/config"),
        ("removed.json", "removed", "weights/config"),
        ("requirements.txt", "added", "weights/config"),
        ("tokens.json", "changed", "weights/config"),
    ]
    assert ab.docs_only("fig/chart.PNG")
    assert not ab.docs_only("am.mvn")
    assert diff[-1]["baseline"]["sha256"] == HASH
    assert diff[-1]["upstream"]["sha256"] == "b" * 64


def test_generate_manifest_excludes_gitattributes(tmp_path: Path) -> None:
    provenance = tmp_path / "provenance.json"
    ab.write_json(
        provenance,
        {
            "collected_at_utc": manifest()["recorded_at"],
            "models": {
                key: {
                    "modelscope_id": f"iic/{key}",
                    "files": [
                        {
                            "path": path,
                            "size": 5,
                            "sha256": HASH,
                            "modelscope_file_commit": PIN,
                        }
                        for path in (".gitattributes", "README.md", "model.pt")
                    ],
                }
                for keys in ab.MS_MODELS.values()
                for key in keys
            },
        },
    )

    generated = ab.generate_manifest(provenance)
    assert generated["models"]["vad"]["files"] == [file("README.md"), file("model.pt")]


def test_pin_extraction_returns_a_copy_of_the_revision_map() -> None:
    qwen = "mlx-community/Qwen3-ASR-1.7B-8bit"
    registry = SimpleNamespace(_MODEL_REVISIONS={qwen: PIN})
    pins = ab.registry_pins(registry)
    assert pins == {qwen: PIN}
    assert pins is not registry._MODEL_REVISIONS


def fake_lock(tmp_path: Path) -> Path:
    lock = tmp_path / "uv.lock"
    lock.write_text(
        "".join(
            f'[[package]]\nname = "{name}"\nversion = "1.4.19"\n' for name in ab.PACKAGE_MODELS
        ),
        encoding="utf-8",
    )
    return lock


def test_lock_and_version_order(tmp_path: Path) -> None:
    lock = fake_lock(tmp_path)
    assert ab.locked_version(lock, "funasr") == "1.4.19"
    with pytest.raises(ValueError, match="Expected one locked version"):
        ab.locked_version(lock, "torch")
    versions = [
        "1.4.9",
        "1.4.19.dev1",
        "1.4.19a1",
        "1.4.19rc1",
        "1.4.19",
        "1.4.19+arm64",
        "1.4.19.post1.dev2",
        "1.4.19.post1",
        "1.4.20",
        "1!1.0",
    ]
    assert sorted(reversed(versions), key=ab.version_key) == versions
    assert ab.version_key("1.4.19.0") == ab.version_key("v1.4.19")


@pytest.mark.parametrize("manifest_has_gitattributes", [False, True])
def test_check_uses_get_metadata_and_reports_per_item_errors(
    tmp_path: Path, manifest_has_gitattributes: bool
) -> None:
    def fetch(url: str) -> object:
        if "modelscope" in url:
            assert url.endswith("/api/v1/models/iic/vad/repo/files?Revision=master&Recursive=True")
            return {
                "Code": 200,
                "Data": {
                    "Files": [
                        {
                            "Type": "blob",
                            "Path": "model.pt",
                            "Size": 5,
                            "Sha256": HASH,
                            "Revision": PIN,
                        },
                        {"Type": "blob", "Path": ".gitattributes", "Size": 1, "Revision": PIN},
                    ]
                },
            }
        if "huggingface" in url:
            assert url.endswith("/api/models/owner/repo/revision/main")
            return {"sha": OTHER_PIN, "lastModified": "2026-11-29T00:00:00.000Z"}
        if url.endswith("/funasr/json"):
            raise URLError("offline")
        return {
            "releases": {
                "1.4.9": [{"yanked": False}],
                "1.4.20": [{"yanked": False}],
                "1.4.21": [{"yanked": True}],
                "1.4.22": [],
            }
        }

    baseline = manifest()
    if manifest_has_gitattributes:
        baseline["models"]["vad"]["files"].append(file(".gitattributes"))
    rows = ab.check_upstream(baseline, {"owner/repo": PIN}, fake_lock(tmp_path), fetch)
    by_name = {row["name"]: row for row in rows}
    assert "sensevoice" not in by_name
    assert by_name["vad"]["status"] == "unchanged"
    assert by_name["vad"]["changes"] == []
    assert by_name["vad"]["unavailable_sha256"] == []
    assert "spec" not in by_name["vad"]
    assert by_name["owner/repo"]["spec"] == f"hf:owner/repo@{OTHER_PIN}"
    assert by_name["owner/repo"]["main_commit_date"] == "2026-11-29T00:00:00.000Z"
    assert by_name["funasr"]["status"] == "error"
    assert "offline" in by_name["funasr"]["error"]
    assert by_name["mlx"]["spec"] == "pkg:mlx==1.4.20"
    assert "ab --candidate pkg:mlx==1.4.20" in ab.check_markdown(rows)
    assert len(rows) == 6


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ms:vad", ab.Candidate("ms", "vad", "master")),
        ("ms:iic/vad@releases/v2", ab.Candidate("ms", "vad", "releases/v2")),
        ("pkg:funasr==1.4.28", ab.Candidate("pkg", "funasr", "1.4.28")),
        (f"hf:owner/repo@{PIN}", ab.Candidate("hf", "owner/repo", PIN)),
    ],
)
def test_candidate_syntax(text: str, expected: ab.Candidate) -> None:
    assert ab.parse_candidate(text, manifest()["models"]) == expected


@pytest.mark.parametrize(
    "text",
    [
        "ms:other",
        "ms:sensevoice",
        "ms:iic/SenseVoiceSmall@master",
        "ms:vad@",
        f"ms:vad@{PIN}",
        "hf:owner/repo@main",
        f"hf:../repo@{PIN}",
        "pkg:torch==2.0",
        "pkg:mlx>=1",
        "pkg:mlx==1;marker",
        "bad",
    ],
)
def test_rejects_invalid_candidates(text: str) -> None:
    with pytest.raises(ValueError, match="Invalid candidate"):
        ab.parse_candidate(text, manifest()["models"])


def test_verified_clips_respect_selection_and_directory_order(tmp_path: Path) -> None:
    missing = tmp_path / "empty"
    missing.mkdir()
    content = b"sample audio"
    name = "zh-one.wav"
    (tmp_path / name).write_bytes(content)
    entries: list[ab.ClipEntry] = [
        {
            "file": name,
            "sha256": hashlib.sha256(content).hexdigest(),
            "duration_seconds": 2,
            "purpose": "",
        },
        {"file": "zh-missing.wav", "sha256": HASH, "duration_seconds": 2, "purpose": ""},
    ]
    (verified,) = ab.verify_clips(entries, [missing, tmp_path], [name])
    assert verified.path == str((tmp_path / name).resolve())
    assert verified.language == "zh"
    with pytest.raises(ValueError, match="Missing clip: zh-missing.wav"):
        ab.verify_clips(entries, [missing, tmp_path], [])
    (missing / name).write_bytes(b"wrong audio")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ab.verify_clips(entries, [missing, tmp_path], [name])


def test_text_change_uses_normalized_characters_and_words() -> None:
    assert ab.text_change("HELLO, world!", "Hello world") == {"cer_change": 0, "wer_change": 0}
    assert ab.text_change("One two", "One too") == {"cer_change": 1 / 6, "wer_change": 1 / 2}
    assert ab.text_change("你 好。", "你好！")["cer_change"] == 0
    assert ab.text_change("", "one") == {"cer_change": 3, "wer_change": 1}


def segment(start: float, end: float, speaker: str = "Speaker 0") -> dict[str, object]:
    return {"start": start, "end": end, "speaker": speaker}


@pytest.mark.parametrize(
    "invalid_segment",
    [{}, segment(1.0, 2.0), segment(2.5, 2.0), segment(2.0, 10.051), segment(2.0, float("nan"))],
)
def test_timestamp_bounds_and_monotonic_starts(invalid_segment: dict[str, object]) -> None:
    output = {"text": "words", "segments": [segment(1.5, 2.5), invalid_segment]}
    stats = ab.inspect_structure(output, 10, True, False, 0.05)
    assert stats.problems == ["segment 2: missing or invalid timestamps"]
    output["segments"][1] = segment(2.0, 10.05, "Speaker 1")
    stats = ab.inspect_structure(output, 10, True, True, 0.05)
    assert not stats.problems
    assert (stats.segments, stats.speakers) == (2, 2)


def test_text_only_output_when_timestamps_and_speakers_are_optional() -> None:
    stats = ab.inspect_structure({"text": "speech", "segments": None}, 10, False, False, 0.05)
    assert not stats.problems


def decision(
    base: ab.Structure, candidate: ab.Structure, cer: float, rtf: float, rss: float
) -> ab.Decision:
    return ab.threshold_decision(
        base, candidate, {"cer_change": cer}, {"rtf_ratio": rtf, "rss_ratio": rss}, THRESHOLDS
    )


@pytest.mark.parametrize(
    ("cer", "rtf", "rss", "speakers", "expected_reason"),
    [
        (0.02, 1.25, 1.25, 3, None),
        (0.02001, 1.25, 1.25, 3, "CER change"),
        (0.02, 1.25001, 1.25, 3, "rtf_ratio"),
        (0.02, 1.25, 1.25001, 3, "rss_ratio"),
        (0.0, 1.0, 1.0, 4, "speaker count"),
    ],
)
def test_verdict_boundaries(
    cer: float, rtf: float, rss: float, speakers: int, expected_reason: str | None
) -> None:
    result = decision(ab.Structure(speakers=3), ab.Structure(speakers=speakers), cer, rtf, rss)
    assert result.verdict == ("REVIEW" if expected_reason else "PASS")
    if expected_reason:
        assert expected_reason in result.reasons[0]


def test_missing_candidate_speaker_fails() -> None:
    base = ab.inspect_structure({"text": "Hi", "segments": [segment(0, 1)]}, 2, True, True, 0.05)
    candidate = ab.inspect_structure(
        {"text": "Hi", "segments": [{"start": 0, "end": 1}]}, 2, True, True, 0.05
    )
    result = decision(base, candidate, 0, 1, 1)
    assert result.verdict == "FAIL"
    assert result.reasons == ["segment 1: missing speaker"]
    assert decision(candidate, base, 0, 1, 1).verdict == "BASELINE_INVALID"


def test_old_thresholds_json_loads_with_defaults(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.json"
    ab.write_json(
        path,
        {
            "cer_change": 0.02,
            "rtf_ratio": 1.25,
            "rss_ratio": 1.25,
            "timestamp_tolerance_seconds": 0.05,
        },
    )
    thresholds = ab.Thresholds(**cast(dict[str, float], ab.read_json(path)))
    assert thresholds.load_ratio == 2.0
    assert thresholds.load_abs_increase_s == 2.0


@pytest.mark.parametrize(
    ("baseline_load", "candidate_load", "expected", "reason_parts"),
    [
        pytest.param(0.5, 3.0, "REVIEW", ("0.500 s", "3.000 s", "6.000", "2.500 s"), id="both"),
        pytest.param(1.0, 3.0, "PASS", (), id="only-ratio"),
        pytest.param(3.0, 6.0, "PASS", (), id="only-increase"),
        pytest.param(
            0.0, 3.0, "REVIEW", ("0.000 s", "3.000 s", "ratio unavailable"), id="zero-baseline"
        ),
        pytest.param(
            None,
            3.0,
            "REVIEW",
            ("baseline unavailable", "3.000 s", "ratio unavailable", "possible increase 3.000 s"),
            id="missing-baseline",
        ),
        pytest.param(None, 2.0, "PASS", (), id="missing-baseline-short-load"),
        pytest.param(1.0, None, "PASS", (), id="missing-candidate"),
    ],
)
def test_model_load_threshold(
    baseline_load: float | None,
    candidate_load: float | None,
    expected: ab.Verdict,
    reason_parts: tuple[str, ...],
) -> None:
    clip = ab.Clip("zh-sample.wav", "", HASH, 2, "zh")
    run = ab.ModelRun("qwen3-asr", [clip], {})
    clips = {clip.file: ab.ClipResult(2, 1, {"text": "Hi", "segments": [segment(0, 2)]})}
    baseline = ab.RunnerResult(
        loaded=True, load_seconds=baseline_load, peak_rss_bytes=100, clips=clips
    )
    candidate = ab.RunnerResult(
        loaded=True, load_seconds=candidate_load, peak_rss_bytes=100, clips=clips
    )

    row = ab.model_comparison(run, [clip], baseline, candidate, THRESHOLDS)
    assert row["verdict"] == expected
    assert row["clips"][0]["verdict"] == "PASS"
    reasons = cast(list[str], row["reasons"])
    if reason_parts:
        assert len(reasons) == 1
        assert all(part in reasons[0] for part in reason_parts)
    else:
        assert reasons == []


def test_ab_refuses_listening_service_before_accessing_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cache_access(*args: object) -> None:
        pytest.fail("A/B reached the cache despite a listening service")

    monkeypatch.setattr(ab, "cache_locations", cache_access)
    with socket.socket() as first, socket.socket() as second:
        first.bind(("127.0.0.1", 0))
        listener = first
        if first.getsockname()[1] == ab.DEFAULT_PORT:
            second.bind(("127.0.0.1", 0))
            listener = second
        port = listener.getsockname()[1]
        listener.listen()
        inputs = ab.AbInputs(Path("python"), (port,), tmp_path, [], [], [], manifest(), THRESHOLDS)
        with pytest.raises(RuntimeError, match=f"listening on 127.0.0.1:{port}"):
            ab.run_ab(inputs)
    assert not list(tmp_path.iterdir())


def test_requirement_override_preserves_extras_and_platform_markers() -> None:
    original = "funasr[llm]==1.4.19\nmlx-metal==0.32.4 ; sys_platform == 'darwin'\ntorch==2.13.0\n"
    assert ab.overridden_requirements(original, {"funasr": "1.4.28", "mlx-metal": "0.33.0"}) == (
        "funasr[llm]==1.4.28\nmlx-metal==0.33.0 ; sys_platform == 'darwin'\ntorch==2.13.0\n"
    )
    with pytest.raises(ValueError, match="No exported requirement"):
        ab.overridden_requirements(original, {"mlx": "0.33.0"})


def test_cache_links_must_resolve_to_a_regular_path_within_the_clone(tmp_path: Path) -> None:
    model = tmp_path / "models--owner--repo"
    snapshot, blobs = model / "snapshots" / PIN, model / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    (blobs / "weights").write_bytes(b"fixture")
    (snapshot / "model.bin").symlink_to("../../blobs/weights")
    assert snapshot / "model.bin" in ab.validate_tree(model)
    before = ab.cache_inventory({"owner/repo": model})
    (model / ".mdl").write_bytes(b"metadata")
    assert ab.cache_inventory({"owner/repo": model}) != before
    external = tmp_path / "external"
    external.write_bytes(b"outside fixture")
    (snapshot / "outside").symlink_to(external)
    with pytest.raises(ValueError, match="escapes its tree"):
        ab.validate_tree(model)


def test_hf_loader_keeps_model_id_but_uses_staged_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    repo = "owner/repo"
    cache = ab.CacheRoots(tmp_path / "modelscope", tmp_path / "hf/hub")
    staged = cache.model("hf", repo) / "snapshots" / OTHER_PIN
    staged.mkdir(parents=True)
    served = staged
    cache.ms.mkdir()
    calls = []

    def snapshot(repo_id: str, **kwargs: object) -> str:
        calls.append((repo_id, kwargs))
        return str(served)

    fake = SimpleNamespace(snapshot_download=snapshot)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(cache.ms))
    monkeypatch.setenv("HF_HUB_CACHE", str(cache.hf))
    resolved = ab.offline_snapshots(ab.ModelRun("qwen3-asr", [], {repo: "hf"}, OTHER_PIN))
    assert fake.snapshot_download(repo, revision=PIN) == str(staged)
    assert calls == [
        (repo, {"revision": OTHER_PIN, "cache_dir": cache.hf, "local_files_only": True})
    ]
    assert resolved == {repo: staged}
    served = cache.model("hf", repo) / "snapshots" / PIN
    served.mkdir()
    with pytest.raises(ValueError, match="snapshot does not match"):
        fake.snapshot_download(repo, revision=PIN)


def test_ms_loader_uses_staged_cache_and_never_checks_master(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    repo = "iic/vad"
    cache = ab.CacheRoots(tmp_path / "modelscope", tmp_path / "hf/hub")
    staged = cache.model("ms", repo)
    staged.mkdir(parents=True)
    cache.hf.mkdir(parents=True)
    calls = []

    def snapshot(repo_id: str, **kwargs: object) -> str:
        calls.append((repo_id, kwargs))
        return str(staged)

    fake = SimpleNamespace(snapshot_download=snapshot)
    monkeypatch.setitem(sys.modules, "modelscope.hub.snapshot_download", fake)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODELSCOPE_CACHE", str(cache.ms))
    monkeypatch.setenv("HF_HUB_CACHE", str(cache.hf))
    resolved = ab.offline_snapshots(ab.ModelRun("paraformer", [], {repo: "ms"}))
    assert fake.snapshot_download(repo, revision="master") == str(staged)
    assert calls == [
        (repo, {"revision": "master", "cache_dir": cache.ms / "models", "local_files_only": True})
    ]
    assert resolved == {repo: staged}


def test_reports_structural_failure_per_clip_and_lists_unselected_clips() -> None:
    en = ab.Clip("en-sample.wav", "", HASH, 2, "en")
    zh = ab.Clip("zh-sample.wav", "", HASH, 2, "zh")
    model = ab.ModelRun("paraformer", [en], {})
    old = ab.ClipResult(2, 1, {"text": "Hi", "segments": [segment(0, 1)]})
    new = ab.ClipResult(2, 1, {"text": "Hi", "segments": [{"start": 0, "end": 1}]})
    baseline = ab.RunnerResult(loaded=True, load_seconds=0.5, peak_rss_bytes=100, clips={en.file: old})
    candidate = ab.RunnerResult(loaded=True, load_seconds=3.0, peak_rss_bytes=100, clips={en.file: new})
    report = ab.model_comparison(model, [zh, en], baseline, candidate, THRESHOLDS)
    assert report["verdict"] == "FAIL"
    assert report["clips"][0]["verdict"] == "FAIL"
    markdown = ab.ab_markdown({"verdict": "FAIL", "main_cache_unchanged": True, "models": [report]})
    assert "- baseline loaded True · load 0.5 s" in markdown
    assert "- candidate loaded True · load 3.0 s" in markdown
    assert report["skipped"] == [{"clip": zh.file, "reason": "Clip was not selected for this model"}]
    assert (
        ab.model_comparison(model, [en], candidate, baseline, THRESHOLDS)["verdict"]
        == "BASELINE_INVALID"
    )
    assert (
        ab.model_comparison(model, [en], baseline, ab.RunnerResult(error="crash"), THRESHOLDS)[
            "verdict"
        ]
        == "FAIL"
    )


@pytest.mark.parametrize("accuracy", [False, True])
def test_port_50700_and_performance_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accuracy: bool) -> None:
    from dataclasses import replace

    clip = ab.Clip("zh-fake.wav", "/fake", HASH, 10, "zh")
    run = ab.ModelRun("paraformer", [clip], {})
    output = {"text": "Synthetic.", "segments": [{"start": 0, "end": 10, "speaker": "1"}]}
    baseline = ab.RunnerResult(loaded=True, load_seconds=1, peak_rss_bytes=10,
                               clips={clip.file: ab.ClipResult(1, 0.1, output)})
    new = replace(baseline, load_seconds=100, peak_rss_bytes=10000,
                  clips={clip.file: ab.ClipResult(100, 10, output)})
    attempts = []

    def connect(address: tuple[str, int], **_: object) -> SimpleNamespace:
        attempts.append(address)
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(ab.socket, "create_connection", connect)
    monkeypatch.setattr(ab, "cache_locations", lambda *_: {"dummy": tmp_path})
    monkeypatch.setattr(ab, "cache_inventory", lambda *_: {})
    monkeypatch.setattr(ab, "stage_caches", lambda *_: None)
    monkeypatch.setattr(ab, "execute_model", lambda side, _: new if side.work.name == "candidate" else baseline)
    inputs = ab.AbInputs(Path("python"), () if accuracy else (50700,), tmp_path, [clip], [run],
                        [], manifest(), THRESHOLDS, accuracy_only=accuracy)
    if not accuracy:
        with pytest.raises(RuntimeError, match="127.0.0.1:50700"):
            ab.run_ab(inputs)
        assert attempts == [("127.0.0.1", 50700)]
        assert ab.model_comparison(run, [clip], baseline, new, THRESHOLDS)["verdict"] == "REVIEW"
        return
    assert ab.run_ab(inputs) == "PASS"
    assert attempts == []
    report = ab.read_json(tmp_path / "report.json")
    assert report["performance"] == "not judged"
    assert report["mode"] == "accuracy-only"
    assert "rtf_ratio" not in report["models"][0]["clips"][0]
    rendered = (tmp_path / "report.md").read_text()
    assert "PASS (accuracy only, speed and memory not judged)" in rendered
    assert "RTF ×" not in rendered
    assert "RSS ×" not in rendered


@pytest.mark.parametrize("accuracy", [False, True])
def test_ab_command_passes_service_ports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accuracy: bool
) -> None:
    seen: list[ab.AbInputs] = []

    def fake_run(inputs: ab.AbInputs) -> str:
        seen.append(inputs)
        return "PASS"

    monkeypatch.setattr(ab, "verify_clips", lambda *_: [])
    monkeypatch.setattr(ab, "primary_checkout", lambda: tmp_path)
    monkeypatch.setattr(ab, "configured_port", lambda _python, root: 50001 if root == tmp_path else 50002)
    monkeypatch.setattr(ab, "run_ab", fake_run)
    command = ["ab", "--candidate", "pkg:funasr==1.5.0", "--clips", str(tmp_path)]
    command += ["--baseline-python", ab.sys.executable, "--out", str(tmp_path / "out")]
    assert ab.main([*command, "--accuracy-only"] if accuracy else command) == 0
    assert seen[0].accuracy_only is accuracy
    assert seen[0].ports == (() if accuracy else (ab.DEFAULT_PORT, 50001, 50002))
    assert all(run.proof_packages == ("funasr",) for run in seen[0].runs)


def test_package_proof_checks_wheel_files_without_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import base64

    site = tmp_path / "site"
    package = site / "test_funasr_wheel"
    package.mkdir(parents=True)
    module = package / "__init__.py"
    module.write_text("raise RuntimeError('This module must never be imported')")
    dist = site / "test_funasr_wheel-1.2.3.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: test-funasr-wheel\nVersion: 1.2.3\n")
    digest = base64.urlsafe_b64encode(hashlib.sha256(module.read_bytes()).digest()).rstrip(b"=").decode()
    (dist / "RECORD").write_text(f"test_funasr_wheel/__init__.py,sha256={digest},\n")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setattr(ab.sys, "prefix", str(tmp_path))
    proof = ab.package_proof("test-funasr-wheel")
    assert proof["files"] == 1 and proof["version"] == "1.2.3"
    assert proof["own_environment"] is True
    assert proof["changed_files"] == []
    module.write_text("changed")
    assert ab.package_proof("test-funasr-wheel")["changed_files"] == ["test_funasr_wheel/__init__.py"]


def test_step_report_is_published_after_markdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(_report: dict[str, object]) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(ab, "cache_locations", lambda *_: {})
    monkeypatch.setattr(ab, "cache_inventory", lambda *_: {})
    monkeypatch.setattr(ab, "perform_ab", lambda *_: ([], ab.Decision()))
    monkeypatch.setattr(ab, "ab_markdown", interrupted)
    inputs = ab.AbInputs(Path("python"), (), tmp_path, [], [], [], manifest(), THRESHOLDS)
    with pytest.raises(KeyboardInterrupt):
        ab.run_ab(inputs)
    assert not (tmp_path / "report.json").exists()
