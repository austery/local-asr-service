"""Check the committed benchmark drafts and registry without running inference."""

import json
import math
import re
from pathlib import Path
from typing import cast

import pytest

JsonObject = dict[str, object]
DOCS = Path(__file__).resolve().parents[2] / "docs/agents"
IDENTITY_FIELDS = {
    "model": {
        "model_ids",
        "sources",
        "weight_digests",
        "hf_revisions",
        "modelscope_refs",
        "precision",
    },
    "runtime": {
        "lockfile_sha256",
        "python",
        "backend",
        "hardware",
        "mlx",
        "mlx_audio",
        "funasr",
    },
    "prompt-or-config": {"prompt_sha256", "language", "seed", "decoding", "response_format"},
    "design": {
        "pipeline_stages",
        "audio_preparation",
        "chunk_duration_s",
        "outer_split_trigger_s",
        "split_rule",
        "overlap_s",
        "timestamp_offset_policy",
    },
}
PLAN_FIELDS = {
    "axis",
    "source_commits",
    "comparison",
    "pinned",
    "profile",
    "repeat",
    "order",
    "suite",
    "owner_thresholds",
    "wall_clock_limit_s",
    "attempt_limits",
    "service_stop_requires_card",
    "evidence_root",
}
ATTEMPT_LIMIT_FIELDS = {
    "wall_clock_s",
    "output_tokens",
    "rss_bytes",
    "mlx_bytes",
    "min_available_memory_bytes",
}
THRESHOLD_FIELDS = {
    "max_cer",
    "max_wer_verbatim",
    "max_wer_no_fillers",
    "max_cpwer_verbatim",
    "max_cpwer_no_fillers",
    "max_der_zero_collar",
    "max_der_025s_collar",
    "max_speaker_count_delta",
    "timestamp_bounds_tolerance_s",
    "max_timestamp_drift_s",
    "max_repeated_spans",
    "max_uncovered_speech_tail_s",
    "max_rtf",
    "max_peak_rss_bytes",
    "max_peak_mlx_bytes",
    "min_available_memory_bytes",
}
SAMPLE_FIELDS = {
    "id",
    "sha256",
    "sha256_reason",
    "language",
    "duration_seconds",
    "speaker_mode",
    "visibility",
    "reference_kind",
    "hard_case_tags",
}
SUITE_REPEATS = {"smoke": 3, "standard": 3, "extended": 1}
STANDARD_HARD_CASES = {
    "english_moss_meeting",
    "chinese_single_speaker",
    "silence_false_reject",
    "qwen_long_audio_loop",
    "youtube_regression",
}
OMIT = object()


def _object(value: object, label: str, fields: set[str] | None = None) -> JsonObject:
    assert isinstance(value, dict), f"{label} must be an object"
    if fields is not None:
        assert value.keys() == fields, f"{label} has missing or unexpected fields"
    return cast(JsonObject, value)


def _read(path: Path) -> JsonObject:
    return _object(json.loads(path.read_text(encoding="utf-8")), path.name)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _number(value: object, minimum: float = 0) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= minimum
    )


def _strings(value: object, label: str) -> list[str]:
    assert isinstance(value, list) and value and all(map(_text, value)), (
        f"{label} must be a nonempty list of strings"
    )
    return cast(list[str], value)


def _validate_sample(value: object) -> tuple[str, set[str]]:
    sample = _object(value, "sample", SAMPLE_FIELDS)
    sample_id = sample["id"]
    assert isinstance(sample_id, str) and sample_id.strip(), "sample ID is required"
    sha256, reason = sample["sha256"], sample["sha256_reason"]
    if sha256 is None:
        assert _text(reason), f"{sample_id}: missing SHA-256 requires a reason"
    else:
        assert isinstance(sha256, str) and re.fullmatch(r"[0-9a-f]{64}", sha256), (
            f"{sample_id}: invalid SHA-256"
        )
        assert reason is None, f"{sample_id}: SHA-256 already recorded"
    assert sample["language"] in ("zh", "en"), f"{sample_id}: invalid language"
    assert _number(sample["duration_seconds"], 0.001), f"{sample_id}: invalid duration"
    assert sample["speaker_mode"] in ("single", "multi", "unknown"), (
        f"{sample_id}: invalid speaker mode"
    )
    assert sample["visibility"] in ("public", "private"), f"{sample_id}: invalid visibility"
    assert sample["reference_kind"] in ("git", "private", "none"), (
        f"{sample_id}: invalid reference kind"
    )
    assert (sample["visibility"], sample["reference_kind"]) != ("private", "git"), (
        f"{sample_id}: private audio cannot have a Git reference"
    )
    return sample_id, set(_strings(sample["hard_case_tags"], f"{sample_id}: hard-case tags"))


def _validate_registry(value: JsonObject) -> set[str]:
    registry = _object(value, "registry", {"samples", "suites"})
    samples = registry["samples"]
    assert isinstance(samples, list) and samples, "sample registry is empty"
    rows = [_validate_sample(sample) for sample in samples]
    by_id = dict(rows)
    assert len(by_id) == len(rows), "duplicate sample ID"

    suites = _object(registry["suites"], "suites", set(SUITE_REPEATS))
    for name, entries in suites.items():
        ids = _strings(entries, f"{name} suite IDs")
        assert len(ids) == len(set(ids)), f"{name}: duplicate suite sample ID"
        assert set(ids) <= by_id.keys(), f"{name}: unknown sample ID"
        if name == "standard":
            hard_cases = set().union(*(by_id[sample] for sample in ids))
            assert hard_cases >= STANDARD_HARD_CASES, "standard suite is missing a hard case"
    return set(suites)


def _validate_repeats(value: object, suite: str) -> None:
    repeat = _object(value, "repeat", {"k", "reason", "long_audio"})
    k = repeat["k"]
    assert type(k) is int and k == SUITE_REPEATS[suite], f"invalid repeat k for {suite}"
    assert _text(repeat["reason"]), "missing repeat reason"
    long_audio = _object(
        repeat["long_audio"], "long audio repeat", {"min_duration_s", "k", "reason"}
    )
    assert long_audio["min_duration_s"] == 3000, "50-minute repeat threshold must be 3000 s"
    assert type(long_audio["k"]) is int and long_audio["k"] == 1, "invalid long audio repeat k"
    assert _text(long_audio["reason"]), "missing long audio repeat reason"


def _validate_plan(value: JsonObject, expected_axis: str, suites: set[str]) -> None:
    plan = _object(value, "plan", PLAN_FIELDS)
    assert plan["axis"] == expected_axis, "plan must name its single comparison axis"
    commits = _object(plan["source_commits"], "source commits", {"baseline", "candidate"})
    for commit in commits.values():
        assert (
            commit is None or isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)
        ), "source commit must be a full Git SHA"
    comparison = _object(plan["comparison"], "comparison", {"baseline", "candidate"})
    for side, identity in comparison.items():
        _object(identity, side, IDENTITY_FIELDS[expected_axis])
    pins = _object(plan["pinned"], "pinned axes", IDENTITY_FIELDS.keys() - {expected_axis})
    for axis, identity in pins.items():
        _object(identity, axis, IDENTITY_FIELDS[axis])

    suite = plan["suite"]
    assert isinstance(suite, str) and suite in suites, "plan names an unknown suite"
    assert plan["profile"] in ("production", "strict"), "unknown run profile"
    assert plan["order"] == "baseline_first_then_alternate", "plan must alternate run order"
    _validate_repeats(plan["repeat"], suite)
    thresholds = _object(plan["owner_thresholds"], "owner thresholds", THRESHOLD_FIELDS)
    for key, limit in thresholds.items():
        assert limit is None or _number(limit), f"invalid owner threshold: {key}"

    limit = plan["wall_clock_limit_s"]
    assert limit is None or _number(limit, 0.001), "invalid wall-clock limit"
    attempts = _object(plan["attempt_limits"], "attempt limits", ATTEMPT_LIMIT_FIELDS)
    for key, limit in attempts.items():
        assert limit is None or _number(limit, 0.001), f"invalid attempt limit: {key}"
    assert plan["service_stop_requires_card"] is True, "service stop requires an approval card"
    evidence_root = plan["evidence_root"]
    assert isinstance(evidence_root, str) and evidence_root.strip(), "evidence root is required"
    assert Path(evidence_root).expanduser().is_absolute(), "evidence root must be absolute"


def test_benchmark_suite_registry() -> None:
    _validate_registry(_read(DOCS / "benchmark-suites.json"))


def test_benchmark_template_files_match_axes() -> None:
    assert {
        path.stem for path in (DOCS / "benchmark-plans").glob("*.json")
    } == IDENTITY_FIELDS.keys()


@pytest.mark.parametrize("axis", IDENTITY_FIELDS)
def test_benchmark_plan_template(axis: str) -> None:
    suites = _validate_registry(_read(DOCS / "benchmark-suites.json"))
    _validate_plan(_read(DOCS / "benchmark-plans" / f"{axis}.json"), axis, suites)


@pytest.mark.parametrize(
    ("path", "replacement", "message"),
    [
        (("wall_clock_limit_s",), OMIT, "plan has missing"),
        (("axis",), ["model", "design"], "single comparison axis"),
        (("pinned", "model"), {}, "pinned axes"),
        (("pinned", "runtime", "mlx"), OMIT, "runtime has missing"),
        (("suite",), "unknown", "unknown suite"),
        (("owner_thresholds", "max_cer"), OMIT, "owner thresholds has missing"),
        (("owner_thresholds", "max_cer"), "default", "invalid owner threshold"),
        (("repeat", "k"), 1, "invalid repeat k for standard"),
        (("repeat", "long_audio", "k"), 3, "invalid long audio repeat k"),
        (("repeat", "reason"), "", "missing repeat reason"),
        (("order",), "baseline_first_every_time", "alternate run order"),
        (("service_stop_requires_card",), False, "requires an approval card"),
    ],
)
def test_benchmark_plan_rejects_invalid_drafts(
    path: tuple[str, ...], replacement: object, message: str
) -> None:
    plan = _read(DOCS / "benchmark-plans/model.json")
    target = plan
    *parents, key = path
    for parent in parents:
        target = _object(target[parent], parent)
    if replacement is OMIT:
        del target[key]
    else:
        target[key] = replacement
    with pytest.raises(AssertionError, match=message):
        _validate_plan(plan, "model", set(SUITE_REPEATS))


def test_extended_plan_requires_one_repeat() -> None:
    plan = _read(DOCS / "benchmark-plans/design.json")
    plan["suite"] = "extended"
    with pytest.raises(AssertionError, match="invalid repeat k for extended"):
        _validate_plan(plan, "design", set(SUITE_REPEATS))
    repeat = _object(plan["repeat"], "repeat")
    repeat["k"] = 1
    repeat["reason"] = "Bound time for the extended suite."
    _validate_plan(plan, "design", set(SUITE_REPEATS))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"reference_kind": "git"}, "private audio cannot have a Git reference"),
        ({"sha256": None, "sha256_reason": None}, "missing SHA-256 requires a reason"),
        ({"sha256": "fake"}, "invalid SHA-256"),
    ],
)
def test_benchmark_registry_rejects_invalid_samples(changes: JsonObject, message: str) -> None:
    registry = _read(DOCS / "benchmark-suites.json")
    samples = registry["samples"]
    assert isinstance(samples, list)
    sample = next(
        _object(row, "sample") for row in samples if row["id"] == "zh-single-0914-60s.wav"
    )
    sample.update(changes)
    with pytest.raises(AssertionError, match=message):
        _validate_registry(registry)


def test_benchmark_registry_rejects_unknown_suite_sample() -> None:
    registry = _read(DOCS / "benchmark-suites.json")
    suites = _object(registry["suites"], "suites")
    suites["standard"] = ["unknown"]
    with pytest.raises(AssertionError, match="unknown sample ID"):
        _validate_registry(registry)
