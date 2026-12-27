"""Rebuild the timing and meeting tables without audio, a gateway or dependencies."""

import csv
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from statistics import mean, median
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from examples.corpus import Corpus, EnglishInput, MandarinInput

DATA = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
ZH = {"paraformer": "Paraformer + CAM++", "dots-q8_0": "dots Q8_0", "dots-f16": "dots F16"}
EN = {
    "moss": "MOSS, explicit English",
    "qwen+sherpa-en-t0.90": "Qwen3-ASR + aligner + Sherpa",
    "whisper+sherpa-en-t0.90": "Whisper large-v3-turbo + Sherpa",
}
WARM_RUNS = 3
TIMING_PAIRS = {
    "zh": ("paraformer", "qwen3-asr"),
    "en": ("qwen3-asr", "moss-transcribe-diarize"),
    "R8009_M8018": ("paraformer", "qwen3-asr"),
    "ES2004a": ("qwen3-asr", "moss-transcribe-diarize"),
}


class Measurement(TypedDict):
    sample: str
    model: str
    input_sha256: str
    duration_s: float
    first_s: float
    repeat_s: list[float]
    repeat_median_s: float
    repeat_median_rtf: float
    worker_peak_rss_bytes: int
    same_worker: bool


def _timing_row(entry: Measurement) -> str:
    warm = entry["repeat_s"]
    duration, first = entry["duration_s"], entry["first_s"]
    peak = entry["worker_peak_rss_bytes"]
    if (
        entry["same_worker"] is not True
        or len(warm) != WARM_RUNS
        or any(
            isinstance(n, bool) or not math.isfinite(n) or n <= 0
            for n in (first, duration, peak, *warm)
        )
    ):
        raise ValueError(
            "Expected a first request and three resident repeats with positive measurements"
        )
    mid = median(warm)
    rtf = mid / duration
    if mid != entry["repeat_median_s"] or not math.isclose(rtf, entry["repeat_median_rtf"]):
        raise ValueError("Recorded median or RTF differs from the request times")
    return (
        f"| {entry['sample']} | {entry['model']} | {duration:.2f} | {first:.2f} | "
        f"{mid:.2f} | {min(warm):.2f}–{max(warm):.2f} | {rtf:.3f} | {peak / 2**30:.2f} |"
    )


def _manifest() -> "Corpus":
    manifest: Corpus = json.loads(Path(__file__).with_name("corpus.json").read_text())
    return manifest


def latency_table(data: Path = DATA) -> str:
    cases: list[Measurement] = json.loads((data / "http.json").read_text())["latency"]
    expected = [(s, m) for s, models in TIMING_PAIRS.items() for m in models]
    expected.extend((s, "cohere-transcribe-2b") for s in TIMING_PAIRS)
    if [(r["sample"], r["model"]) for r in cases] != expected:
        raise ValueError("Incomplete or reordered HTTP measurements")
    manifest = _manifest()
    inputs = {name: zh["input_sha256"] for name, zh in manifest["alimeeting"].items()}
    inputs.update({name: en["input_sha256"] for name, en in manifest["ami"].items()})
    lengths: dict[str, float] = {}
    lines = [
        "| Sample | Model | Audio s | First s | Warm s | Warm range s | RTF | RSS GiB |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in cases:
        name, digest = row["sample"], row["input_sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or inputs.setdefault(name, digest) != digest:
            raise ValueError("Mismatched input digest in HTTP measurements")
        if lengths.setdefault(name, row["duration_s"]) != row["duration_s"]:
            raise ValueError("Mismatched recording duration in HTTP measurements")
        lines.append(_timing_row(row))
    return "\n".join(lines)


def _error_cell(record: dict[str, object], count: int, mode: str | None) -> str:
    scores = record[mode] if mode else record
    if (
        not isinstance(scores, dict)
        or scores.get("reference_words" if mode else "reference_characters") != count
    ):
        raise ValueError("Mismatched HTTP reference length")
    rate = scores.get("wer" if mode else "cer")
    if (
        isinstance(rate, bool)
        or not isinstance(rate, int | float)
        or not math.isfinite(rate)
        or rate < 0
        or not math.isclose(rate * count, round(rate * count))
    ):
        raise ValueError("Expected a whole number of recognition errors")
    return f"{rate:.2%}"


def recognition_table(data: Path = DATA) -> str:
    scores: dict[str, dict[str, dict[str, object]]] = json.loads((data / "http.json").read_text())[
        "meeting_scores"
    ]
    manifest = _manifest()
    rows: list[tuple[str, str, int, str | None]] = [
        (name, zh["input_sha256"], zh["characters"], None)
        for name, zh in manifest["alimeeting"].items()
    ]
    en = manifest["ami"]["ES2004a"]
    for mode in ("verbatim", "no-fillers"):
        rows.append(("ES2004a", en["input_sha256"], en["ref_words"][mode], mode))
    lines = [
        "| Recording | Text error | Paraformer or MOSS | Qwen | Cohere |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name, digest, count, normalization in rows:
        alias = "moss-transcribe-diarize" if normalization else "paraformer"
        cells = []
        for model in (alias, "qwen3-asr", "cohere-transcribe-2b"):
            item = scores.get(model, {}).get(name)
            if not item or item.get("model") != model or item.get("input_sha256") != digest:
                raise ValueError(f"Missing or mismatched HTTP result for {name}, {model}")
            cells.append(_error_cell(item, count, normalization))
        metric = f"WER ({normalization})" if normalization else "CER"
        lines.append(f"| {name} | {metric} | {' | '.join(cells)} |")
    return "\n".join(lines)


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        for field, value in row.items():
            if field in {"meeting", "model", "normalization"}:
                continue
            if not field or not value:
                raise ValueError(f"Malformed count row in {path.name}")
            number = float(value) if field.endswith("_s") else int(value)
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"Invalid {field} in {path.name}")
    return rows


def _cells(values: tuple[float, ...], digits: int) -> str:
    return " / ".join(f"{100 * value:.{digits}f}" for value in values)


def _mandarin(data: Path, zh: dict[str, "MandarinInput"]) -> Iterator[str]:
    rates: dict[tuple[str, str], tuple[float, float, float]] = {}
    counts: dict[str, int] = defaultdict(int)
    for r in _read(data / "mandarin.csv"):
        name, model = r["meeting"], r["model"]
        key = name, model
        n = int(r["ref_characters"])
        if (
            key in rates
            or name not in zh
            or n != zh[name]["characters"]
            or int(r["ref_speakers"]) != zh[name]["speakers"]
            or float(r["ref_speaker_s"]) != zh[name]["ref_speaker_s"]
        ):
            raise ValueError(f"Duplicate row or mismatched Mandarin reference for {key}")
        errors = sum(float(r[k]) for k in ("miss_s", "extra_s", "confusion_s"))
        rates[key] = (
            int(r["edits"]) / n,
            int(r["speaker_edits"]) / n,
            errors / float(r["ref_speaker_s"]),
        )
        counts[model] += int(r["speakers"]) == zh[name]["speakers"]
    if set(rates) != {(name, model) for name in zh for model in ZH}:
        raise ValueError("Incomplete Mandarin comparison")
    yield "| System | Mean CER | Mean cpCER | Mean DER | Correct speaker count |"
    yield "| --- | ---: | ---: | ---: | ---: |"
    for model, label in ZH.items():
        values = [rates[name, model] for name in zh]
        means = " | ".join(f"{mean(column):.2%}" for column in zip(*values, strict=True))
        yield f"| {label} | {means} | {counts[model]} / {len(zh)} |"
    yield ""
    yield "| AliMeeting ID | Seconds | Speakers | Paraformer | dots Q8_0 | dots F16 |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: |"
    for name, item in zh.items():
        cells = " | ".join(_cells(rates[name, model], 2) for model in ZH)
        yield f"| {name} | {item['frames'] / 16000} | {item['speakers']} | {cells} |"


def _english(data: Path, en: dict[str, "EnglishInput"]) -> Iterator[str]:
    english = _read(data / "english.csv")
    modes = ("no-fillers", "verbatim")
    if any(row["normalization"] not in modes for row in english):
        raise ValueError("Unknown English normalization")
    for mode in modes:
        pairs: dict[tuple[str, str], str] = {}
        for r in english:
            if r["normalization"] != mode:
                continue
            key = r["meeting"], r["model"]
            if key in pairs:
                raise ValueError(f"Duplicate English comparison for {key}")
            n = int(r["ref_words"])
            if key[0] not in en or n != en[key[0]]["ref_words"][mode]:
                raise ValueError(f"Mismatched English reference for {key} ({mode})")
            pairs[key] = _cells((int(r["edits"]) / n, int(r["speaker_edits"]) / n), 1)
        if set(pairs) != {(name, model) for name in en for model in EN}:
            raise ValueError(f"Incomplete English comparison for {mode}")
        yield ""
        yield f"AMI ({mode})"
        yield ""
        yield "| Experimental system | ES2004a (17.5 min) | ES2004b (39.1 min) |"
        yield "| --- | ---: | ---: |"
        for model, label in EN.items():
            cells = " | ".join(pairs[name, model] for name in en)
            yield f"| {label} | {cells} |"


def tables(data: Path = DATA) -> Iterator[str]:
    manifest = _manifest()
    yield from _mandarin(data, manifest["alimeeting"])
    yield from _english(data, manifest["ami"])


if __name__ == "__main__":
    print(latency_table(), end="\n\n")
    print(recognition_table(), end="\n\n")
    print("\n".join(tables()))
