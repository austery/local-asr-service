"""Rebuild the meeting tables from counts alone, without audio or a gateway."""

import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from examples.corpus import Corpus, EnglishInput, MandarinInput

DATA = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
ZH = {"paraformer": "Paraformer + CAM++", "dots-q8_0": "dots Q8_0", "dots-f16": "dots F16"}
EN = {
    "moss": "MOSS, explicit English",
    "qwen+sherpa-en-t0.90": "Qwen3-ASR + aligner + Sherpa",
    "whisper+sherpa-en-t0.90": "Whisper large-v3-turbo + Sherpa",
}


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
    manifest: Corpus = json.loads(Path(__file__).with_name("corpus.json").read_text())
    yield from _mandarin(data, manifest["alimeeting"])
    yield from _english(data, manifest["ami"])


if __name__ == "__main__":
    print("\n".join(tables()))
