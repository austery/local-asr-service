"""Analyze saved Round 4 results and refresh the private notes and public metrics."""

from __future__ import annotations

import math
import re
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from rapidfuzz.distance import Levenshtein

from benchmarks.longform_en_common import RECORDING_IDS
from benchmarks.longform_report import RUN_ROOT, JsonObject, _number, _object, _read_json
from benchmarks.score_words import MOSS_TAG
from benchmarks.word_metrics import normalize_words

RECORDINGS = (
    "private-1on1-37m",
    "private-call-24m",
    "public-podcast-32m",
    "private-1on1-53m-split",
)
SPLIT_RECORDING = RECORDINGS[-1]
CANDIDATES = ("moss", "funasr-paraformer", "funasr-sensevoice")
DOC = (
    Path(__file__).resolve().parents[1]
    / "docs/plans/2026-12-02-longform-english-benchmark-results.md"
)
SECTION_START = "<!-- round4-metrics-start -->"
SECTION_END = "<!-- round4-metrics-end -->"
REPEAT = re.compile(r"(.{15,400}?)\1\1")
ASCII_WORD = r"[A-Za-z]+(?:['’][A-Za-z]+)*"
CJK = r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U000323af]"
LANGUAGE_TOKEN = re.compile(f"({ASCII_WORD})|({CJK})|[^\\W\\d_]")
LISTEN_WINDOW_S = 20


@dataclass(frozen=True)
class SavedRun:
    text: str
    segments: list[JsonObject]
    metrics: JsonObject

    def number(self, key: str) -> int | float | None:
        return _number(self.metrics.get(key))


def read_run(root: Path, name: str, candidate: str, duration: float) -> SavedRun:
    stem = root / "results" / candidate / name
    result = _read_json(stem.with_suffix(".json"))
    metrics = _read_json(stem.with_suffix(".metrics.json"))
    for item in (result, metrics):
        seconds = _number(item.get("duration_s"))
        if (
            (item.get("recording"), item.get("candidate")) != (name, candidate)
            or seconds is None
            or not math.isclose(seconds, duration, abs_tol=1e-6)
        ):
            raise ValueError(f"Saved identity or duration mismatch: {stem}")
    text = result["text"]
    if not isinstance(text, str):
        raise ValueError(f"Expected transcript text: {stem}")
    if candidate.startswith("moss"):
        text = MOSS_TAG.sub(" ", text)
    return SavedRun(text, cast(list[JsonObject], result.get("segments", [])), metrics)


def language_counts(text: str) -> tuple[int, int, int, int]:
    words = singles = cjk = other = 0
    for match in LANGUAGE_TOKEN.finditer(text):
        if match[1] is not None:
            if len(match[1]) == 1:
                singles += 1
            else:
                words += 1
        elif match[2] is not None:
            cjk += 1
        else:
            other += 1
    return words, singles, cjk, other


def edit_delta(base: list[str], other: list[str]) -> float | None:
    return Levenshtein.distance(base, other) / len(base) if base else None


def repetition(text: str) -> str:
    match = REPEAT.search(" ".join(text.split()))
    return f"yes ({len(match[1])} chars)" if match else "no"


def window_words(segments: list[JsonObject], duration: float) -> list[list[str]]:
    windows: list[list[str]] = [[] for _ in range(math.ceil(duration / LISTEN_WINDOW_S))]
    timed = []
    for row in segments:
        start, end = _number(row.get("start")), _number(row.get("end"))
        text = row.get("text")
        if (
            start is not None
            and end is not None
            and isinstance(text, str)
            and 0 <= start < min(duration, end)
        ):
            timed.append((start, min(duration, end), normalize_words(text)))
    # Estimate word positions within each segment because these engines emit sentence times.
    for start, end, words in sorted(timed, key=lambda row: row[0]):
        for index, word in enumerate(words):
            midpoint = start + (index + 0.5) * (end - start) / len(words)
            windows[min(int(midpoint // LISTEN_WINDOW_S), len(windows) - 1)].append(word)
    return windows


def listening_windows(
    moss: SavedRun, paraformer: SavedRun, duration: float
) -> list[tuple[float, float]]:
    if not moss.segments or not paraformer.segments:
        return []
    pairs = zip(
        window_words(moss.segments, duration),
        window_words(paraformer.segments, duration),
        strict=True,
    )
    ranked = sorted(
        ((Levenshtein.distance(left, right), index) for index, (left, right) in enumerate(pairs)),
        key=lambda row: (-row[0], row[1]),
    )
    return [
        (i * LISTEN_WINDOW_S, min((i + 1) * LISTEN_WINDOW_S, duration))
        for distance, i in ranked[:3]
        if distance > 0
    ]


def cell(value: int | float | None, pattern: str) -> str:
    return format(value, pattern) if value is not None else "n/a"


def duration_from(entry: JsonObject) -> float:
    value = _number(entry.get("duration_s"))
    if value is None or value <= 0:
        raise ValueError("Expected a positive audio duration in the corpus manifest")
    return value


def metrics_row(
    name: str, candidate: str, run: SavedRun, moss: SavedRun, duration: float
) -> list[str]:
    tokens = normalize_words(run.text)
    language = "n/a"
    if candidate == "funasr-paraformer":
        counts = language_counts(run.text)
        ratio = counts[0] / sum(counts) if sum(counts) else None
        language = f"{cell(ratio, '.1%')} ({'/'.join(map(str, counts))})"
    rss, mlx = run.number("process_peak_rss_bytes"), run.number("peak_mlx_bytes")
    return [
        name,
        candidate,
        f"{duration:.1f}",
        cell(run.number("hypothesis_speakers"), "g"),
        cell(run.number("coverage"), ".1%"),
        repetition(run.text),
        f"{60 * len(tokens) / duration:.1f}",
        cell(edit_delta(normalize_words(moss.text), tokens), ".1%") if run is not moss else "n/a",
        language,
        cell(run.number("load_s"), ".1f"),
        cell(run.number("inference_s"), ".1f"),
        cell(run.number("rtf_inference"), ".3f"),
        cell(rss / 1e9 if rss is not None else None, ".2f"),
        cell(mlx / 1e9 if mlx is not None else None, ".2f"),
    ]


def joined_run(link: SavedRun, parts: list[SavedRun], duration: float) -> SavedRun:
    stages = [*parts, link]

    def required(key: str, run: SavedRun) -> int | float:
        if (value := run.number(key)) is None:
            raise ValueError(f"Missing required cost metric {key} in a MOSS split stage")
        return value

    inference = sum(required("inference_s", run) for run in stages)
    return SavedRun(
        link.text,
        link.segments,
        {
            **link.metrics,
            "load_s": sum(required("load_s", run) for run in stages),
            "inference_s": inference,
            "rtf_inference": inference / duration,
            "process_peak_rss_bytes": max(
                required("process_peak_rss_bytes", run) for run in stages
            ),
            "peak_mlx_bytes": max(required("peak_mlx_bytes", run) for run in parts),
        },
    )


def table(headers: list[str], rows: list[list[str]]) -> str:
    def row(values: list[str]) -> str:
        return "| " + " | ".join(values) + " |"

    return "\n".join([row(headers), row(["---"] * len(headers)), *(row(values) for values in rows)])


def ami_table(root: Path) -> str:
    rows = []
    for recording in RECORDING_IDS:
        for candidate in CANDIDATES:
            stem = root / "results" / candidate / recording
            metrics = _read_json(stem.with_suffix(".metrics.json"))
            words = _read_json(stem.with_suffix(".words.json"))
            der = {
                score["collar_s"]: score.get("der")
                for score in cast(list[JsonObject], metrics.get("scores", []))
            }
            rows.append(
                [
                    recording,
                    candidate,
                    cell(_number(der.get(0.25)), ".1%"),
                    cell(_number(der.get(0.0)), ".1%"),
                    *(
                        cell(_number(_object(words.get(key)).get("rate")), ".1%")
                        for key in ("wer", "wer_no_fillers", "cpwer", "cpwer_no_fillers")
                    ),
                ]
            )
    return table(
        [
            "AMI",
            "Candidate",
            "DER 0.25 s",
            "DER 0 s",
            "WER",
            "WER no fillers",
            "cpWER",
            "cpWER no fillers",
        ],
        rows,
    )


def clock(seconds: float) -> str:
    minutes, remainder = divmod(round(seconds * 1000), 60_000)
    return f"{minutes:02d}:{remainder / 1000:06.3f}"


def render(root: Path) -> tuple[str, str]:
    corpus = _object(_read_json(root / "private-corpus.json")["recordings"])
    split = _object(corpus[SPLIT_RECORDING])
    cut = _number(split["cut_s"])
    if cut is None or not 0 < cut < duration_from(split):
        raise ValueError("Invalid cut in the corpus manifest")
    rows, listening = [], []

    def collect(name: str, duration: float, linked: SavedRun | None = None) -> SavedRun:
        moss = linked if linked is not None else read_run(root, name, "moss", duration)
        paraformer = read_run(root, name, "funasr-paraformer", duration)
        sensevoice = read_run(root, name, "funasr-sensevoice", duration)
        for candidate, run in zip(CANDIDATES, (moss, paraformer, sensevoice), strict=True):
            label = "moss-linked" if candidate == "moss" and linked is not None else candidate
            rows.append(metrics_row(name, label, run, moss, duration))
        if name in RECORDINGS:
            timestamps = ", ".join(
                f"{clock(a)}–{clock(b)}" for a, b in listening_windows(moss, paraformer, duration)
            )
            listening.append(
                f"- {name} — {timestamps or 'no differing windows with usable timing'}"
            )
        return moss

    for name in RECORDINGS[:-1]:
        collect(name, duration_from(_object(corpus[name])))

    duration = duration_from(split)
    parts = [
        collect(f"{SPLIT_RECORDING}-part{index}", seconds)
        for index, seconds in enumerate((cut, duration - cut), 1)
    ]
    link = read_run(root, SPLIT_RECORDING, "moss-linked", duration)
    if link.number("cut_s") != cut:
        raise ValueError("Saved speaker link uses a different cut")
    collect(SPLIT_RECORDING, duration, joined_run(link, parts, duration))
    metrics_table = table(
        [
            "Recording",
            "Candidate",
            "Audio s",
            "Speakers",
            "Coverage",
            "Repeat",
            "Words/min",
            "Delta vs MOSS",
            "ASCII share (words/single/CJK/other)",
            "Load s",
            "Inference s",
            "RTF",
            "Peak RSS GB",
            "Peak MLX GB",
        ],
        rows,
    )
    before = cell(link.number("speakers_before_linking"), "g")
    after = cell(link.number("hypothesis_speakers"), "g")
    section = "\n\n".join(
        [
            "## Round 4 — MOSS and FunASR on English",
            "### AMI with human references",
            "SenseVoice supplies text alone. DER and cpWER are unavailable for it. "
            "DER includes overlap at both collar settings.",
            ami_table(root),
            "### Local recordings without human references",
            "Coverage is the last timed endpoint divided by audio duration. Repeat flags an exact "
            "15–400 character passage repeated three times after whitespace normalization. "
            "Word counts and edit deltas use the verbatim normalization. The delta is directional "
            "and divides by the MOSS word count. The ASCII share counts multi-letter ASCII words "
            "among lexical tokens, including single ASCII letters, CJK characters and other letters.",
            metrics_table,
            f"The cut was at {cut:.3f} s. The MOSS speaker count went from {before} part-local "
            f"labels to {after} linked labels. The fixed ERes2Net cosine threshold was "
            f"{cell(link.number('cosine_threshold'), '.2f')}. It has no labeled calibration "
            "on these recordings. Linked timings sum the two MOSS runs "
            "and the linking run. Peak memory is the maximum across those serial stages. "
            "Listening review is pending.",
        ]
    )
    notes = "\n\n".join(
        [
            "# MOSS versus FunASR",
            section,
            "## Listening timestamps",
            "Windows are ranked by MOSS versus Paraformer edit count. Word positions within "
            "each segment are estimated. Times use the whole recording timeline.",
            "\n".join(listening),
        ]
    )
    return notes + "\n", section


def update_section(document: str, section: str) -> str:
    block = f"{SECTION_START}\n\n{section}\n\n{SECTION_END}"
    if SECTION_START not in document and SECTION_END not in document:
        return f"{document.rstrip()}\n\n{block}\n"
    if (
        document.count(SECTION_START) != 1
        or document.count(SECTION_END) != 1
        or document.index(SECTION_START) > document.index(SECTION_END)
    ):
        raise ValueError("Malformed Round 4 markers in results document")
    return document[: document.index(SECTION_START)] + block + document.split(SECTION_END, 1)[1]


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--doc", type=Path, default=DOC)
    args = parser.parse_args()
    notes, section = render(args.run_root)
    original = args.doc.read_text(encoding="utf-8")
    document = update_section(original, section)
    notes_dir = args.run_root / "notes"
    notes_dir.mkdir(exist_ok=True)
    (notes_dir / "moss-vs-funasr.md").write_text(notes, encoding="utf-8")
    if document != original:
        args.doc.write_text(document, encoding="utf-8")


if __name__ == "__main__":
    main()
