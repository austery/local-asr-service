"""Reference metrics and verdicts for the Paraformer upgrade test."""

import json
import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast

import regex
from rapidfuzz.distance import LCSseq, Levenshtein
from scipy.optimize import linear_sum_assignment

from benchmarks.diarization_metrics import Turn, score_turns
from scripts import upstream_ab as ab

type Row = dict[str, object]
ERRORS = (OSError, ValueError, TypeError, KeyError, ArithmeticError)

type Span = tuple[float, float]
EPS = 1e-9
POINT = 1 + EPS
UNIT_SECONDS, MIN_CHARS, MIN_RECALL, JOIN_GAP = 5, 10, 0.5, 0.01
CONTROL_SIDES = 2
JUDGES = {"cer", "cpcer", "der", "speakers", "missed", "silence"}
MARKUP = regex.compile(
    r"</?(?:[a-z][\w.-]*(?:\s+[^<>]*?)?\s*/?|\|[a-z_]+\|)>"
    r"|\[(?:sil(?:ence)?|noise|laughter|laugh|breath|cough|music|unk|"
    r"静音|噪声|噪音|笑声|杂音|音乐)\]",
    regex.IGNORECASE,
)
KEEP = regex.compile(r"[\p{Script=Han}\p{Nd}]|(?=\p{Script=Latin})\p{L}")


class InputError(ValueError):
    pass


def require(ok: object, reason: str) -> None:
    if not ok:
        raise InputError(reason)


def obj(value: object) -> Row:
    require(isinstance(value, dict), "Expected an object")
    return cast(Row, value)


def rows(value: object) -> list[Row]:
    require(isinstance(value, list), "Expected a list")
    return [obj(item) for item in cast(list[object], value)]


def number(value: object) -> float:
    if type(value) not in (int, float):
        raise InputError("Expected a number")
    count = cast(float, value)
    require(math.isfinite(count) and count >= 0, "Expected a finite nonnegative number")
    return count


def load(source: Path | bytes) -> object:
    def unique(pairs: list[tuple[str, object]]) -> Row:
        result = dict(pairs)
        require(len(result) == len(pairs), "Duplicate JSON key")
        return result

    def finite(token: str) -> float:
        value = float(token)
        require(math.isfinite(value), "Non-finite JSON number")
        return value

    content = source.read_bytes() if isinstance(source, Path) else source
    return json.loads(content, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)


def normalize(text: str) -> str:
    text = MARKUP.sub("", unicodedata.normalize("NFKC", text)).lower()
    return "".join(c for c in text if unicodedata.category(c)[0] not in "PS" and KEEP.fullmatch(c))


class Segment(TypedDict):
    start: float
    end: float
    speaker: str
    text: str


def segments(value: object) -> list[Segment]:
    entries = rows(value)
    require(entries, "Empty segments")
    result: list[Segment] = []
    for row in entries:
        start, end = number(row.get("start")), number(row.get("end"))
        speaker, text = row.get("speaker"), row.get("text")
        require(
            start < end and isinstance(text, str) and text.strip(), "Invalid segment text or timing"
        )
        require(type(speaker) in (str, int) and str(speaker).strip(), "Invalid speaker label")
        result.append(dict(start=start, end=end, speaker=str(speaker), text=cast(str, text)))
    return result


def order(items: list[Segment]) -> list[Segment]:
    return sorted(items, key=lambda s: (s["start"], s["end"]))


def units(ref: list[Segment]) -> Iterator[tuple[str, float, float, str]]:
    for s in ref:
        text, duration = normalize(s["text"]), s["end"] - s["start"]
        count = int(duration // UNIT_SECONDS)
        for i in range(count):
            piece = text[len(text) * i // count : len(text) * (i + 1) // count]
            if len(piece) >= MIN_CHARS:
                start = s["start"] + duration * i / count
                end = s["start"] + duration * (i + 1) / count
                yield s["speaker"], start, end, piece


def recall(piece: str, hyp: str) -> float:
    width, step = math.ceil(1.3 * len(piece)), max(1, len(piece) // 5)
    return max(
        LCSseq.similarity(piece, hyp[i : i + width])
        for i in range(0, max(1, len(hyp) - width + step), step)
    ) / len(piece)


def omissions(ref: list[Segment], hyp: list[Segment]) -> list[Span]:
    events: list[Span] = []
    last: dict[str, int] = {}
    normalized = [(s["start"], s["end"], normalize(s["text"])) for s in hyp]
    for speaker, a, b, piece in units(ref):
        local = "".join(text for start, end, text in normalized if end > a - 5 and start < b + 5)
        if recall(piece, local) >= MIN_RECALL:
            continue
        index = last.get(speaker)
        if index is not None and a - events[index][1] < JOIN_GAP:
            events[index] = (events[index][0], b)
        else:
            last[speaker] = len(events)
            events.append((a, b))
    return [(round(a, 2), round(b, 2)) for a, b in events]


def streams(items: list[Segment]) -> list[str]:
    groups: dict[str, str] = defaultdict(str)
    for item in order(items):
        groups[item["speaker"]] += normalize(item["text"])
    return list(groups.values())


def cp_errors(left: list[str], right: list[str], ref_n: int) -> int:
    size = max(len(left), len(right))
    left = left + [""] * (size - len(left))
    right = right + [""] * (size - len(right))
    matrix = [[Levenshtein.distance(a, b) for b in right] for a in left]
    errors = sum(
        matrix[int(i)][int(j)] for i, j in zip(*linear_sum_assignment(matrix), strict=True)
    )
    return round(errors / ref_n * ref_n)


def silence(hyp: list[Segment], span: Row) -> Row:
    a, b = number(span["start"]) + 1, number(span["end"]) - 1
    require(a < b, "Invalid silent span")
    inside, across = [], []
    for s in hyp:
        start, end, text = s["start"], s["end"], normalize(s["text"])
        if not text:
            continue
        if a < start < b or a < end < b:
            inside.append([round(start, 2), round(end, 2), len(text)])
        elif start <= a and end >= b:
            across.append([round(start, 2), round(end, 2)])
    return dict(inside=inside, across=across)


def turns(items: list[Segment], duration: float) -> list[Turn]:
    return [
        Turn(t["speaker"], t["start"], min(duration, t["end"]))
        for t in items
        if t["start"] < min(duration, t["end"])
    ]


def score_clip(ref: list[Segment], hyp: list[Segment], clip: Row) -> Row:
    duration = number(clip["duration_seconds"])
    hyp = order(hyp)
    want = "".join(normalize(s["text"]) for s in order(ref))
    text = normalize(" ".join(s["text"] for s in hyp))
    require(want and text, "Empty normalized transcript")
    left, right = streams(ref), streams(hyp)
    der = score_turns(turns(ref, duration), turns(hyp, duration), duration, 0.25, [(0, duration)])
    result: Row = dict(
        ref_n=len(want), errors=Levenshtein.distance(want, text), speakers=len(right)
    )
    wrong = der.missed_speaker_s + der.false_alarm_speaker_s + der.confusion_speaker_s
    result.update(
        cp_errors=cp_errors(left, right, len(want)), der=100 * wrong / der.reference_speaker_s
    )
    result = metrics(result | {"omissions": omissions(ref, hyp)})
    result.update(ref_speakers=len(left), segments=len(hyp))
    if span := clip.get("silence"):
        result["silence"] = silence(hyp, obj(span))
    return result


def metrics(row: Row) -> Row:
    keys = ("ref_n", "errors", "cp_errors", "speakers")
    require(all(type(row[k]) is int for k in keys), "Invalid count")
    ref_n, errors, cp, speakers = (number(row[k]) for k in keys)
    require(ref_n > 0, "Empty reference")
    omissions = row["omissions"]
    require(isinstance(omissions, list), "Invalid omission list")
    spans = []
    for span in cast(list[object], omissions):
        require(isinstance(span, (list, tuple)), "Invalid omission span")
        a, b = cast(tuple[object, object], span)
        spans.append((number(a), number(b)))
    require(all(a < b for a, b in spans), "Invalid omission span")
    return dict(
        ref_n=ref_n,
        errors=errors,
        cp_errors=cp,
        speakers=speakers,
        der=number(row["der"]),
        cer=100 * errors / ref_n,
        cpcer=100 * cp / ref_n,
        omissions=spans,
        omitted_s=round(sum(b - a for a, b in spans), 2),
    )


def package_versions(value: object) -> dict[str, str]:
    packages = obj(value)
    result = {re.sub(r"[-_.]+", "-", k.lower()): v for k, v in packages.items()}
    require(len(result) == len(packages), "Duplicate package name")
    valid = all(isinstance(v, str) and v.strip() for v in result.values())
    require(valid, "Invalid package version")
    return cast(dict[str, str], result)


@dataclass
class Evidence:
    packages: dict[str, str]
    python: object

    def recorded(self, entry: Row, clip: Row) -> list[Row]:
        expected = package_versions(entry["packages"])
        pins = obj(obj(entry["recordings"])[str(clip["file"])])
        date = entry["date"]
        require(entry["package"] == "funasr" and "funasr" in expected, "Wrong recorded package")
        require(isinstance(date, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", date), "Invalid date")
        require(isinstance(self.python, str) and self.python == entry["python"], "Python differs")
        require(expected.items() <= self.packages.items(), "Package versions differ")
        hashes = ("sha256", "reference_sha256")
        require(all(pins[k] == clip[k] for k in hashes), "Input hashes differ")
        runs = rows(obj(entry["runs"])[str(clip["file"])])
        require(len(runs) >= CONTROL_SIDES, "Insufficient recorded runs")
        return [metrics(row) for row in runs]


def rule(name: str, clip: str, verdict: str, reason: str = "", **details: object) -> Row:
    if verdict == "PASS":
        reason = ""
    return dict(rule=name, clip=clip, verdict=verdict, reason=reason, **details)


def reference_rules(
    name: str, judge: list[str], new: Row, old: list[Row], source: str
) -> list[Row]:
    return [clip_rule(key, name, new, old, source) for key in judge if key != "missed"]


def clip_rule(key: str, name: str, new: Row, old: list[Row], source: str) -> Row:
    if key == "silence":
        span = obj(new["silence"])
        verdict = "FAIL" if span["inside"] else "REVIEW" if span["across"] else "PASS"
        return rule(key, name, verdict, "Listen to the silent span.", **span)
    if not old:
        return rule(key, name, "REVIEW", source)
    values = [number(row[key]) for row in old]
    value = number(new[key])
    if key == "speakers":
        truth = number(new["ref_speakers"])
        distances = [abs(count - truth) for count in values]
        far = abs(value - truth)
        verdict = "FAIL" if far > max(distances) else "REVIEW" if far > min(distances) else "PASS"
        reason = "Check speaker assignments against the reference."
        return rule(key, name, verdict, reason, new=value, old=values, true=truth, source=source)
    d, v = value - values[0], max(values) - min(values)
    if key == "der":
        verdict = "REVIEW" if d - v > POINT else "PASS"
        reason = "Check timestamps against the reference."
    else:
        verdict = "FAIL" if d - v > POINT else "PASS" if d + v <= POINT else "REVIEW"
        reason = "Check the changed text or repeat the control."
    return rule(key, name, verdict, reason, d=d, v=v, source=source)


def missed_rule(new: dict[str, Row], old: list[dict[str, Row]], source: str) -> Row:
    if len(old) < CONTROL_SIDES + 1 or any(run.keys() != new.keys() for run in old):
        return rule("missed", "all", "REVIEW", source)
    total = round(sum(number(row["omitted_s"]) for row in new.values()), 2)
    previous = [round(sum(number(row["omitted_s"]) for row in run.values()), 2) for run in old]
    spans = {}
    for name, row in new.items():
        before = [span for run in old for span in cast(list[Span], run[name]["omissions"])]
        after = cast(list[Span], row["omissions"])
        added = [(a, b) for a, b in after if not any(x < b and y > a for x, y in before)]
        if added:
            spans[name] = added
    verdict = "REVIEW" if spans or total > max(previous) + EPS else "PASS"
    details: Row = dict(
        new=total, old=previous, d=total - previous[0], v=max(previous) - min(previous)
    )
    details.update(source=source, new_omissions=spans)
    return rule("missed", "all", verdict, "Listen to the new omissions.", **details)


def proof_rule(raw: Row, version: str, candidate: bool, label: str) -> Row:
    if not raw or version == "unknown":
        return rule(
            "proof", label, "REVIEW", "Rerun to collect wheel proof and the expected version."
        )
    status = "FAIL" if candidate else "REVIEW"
    reason = "Rebuild with the expected version and verify the wheel and import path."
    try:
        require(package_versions(raw["packages"]).get("funasr") == version, "Wrong FunASR version")
        if raw.get("proof") is None:
            return rule("proof", label, "REVIEW", "Rerun with wheel proof enabled.")
        proof = obj(raw["proof"])
        origin = Path(cast(str, proof["imported_from"]))
        prefix = Path(cast(str, proof["prefix"]))
        require(origin.is_absolute() and prefix.is_absolute(), "Relative import path")
        require(".." not in origin.parts and ".." not in prefix.parts, "Noncanonical import path")
        require(prefix != Path("/") and prefix in origin.parents, "Foreign import path")
        require(
            proof["version"] == version and proof["own_environment"] is True, "Unverified import"
        )
        require(type(proof["files"]) is int and number(proof["files"]) > 0, "No verified files")
        require(proof["changed_files"] == [], "Changed wheel files")
    except ERRORS:
        return rule("proof", label, status, reason)
    return rule("proof", label, "PASS")


def package_rule(base: Row, new: Row, label: str) -> Row:
    a, b = (package_versions(r.get("packages", {})) for r in (base, new))
    changed = b.keys() - a.keys() or any(a[k] != b[k] for k in a.keys() & b.keys() - {"funasr"})
    verdict = "REVIEW" if changed or not a or not b else "PASS"
    return rule("packages", label, verdict, "Match dependencies. Comparison is invalid.")


def recorded(registry: Row, base: Evidence, clip: Row, ref_n: object) -> tuple[list[Row], str]:
    installed = base.packages.get("funasr", "")
    version = installed if ab.VERSION.fullmatch(installed) else "unknown"
    matched = []
    for index, entry in enumerate(rows(registry["variations"]), 1):
        try:
            runs = base.recorded(entry, clip)
            require(all(r["ref_n"] == ref_n for r in runs), "Reference character count differs")
            matched.append((runs, f"recorded {entry['date']} (entry {index})"))
        except ERRORS:
            continue
    if len(matched) == 1:
        return matched[0]
    return [], f"no recorded variation for {version}, run again with --control"


def judge(clips: list[Row], runs: list[dict[str, Row]], registry: Row, base: Evidence) -> list[Row]:
    baseline, new, *controls = runs
    result = []
    missed: dict[str, tuple[list[Row], str]] = {}
    judged = False
    for clip in clips:
        name, keys = str(clip["file"]), cast(list[str], clip.get("judge", []))
        valid = isinstance(keys, list) and set(keys) <= JUDGES and len(set(keys)) == len(keys)
        require(valid, "Unknown or duplicate rule")
        source = "Rerun missing recordings."
        if "missed" in keys:
            missed[name] = ([], source)
        if name not in new or not keys:
            continue
        judged |= "cer" in keys
        previous: list[Row] = []
        if name in baseline:
            if controls:
                previous = [run[name] for run in controls if name in run]
                source = "control" if len(previous) == CONTROL_SIDES else "Rerun the control."
            else:
                previous, source = recorded(registry, base, clip, baseline[name]["ref_n"])
        old = [baseline[name], *previous] if len(previous) >= CONTROL_SIDES else []
        result.extend(reference_rules(name, keys, new[name], old, source))
        if "missed" in keys:
            missed[name] = (old, source)
    if missed:
        sources = {source for _, source in missed.values()}
        series = [old for old, _ in missed.values()]
        old_runs = []
        if len(sources) == 1 and len({len(old) for old in series}) == 1:
            old_runs = [
                dict(zip(missed, group, strict=True)) for group in zip(*series, strict=True)
            ]
        reason = ", ".join(sorted(sources))
        result.append(
            missed_rule({name: new[name] for name in missed if name in new}, old_runs, reason)
        )
    if not judged:
        result.append(rule("reference", "all", "REVIEW", "Select a recording judged by CER."))
    return result
