"""Score gateway responses against the pinned public meeting references."""

import math
import unicodedata
from collections import defaultdict

import regex
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

from benchmarks.ami_reference_words import ReferenceWord
from benchmarks.diarization_metrics import Turn, score_turns
from benchmarks.private_longform_analysis import REPEAT
from benchmarks.word_metrics import (
    NORMALIZATIONS,
    concatenated_minimum_permutation_wer,
    normalize_words,
    word_error_rate,
)
from examples.corpus import CORPUS, Meeting, Segment
from examples.gateway import TEXT_MODELS

MARKUP = regex.compile(
    r"</?(?:[a-z][\w.-]*(?:\s+[^<>]*?)?\s*/?|\|[a-z_]+\|)>"
    r"|\[(?:sil(?:ence)?|noise|laughter|laugh|breath|cough|music|unk|"
    r"静音|噪声|噪音|笑声|杂音|音乐)\]",
    regex.IGNORECASE,
)
KEEP = regex.compile(r"[\p{Script=Han}\p{Nd}]|(?=\p{Script=Latin})\p{L}")
TIMING_TOLERANCE = 0.05


def characters(text: str) -> str:
    clean = MARKUP.sub("", unicodedata.normalize("NFKC", text)).lower()
    return "".join(c for c in clean if unicodedata.category(c)[0] not in "PS" and KEEP.fullmatch(c))


def _time(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError("Missing or invalid timestamp.")
    return float(value)


def segment_bounds(
    item: dict[str, object], previous: float, duration: float
) -> tuple[float, float]:
    start, end = _time(item.get("start")), _time(item.get("end"))
    if not previous <= start < min(end, duration) or end > duration + TIMING_TOLERANCE:
        raise ValueError("Out-of-order or out-of-bounds timestamp.")
    return start, min(end, duration)


def read_segments(value: object, duration: float) -> list[Segment]:
    if not isinstance(value, list) or not value:
        raise ValueError("A nonempty list of timed speaker segments is required.")
    segments = []
    previous = 0.0
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("Invalid segment.")
        start, end = segment_bounds(item, previous, duration)
        speaker, text = item.get("speaker"), item.get("text")
        if not isinstance(speaker, str) or not speaker.strip():
            raise ValueError("Missing speaker label.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Missing segment text.")
        segments.append(Segment(start, end, speaker.strip(), text))
        previous = start
    return segments


def _streams(rows: list[Segment]) -> list[str]:
    streams: dict[str, str] = defaultdict(str)
    for row in sorted(rows, key=lambda item: (item.start, item.end)):
        streams[row.speaker] += characters(row.text)
    return list(streams.values())


def _cp_edits(reference: list[Segment], hypothesis: list[Segment]) -> int:
    refs, hyps = _streams(reference), _streams(hypothesis)
    size = max(len(refs), len(hyps))
    refs.extend([""] * (size - len(refs)))
    hyps.extend([""] * (size - len(hyps)))
    costs = [[Levenshtein.distance(a, b) for b in hyps] for a in refs]
    return sum(costs[i][j] for i, j in zip(*linear_sum_assignment(costs), strict=True))


def _turns(rows: list[Segment]) -> list[Turn]:
    return [Turn(row.speaker, row.start, row.end) for row in rows]


def _sequence(rows: list[Segment]) -> str:
    return characters("".join(s.text for s in sorted(rows, key=lambda s: (s.start, s.end))))


def mandarin_scores(
    reference: list[Segment], hypothesis: list[Segment], duration: float
) -> dict[str, object]:
    ref, hyp = _sequence(reference), _sequence(hypothesis)
    if not ref or not hyp:
        raise ValueError("No scorable characters.")
    diarization = score_turns(_turns(reference), _turns(hypothesis), duration, collar=0.25)
    if diarization.der is None:
        raise ValueError("No reference speaker time outside the collar.")
    return {
        "reference_characters": len(ref),
        "cer": Levenshtein.distance(ref, hyp) / len(ref),
        "cpcer": _cp_edits(reference, hypothesis) / len(ref),
        "der_0.25": diarization.der,
        "reference_tail_gap_s": max(s.end for s in reference) - max(s.end for s in hypothesis),
    }


def english_scores(
    reference: dict[str, list[ReferenceWord]], text: str, segments: list[Segment] | None
) -> dict[str, object]:
    streams: dict[str | None, list[str]] = defaultdict(list)
    for row in segments or []:
        streams[row.speaker].append(row.text)
    metrics: dict[str, object] = {}
    for mode in NORMALIZATIONS:
        wer = word_error_rate(reference, text, mode)
        if wer.rate is None:
            raise ValueError("No reference words.")
        errors = {"reference_words": wer.reference_words, "wer": wer.rate}
        if segments is not None:
            cpwer = concatenated_minimum_permutation_wer(reference, streams, mode)
            if cpwer.rate is None:
                raise ValueError("No reference words.")
            errors["cpwer"] = cpwer.rate
        metrics[mode] = errors
    if segments is not None:
        last_word = max(word.end for words in reference.values() for word in words)
        metrics["reference_tail_gap_s"] = last_word - max(s.end for s in segments)
    return metrics


def _text_scores(meeting: Meeting, text: str) -> dict[str, object]:
    if isinstance(meeting.reference, dict):
        return english_scores(meeting.reference, text, None)
    ref, hyp = _sequence(meeting.reference), characters(text)
    if not ref or not hyp:
        raise ValueError("No scorable characters.")
    return {"reference_characters": len(ref), "cer": Levenshtein.distance(ref, hyp) / len(ref)}


def _speaker_scores(meeting: Meeting, text: str, rows: list[Segment]) -> dict[str, object]:
    ref = meeting.reference
    if isinstance(ref, list):
        if characters(text) != characters("".join(s.text for s in rows)):
            raise ValueError("Transcript differs from timed Mandarin segments.")
        metrics = mandarin_scores(ref, rows, meeting.duration)
    else:
        if normalize_words(text) != normalize_words(" ".join(s.text for s in rows)):
            raise ValueError("Transcript differs from timed English segments.")
        metrics = english_scores(ref, text, rows)
    return {"speaker_count": len({s.speaker for s in rows}), **metrics}


def score(meeting: Meeting, response: dict[str, object]) -> dict[str, object]:
    text = response.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing transcript.")
    model = response.get("model")
    if isinstance(model, str) and model in TEXT_MODELS:
        metrics = _text_scores(meeting, text)
    else:
        rows = read_segments(response.get("segments"), meeting.duration)
        metrics = _speaker_scores(meeting, text, rows)
    if (
        isinstance(meeting.reference, list)
        and metrics["reference_characters"] != CORPUS["alimeeting"][meeting.name]["characters"]
    ):
        raise ValueError("Unexpected reference character count.")
    # Preserve a word separator when an exact third repetition ends the file.
    loop = REPEAT.search(" ".join(text.split()) + " ")
    return {
        "input_sha256": meeting.sha256,
        "duration_s": meeting.duration,
        "repetition_screen": f"yes ({len(loop[1])} chars)" if loop else "no",
        **metrics,
    }
