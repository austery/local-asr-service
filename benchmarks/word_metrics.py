"""English word scoring for the long-form benchmark."""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

from benchmarks.ami_reference_words import ReferenceWord

Normalization = Literal["verbatim", "no-fillers"]
NORMALIZATIONS: tuple[Normalization, ...] = ("verbatim", "no-fillers")

# Frozen spellings after lowercasing and deleting punctuation. The AMI 1.6.2
# words XML uses Mm-hmm, Uh-huh, Hm, Huh, Mm-hm, Mmm-hmm, Um-hmm and Uh-hum
# in <w> elements. Separate <vocalsound> events never enter the word reference.
# Keep distinct interjections such as "uh-uh", "mm-mm" and "ah-ha".
FILLER_TOKENS = frozenset(
    (
        "um",
        "uh",
        "uhm",
        "er",
        "erm",
        "ah",
        "eh",
        "mm",
        "mmm",
        "mmhmm",
        "hmm",
        "uhhuh",
        "hm",
        "huh",
        "mmhm",
        "mmmhmm",
        "umhmm",
        "uhhum",
    )
)


def normalize_words(text: str, normalization: Normalization = "verbatim") -> list[str]:
    """Lowercase, delete Unicode punctuation (category P), and split on whitespace.

    Punctuation inside a token joins its surrounding parts. Preserve symbols,
    accents and digits. In no-fillers mode, drop only exact filler tokens.
    """
    tokens = "".join(c for c in text.lower() if not unicodedata.category(c).startswith("P")).split()
    if normalization == "no-fillers":
        return [token for token in tokens if token not in FILLER_TOKENS]
    return tokens


@dataclass(frozen=True)
class WordScore:
    rate: float | None
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int
    hypothesis_words: int
    reference_speakers: int
    hypothesis_speakers: int | None


def _score_pairs(
    pairs: Sequence[tuple[list[str], list[str]]],
    reference_speakers: int,
    hypothesis_speakers: int | None,
) -> WordScore:
    counts: Counter[str] = Counter()
    reference_words = hypothesis_words = 0
    for reference, hypothesis in pairs:
        counts.update(edit.tag for edit in Levenshtein.editops(reference, hypothesis))
        reference_words += len(reference)
        hypothesis_words += len(hypothesis)

    return WordScore(
        sum(counts.values()) / reference_words if reference_words else None,
        counts["replace"],
        counts["delete"],
        counts["insert"],
        reference_words,
        hypothesis_words,
        reference_speakers,
        hypothesis_speakers,
    )


def word_error_rate(
    reference: Mapping[str, Sequence[ReferenceWord]],
    hypothesis_text: str,
    normalization: Normalization = "verbatim",
) -> WordScore:
    """Score hypothesis text against the reference in global onset order."""
    words = sorted(
        (word for stream in reference.values() for word in stream),
        key=lambda word: word.start,
    )
    tokens = normalize_words(" ".join(word.text for word in words), normalization)
    speakers = sum(
        bool(_normalize_reference_stream(stream, normalization)) for stream in reference.values()
    )
    return _score_pairs([(tokens, normalize_words(hypothesis_text, normalization))], speakers, None)


def _normalize_reference_stream(
    stream: Sequence[ReferenceWord], normalization: Normalization
) -> list[str]:
    return normalize_words(
        " ".join(word.text for word in sorted(stream, key=lambda w: w.start)), normalization
    )


def concatenated_minimum_permutation_wer(
    reference: Mapping[str, Sequence[ReferenceWord]],
    hypothesis: Mapping[str | None, Sequence[str]],
    normalization: Normalization = "verbatim",
) -> WordScore:
    """Match normalized, nonempty speaker streams with minimum total word errors.

    Order each hypothesis stream chronologically before calling. A None label
    counts as one unassigned hypothesis stream when it contains words. Padding
    with empty streams counts every word from an unmatched speaker as an error.
    """
    ref = [
        tokens
        for stream in reference.values()
        if (tokens := _normalize_reference_stream(stream, normalization))
    ]
    hyp = [
        tokens
        for stream in hypothesis.values()
        if (tokens := normalize_words(" ".join(stream), normalization))
    ]
    ref_count, hyp_count = len(ref), len(hyp)
    size = max(ref_count, hyp_count)
    if not size:
        return _score_pairs([], ref_count, hyp_count)

    ref.extend([] for _ in range(size - ref_count))
    hyp.extend([] for _ in range(size - hyp_count))
    costs = [[Levenshtein.distance(left, right) for right in hyp] for left in ref]
    rows, columns = linear_sum_assignment(costs)
    pairs = [(ref[row], hyp[col]) for row, col in zip(rows, columns, strict=True)]
    return _score_pairs(pairs, ref_count, hyp_count)
