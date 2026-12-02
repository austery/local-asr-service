"""Read timed AMI reference words under the speaker IDs used by the RTTM."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from benchmarks.diarization_metrics import read_rttm

AMI_CHANNELS = "ABCD"


@dataclass(frozen=True)
class ReferenceWord:
    text: str
    start: float
    end: float


def _channel_speakers(annotations_root: Path, meeting: str, rttm_path: Path) -> dict[str, str]:
    meetings = ET.parse(annotations_root / "corpusResources" / "meetings.xml")
    entry = meetings.find(f".//meeting[@observation='{meeting}']")
    if entry is None:
        raise ValueError(f"Meeting {meeting} is missing from meetings.xml")

    channels: dict[str, str] = {}
    for speaker in entry.findall("speaker"):
        channel = speaker.attrib["nxt_agent"]
        if channel in channels:
            raise ValueError(f"Duplicate AMI channel {channel} for {meeting}")
        channels[channel] = speaker.attrib["global_name"]

    rttm_speakers = {turn.speaker for turn in read_rttm(rttm_path, meeting, math.inf)}
    if (
        channels.keys() != set(AMI_CHANNELS)
        or len(set(channels.values())) != len(AMI_CHANNELS)
        or set(channels.values()) != rttm_speakers
    ):
        raise ValueError(f"AMI channel mapping does not match RTTM speakers for {meeting}")
    return channels


def _read_channel(path: Path, start: float, end: float) -> list[ReferenceWord]:
    words = []
    for token in ET.parse(path).getroot().iter("w"):
        # NITE stores vocalsound, disfmarker and gap as separate elements.
        if token.get("punc") == "true" or token.get("trunc") == "true":
            continue
        text = (token.text or "").strip()
        if not text:
            continue
        onset, offset = float(token.attrib["starttime"]), float(token.attrib["endtime"])
        if not all(map(math.isfinite, (onset, offset))) or not 0 <= onset <= offset:
            raise ValueError(f"Invalid word interval {onset}, {offset} in {path}")
        if start <= onset < end:
            words.append(ReferenceWord(text, onset, offset))
    return sorted(words, key=lambda word: word.start)


def read_reference_words(
    annotations_root: Path, meeting: str, rttm_path: Path, start: float, end: float
) -> dict[str, list[ReferenceWord]]:
    """Use word onset in [start, end), keeping original meeting timestamps.

    Drop marked punctuation and all truncated words (trunc="true"). Keep
    lexical fillers, repetitions and other complete words as transcribed.
    """
    if not all(map(math.isfinite, (start, end))) or not 0 <= start < end:
        raise ValueError("Reference window must be finite, nonnegative and increasing")

    channels = _channel_speakers(annotations_root, meeting, rttm_path)
    words_dir = annotations_root / "words"
    return {
        channels[channel]: _read_channel(words_dir / f"{meeting}.{channel}.words.xml", start, end)
        for channel in AMI_CHANNELS
    }
