"""Read only the pinned AliMeeting and AMI inputs. No downloads or model imports."""

import hashlib
import io
import json
import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import soundfile as sf

from benchmarks.ami_reference_words import ReferenceWord, read_reference_words


class MandarinInput(TypedDict):
    wav: str
    source_sha256: str
    grid_sha256: str
    frames: int
    input_sha256: str
    speakers: int
    ref_speaker_s: float
    characters: int


class EnglishInput(TypedDict):
    ref_words: dict[str, int]
    input_sha256: str
    rttm_sha256: str
    annotations: dict[str, str]


class Corpus(TypedDict):
    alimeeting: dict[str, MandarinInput]
    ami: dict[str, EnglishInput]


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: str
    text: str


@dataclass(frozen=True)
class Meeting:
    name: str
    audio: bytes
    duration: float
    reference: list[Segment] | dict[str, list[ReferenceWord]]

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.audio).hexdigest()


CORPUS: Corpus = json.loads(Path(__file__).with_name("corpus.json").read_text())
RATE = 16_000
CHANNELS = 8


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Check the corpus version.")


def read_grid(grid: str, duration: float) -> list[Segment]:
    """Only the three hash-verified UTF-8 Praat interval grids are supported."""
    rows = []
    for tier in re.split(r"(?m)^\s*item \[\d+\]:", grid)[1:]:
        name = re.search(r'name = "([\w.-]+)"', tier)
        count = re.search(r"intervals: size = (\d+)", tier)
        intervals = re.findall(
            r'intervals \[\d+\]:\s+xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "((?:[^"]|"")*)"',
            tier,
        )
        if not name or not count or int(count[1]) != len(intervals):
            raise ValueError("Unexpected AliMeeting tier or interval count.")
        for left, right, text in intervals:
            start, end = float(left), float(right)
            if start < duration < end:
                raise ValueError("Clip boundary intersects a reference interval.")
            if end <= duration and text.strip():
                rows.append(Segment(start, end, name[1], text.replace('""', '"')))
    if not rows:
        raise ValueError("Missing AliMeeting reference speech.")
    return sorted(rows, key=lambda row: (row.start, row.end))


def alimeeting(root: Path, name: str) -> Meeting:
    spec = CORPUS["alimeeting"][name]
    wav = root / "audio_dir" / spec["wav"]
    grid = root / "textgrid_dir" / f"{name}.TextGrid"
    verify(wav, spec["source_sha256"])
    verify(grid, spec["grid_sha256"])
    with sf.SoundFile(wav) as source:
        if (source.channels, source.samplerate, source.subtype) != (CHANNELS, RATE, "PCM_16"):
            raise ValueError("Expected eight channels of 16 kHz PCM16.")
        samples = source.read(spec["frames"], dtype="int16")[:, 0]
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(samples.astype("<i2", copy=False).tobytes())
    duration = spec["frames"] / RATE
    reference = read_grid(grid.read_text(encoding="utf-8"), duration)
    meeting = Meeting(name, buffer.getvalue(), duration, reference)
    if (
        meeting.sha256 != spec["input_sha256"]
        or len({s.speaker for s in reference}) != spec["speakers"]
    ):
        raise ValueError(f"Unexpected excerpt or reference for {name}.")
    return meeting


def ami(root: Path, name: str) -> Meeting:
    spec = CORPUS["ami"][name]
    audio = root / "media" / f"{name}.wav"
    rttm = root / "references" / f"{name}.rttm"
    annotations = root / "annotations"
    verify(audio, spec["input_sha256"])
    verify(rttm, spec["rttm_sha256"])
    for relative, expected in spec["annotations"].items():
        verify(annotations / relative, expected)
    data = audio.read_bytes()
    with wave.open(io.BytesIO(data)) as source:
        duration = source.getnframes() / source.getframerate()
    reference = read_reference_words(annotations, name, rttm, 0, duration)
    return Meeting(name, data, duration, reference)
