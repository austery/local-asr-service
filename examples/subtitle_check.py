"""Compare Mandarin Cohere subtitle coverage to the text on a pinned public excerpt."""

import argparse
import asyncio
import html
import json
from pathlib import Path

import httpx

from examples.corpus import CORPUS, Meeting, alimeeting
from examples.gateway import gateway, transcribe
from examples.meeting_metrics import characters

MODEL = "cohere-transcribe-2b"


def cue_text(fmt: str, body: str) -> tuple[int, str]:
    """Read numbered cues in the gateway's SRT and WebVTT output."""
    if fmt == "vtt":
        if not body.startswith("WEBVTT\n\n"):
            raise ValueError("Missing WebVTT header.")
        body = body.removeprefix("WEBVTT\n\n")
    lines = []
    for number, block in enumerate(body.strip().split("\n\n"), 1):
        index, _, rest = block.partition("\n")
        times, _, text = rest.partition("\n")
        if index != str(number) or " --> " not in times or not text.strip():
            raise ValueError(f"Invalid {fmt} cue {number}.")
        lines.append(html.unescape(text) if fmt == "vtt" else text)
    return len(lines), characters("".join(lines))


def transcript(body: str) -> tuple[str, str, int, int]:
    data = json.loads(body)
    segments = data["segments"]
    text = characters(data["text"])
    if not text or not isinstance(segments, list):
        raise ValueError("Expected Mandarin text and a list of segments.")
    words = [word["word"] for segment in segments for word in segment["words"]]
    gaps = sum(1 for s in segments if characters(s["text"]) and not s["words"])
    return text, characters("".join(words)), len(words), gaps


async def check(meeting: Meeting, port: int) -> dict[str, object]:
    async with gateway(port) as client:
        first = transcript(await transcribe(client, meeting.audio, MODEL, "zh", "verbose_json"))
        text, words, count, gaps = first
        result: dict[str, object] = {
            "meeting": meeting.name,
            "input_sha256": meeting.sha256,
            "model": MODEL,
            "normalized_characters": len(text),
            "normalized_word_characters": len(words),
            "word_entries": count,
            "text_segments_without_words": gaps,
        }
        review = text != words or gaps > 0
        for fmt in ("srt", "vtt"):
            cues, content = cue_text(fmt, await transcribe(client, meeting.audio, MODEL, "zh", fmt))
            result[fmt] = {
                "cues": cues,
                "normalized_characters": len(content),
                "matches_text": content == text,
                "matches_words": content == words,
            }
            review = review or content != text
        repeat = transcript(await transcribe(client, meeting.audio, MODEL, "zh", "verbose_json"))
        result["repeat_matches"] = repeat == first
        result["review_required"] = review or repeat != first
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="AliMeeting directory from docs/reproduce.md")
    parser.add_argument("--meeting", choices=sorted(CORPUS["alimeeting"]), default="R8008_M8013")
    parser.add_argument("--port", type=int, required=True, help="Dedicated loopback test port")
    args = parser.parse_args()
    try:
        meeting = alimeeting(args.root, args.meeting)
        print(json.dumps(asyncio.run(check(meeting, args.port)), indent=2))
    except (OSError, ValueError, TypeError, KeyError, httpx.HTTPError) as exc:
        parser.exit(1, f"Subtitle comparison failed: {exc}.\n")


if __name__ == "__main__":
    main()
