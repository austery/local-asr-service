"""Generate original short speech locally and exercise a dedicated gateway."""

import argparse
import asyncio
import hashlib
import io
import json
import statistics
import subprocess
import tempfile
import time
import wave
from collections.abc import Sequence
from pathlib import Path

import httpx

from examples.gateway import gateway, private_run, transcribe
from examples.meeting_metrics import read_segments

RATE = 16_000
ZH_A = "Tingting"
ZH_B = "Reed (Chinese (China mainland))"
SCRIPTS = {
    "zh": (
        (ZH_A, "明天上午九点，我们在图书馆门口见面，一起去看照片展。"),
        (ZH_B, "好啊，我带上相机。听说这次展出了很多老街的照片。"),
        (ZH_A, "看完展览，我们还可以沿着河边走一走。"),
        (ZH_B, "没问题，记得带一把雨伞，下午可能会下雨。"),
    ),
    "en": (
        (
            "Samantha",
            "Meet me at the library tomorrow morning. After the photo exhibition, "
            "we can walk along the river. Remember to bring an umbrella.",
        ),
    ),
}
MODELS = {"zh": "paraformer", "en": "qwen3-asr"}


def synthesize(lines: Sequence[tuple[str, str]]) -> bytes:
    """Keep system voice audio in a private temporary directory and memory."""
    buffer = io.BytesIO()
    with tempfile.TemporaryDirectory() as folder, wave.open(buffer, "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        for index, (voice, text) in enumerate(lines):
            part = Path(folder) / f"{index}.wav"
            subprocess.run(
                [
                    "say",
                    "-v",
                    voice,
                    "-o",
                    str(part),
                    "--file-format=WAVE",
                    "--data-format=LEI16@16000",
                    text,
                ],
                check=True,
                timeout=60,
            )
            with wave.open(str(part), "rb") as src:
                if src.getparams()[:3] != (1, 2, RATE) or not src.getnframes():
                    raise ValueError(f"Expected mono PCM16 at 16 kHz from {voice}.")
                if index:
                    out.writeframesraw(bytes(RATE))  # Half a second of silence.
                out.writeframesraw(src.readframes(src.getnframes()))
    return buffer.getvalue()


async def demonstrate(
    client: httpx.AsyncClient,
    output: Path,
    language: str,
    measure: bool,
    *,
    english_srt: bool = False,
) -> None:
    audio = await asyncio.to_thread(synthesize, SCRIPTS[language])
    with wave.open(io.BytesIO(audio)) as source:
        duration = source.getnframes() / RATE
    model = MODELS[language]
    print(f"{model}  {duration:.2f} s  {language}", flush=True)
    timings = []
    for attempt in range(4 if measure else 1):
        start = time.perf_counter()
        result = await transcribe(client, audio, model, language, "verbose_json")
        timings.append(time.perf_counter() - start)
        body = json.loads(result)
        if language == "zh":
            segments = read_segments(body.get("segments"), duration)
            if attempt == 0:
                print(f"{len(segments)} segments · {len({s.speaker for s in segments})} speakers")
        if attempt == 0:
            (output / f"{language}.json").write_text(result, encoding="utf-8")
            print(body["text"], flush=True)
    if measure:
        median = statistics.median(timings[1:])
        metrics = {
            "model": model,
            "language": language,
            "duration_s": duration,
            "input_sha256": hashlib.sha256(audio).hexdigest(),
            "first_s": timings[0],
            "repeat_s": timings[1:],
            "repeat_median_s": median,
            "repeat_median_rtf": median / duration,
        }
        (output / f"{language}.timing.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(
            f"First {timings[0]:.2f} s · repeat median {median:.2f} s · RTF {median / duration:.3f}"
        )
    text = await transcribe(client, audio, model, language, "text")
    (output / f"{language}.txt").write_text(text, encoding="utf-8")
    # Qwen can return text without valid cue times. Do not invent subtitles.
    if language == "zh" or english_srt:
        srt = await transcribe(client, audio, model, language, "srt")
        (output / f"{language}.srt").write_text(srt, encoding="utf-8")


async def run(port: int, language: str, measure: bool, *, english_srt: bool = False) -> None:
    async with gateway(port) as client:
        output = private_run("demo-")
        print(f"Output directory: {output}", flush=True)
        for code in MODELS if language == "both" else [language]:
            await demonstrate(client, output, code, measure, english_srt=english_srt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True, help="Dedicated loopback test port")
    parser.add_argument("--language", choices=["zh", "en", "both"], default="both")
    parser.add_argument(
        "--measure", action="store_true", help="Time a first request and three repeats"
    )
    parser.add_argument(
        "--english-srt", action="store_true", help="Also request English cues from Qwen"
    )
    args = parser.parse_args()
    if args.english_srt and args.language == "zh":
        parser.error("--english-srt requires --language en or both")
    try:
        asyncio.run(run(args.port, args.language, args.measure, english_srt=args.english_srt))
    except (httpx.HTTPError, ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Demo failed: {exc}. Check the test gateway and installed voices.\n")


if __name__ == "__main__":
    main()
