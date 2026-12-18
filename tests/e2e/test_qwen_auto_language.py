"""Real Qwen regression for automatic detection after a silent first chunk.

Requires Apple Silicon, cached Qwen3-ASR-1.7B-8bit weights, and macOS
`say` with the Samantha voice to generate English speech at runtime.
No model inference belongs in the unit suite; CI runs tests/unit only.
"""

import subprocess
import wave
from pathlib import Path

import pytest


def _generate_english_speech(path: Path) -> None:
    script = (
        "A fresh start was exactly what our neighborhood library needed this spring. "
        "On Monday morning, we unlocked the front door and carried boxes of books inside. "
        "The volunteers checked each shelf and set aside the books that needed new covers. "
        "While they worked, I made a simple map so visitors could find their way around. "
        "We used Codex to draft the release notes and GitHub to review the changes. "
        "After lunch, the rain stopped and a few families came in to see the reading room. "
        "Children picked out stories while their parents signed up for library cards. "
        "One visitor asked if we could stay open a little later on Thursday evenings. "
        "I wrote down her suggestion and promised to bring it to our next meeting. "
        "The librarian showed me the old photographs she found in a desk drawer. "
        "One picture showed the original front steps covered in snow, with a dog waiting by the door. "
        "We chose a spot for the photographs next to the window where everyone could see them. "
        "Before we closed, we watered the plants, stacked the chairs, and turned off the lights. "
        "By the time the sun went down, every book and every visitor was safe and sound."
    )
    try:
        subprocess.run(
            [
                "say", "-v", "Samantha", "-o", str(path),
                "--file-format=WAVE", "--data-format=LEI16@16000", script,
            ],
            check=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "Could not generate English speech with macOS say and the Samantha voice"
        ) from exc
    assert path.is_file(), "macOS say did not create the English test recording with Samantha"


@pytest.mark.e2e
def test_qwen_auto_should_transcribe_speech_after_silent_first_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.mlx_engine import MlxAudioEngine

    speech_path = tmp_path / "english_speech.wav"
    _generate_english_speech(speech_path)
    recording = tmp_path / "silence1200_then_speech.wav"
    with wave.open(str(speech_path), "rb") as speech:
        assert (speech.getnchannels(), speech.getsampwidth(), speech.getframerate()) == (1, 2, 16000)
        assert speech.getnframes() / speech.getframerate() >= 50, "Samantha generated less than 50 seconds of speech"
        with wave.open(str(recording), "wb") as output:
            output.setparams(speech.getparams())
            one_second = bytes(16000 * 2)
            for _ in range(1200):
                output.writeframesraw(one_second)
            output.writeframesraw(speech.readframes(speech.getnframes()))
            # End on a whole second, so timestamp rounding cannot affect the end assertion.
            output.writeframes(bytes(-speech.getnframes() % 16000 * 2))
            recording_duration = output.getnframes() / output.getframerate()

    cwd = tmp_path / "caller"
    cwd.mkdir()
    preserved_export = cwd / "transcript.json"
    preserved_export.write_text("existing transcript", encoding="utf-8")
    monkeypatch.chdir(cwd)
    engine = MlxAudioEngine()
    try:
        engine.load()
        result = engine.transcribe_file(str(recording), output_format="json")
    finally:
        engine.release()

    assert isinstance(result, dict)
    text = result["text"]
    assert isinstance(text, str)
    assert "codex" in text.lower()
    assert "github" in text.lower()
    assert "fresh start" in text.lower()
    assert "safe and sound" in text.lower()
    segments = result["segments"]
    assert isinstance(segments, list)
    assert len(segments) == 2
    assert segments[0]["text"].strip() == ""
    assert segments[1]["text"].strip()
    assert segments[1]["language"] == "English"
    assert segments[1]["start"] > 1190
    assert segments[1]["end"] == pytest.approx(recording_duration)

    assert preserved_export.read_text(encoding="utf-8") == "existing transcript"
    assert list(cwd.iterdir()) == [preserved_export]
    assert not list(tmp_path.glob("mlx_output_*"))
