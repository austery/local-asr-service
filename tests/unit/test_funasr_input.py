"""FunASR gets a 16 kHz mono copy of common audio that it would load whole at a higher rate."""

import subprocess
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile

from src.adapters.audio_chunking import AudioChunkingService
from src.adapters.media_probe import AudioToolTimeoutError
from src.core.base_engine import TranscriptionInputError
from src.core.funasr_engine import FunASREngine


@pytest.fixture
def engine() -> FunASREngine:
    engine = FunASREngine(device="cpu")
    engine.model = MagicMock()
    engine.model.generate.return_value = [{"text": "speech"}]
    return engine


def _write(path: Path, rate: int = 44_100, channels: int = 2, **options: str) -> Path:
    samples = np.zeros((rate // 10, channels), dtype="int16")
    soundfile.write(path, samples, rate, **options)
    return path


@pytest.mark.parametrize(("name", "options"), [
    ("input.mp3", {}), ("input.flac", {}), ("input.wav", {}), ("input.wav", {"format": "WAVEX", "subtype": "PCM_24"}),
    ("input.wav", {"rate": 16_000}), ("input.wav", {"channels": 1}), ("wrong-name.wav", {"format": "MP3"}),
])
def test_converts_common_audio(engine: FunASREngine, tmp_path: Path, name: str, options: dict) -> None:
    source = _write(tmp_path / name, **options)
    original = source.read_bytes()
    sibling = source.with_suffix(".normalized.wav")
    sibling.write_bytes(b"unrelated file")

    def generate(input: str, **kwargs: object) -> list[dict[str, str]]:
        # The service removes this directory even when the worker is killed.
        assert tmp_path in Path(input).parents
        with wave.open(input, "rb") as audio:
            assert (audio.getframerate(), audio.getnchannels()) == (16_000, 1)
            assert audio.getnframes() > 0
        return [{"text": "speech"}]

    engine.model.generate.side_effect = generate
    assert engine.transcribe_file(str(source)) == {"text": "speech", "segments": None}
    assert not Path(engine.model.generate.call_args.kwargs["input"]).exists()
    assert source.read_bytes() == original
    assert sibling.read_bytes() == b"unrelated file"


def test_ignores_the_configured_rate_of_other_models(engine: FunASREngine, tmp_path: Path) -> None:
    source = _write(tmp_path / "input.wav")
    rates = []

    def generate(input: str, **kwargs: object) -> list[dict[str, str]]:
        with wave.open(input, "rb") as audio:
            rates.append(audio.getframerate())
        return [{"text": "speech"}]

    engine.model.generate.side_effect = generate
    defaults = (50, 0.5, "-30dB", 48_000, "64k")
    with patch.object(AudioChunkingService.__init__, "__defaults__", defaults):
        engine.transcribe_file(str(source))
    assert rates == [16_000]


@pytest.mark.parametrize(("name", "options"), [
    ("mono.wav", {"rate": 16_000, "channels": 1}),
    ("mono.mp3", {"rate": 16_000, "channels": 1}),
    ("six.wav", {"rate": 16_000, "channels": 6}),
    ("six.flac", {"channels": 6}),
    ("ulaw.wav", {"subtype": "ULAW"}),
    ("adpcm.wav", {"channels": 1, "subtype": "NMS_ADPCM_24"}),
    ("big-endian.wav", {"endian": "BIG"}),
    ("float.wav", {"subtype": "FLOAT"}),
    ("input.ogg", {}),
])
def test_leaves_other_audio_to_funasr(engine: FunASREngine, tmp_path: Path, name: str, options: dict) -> None:
    source = _write(tmp_path / name, **options)
    engine.transcribe_file(str(source))
    assert engine.model.generate.call_args.kwargs["input"] == str(source)
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("name", ["recording.pcm", "bad.mp3", "recording.raw"])
def test_leaves_files_that_soundfile_cannot_open_to_funasr(engine: FunASREngine, tmp_path: Path, name: str) -> None:
    source = tmp_path / name
    source.write_bytes(b"no audio header " * 100)
    engine.transcribe_file(str(source))
    assert engine.model.generate.call_args.kwargs["input"] == str(source)


def test_removes_conversion_on_model_error(engine: FunASREngine, tmp_path: Path) -> None:
    source = _write(tmp_path / "input.wav")
    engine.model.generate.side_effect = RuntimeError("inference failed")
    with pytest.raises(RuntimeError, match="inference failed"):
        engine.transcribe_file(str(source))
    engine.model.generate.assert_called_once()
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("error", [
    subprocess.CalledProcessError(1, "ffmpeg", stderr="private title"),
    subprocess.CalledProcessError(228, "ffmpeg", stderr="No space left on device"),
    subprocess.CalledProcessError(-9, "ffmpeg", stderr=""),
    AudioToolTimeoutError("timed out"),
    OSError("no ffmpeg"),
])
def test_failed_conversion_uses_the_original(
    engine: FunASREngine, tmp_path: Path, caplog: pytest.LogCaptureFixture, error: Exception,
) -> None:
    source = _write(tmp_path / "input.mp3")
    original = source.read_bytes()

    def fail(command: list[str], *, output_path: str | None = None, **kwargs: object) -> None:
        if output_path is not None:  # Not the version check.
            Path(output_path).write_bytes(b"partial")
            raise error

    def generate(input: str, **kwargs: object) -> list[dict[str, str]]:
        assert input == str(source)
        assert list(tmp_path.iterdir()) == [source]  # The partial copy no longer takes disk space.
        return [{"text": "speech"}]

    engine.model.generate.side_effect = generate
    with patch("src.adapters.audio_chunking._run_media_tool", side_effect=fail):
        assert engine.transcribe_file(str(source))["text"] == "speech"
    assert source.read_bytes() == original
    assert [record.getMessage() for record in caplog.records if record.name == "src.core.funasr_engine"] == [
        f"Audio not converted ({_raised(error)}). FunASR loads the original file."
    ]


def _raised(error: Exception) -> str:
    if not isinstance(error, subprocess.CalledProcessError):
        return type(error).__name__
    return "RuntimeError" if error.returncode < 0 else "TranscriptionInputError"


def test_unwritable_folder_uses_the_original(engine: FunASREngine, tmp_path: Path) -> None:
    source = _write(tmp_path / "input.wav")
    tmp_path.chmod(0o500)
    try:
        engine.transcribe_file(str(source))
    finally:
        tmp_path.chmod(0o700)
    assert engine.model.generate.call_args.kwargs["input"] == str(source)


def test_log_does_not_contain_the_title(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    source = tmp_path / "input.mp3"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1", "-metadata", "title=private title", str(source),
    ], check=True)
    with pytest.raises(TranscriptionInputError):
        AudioChunkingService().normalize_audio(str(source), str(tmp_path / "missing" / "audio.wav"))
    assert "failed" in caplog.text
    assert "private title" not in caplog.text


def _speech_like_mp3(path: Path, seconds: int, rate: int) -> bytes:
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=sample_rate={rate}:duration={seconds}",
        "-ac", "2", "-write_xing", "0", "-id3v2_version", "0", str(path),
    ], check=True)
    return path.read_bytes()


@pytest.mark.parametrize(("kind", "seconds"), [("cut off", 5), ("inserted advert", 13)])
def test_converts_damaged_mp3_completely(engine: FunASREngine, tmp_path: Path, kind: str, seconds: int) -> None:
    source = tmp_path / "input.mp3"
    programme = _speech_like_mp3(source, 10, 44_100)
    half = len(programme) // 2 + 7
    advert = _speech_like_mp3(tmp_path / "advert.mp3", 3, 48_000)
    source.write_bytes(programme[:half] if kind == "cut off" else programme[:half] + advert + programme[half:])
    lengths = []

    def generate(input: str, **kwargs: object) -> list[dict[str, str]]:
        with wave.open(input, "rb") as audio:
            lengths.append(audio.getnframes() / audio.getframerate())
        return [{"text": "speech"}]

    engine.model.generate.side_effect = generate
    engine.transcribe_file(str(source))
    assert lengths == [pytest.approx(seconds, abs=0.2)]
