"""FunASR gets a 16 kHz mono copy of common audio that it would load whole at a higher rate."""

import subprocess
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile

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


def _with_title(path: Path, title: bytes) -> None:
    data = path.read_bytes()
    info = b"INFOINAM" + len(title).to_bytes(4, "little") + title
    data += b"LIST" + len(info).to_bytes(4, "little") + info
    path.write_bytes(data[:4] + (len(data) - 8).to_bytes(4, "little") + data[8:])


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


@pytest.mark.parametrize("name", ["recording.pcm", "bad.mp3"])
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
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize(("returncode", "stderr", "error"), [
    (1, "title: No space left on device", TranscriptionInputError),
    (228, "Error writing trailer: No space left on device", RuntimeError),
    (-9, "", RuntimeError),
])
def test_removes_partial_conversion(
    engine: FunASREngine, tmp_path: Path, returncode: int, stderr: str, error: type[Exception],
) -> None:
    source = _write(tmp_path / "input.mp3")

    def fail(command: list[str], *, output_path: str, **kwargs: object) -> None:
        Path(output_path).write_bytes(b"partial")
        raise subprocess.CalledProcessError(returncode, command, stderr=stderr)

    with patch("src.adapters.audio_chunking._run_media_tool", side_effect=fail), pytest.raises(error):
        engine.transcribe_file(str(source))
    engine.model.generate.assert_not_called()
    assert list(tmp_path.iterdir()) == [source]


def test_converts_wav_with_wrong_riff_length(engine: FunASREngine, tmp_path: Path) -> None:
    source = _write(tmp_path / "input.wav")
    data = source.read_bytes()
    junk = b"JUNK" + (45).to_bytes(4, "little") + bytes(46)
    source.write_bytes(data[:4] + (12).to_bytes(4, "little") + data[8:12] + junk + data[12:])
    with pytest.raises(RuntimeError), wave.open(str(source), "rb"):
        pass
    engine.transcribe_file(str(source))
    assert engine.model.generate.call_args.kwargs["input"] != str(source)


def test_converts_audio_with_a_title_in_another_encoding(engine: FunASREngine, tmp_path: Path) -> None:
    source = _write(tmp_path / "input.wav")
    _with_title(source, "\u6807\u9898".encode("gbk"))
    engine.transcribe_file(str(source))
    assert engine.model.generate.call_args.kwargs["input"] != str(source)
