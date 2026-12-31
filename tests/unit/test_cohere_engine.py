"""Exercise the Cohere engine path with a fake model and local scratch files."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.adapters.audio_chunking import AudioChunk
from src.core.base_engine import TranscriptionInputError, TranscriptionOutputError
from src.core.mlx_engine import MlxAudioEngine
from src.core.model_registry import COHERE_2B_MODEL_ID


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> tuple[MlxAudioEngine, MagicMock]:
    chunker = MagicMock()
    monkeypatch.setattr("src.core.mlx_engine.AudioChunkingService", lambda: chunker)
    engine = MlxAudioEngine(COHERE_2B_MODEL_ID)
    engine.model = object()
    return engine, chunker


def test_load_forwards_the_pinned_revision(
    runtime: tuple[MlxAudioEngine, MagicMock], monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, _ = runtime
    engine.model = None
    load_model = MagicMock()
    monkeypatch.setattr("src.core.mlx_engine.load_model", load_model)
    engine.load()
    load_model.assert_called_once_with(
        COHERE_2B_MODEL_ID, revision="48365bd792a8542f8a833ee468c261106a9dc80d"
    )


@pytest.mark.parametrize(("option", "output_format"), [
    ("output_format", "json"), ("response_format", "verbose_json"), ("output_format", "txt"),
    ("response_format", "text"), ("format", "srt"), ("format", "vtt"),
])
def test_transcribes_each_chunk_in_verbatim_mode_with_aligned_words(
    runtime: tuple[MlxAudioEngine, MagicMock], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    option: str, output_format: str,
) -> None:
    engine, chunker = runtime
    upload = tmp_path / "original.wav"
    upload.touch()
    paths = [tmp_path / f"original.chunk_{index}.wav" for index in range(2)]
    for path in paths:
        path.touch()
    chunker.process_audio_with_offsets.return_value = [
        AudioChunk(str(paths[0]), 0.0), AudioChunk(str(paths[1]), 30.0),
    ]
    chunker.get_audio_duration.return_value = 2.0
    calls: list[dict[str, object]] = []

    def generate(*, output_path: str, **options: object) -> SimpleNamespace:
        artifact = Path(f"{output_path}.txt")
        assert artifact.parent.parent == tmp_path
        artifact.touch()
        calls.append(options)
        text = "First." if len(calls) == 1 else "Second."
        return SimpleNamespace(text=text, segments=[{
            "text": text, "start": 0.0, "end": 2.0,
            "words": [{"word": text, "start": 0.25, "end": 1.0}],
        }])

    monkeypatch.setattr("src.core.mlx_engine.generate_transcription", generate)
    result = engine.transcribe_file(str(upload), " EN_us ", verbose=True, **{option: output_format})
    assert calls == [
        {
            "audio": str(path), "model": engine.model, "verbose": True, "format": "txt",
            "language": "en", "transcript_mode": "verbatim", "word_timestamps": True,
        }
        for path in paths
    ]
    chunker.process_audio_with_offsets.assert_called_once_with(str(upload))
    chunker.get_audio_duration.assert_called_once_with(str(paths[-1]))
    assert list(tmp_path.iterdir()) == [upload]

    if output_format in ("json", "verbose_json"):
        assert result == {
            "text": "First. Second.", "language": "en", "segments": [
                {"start": 0.0, "end": 2.0, "text": "First.", "words": [
                    {"word": "First.", "start": 0.25, "end": 1.0},
                ]},
                {"start": 30.0, "end": 32.0, "text": "Second.", "words": [
                    {"word": "Second.", "start": 30.25, "end": 31.0},
                ]},
            ],
        }
    elif output_format in ("txt", "text"):
        assert result == "First. Second."
    elif output_format == "srt":
        assert result == (
            "1\n00:00:00,250 --> 00:00:01,000\nFirst.\n\n"
            "2\n00:00:30,250 --> 00:00:31,000\nSecond.\n"
        )
    else:
        assert result == (
            "WEBVTT\n\n1\n00:00:00.250 --> 00:00:01.000\nFirst.\n\n"
            "2\n00:00:30.250 --> 00:00:31.000\nSecond.\n"
        )


@pytest.mark.parametrize(("response_format", "failing_chunk"), [
    ("srt", 0), ("vtt", 0), ("json", 0), ("verbose_json", 0), ("txt", 0), ("text", 0),
    ("verbose_json", 1),
])
def test_rejects_unaligned_words_and_cleans_artifacts(
    runtime: tuple[MlxAudioEngine, MagicMock], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    response_format: str, failing_chunk: int,
) -> None:
    engine, chunker = runtime
    upload = tmp_path / "original.wav"
    upload.touch()
    paths = [tmp_path / f"original.chunk_{index}.wav" for index in range(failing_chunk + 1)]
    for path in paths:
        path.touch()
    chunker.process_audio_with_offsets.return_value = [
        AudioChunk(str(path), index * 30.0) for index, path in enumerate(paths)
    ]
    chunker.get_audio_duration.return_value = 2.0

    def generate(*, audio: str, output_path: str, **options: object) -> SimpleNamespace:
        Path(f"{output_path}.txt").touch()
        is_failing_chunk = audio == str(paths[failing_chunk])
        text = "First missing tail" if is_failing_chunk else "First"
        unaligned_words = [{"word": "missing"}, {"word": "tail"}] if is_failing_chunk else []
        return SimpleNamespace(
            text=text,
            segments=[{
                "text": text, "start": 0.0, "end": 2.0,
                "words": [{"word": "First", "start": 0.25, "end": 1.0}],
            }],
            unaligned_words=unaligned_words,
        )

    monkeypatch.setattr("src.core.mlx_engine.generate_transcription", generate)
    with pytest.raises(TranscriptionOutputError) as error:
        engine.transcribe_file(str(upload), "en", response_format=response_format)
    assert str(error.value) == (
        "Cohere could not align 2 words with the audio. The transcript may not match the "
        "audio and its word timing is incomplete. Try another model such as paraformer."
    )
    assert list(tmp_path.iterdir()) == [upload]


def test_rejects_a_loop_in_the_second_chunk_and_cleans_all_artifacts(
    runtime: tuple[MlxAudioEngine, MagicMock], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, chunker = runtime
    upload = tmp_path / "original.wav"
    upload.touch()
    paths = [tmp_path / f"original.chunk_{index}.wav" for index in range(3)]
    for path in paths:
        path.touch()
    chunker.process_audio_with_offsets.return_value = [
        AudioChunk(str(path), index * 30.0) for index, path in enumerate(paths)
    ]
    chunker.get_audio_duration.return_value = 2.0
    processed: list[str] = []

    def generate(*, audio: str, output_path: str, **options: object) -> SimpleNamespace:
        Path(f"{output_path}.txt").touch()
        processed.append(audio)
        text = "words words " * 200 if audio == str(paths[1]) else "First."
        return SimpleNamespace(text=text, segments=[])

    monkeypatch.setattr("src.core.mlx_engine.generate_transcription", generate)
    with pytest.raises(TranscriptionOutputError, match="repetition loop in gateway chunk 2"):
        engine.transcribe_file(str(upload), "en")
    assert processed == [str(path) for path in paths[:2]]
    assert list(tmp_path.iterdir()) == [upload]


def test_engine_rejects_bad_language_before_processing_audio(
    runtime: tuple[MlxAudioEngine, MagicMock],
) -> None:
    engine, chunker = runtime
    with pytest.raises(TranscriptionInputError, match="requires language"):
        engine.transcribe_file("original.wav", "ru")
    chunker.process_audio_with_offsets.assert_not_called()
