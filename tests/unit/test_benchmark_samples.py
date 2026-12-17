from argparse import Namespace
from pathlib import Path

import pytest

from benchmarks import run


@pytest.mark.parametrize("all_samples", [False, True], ids=["default", "all"])
def test_collect_files_uses_only_local_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, all_samples: bool
) -> None:
    samples = tmp_path / "samples"
    samples.mkdir()
    first = samples / "a.wav"
    second = samples / "b.MP3"
    for path in (second, first, samples / "README.md"):
        path.touch()
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    (fixtures / "two_speakers_60s.wav").touch()
    monkeypatch.setattr(run, "SAMPLES_DIR", samples)
    # Also exercise revisions where the runner could still fall back to fixtures.
    monkeypatch.setattr(run, "FIXTURE_DIR", fixtures, raising=False)

    expected = [first, second] if all_samples else [first]
    assert run.collect_files(Namespace(file=None, all=all_samples)) == expected


@pytest.mark.parametrize("all_samples", [False, True], ids=["default", "all"])
def test_collect_files_explains_how_to_supply_audio_when_no_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    all_samples: bool,
) -> None:
    (tmp_path / "README.md").touch()
    monkeypatch.setattr(run, "SAMPLES_DIR", tmp_path)
    monkeypatch.setattr(run, "FIXTURE_DIR", tmp_path / "absent-fixtures", raising=False)

    with pytest.raises(SystemExit) as exc:
        run.collect_files(Namespace(file=None, all=all_samples))

    assert exc.value.code == 1
    captured = capsys.readouterr()
    message = captured.err + captured.out
    assert "No audio files found" in message
    assert "--file" in message
    assert "benchmarks/samples/README.md" in message
