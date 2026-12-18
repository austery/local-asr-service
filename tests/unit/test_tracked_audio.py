import subprocess
from pathlib import Path


def test_repository_tracks_no_audio_files() -> None:
    root = Path(__file__).resolve().parents[2]
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True, text=True
    ).stdout
    audio_extensions = {
        ".aac", ".aif", ".aiff", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav", ".wma"
    }
    audio_files = [
        path for path in tracked.split("\0") if Path(path).suffix.lower() in audio_extensions
    ]
    assert not audio_files, f"Audio files in the Git index: {audio_files}"
