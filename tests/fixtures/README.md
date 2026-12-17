# Test Audio

Git tracks no audio files. The former fixtures came from third-party
podcasts, and this public repository keeps audio references in Git instead
of redistributing recordings. Keep speech samples local.

- The [Qwen automatic-language E2E](../e2e/test_qwen_auto_language.py) uses
  macOS `say` with the Samantha voice to synthesize at least 50 seconds of
  original English speech in a temporary 16 kHz mono WAV. It prepends 20
  minutes of silence and checks that Qwen detects English and transcribes
  speech from both ends of the spoken excerpt. This manual test needs Apple
  Silicon and cached `mlx-community/Qwen3-ASR-1.7B-8bit` weights. Use
  `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` to enforce cached-weight testing.
- The [benchmark runner](../../benchmarks/run.py) reads local
  [benchmark samples](../../benchmarks/samples/README.md) or a file supplied
  with `--file`.
- The [diarization demo](../../examples/demo_diarization.py) takes a local
  recording with multiple speakers as a required positional argument.

Model-free tests run without audio files from this directory.
