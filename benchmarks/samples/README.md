# Benchmark Samples

Keep local benchmark recordings here. Common formats such as WAV, MP3, and
M4A are ignored by Git. Keep all recordings out of Git.

## Recommended Test Set

| File | Duration | Language | Speakers | Purpose |
|------|----------|----------|----------|---------|
| `short_zh.wav` | ~10s | Chinese | 1 | Latency baseline |
| `medium_en.wav` | ~60s | English | 2 | Diarization + mid-length |
| `long_mixed.mp3` | ~5min | Mixed | 2+ | Throughput + chunking |

## Quick Start

Use a local recording that contains recognizable speech. Pass it directly
with `--file`, or copy it here to include it in sample discovery.

```bash
uv run python benchmarks/run.py --file /path/to/your-recording.wav
cp /path/to/your-recording.wav benchmarks/samples/medium_en.wav
```

From the repository root, run `uv run python benchmarks/run.py` to use the
first sample by filename, or add `--all` to benchmark every sample.
