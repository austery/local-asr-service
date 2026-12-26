# Local ASR Service

Transcribe a file on an Apple Silicon Mac, separate speakers in a meeting,
or export subtitles through a single HTTP endpoint. Choose a model per request.
The gateway queues local work and unloads the model after a minute of inactivity
so other applications can use the memory.

[Try the demo](examples/README.md) · [Choose a model](MODELS.md) · [API](docs/api.md) · [Benchmarks](BENCHMARKS.md) · [Contribute](CONTRIBUTING.md)

## Quick start

You need an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), Git and
[FFmpeg](https://ffmpeg.org/download.html) with `ffprobe`. The project requires
**Python 3.12.x**. See [upgrading safely](docs/operations.md#upgrading-to-python-312)
if you already run the service.
Use a fresh directory and a free port. Local transcription needs no API key.
First use can download gigabytes of weights from ModelScope or Hugging Face.

```sh
git clone https://github.com/austery/local-asr-service.git
cd local-asr-service
uv sync --locked --dev
uv run --locked python -V
HOST=127.0.0.1 PORT=50701 uv run --locked python -m src.main
```

Leave the server running. In another terminal in the same checkout, check
the server and try the demo. It generates short Mandarin and English speech
on the Mac, exercises both local models and saves JSON, plain text and SRT
in a new private directory. See [demo requirements](examples/README.md) for voices.

```sh
curl -fsS http://127.0.0.1:50701/health
uv run --locked python -m examples.demo --port 50701
```

`/health` reports HTTP availability. Only a transcription exercises the
worker. The example uses **50701** for a dedicated instance. The normal
default is **50700**. Do not point the demo at a busy server. Switching models
can interrupt other requests. Stop your test instance with Ctrl+C.

### Bring your own audio

For a Mandarin conversation, replace `meeting.wav` with your own file.
Look for `text` and timed `segments` with recording-local speaker labels.

```sh
curl --fail-with-body -sS http://127.0.0.1:50701/v1/audio/transcriptions \
  -F 'file=@meeting.wav;type=audio/wav' \
  -F model=paraformer -F language=zh -F response_format=verbose_json
```

Or open [interactive docs](http://127.0.0.1:50701/docs), expand
`POST /v1/audio/transcriptions`, choose **Try it out** and select a file.
The endpoint accepts Whisper-style multipart requests. Some response formats
differ from OpenAI's API. In particular, `text` returns a JSON envelope.

## Choose a model

| Recording | Local alias | What to expect |
| --- | --- | --- |
| Mandarin meetings and podcasts | `paraformer` (default) | FunASR with CAM++ speaker labels |
| English, Chinese or mixed speech | `qwen3-asr` | MLX transcription without speaker labels |
| English conversations up to 30 minutes | `moss-transcribe-diarize` | Speaker labels. Select explicitly and pass `language=en`. |
| Verbatim text with word times | `cohere-transcribe-2b` | Experimental. Select explicitly. No speaker labels. |

See [model limits and revisions](MODELS.md) before processing a long recording.
`whisper-1` means passthrough. It does not load Whisper or call OpenAI.
[Deepgram](docs/operations.md#optional-cloud-file-transcription) is a separate
paid, external option, disabled by default pending acceptance.

## Benchmark

On two held-out English AMI meetings, MOSS scored **9.3% and 9.0%**
speaker-attributed word error with fillers removed. The longer meeting
ran in an offline experiment beyond the gateway's 30-minute MOSS limit.
[See the evidence](BENCHMARKS.md) for Mandarin meetings, English interviews,
inference cost and where the systems lost speech.

[Reproduce the measurements](docs/reproduce.md) with public corpus inputs,
or measure HTTP time on your own Mac using the generated demo.

## Running locally

- Keep the unauthenticated service on loopback. Local files stay on the Mac
  with the local models. Review [security and logging](SECURITY.md) before using
  sensitive recordings.
- The gateway runs one Uvicorn worker and one local inference subprocess at
  a time. It reuses upstream models and handles admission, process lifetime
  and response formatting. See [architecture](docs/ADR-002-Lightweight-Local-Speech-Gateway-Boundary.md).
- [API examples](docs/api.md) cover JSON, text and subtitles.
  [Operations](docs/operations.md) covers settings, memory and troubleshooting.

## Testing

```sh
uv run --locked pytest tests/integration/test_api.py
```

This focused check uses a fake service. See [contributing](CONTRIBUTING.md)
for all CI commands. Unfiltered `pytest` includes real inference.

[Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) · [Report a vulnerability](SECURITY.md)

## License

[MIT](LICENSE) © 2026 austery. [Third-party notices](THIRD_PARTY_NOTICES.md)
cover runtime, model and dataset sources.
