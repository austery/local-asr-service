# Local ASR Service

Transcribe a file on an Apple Silicon Mac, separate speakers in a meeting,
or export subtitles through a single HTTP endpoint. Choose a model per request.
The gateway queues local work and unloads the model after a minute of inactivity
so other applications can use the memory.

This is a local, single-operator gateway. Run your own instance on
loopback. The project provides no hosted endpoint or user accounts.

[Try the demo](examples/README.md) · [Choose a model](MODELS.md) · [API](docs/api.md) · [Benchmarks](BENCHMARKS.md) · [Contribute](CONTRIBUTING.md)

## Quick start

You need an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), Git and
[FFmpeg](https://ffmpeg.org/download.html) with `ffprobe`. The project requires
**Python 3.12.x**. See [upgrading safely](docs/operations.md#upgrading-to-python-312)
if you already run the service.
Use a fresh directory and a free port. Local transcription needs no API key.
If this Mac already serves requests, keep its environment and
[model caches](docs/operations.md#download-the-demo-models) separate.

```sh
git clone https://github.com/austery/local-asr-service.git
cd local-asr-service
uv sync --locked --dev
uv run --locked python -V
```

For the bilingual demo, the five main weight files alone totaled **4.29 GiB**.
With an empty cache, we recommend [downloading the demo models first](docs/operations.md#download-the-demo-models).
The worker waits up to 120 seconds for startup, including any downloads.

### Start the server

```sh
HOST=127.0.0.1 PORT=50701 uv run --locked python -m src.main
```

Leave the server running. In another terminal in the same checkout, check
the server and try the demo. It generates short Mandarin and English speech
on the Mac and exercises both local models. With `--english-srt`, it saves
JSON, plain text and SRT for both languages in a new private directory.
See [demo requirements](examples/README.md) for voices.

```sh
curl --noproxy 127.0.0.1 -fsS http://127.0.0.1:50701/health
uv run --locked python -m examples.demo --port 50701 --english-srt
```

`/health` reports HTTP availability. Only a transcription exercises the
worker. The example uses **50701** for a dedicated instance. The normal
default is **50700**. Do not point the demo at a busy server. Switching models
can interrupt other requests. Stop your test instance with Ctrl+C.

### Example output

[![Two Mandarin speakers in four turns, followed by an English transcription](examples/demo.png)](examples/output.md)

This [recorded run](examples/output.md) shows the gateway's actual output
on synthetic speech. It groups adjacent segments by speaker for display.
Open the example to inspect JSON, subtitles and text, including word errors.

### Bring your own audio

For a Mandarin conversation, replace `meeting.wav` with your own file.
Look for `text` and timed `segments` with recording-local speaker labels.

```sh
curl --noproxy 127.0.0.1 --fail-with-body -sS http://127.0.0.1:50701/v1/audio/transcriptions \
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
| English conversations up to 5 hours | `moss-transcribe-diarize` | Speaker labels. Select explicitly and pass `language=en`. The gateway splits above 1,800 seconds. Two people can share one label. |
| Mandarin conversations up to 5 hours | `moss-transcribe-diarize` | Speaker labels. Select explicitly and pass `language=zh`. The gateway splits above 3,100 seconds. Slower than Paraformer and needs more memory. Long recordings can fail with HTTP 422. Then use `paraformer`. |
| `qwen3-asr` repetition-loop fallback | `cohere-transcribe-2b` | Experimental, explicit opt-in only. PureSubs uses it for this retry. Unaligned words or untimed text return HTTP 422 across all formats. No speaker labels. |

See [model limits and revisions](MODELS.md) before processing a long recording.
`whisper-1` means passthrough. It does not load Whisper or call OpenAI.

## Benchmark

On an M4 Pro with 64 GiB and Python 3.12, Paraformer transcribed a **4 min
51 s Mandarin meeting excerpt** in **33.88 s** with cached weights and no
worker loaded. The next three requests took a median of **16.50 s**.
It recognized two speakers on that excerpt. On a harder four-speaker
excerpt it returned only three, with a character error rate of 53.71%.

On a 17.5-minute English AMI meeting, MOSS returned four speakers and
scored **9.3%** speaker-attributed word error with fillers removed.
[See the individual runs](BENCHMARKS.md) and the separate
[full-length Mandarin study](docs/2026-12-26-dots-scribe-mandarin.md)
for accuracy, memory use and observed omissions.

[Reproduce the measurements](docs/reproduce.md) with public corpus inputs,
or measure HTTP time on your own Mac using the generated demo.

## Running locally

- Keep the unauthenticated service on loopback. Connect directly to
  `127.0.0.1` and select a local model to keep audio on the Mac. The curl
  examples bypass proxies for this address. Review [security and logging](SECURITY.md)
  and the [privacy rules](docs/ADR-007-Audio-And-Transcript-Privacy.md) before using sensitive recordings.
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
