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
on the Mac and exercises two of the local models. With `--english-srt`, it saves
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

For a short Mandarin conversation, replace `meeting.wav` with your own file.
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
| One speaker, including dictation | `qwen3-asr` | Text in English, Chinese and other languages. No speaker labels |
| Several speakers, Mandarin or English | `moss-transcribe-diarize` | Speaker labels, also on recordings of several hours. Pass `language=zh` or `language=en`. Slower, and it can reject a recording with HTTP 422 |
| Mandarin with several speakers, as a fast option or after a MOSS rejection | `paraformer` | Speaker labels with more errors than MOSS. It is the startup model when none is configured |
| A retry after `qwen3-asr` rejects its own repetition loop | `cohere-transcribe-2b` | Experimental. No speaker labels |

Send the model with every request. The [model reference](MODELS.md) is the one
place for languages, recording limits, failure cases and fallbacks.
`whisper-1` means passthrough. It does not load Whisper or call OpenAI.

## Benchmark

All results come from one M4 Pro with 64 GiB. Lower error is better.

| Recordings | Speaker-attributed error |
| --- | --- |
| Seven Mandarin AliMeeting recordings, pooled characters | MOSS **15.84%**, Paraformer **49.32%** |
| One 17.5-minute English AMI meeting, words without fillers | MOSS **9.3%** |

A 4 min 51 s Mandarin excerpt took Paraformer a median of **16.50 s** per
request with the model loaded, and 33.88 s for the first request.
The Mandarin comparison ran outside the gateway. It scores two MOSS outputs that
the gateway's validator then rejected for a 0.04 s step back in time, which it now
accepts.
See [that comparison](docs/2026-12-28-moss-dots-mandarin-round4.md) and
the [individual runs](BENCHMARKS.md) for versions, memory use, failures and limits.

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
