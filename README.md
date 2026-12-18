# Local ASR Service (Mac Silicon)

Local speech runtime gateway optimized for Apple Silicon (M-series).
It exposes an OpenAI Whisper-compatible HTTP API on port **50700** for local
dictation, transcription, and batch ASR workflows.

The project exists because cloud speech APIs are not always reliable enough for
interactive work. A 10-20 second stall from a remote provider can break flow for
dictation and block downstream batch pipelines. This service keeps a local,
high-quality fallback available for tools that already know how to call an
OpenAI-compatible transcription endpoint.

## Project Role

This repo is the **API, queue, runtime-isolation, and response-normalization
layer**. It should stay thin around model runtimes instead of becoming a new
speech-model framework.

PureSubs uses the gateway for batch transcription and speaker separation.

TypeWhisper has replaced Spokenly for daily dictation. That workflow is
separate from this gateway.

Non-goals:

- Reimplement `mlx-audio`, WhisperKit, FunASR, Sortformer, forced alignment, or
  speaker-clustering internals.
- Turn this service into a generic audio ML framework.
- Mix low-latency dictation behavior with slower batch speaker-diarization
  behavior in one default path.

The gateway uses upstream runtimes such as `mlx-audio` for Qwen3-ASR. It owns
the local HTTP contract and Apple Silicon memory boundary.

## Optional cloud file transcription

Deepgram is available as the explicit `deepgram-nova-3-diarize` alias, disabled
by default pending live-media acceptance. Existing local models and defaults
remain available without credentials. Do not use this alias as startup `MODEL_ID`.
After acceptance, the operator can set `DEEPGRAM_ENABLED=true` and a server-side
`DEEPGRAM_API_KEY`; key presence alone is not verification. Per-request uploads
use Nova-3, fixed batch diarizer v1 and utterances; supported language scope is explicit
`en` or `zh`, with no enabled auto/mixed-language mode. No automatic retries or
fallback are performed. The fixed v1 choice follows a dated two-speaker fixture
comparison. The short English v1 gateway test passed. The original long-recording
502 was fixed, and captured-response replay passed. Fresh live testing, broader
quality acceptance, and activation remain pending. This remains a default-off
backup option, with activation on hold. See [Deepgram scope and limits](MODELS.md#deepgram-batch-diarized-transcription-disabled-pending-acceptance).

Operator enablement recipe (only after acceptance; activation remains on hold):

1. Load the merged code and current docs. Keep startup `MODEL_ID` local.
2. Set `DEEPGRAM_ENABLED=true` and `DEEPGRAM_API_KEY` in the server environment.
   Bind `HOST=127.0.0.1` or use an authenticated proxy. Never enter the key in Swagger.
3. Plan a server restart to apply code or environment changes. Refreshing the browser
   does not apply them. These instructions do not perform a restart or enablement.
4. Check the alias in `GET /v1/models`. Inspect `configured`, `requestable`, and
   `unavailable_reason`. Disabled requests return 503 without a paid upload.

Swagger steps after enablement:

1. Open `/docs`, expand `POST /v1/audio/transcriptions`, and click **Try it out**.
2. Click **Choose file**. Select a nonempty wav/mp3/m4a/mp4/flac/ogg/webm file.
3. Set **model** to `deepgram-nova-3-diarize`.
4. Set **language** to `en` or `zh`. The default `auto` is invalid and returns 400.
5. Set **response_format** to `verbose_json` to inspect speaker segments.
6. Click **Execute** only when ready to upload audio externally and spend Deepgram
   credits. This cloud request does not switch the resident local model. There is no
   automatic retry, fallback, or local model change.

The upload limit is 200 MiB or the lower configured `MAX_UPLOAD_SIZE_MB` limit.
There is no audio-minute cap; processing timeouts are not recording-duration limits.
The output validator accepts a single-channel provider response. See the
[full limits table](MODELS.md#deepgram-batch-diarized-transcription-disabled-pending-acceptance)
for channel handling and other constraints.

```bash
# Only after operator acceptance and enablement:
curl http://127.0.0.1:50700/v1/audio/transcriptions \
  -F file=@conversation.wav -F model=deepgram-nova-3-diarize \
  -F language=en -F response_format=verbose_json
```

## Background

This project grew out of earlier local transcription workflows for YouTube and
puresubs. The initial reference point was Whisper-style local API servers such
as WhisperKit: useful server shape, but limited by Whisper-family model quality
and behavior. The service then explored FunASR/SenseVoice and Paraformer for
local transcription and speaker diarization and added MLX/Qwen3-ASR for stronger
Chinese/English transcription quality.

**Local inference runtimes**

- **FunASR** — Paraformer (Chinese SOTA) + CAM++ speaker diarization
- **MLX Audio** — Apple-native models (Qwen3-ASR, Whisper, etc.)

**Runtime-aware model registration:** models are added through `ModelSpec` when
they fit an existing runtime contract. New engines are only needed for new
runtime APIs, not for every new model release.

See [MODELS.md](./MODELS.md) for model selection and [CHANGELOG.md](./CHANGELOG.md) for delivered changes.

---

## Quick Start

```bash
# Install dependencies
uv sync --prerelease=allow

# Start with FunASR engine (default — Paraformer, supports diarization)
uv run python -m src.main

# Start with MLX engine
ENGINE_TYPE=mlx uv run python -m src.main
```

First launch downloads the model automatically (~1-2GB, may take a few minutes).

---

## Use Cases

| Scenario | Recommended | Command |
|----------|-------------|---------|
| Local dictation | `qwen3-asr` | `ENGINE_TYPE=mlx uv run python -m src.main` |
| Chinese/English quality-first single-speaker transcription | `qwen3-asr` | `ENGINE_TYPE=mlx uv run python -m src.main` |
| Mandarin multi-speaker podcast / meeting today | `paraformer` (default) | `uv run python -m src.main` |
| English multi-speaker continuous speech up to 30 minutes | `moss-transcribe-diarize` | Per request, set `model=moss-transcribe-diarize` and `language=en` |
| Long multi-speaker or far-field recordings without MOSS, or a retry after a Qwen repetition-loop 422 | `cohere-transcribe-2b` (experimental) | Per request, set `model=cohere-transcribe-2b` and an explicit `language` such as `zh` or `en` |

`sensevoice-small` is retired. Use `qwen3-asr` or `paraformer` for transcription.
Re-adding SenseVoice with tag passthrough is tracked in
[#127](https://github.com/austery/local-asr-service/issues/127).

## API & Web UI

### Web UI (Interactive Docs) — Recommended for Quick Testing
The easiest way to test the service without using the command line:
1. Open **[http://localhost:50700/docs](http://localhost:50700/docs)** in your browser.
2. Find the `POST /v1/audio/transcriptions` endpoint.
3. Click **"Try it out"** and upload your audio file.
4. Enter an alias from `GET /v1/models` or leave `model` empty for passthrough.
5. Set `response_format` to `verbose_json` to inspect `segments[].speaker`,
   timestamps, and text, then click **"Execute"**.
6. Inspect the response or download it.

Omitting `model`, leaving it empty, or passing `whisper-1` uses passthrough.
Passthrough returns HTTP 400 while the MOSS worker is loaded. After that
worker exits, the next passthrough request starts the configured startup model.
You do not need an OpenAI-compatible client or an installed Whisper model.
You can ignore this compatibility value when using Swagger.
It does not select Whisper, download Whisper, or call OpenAI. A running server
must load the updated application before `/docs` reflects source changes.

### CLI (curl)

#### Health check
```bash
curl http://localhost:50700/health
```

#### Transcription
```bash
# Default: JSON response
curl http://localhost:50700/v1/audio/transcriptions \
  -F "file=@audio.mp3;type=audio/mpeg"

# Plain text (for RAG / LLM input)
curl http://localhost:50700/v1/audio/transcriptions \
  -F "file=@audio.mp3;type=audio/mpeg" \
  -F "output_format=txt"

# SRT subtitles
curl http://localhost:50700/v1/audio/transcriptions \
  -F "file=@audio.mp3;type=audio/mpeg" \
  -F "output_format=srt"

# Per-request model switch (hot-swap, no restart needed)
curl http://localhost:50700/v1/audio/transcriptions \
  -F "file=@audio.mp3;type=audio/mpeg" \
  -F "model=qwen3-asr"
```

**Request parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `file` | required | Audio file (wav, mp3, m4a, flac, ogg, webm) |
| `output_format` | `json` | Output: `json`, `txt`, `srt` |
| `response_format` | — | `verbose_json` returns structured JSON. `text` keeps the JSON envelope. `srt` and `vtt` return subtitle documents. |
| `with_timestamp` | `false` | Prepend `[MM:SS]` to each line in txt mode |
| `language` | `auto` | Language code such as `zh` or `en`. MOSS requires explicit `en`. Deepgram requires explicit `en` or `zh`. `cohere-transcribe-2b` accepts `ar de el en es fr it ja ko nl pl pt vi zh` or `auto`; pass an explicit code when you know it. |
| `model` | — | Alias or registered model ID. Unregistered model paths return 400 unless the operator sets `ALLOW_CUSTOM_MODELS=true`. MOSS and `cohere-transcribe-2b` require explicit selection on each request. |

**Supported Models (`model` parameter):**

| Alias | Engine | Description |
|-------|--------|-------------|
| `paraformer` | FunASR | FunASR/PyTorch MPS path; Mandarin-focused with CAM++ diarization |
| `qwen3-asr` | MLX | mlx-audio/MLX Metal path; Chinese/English quality-first ASR |
| `moss-transcribe-diarize` | MLX | English multi-speaker transcription with recording-local speaker labels |
| `cohere-transcribe-2b` | MLX | Experimental, explicit only. Verbatim transcription with word timestamps; SRT/VTT cues built from words (at most 7 s). No speaker labels. See [MODELS.md](MODELS.md#cohere-transcribe-2b-opt-in-experimental) |

`qwen3-sortformer` has been retired from the public API. It is absent from
`GET /v1/models`, and explicit requests return 400. The standalone `qwen3-asr`
model remains supported. Historical evaluation records and internal pipeline
infrastructure remain for traceability and a separate reference-audited cleanup.

MOSS accepts one recording per request. It rejects recordings over 30 minutes
with HTTP 422 and unreadable audio duration with HTTP 400 before enqueue.
Use `verbose_json` to inspect speaker segments.
Select MOSS per request and keep a different startup `MODEL_ID`. See the
[MOSS model reference](MODELS.md#bounded-moss-opt-in).

The gateway rejects `apple-speech` and `apple-speech:speechTranscriber` with
HTTP 400. Both values fail as startup `MODEL_ID`.
The [standalone Apple Speech Swift CLI](apple-speech-worker/) and its
[fixture](docs/fixtures/apple-speech-transcribe-en-US.json) remain available.
The repository retains the experiment and evaluation records.

### Query models

```bash
curl http://localhost:50700/v1/models | jq          # all registered models
curl http://localhost:50700/v1/models/current | jq  # currently loaded model + capabilities
```

### Interactive docs

```
http://localhost:50700/docs
```

---

## Configuration

```bash
# Engine and model
ENGINE_TYPE=funasr            # funasr | mlx
MODEL_ID=                     # Override model for any engine (highest priority)
FUNASR_MODEL_ID=iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch
MLX_MODEL_ID=mlx-community/Qwen3-ASR-1.7B-8bit

# Service
HOST=127.0.0.1            # no authentication; use 0.0.0.0 only on a trusted network
ALLOW_CUSTOM_MODELS=false # true lets a request load an unregistered model path
PORT=50700
MAX_QUEUE_SIZE=50
MAX_UPLOAD_SIZE_MB=200
ALLOWED_ORIGINS=http://localhost,http://127.0.0.1
LOG_LEVEL=INFO
# LOG_FILE=logs/service.log
MODEL_IDLE_TIMEOUT_SEC=60     # Worker auto-terminates after idle period (0 = disabled, worker stays resident)

# Audio processing (MLX)
MAX_AUDIO_DURATION_MINUTES=50   # Auto-chunk audio longer than this
SILENCE_THRESHOLD_SEC=0.5
SILENCE_NOISE_DB=-30dB
```

Copy `.env.example` to `.env` to persist settings.

With `python -m src.main`, both processes log to stderr at `LOG_LEVEL`. Set
`LOG_FILE=logs/service.log` to also write the parent log there and the worker log
to `logs/service.worker.log`. Relative paths use the launch directory. Unset or
blank `LOG_FILE` leaves file logging off. Each UTF-8 file rotates at 10 MiB
and keeps five backups. Active files and backups are owner-only (mode `0600`).
The parent exits if its log file cannot be opened. The worker warns on stderr
and continues. Progress bars and direct print output are excluded from the files.

`MAX_UPLOAD_SIZE_MB` limits the audio file size in MiB. The server allows an
extra 64 KiB in the request body for multipart fields and framing. It returns
HTTP 413 before reading a body whose `Content-Length` exceeds that total. It
also counts the bytes it reads and stops before passing an over-limit chunk to
the multipart parser. The file itself must still fit within the configured limit.

For `POST /v1/audio/transcriptions`, the server accepts requests without an
`Origin` header, including curl and server-side clients. When the header is
present, the origin must match the request's scheme, host, and port or appear in
`ALLOWED_ORIGINS`. Default ports are equivalent to their explicit forms. The
server returns HTTP 403 for a disallowed or malformed origin before checking size.
Set `ALLOWED_ORIGINS=*` to accept any valid origin, including `null`.

---

## Testing

```bash
uv run python -m pytest                  # all tests
uv run python -m pytest tests/unit       # unit (mocked)
uv run python -m pytest tests/integration
uv run python -m pytest tests/e2e        # real model, slow

# Code quality
uv run mypy src/
uv run ruff check src/
```

### Benchmark

```bash
uv run python benchmarks/run.py                       # first local sample by name
uv run python benchmarks/run.py --file path/to.wav    # specific file
uv run python benchmarks/run.py --all --save          # all local samples, save JSON
```

---

## Memory Management

This service is designed for Apple Silicon M-series chips with unified memory.
Memory use depends on the model. The established FunASR path can consume
**17–23 GB** while active. See [MODELS.md](MODELS.md) for model benchmarks.

### Idle Model Offloading (SPEC-009 v2)

By default (`MODEL_IDLE_TIMEOUT_SEC=60`), the ASR model runs in an isolated child subprocess. When idle for 60+ seconds with no pending requests, the subprocess self-terminates, allowing the OS to reclaim all memory (including the PyTorch MPS Metal heap).

**Memory profile:**
- **Startup** (before first request): ~150 MB
- **Transcribing** (model active): ~20–23 GB
- **Idle** (after 60s timeout): < 500 MB

**When the next request arrives**, a new subprocess is spawned and the model reloaded:
- FunASR: ~10–30s reload (warm cache)
- MLX: ~3–5s reload

To disable idle termination (keep model resident):
```bash
MODEL_IDLE_TIMEOUT_SEC=0 uv run python -m src.main
```

**Design rationale**: In-process `release()` calls (SPEC-009 v1) could only drop memory from 23 GB to 15–18 GB because PyTorch's MPS allocator retains its Metal heap. Process termination ensures complete memory reclamation.

---

## Architecture

```
src/
├── api/          # HTTP routes + Pydantic schemas (contract layer)
├── services/     # Async queue + serial worker (scheduling layer)
├── core/         # Engine abstraction + FunASR/MLX implementations
│   ├── base_engine.py      # ASREngine Protocol + EngineCapabilities
│   ├── funasr_engine.py    # FunASR/Paraformer (diarization support)
│   ├── mlx_engine.py       # MLX Audio (Qwen3-ASR, Whisper, etc.)
│   ├── model_registry.py   # Alias → ModelSpec table (SPEC-108)
│   └── factory.py          # Engine factory
├── adapters/     # Pure functions: text cleaning, audio chunking
└── config.py     # Centralized env var configuration
```

**Key constraints:**
- `workers=1` always — prevents OOM on unified memory
- Queue depth 50 — returns 503 when full
- Model switch order: `release()` → `load()` (memory-safe, no double-peak)
- Pending requests interrupted by a model switch or idle worker exit return
  HTTP 503 with `Retry-After: 5` (seconds). The service does not resubmit them.

→ See `docs/` for full specs and ADRs. The
[FunASR 1.4.29 upgrade record](docs/2026-12-06-funasr-1429-upgrade.md)
covers the SEACO Paraformer timestamp fix and the real-audio checks.
