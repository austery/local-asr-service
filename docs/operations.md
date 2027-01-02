# Running the gateway

Start with the [quick start](../README.md#quick-start). The defaults below
apply without an environment file. Set overrides in the launching shell.
For a Qwen startup model, set `MODEL_ID=qwen3-asr`.
A running instance does not pick up environment edits.

## Upgrading to Python 3.12

The [package](../pyproject.toml) requires Python 3.12.x. The
[interpreter pin](../.python-version) selects it for development and CI.
A normal `uv run` or `uv sync` can replace a 3.11 virtual environment.
Do not run either in a directory that serves requests. Keep that checkout
and its environment intact while testing the upgrade in a separate directory.
Use a fresh shell without a conflicting `UV_PYTHON` or a shared
`UV_PROJECT_ENVIRONMENT` override.

```sh
uv sync --locked --dev
uv run --locked python -V
uv run --locked pytest tests/integration/test_api.py
```

Confirm `Python 3.12.x` before starting the server on an unused loopback
port. On an idle machine, try the [demo](../examples/README.md). Check
transcripts, speaker labels and subtitles before switching a client.
Keep the previous checkout, lock, interpreter and model cache together.
For an operator-approved switch, first stop new submissions and let the
old worker finish. Stop the old instance before starting the verified
checkout. If that fails, stop the new instance and launch the previous
one from its original directory with `.venv/bin/python -m src.main` and
its previous environment settings. Check a short transcription before
resuming submissions. Never run two model workers side by side.

If the old environment is gone, use a separate checkout at the previous
revision with its own `.python-version` and `uv.lock`. Run
`uv sync --frozen --dev` in that directory and verify the interpreter
and dependencies before starting any service. This needs disk space and
either the cached packages or network access.

## Download the demo models

The default worker [waits up to 120 seconds](../src/services/worker_session.py)
for [model loading](../src/workers/model_worker.py). That includes first-use
downloads. On a slow connection, download the files before starting the
test gateway. Run the download commands from a fresh checkout after
`uv sync --locked --dev`.

**Protect a running installation.** A new checkout and port still share
the user's default model caches. If this Mac runs another gateway, use
a separate account or set distinct cache directories in the shell that
downloads the models and launches the test server. Keep them outside Git.
Check existing overrides before downloading. For example, in a fresh shell
with no other cache settings, choose an unused directory and run

```sh
export MODELSCOPE_CACHE="$HOME/asr-demo-cache/modelscope/hub"
export HF_HOME="$HOME/asr-demo-cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
```

Keep those settings for the test server. Do not point these commands at
a live installation's cache. A moving upstream revision can replace files
the service uses on its next model load.

The five main weight files totaled 4,608,335,909 bytes (4.29 GiB) in our
test. Allow additional space for supporting files, temporary downloads
and Python packages. Run only the section you need.

For Mandarin, Paraformer uses four ModelScope components. The `master`
revision can move. Compare local files with the
[measured weights](benchmarks/http.json) before comparing scores.

```sh
(
  for model in \
    iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch \
    iic/speech_fsmn_vad_zh-cn-16k-common-pytorch \
    iic/punc_ct-transformer_cn-en-common-vocab471067-large \
    iic/speech_campplus_sv_zh-cn_16k-common
  do
    uv run --locked modelscope download --model "$model" --revision master --max-workers 1 || exit 1
  done
)
```

For English, the demo uses the Qwen checkpoint pinned in the
[registry](../src/core/model_registry.py). The command reads the ID and revision from there.

```sh
pin=$(uv run --locked python -c \
  'from src.core.model_registry import QWEN3_ASR_MODEL_ID as i, QWEN3_ASR_MODEL_REVISION as r; print(i, r)')
uv run --locked hf download "${pin% *}" --revision "${pin#* }" --max-workers 1
```

On our first install, the Mandarin recognizer was still downloading after
20 minutes. If a download stops, keep the partial files and rerun the same
command with the same cache. We resumed the transfer and verified all
five weights against the [benchmark digests](benchmarks/http.json).
Separate fresh Mandarin and English test instances each returned JSON,
text and SRT. Transfer times depend on the network.

Check each download, then [start the server](../README.md#start-the-server).
These commands cache files only. The first request still loads a model into
memory. Model libraries may contact the registries to check cached files.

## Configuration

```bash
# Startup model alias or full model ID. With no startup settings, the default is Paraformer.
# MODEL_ID=paraformer
# ENGINE_TYPE, FUNASR_MODEL_ID and MLX_MODEL_ID are deprecated fallbacks.
# They will be removed in the next release.

# Service
HOST=127.0.0.1            # no authentication; keep loopback unless protected by an authenticated proxy
ALLOW_CUSTOM_MODELS=false # true lets a request load an unregistered model path
PORT=50700
MAX_QUEUE_SIZE=50
MAX_UPLOAD_SIZE_MB=200
ALLOWED_ORIGINS=http://localhost,http://127.0.0.1
LOG_LEVEL=INFO
# LOG_FILE=logs/service.log
MODEL_IDLE_TIMEOUT_SEC=60     # Worker auto-terminates after idle period (0 = disabled, worker stays resident)

# Audio processing (MLX)
MAX_AUDIO_DURATION_MINUTES=50   # MLX splitting threshold, subject to model limits
SILENCE_THRESHOLD_SEC=0.5
SILENCE_NOISE_DB=-30dB
```

Copy [the sample configuration](../.env.example) to a new `.env` only if you need overrides.
Environment variables take precedence. Restart your own instance to apply changes.

Registry aliases and registered IDs determine the engine by exact match. For
unregistered IDs, the case-sensitive prefixes `mlx-community/` and `iic/` select
MLX and FunASR, respectively. After the prefix checks, names containing `funasr`
in any case select FunASR. For other supported IDs, set `ENGINE_TYPE` during the
deprecation period. Leave `MODEL_ID` unset if you still select the startup model
through `ENGINE_TYPE` in the launching shell.

With `python -m src.main`, both processes log to stderr at `LOG_LEVEL`. Set
`LOG_FILE=logs/service.log` to also write the parent log there and the worker log
to `logs/service.worker.log`. Relative paths use the launch directory. Unset or
blank `LOG_FILE` leaves file logging off. Each UTF-8 file rotates at 10 MiB
and keeps five backups. Active files and backups are owner-only (mode `0600`).
The parent exits if its log file cannot be opened. The worker warns on stderr
and continues. Progress bars and direct print output are excluded from the files.
When a transcription job fails, the logs record exception types and code locations.
The logs omit exception messages because they can contain transcript text.
Model load failures keep their full exception messages.
Audio normalization failures keep the ffmpeg error output.

`MAX_UPLOAD_SIZE_MB` limits the audio file size in MiB. The server allows an
extra 64 KiB in the request body for multipart fields and framing. Raise the
limit for long recordings. The default of 200 MiB holds 5 hours only up to
about 93 kbit/s, and 5 hours of 16-bit, 16 kHz mono WAV needs about 550 MiB. The server returns
HTTP 413 before reading a body whose `Content-Length` exceeds that total. It
also counts the bytes it reads and stops before passing an over-limit chunk to
the multipart parser. The file itself must still fit within the configured limit.

For `POST /v1/audio/transcriptions`, the server accepts requests without an
`Origin` header, including curl and server-side clients. When the header is
present, the origin must match the request's scheme, host, and port or appear in
`ALLOWED_ORIGINS`. Default ports are equivalent to their explicit forms. The
server returns HTTP 403 for a disallowed or malformed origin before checking size.
Avoid `ALLOWED_ORIGINS=*`. It would accept any valid origin, including `null`.

## Transcription run records

Set `RUN_RECORDS=true` and restart the gateway with `python -m src.main` to
append one local JSON record per completed, rejected or cancelled transcription
request. A record includes request and model identifiers, input and output
hashes, configuration hashes, timing and outcome. It omits audio, transcript
text, filenames, paths and exception messages. See [SPEC-021](SPEC-021-Run-Records.md).

| Setting | Default |
| --- | --- |
| `RUN_RECORDS` | `false` |
| `RUN_RECORDS_DIR` | `~/Library/Logs/local-asr-service/records.noindex` |
| `RUN_RECORDS_RETENTION_MONTHS` | `12` (minimum `1`) |

Use an owner-only directory ending in `.noindex` outside Git checkouts.
The suffix keeps files out of macOS Spotlight. Files are named
`runs-YYYY-MM.jsonl` by UTC month. At startup, the gateway deletes matching
owner-owned files older than the retention window. To turn recording off,
set `RUN_RECORDS=false` and restart. Delete unwanted record files manually.
Benchmark copies in `$ASR_BENCH_ROOT/run-records.noindex` have no automatic retention.

Job timings use seconds. `asr.load_s` covers closing and starting the worker and loading the model.
Only the request that causes a start or switch gets this time, even if startup fails. `asr.queue_s`
covers the wait from the saved, checked upload to the worker's start message, less that request's load
time. It includes waiting for another request to load a model. `asr.inference_s` covers the engine call,
including audio preparation, splitting, and joining. An engine error keeps the available measurements.
A worker stopped by the MOSS alarm leaves the gateway's times, with inference and memory fields omitted.

`input.duration_s` comes from `ffprobe` on the upload. MOSS reuses its admission check. For other
models the gateway records the duration only if the background probe has completed by job end.

`asr.memory.peak_bytes` with `mlx_peak_per_job` is the maximum MLX allocator peak across the job's
generation calls, including resident model weights. With `process_peak_rss` it is the FunASR worker's
process-wide resident-memory high-water mark since startup. `asr.memory.process_jobs` accompanies
a reported FunASR peak and method. A count of one covers one job plus model load. Process RSS can miss GPU allocations.

Run `uv run python -m benchmarks.compare_records` to compare stored benchmark configurations with the
current checkout, Python environment, and settings. Pass an optional path to another `.noindex`
records directory. The script reads the files in place and reports the best answer for each audio,
model, language, format, and timestamp option. Answers are `reusable`, `only the commit differs`,
`rerun`, or `unknown`. The table shows the selected request ID and UTC timestamp, favoring the newest
run when answers tie. The script skips and counts records without `schema_version: 1`. A missing, refused, or
unreadable directory produces a one-line diagnostic and exit status 1. For speed and memory comparisons,
rerun both models on an idle Mac. See [SPEC-021](SPEC-021-Run-Records.md#10-comparing-stored-benchmark-records).

## Memory and worker lifetime

Run a single Uvicorn worker. A new server selects an alias without loading
weights. The first local request starts a subprocess. Requests for that model
run serially in the same process until a switch, shutdown or idle exit.
Switching waits for disposal before loading another model. An interrupted
request is not automatically resubmitted.

The default idle timeout is 60 seconds. After exit, macOS can reclaim worker
memory. The next request pays load time again. On a dedicated Mac you can
set `MODEL_IDLE_TIMEOUT_SEC=0` before launch to keep the worker resident.
Check Activity Monitor for memory pressure, especially on long files. A
Python process's RSS alone misses some device allocations.

In a [separate test on six long recordings](2026-12-26-dots-scribe-mandarin.md#cost-and-limits),
Paraformer reached **12.16 GiB** of sampled physical memory across the process
tree on Python 3.11.14. That measure differs from the single worker's RSS
below. Neither figure establishes a minimum memory requirement or an upper
bound for other recordings.

In a [Qwen test on a 17.5-minute English meeting](../BENCHMARKS.md#python-311-and-312-compared),
MLX reported a peak allocation of **11.56 GiB** while process RSS peaked at
about 4.1 GiB. These figures overlap. Check memory pressure even when RSS
looks low.

| Mac configuration | Guidance |
| --- | --- |
| 64 GiB M4 Pro | [Measured worker memory](../BENCHMARKS.md#http-latency) is available for short examples and two public meetings. These observations cover one worker at a time. |
| Other chips or memory sizes | No validated minimum. Keep the idle timeout, close memory-intensive jobs and start with one short clip. Check pressure before longer files. |

## Troubleshooting

| Observation | First check |
| --- | --- |
| Connection refused or address in use | Confirm which port **your** terminal bound. Pick an unused loopback port for a new test and change the client too. Do not stop an unrelated process. |
| Health succeeds but first upload fails | Inspect worker logs for missing weights, disk space or a registry error. For a startup timeout, [download the demo models](#download-the-demo-models) separately. Check `ffmpeg -version` and `ffprobe -version` in the launch shell. |
| A model loads unexpectedly | Inspect `/v1/models/current` and send the intended model explicitly. Check overrides in the environment and `.env`. |
| 400 or 415 | Check the model, language, format, nonempty file and MIME type against the [API](api.md). |
| 403 or 413 | Check browser origin and upload limits. Avoid opening all origins to work around a port mismatch. |
| 422 | Inspect the detail for missing fields, duration violations or rejected model output. Check for repetitions or missing speech before accepting a retry. |
| 503 | Respect `Retry-After: 5` for a full queue, a model switch, an idle exit or jobs queued when a MOSS alarm fires. |
| 504 | MOSS inference reached its deadline. Use the [fallback model](../MODELS.md#which-model-to-use) once other local jobs are finished. |
| 500 | Match the request ID with the local log. Check model load, file decoding and memory pressure. Share only a redacted excerpt. |

For a model or runtime upgrade, see [what to edit](agents/model-dependencies.md#what-to-edit-when-something-changes)
and the [benchmark playbook](agents/benchmark-playbook.md).
