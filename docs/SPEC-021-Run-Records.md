---
specId: SPEC-021
title: Run records
status: Design approved by the owner on 2026-12-31. PR 192 implemented sections 2 to 7. The second PR adds sections 9 and 10
priority: P1
creationDate: 2026-12-31
relatedSpecs:
  - ADR-002
  - ADR-007
---

# SPEC-021: Run records

## 1. Goal

When a transcription request ends, with success or failure, the gateway appends one JSON line to a
local file. Benchmark runs use the same format, so a later tool can tell whether an old result still
applies. A record identifies the input, the configuration and the output by hash and number.

Recording is off by default. When it is off, requests take the same path as before.

Times and memory are in section 9. The script that decides which old results can be reused is in section 10.

## 2. Record format

One JSON object per line, UTF-8, no OpenTelemetry SDK. Names follow OpenTelemetry where a name exists.

| Top-level key | Value |
| --- | --- |
| `timestamp` | When the request ended, UTC, ISO 8601 |
| `event_name` | `asr.job` |
| `schema_version` | `1` |
| `resource` | `service.name` = `local-asr-service`; `service.version` = full Git commit at process start, with the suffix `-dirty` when tracked files were modified |
| `attributes` | The table below |

An unknown value is omitted, never guessed or written as null.

| Attribute | Value and when it is present |
| --- | --- |
| `request.id` | The `X-Request-ID` response header |
| `request.client_id` | A valid `X-Client-Request-ID` (section 4) |
| `run.kind` | `benchmark` when the client ID starts with `bench.`, otherwise `production` |
| `run.id`, `run.repeat` | From a client ID `bench.<run>.<case>.<repeat>`: `<run>` and the integer `<repeat>` |
| `input.sha256` | SHA-256 of the uploaded bytes, for a file that passes the type and size checks and a model that resolves. Omitted for a cancelled request |
| `input.duration_s` | The duration that `ffprobe` reads from the upload, for every model, also when an admitted job fails (section 9) |
| `asr.language` | The requested language in lower case, only if the gateway knows the value or it is `auto` |
| `gen_ai.request.model` | The requested registry alias, or `whisper-1`. Omitted for an empty value |
| `gen_ai.response.model` | The alias that produced the result. Success only |
| `asr.model.revision` | The pinned revision in the registry. Paraformer has none (section 3) |
| `asr.runtime.*` | `python`, `mlx`, `mlx_audio`, `funasr`, `torch` (installed package versions) and `hardware` (chip name) |
| `run.config_id`, `run.config.*` | Configuration hashes (section 3) |
| `run.duration_s` | Wall time from the arrival of the request to the response status |
| `http.response.status_code` | Omitted when no response was produced |
| `error.type` | Section 5. Omitted on success |
| `asr.queue_s`, `asr.load_s`, `asr.inference_s` | Times of an admitted job (section 9) |
| `asr.memory.*` | Peak memory and how it was measured (section 9) |
| `asr.output.format`, `asr.output.with_timestamp` | The effective output format (`json`, `txt`, `srt`, `vtt`) and timestamp option. Recorded only when the route reaches format parsing after the file checks and model resolution, and parsing succeeds. Both are part of the prompt hash |
| `output.sha256`, `asr.output.chars` | SHA-256 and length of the transcript text in the response, or of the subtitle document |
| `asr.output.last_end_s` | Latest segment end. JSON results with segments only |
| `asr.output.speakers` | Number of different speaker labels. JSON results with at least one label only |

**Privacy.** A record never contains transcript text, a file name, title or path, or an error
message. Three request fields are free text, so the gateway checks them before it writes them:
`model` must be a registry alias or registered ID (or `whisper-1`), `language` must be known, and the
client ID must match section 4. A custom model path is omitted, because it can be a local path.
The caller is responsible for putting nothing private in the client ID.

## 3. Configuration hashes

Each part is the SHA-256 of canonical JSON (sorted keys). `run.config_id` is the hash of the four parts.
They are present when the request selects a registered model, also if it then fails, and on a success
that used the current model. A failure that names no model has no configuration. A part that cannot be
computed is omitted, and `run.config_id` with it: for example the prompt part when the language or the
output format is not a known value, and the design part when MOSS gets a language it does not support.

| Part | Covers |
| --- | --- |
| `run.config.model` | Model ID and pinned revision. For Paraformer, the local identity below |
| `run.config.prompt` | The engine's prompt text, the language as requested and as Qwen receives it, the output format and `with_timestamp` |
| `run.config.runtime` | All `asr.runtime.*` values |
| `run.config.design` | The engine and adapter source that shapes the output, without comments, formatting and prompts; the chunking settings; the MOSS limits for the language |

The design part reads source files at process start. It does not use the Git commit, so an unrelated commit
does not change it. An internal refactoring does change it: the hash can report a difference that has
no effect, but should not hide one in the files it covers.

**Paraformer weights.** The gateway loads four ModelScope components from the moving `master`
revision: the recognizer, `fsmn-vad`, `ct-punc` and `cam++`. ModelScope keeps a small `.msc` index beside each
component with the commit of every downloaded file. The model part hashes the raw bytes of these four
indexes and the size of each weight file, without reading the weights. If one is missing, the model part
and `run.config_id` are omitted. The gateway reads them when the request ends, because a worker start can
update the cache.

Known limits: model aliases and language tables in the model registry are covered only through the
values above. A weight file edited by hand with an unchanged size is not noticed. A new download
can reorder an index and change the hash for the same weights. A worker that starts after a change on
disk runs code that the process-start hash does not describe. Restart the gateway after an update.

## 4. Client request ID

`X-Client-Request-ID` is an optional request header: 1 to 64 characters from `A-Z a-z 0-9 . _ -`. An
invalid value is ignored and never logged. The gateway does not echo it. Responses, existing headers
and callers that do not send it are unchanged.

## 5. Values of `error.type`

| Case | Value |
| --- | --- |
| The service or the output check raised an error | The existing `ErrorKind` value, for example `queue_full` or `deadline_exceeded` |
| Rejected before submission: origin, size, type, form fields, unknown or retired model | The HTTP status as a string, for example `415`, as OpenTelemetry does for HTTP |
| The request task was cancelled, for example at a forced shutdown | `cancelled`, no status code |
| An unexpected exception without a response | `internal`, no status code |

A client that disconnects during inference does not cancel the job today. The record shows how the job ended.
A process that is killed writes no record for its open requests.

## 6. Storage

- Default file: `~/Library/Logs/local-asr-service/records.noindex/runs-YYYY-MM.jsonl`, by UTC month.
- macOS Spotlight must not index records, so the directory name must end in `.noindex`. Checked on
  macOS 27.3.1 (26C91), 2026-12-31: of the same synthetic files in a normal and a `.noindex` directory,
  Spotlight found only those in the normal one, by name and, for plain text, by content.
- The directory has mode 0700 and files have mode 0600. The directory must be outside any Git checkout. The
  gateway refuses a symlink or a non-regular file.
- Each record is one append. If a crash left an incomplete last line, the next record starts on a new line.
  Readers skip a line that is not valid JSON.
- At startup the gateway deletes its own monthly files that are more than 12 months old. It matches
  the exact file name and ignores everything else.

| Setting | Default |
| --- | --- |
| `RUN_RECORDS` | `false` |
| `RUN_RECORDS_DIR` | the directory above |
| `RUN_RECORDS_RETENTION_MONTHS` | `12`, at least 1 |

Like `LOG_FILE`, recording starts only with `python -m src.main`. Importing the app, as the tests do,
never creates, writes or deletes a record file, even if `.env` enables recording.

**Recording never affects a transcription.** If the directory is unusable at startup, the gateway logs one
warning and runs without records. If a record cannot be built or written, it logs one warning with
the exception type and no message or path, and the response is unchanged. The gateway hashes the upload
in a thread after the service has finished with it, never before submission: a wait there would let a later
request overtake and change the current model. The response of the largest files is a fraction of a
second later.

## 7. Benchmarks

`benchmarks/run.py` sends `bench.<run>.<case>.<repeat>` with every request. At the end it copies the records
of its run to `$ASR_BENCH_ROOT/run-records.noindex/` in the same format. Nothing rotates that store. If
the gateway does not record, the runner says so and continues.

## 8. Consumers

PureSubs needs no change: the only addition to the HTTP contract is an optional request header.
To turn the feature off, remove `RUN_RECORDS` and restart. Record files stay until they are deleted by hand.

## 9. Times and memory

The gateway collects these values only when recording is on. A missing or malformed value is omitted. It
never fails or delays a job and never changes the response.

| Attribute | Covers | Measured in |
| --- | --- | --- |
| `asr.load_s` | Stopping the old worker, starting the new one, and loading the model, until the worker is ready or the start fails. Only on the job that caused it | Gateway |
| `asr.queue_s` | From the moment the upload is saved and checked until the worker takes the job, without `asr.load_s`. It includes waiting while another job loads a model | Gateway |
| `asr.inference_s` | The engine call, including audio preparation, splitting and joining | Worker |

The three do not overlap, apart from the short delay of the message below. The rest of `run.duration_s` is the
upload, the checks, the hash and the response. The worker sends a message when it takes a job, and the gateway reads its own clock when
that message arrives. So no clock is compared between processes. The result reader polls every 10 ms,
which limits the precision of `asr.queue_s`.

A job that fails in the engine keeps all three. When the MOSS alarm stops the worker, the job keeps the
queue and load times, and has no inference time and no memory. A job that never reached the worker has no
queue time.

`input.duration_s` comes from `ffprobe`. MOSS requests already run it, and that value is reused. For the other models the
gateway starts it in a thread when the job is admitted and never waits for it: not before the job is queued, and
not when the job ends. A job that ends before the probe, a MOSS upload that is refused for its duration, and an upload
without a readable duration have no value. If `ffprobe` hangs, a normal exit of the gateway can wait up to 30 s for it.

| `asr.memory.method` | Engine | `asr.memory.peak_bytes` |
| --- | --- | --- |
| `mlx_peak_per_job` | MLX | Peak of the MLX allocator during this job, including the loaded weights. `mlx_audio` resets its counter on every generate call, and one job can make many, so the engine keeps the largest value of the job. It is not the memory of the whole process |
| `process_peak_rss` | FunASR | Highest resident memory of the worker **since it started**, not of this job. `asr.memory.process_jobs` is the number of jobs this worker had taken, including this one. The count is present only with a positive peak and its method. Only a record with `1` describes a single job, including the model load. Memory that PyTorch allocates on the GPU can be missing |

**Worker messages.** With recording on, the job carries `collect_metrics`. The worker then sends
`("METRICS", uid, {})` when it takes the job and `("METRICS", uid, values)` before the result or error
message. `values` holds only numbers and the fixed method names above. The gateway accepts only the known
names with a valid type. With recording off, the messages are the same as before. Result and error
messages do not change in either case. Gateway and worker ship together, and a restart restores a matched pair.

`schema_version` stays 1. The second PR adds optional attributes, and a reader must already accept that any
attribute is missing. No record of the older format exists outside tests, so the new source of `input.duration_s`
affects no stored data.

## 10. Comparing stored benchmark records

`benchmarks/compare_records.py` reads `$ASR_BENCH_ROOT/run-records.noindex/` and changes nothing. For each audio
hash, model, language, output format and timestamp option it compares the stored runs with the current configuration:

| Answer | Meaning |
| --- | --- |
| `reusable` | The run succeeded, all configuration hashes are equal, and both commits are equal and without local changes |
| `only the commit differs` | The hashes are equal, but the commit is not, or one side has local changes. It prints the range to inspect |
| `rerun` | A configuration hash differs. It names the parts |
| `unknown` | The run failed, or a needed hash or value is missing on one side |

Each group reports its best run in this order. Runs with the same answer are ranked by timestamp, newest first.
The table shows the selected run's `request.client_id` (falling back to `request.id`) and its UTC timestamp.
A `reusable` run must have `run.config_id`, a run ID, and a timestamp. The reader skips and counts records
whose `schema_version` is missing or differs from integer `1`. If the directory is missing, refused, or
unreadable, the script prints a one-line diagnostic and exits with status 1.
"Current configuration" means the checkout, Python environment and settings in which the script runs, not a
running gateway. The script prints this, and the commit. It also states that conclusions about speed and memory always
need both models rerun on an idle Mac, whatever the table says.
