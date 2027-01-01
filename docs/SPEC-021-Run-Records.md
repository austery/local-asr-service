---
specId: SPEC-021
title: Run records
status: Design approved by the owner on 2026-12-31. PR 1 implements sections 2 to 7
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

Not in PR 1: the split into queue, load and inference time, memory, worker IPC changes, and the
script that decides which old results can be reused.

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
| `input.duration_s` | The duration in the result. Today only MOSS JSON results have one |
| `asr.language` | The requested language in lower case, only if the gateway knows the value or it is `auto` |
| `gen_ai.request.model` | The requested registry alias, or `whisper-1`. Omitted for an empty value |
| `gen_ai.response.model` | The alias that produced the result. Success only |
| `asr.model.revision` | The pinned revision in the registry. Paraformer has none (section 3) |
| `asr.runtime.*` | `python`, `mlx`, `mlx_audio`, `funasr`, `torch` (installed package versions) and `hardware` (chip name) |
| `run.config_id`, `run.config.*` | Configuration hashes (section 3) |
| `run.duration_s` | Wall time from the arrival of the request to the response status |
| `http.response.status_code` | Omitted when no response was produced |
| `error.type` | Section 5. Omitted on success |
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
