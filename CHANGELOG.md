# Changelog

This file separates merged runtime changes from work that has not yet landed.

## Unreleased

- Add a Paraformer FunASR upgrade command with reference scoring, same-version controls, and private reports.

- Upgrade FunASR to 1.5.0. Paraformer skips segments without speech and finds
  fewer extra speakers. See the
  [real-audio comparison](docs/2027-01-01-funasr-150-upgrade.md).

- Record queue, worker load, inference time, and engine memory for opt-in run records. Read input
  duration from the upload and compare saved benchmark configurations with `benchmarks.compare_records`.
- Add opt-in local transcription run records with input, configuration and output
  hashes, request outcomes and benchmark correlation. See [SPEC-021](docs/SPEC-021-Run-Records.md).

- Log exception types and code locations for failed transcriptions. Omit exception messages.

- Return HTTP 422 for `cohere-transcribe-2b` in every response format when
  any chunk reports unaligned words or malformed alignment metadata, or a
  gateway chunk has spoken text (letters or digits) but no timed words.

- Split MOSS recordings above one pass (3,100 seconds in Mandarin, 1,800 in English) and accept up to 18,000
  seconds. Join the parts on one timeline with recording-wide speaker labels.
  Split JSON results include `unlinked_speakers`. See [SPEC-020](docs/SPEC-020-MOSS-Long-Recordings.md).

- Retire Deepgram. Both `deepgram-nova-3-diarize` and `nova-3` return HTTP 400
  before submission and fail at startup. The `DEEPGRAM_*` settings were removed
  and are ignored if still set. Use a local alias or call Deepgram directly.

- Accept all 31 upstream Qwen3-ASR language codes, including `ja`, and match
  English language names case-insensitively.

- Accept SRT, VTT and `with_timestamp` requests for unregistered Paraformer,
  Qwen3-ASR and Whisper paths when `ALLOW_CUSTOM_MODELS=true`. They returned HTTP
  400 before.

- Return WebVTT from `moss-transcribe-diarize` for `response_format=vtt`. It
  returned HTTP 400 before. MOSS output checks are unchanged.

- Write SRT the same way for every model. A nonempty document ends with exactly one
  newline: Qwen and Cohere ended with a blank line, and Deepgram ended with none.
  Blank lines inside a cue are dropped. Paraformer times with a fraction of a
  millisecond are rounded; they failed with HTTP 500 before. Other cue times, cue
  numbers and speaker labels are unchanged.

- Return HTTP 422 for Paraformer SRT when speech has no usable sentence times, as
  WebVTT already did. Before this change it returned plain text, wrote
  `00:00:00,000` for a missing time, or failed with HTTP 500.

- Reject an unknown `response_format` or `output_format` with HTTP 400 for every
  model. Before this change Paraformer, Qwen and Cohere answered HTTP 200 with the
  transcript text and no segments, so a misspelled `srt` lost its timestamps
  without an error. The accepted values are `json`, `verbose_json`, `text`, `txt`,
  `srt` and `vtt`, in lower case.

- Return HTTP 504 for the MOSS request stopped by its inference deadline.
  Queued requests return HTTP 503 with `Retry-After: 5`.

- Return `Retry-After: 5` with HTTP 503 when the transcription queue is full.

- Accept `language=zh` on `moss-transcribe-diarize` for one pass of at most
  3,100 seconds, with its own prompt, deadline, output checks and a 1 GiB MLX cache
  limit. English results are unchanged. A long recording can fail with HTTP 422
  and must then go to `paraformer`. See
  [ADR-004](docs/ADR-004-MOSS-Mandarin-Multi-Speaker.md).

- Upgrade MLX-Audio to 0.6.12 and MLX / MLX-Metal to 0.33.0. This
  includes the upstream Cohere character timestamp and word alignment fixes.
  See the [runtime upgrade record](docs/SPEC-010-Dependency-Management-And-Dependabot.md#9-status-history).

- Reject unregistered model paths (`mlx-community/...`, `iic/...`) with HTTP 400
  by default. Before this change any request could make the worker download and
  load a model the operator never chose. Registry aliases, registered model IDs
  and the startup model are unaffected. Set `ALLOW_CUSTOM_MODELS=true` to restore
  the old behavior. `HOST` now defaults to `127.0.0.1`; an existing `.env` that
  sets `HOST` keeps its value.

- Require Python 3.12.x for installation, development and CI. Keep existing
  3.11 service environments separate during the [upgrade](docs/operations.md#upgrading-to-python-312).

- Retire `sensevoice-small` and `iic/SenseVoiceSmall`. Both values return HTTP
  400 before submission and fail when selected as the startup model. Use
  `qwen3-asr` or `paraformer` for transcription. Track re-adding SenseVoice
  with tag passthrough in [#127](https://github.com/austery/local-asr-service/issues/127).

- Add the experimental `cohere-transcribe-2b` alias for explicit verbatim
  transcription with word timestamps and word-based SRT and WebVTT cues.

- Upgrade mlx-audio to 0.6.10. Qwen output and speed matched 0.6.8 in the
  real-audio comparison, and MOSS output was identical. A new environment's
  first model load takes about 28 s on either version; send one warm-up
  request after deploying. See the
  [runtime upgrade record](docs/SPEC-010-Dependency-Management-And-Dependabot.md#9-status-history).

- Upgrade FunASR to 1.4.29 and retire the SEACO Paraformer CIF timestamp patch.
  The upstream fix preserves timestamps for very short speech segments.
  The owner accepted the text and speaker changes measured in the
  [real-audio comparison](docs/2026-12-06-funasr-1429-upgrade.md).

- Restore `moss-transcribe-diarize` for explicit English multi-speaker requests.
  Use the fixed prompt from the long-form benchmark. Reject uploads over
  30 minutes with HTTP 422 before worker startup or enqueue. Keep MOSS per
  request and reject passthrough while it is the current model.
- Return timed SRT and WebVTT cues. Use source sample boundaries for MLX
  subtitles and structured JSON. Bounded fallback windows no longer overlap.
  The old `CHUNK_OVERLAP_SECONDS` setting has no effect. See the
  [long-audio comparison](docs/2026-12-01-qwen-long-audio-evaluation.md).
- Report unknown duration as null. Preserve a measured zero and keep the
  existing JSON envelope for text requests. Paraformer sentence endpoints stay
  in the segments. They do not supply the recording duration.
- PR #107 retired MOSS and the Apple Speech HTTP entry. It removed the Apple
  Speech gateway process and queue code. The Apple Speech alias and full ID
  still return HTTP 400 before submission and fail as startup `MODEL_ID` values.
  Keep the standalone Swift CLI, its fixture, and the experiment records.

- Prepare mlx-audio 0.6.8 with MLX and MLX-Metal 0.32.5. Qwen and MOSS passed
  the real-audio comparisons. In the Qwen trial, a fresh process took longer to
  load the model. See the [runtime upgrade record](docs/SPEC-010-Dependency-Management-And-Dependabot.md#9-status-history)
  for timing and the pending activation decision.

- Remove the local FunASR `distribute_spk` patch and use upstream speaker
  attribution. A sentence now goes to the speaker with the largest total
  overlap. On a tie, it goes to the speaker that overlaps first. The patch
  chose the speaker with the largest single overlap. Labels change only where
  these two rules pick different speakers. In a real-model A/B on four clips,
  2 of 1,505 sentences changed. The patch's `None` filter could not trigger on
  FunASR 1.4.19. It did not prevent the 2026-02 crash it was written for. The
  missing sentence start is consistent with a lost CIF token timestamp. See the
  [patch removal review](https://github.com/austery/local-asr-service/pull/89).

- Fix SEACO Paraformer (`paraformer` alias) requests failing with HTTP 500 and "time_stamp is
  missing a retained token timestamp" when a very short VAD segment needs two
  CIF fires in one frame. The local patch placed each missing token in the last
  frames of that segment so the request could succeed. It could change only
  the last upstream timestamp for an affected segment.
  FunASR 1.4.28 still contains the defect reported as
  modelscope/FunASR#3934. FunASR 1.4.29 ships the fix from FunASR#3935
  and retires the patch. See the [upgrade record](docs/2026-12-06-funasr-1429-upgrade.md).

- Prepare mlx-audio 0.6.6 and its required requests 2.33.0 dependency for an
  owner-authorized branch trial. Qwen now budgets tokens per internal chunk.
  Keep existing weights and adapters. The owner waived the full A/B matrix;
  candidate-only validation does not establish a measured improvement. See
  [trial scope](docs/plans/2026-11-17-mlx-audio-066-upgrade-assessment.md).

- Before retirement, explicit `apple-speech` requests gained their own admission limit,
  `APPLE_SPEECH_MAX_QUEUE_SIZE` (default: `MAX_QUEUE_SIZE`), so slow sidecar
  calls could run when the local-model queue was full. Apple Speech passthrough
  counted toward `MAX_QUEUE_SIZE`. The first Apple Speech `load()` ran off the
  event loop (Issue #72).

- Prepare FunASR 1.4.19 with unchanged model weights and the speaker
  attribution patch in use at the time. Isolated Mandarin samples retain full text and timestamps,
  improve segment text allocation, and take longer to process. Runtime activation
  remains separate. See [upgrade evidence](docs/2026-11-01-funasr-1419-upgrade.md).

- Add explicit `deepgram-nova-3-diarize` file transcription, disabled by default
  pending acceptance, using Nova-3 with fixed batch diarizer v1 and utterances.
  Preserve local aliases/current selection and reject cloud startup models.
  Count requests waiting for admission/startup as well as queued/active work
  toward the existing shared queue limit.

- Keep ordinary MLX transcription exports in a request-owned temporary directory,
  cleaned on success and failure. Preserve caller-directory transcript files.

- Prepare mlx-audio 0.6.1 and map Qwen public `language=auto` to upstream
  automatic detection (`None`). Detect language independently after a silent
  first chunk; preserve explicit-language and other MLX model contracts.
  Add mocked adapter coverage and a real cached-weight silent-first-chunk
  regression. Service activation remains owner-controlled. See
  [upgrade evidence](docs/2026-10-22-mlx-audio-061-upgrade.md).

- Prepare mlx-audio 0.5.9 with unchanged model weights and adapters.
  The isolated comparison found equivalent outputs and no clear performance
  benefit; existing MOSS language/coverage failures remain. Runtime activation
  is deferred to the owner. See [upgrade evidence](docs/2026-10-19-mlx-audio-059-upgrade.md).

- Fence shutdown across the entire resident model switch, including cancellation.
  Decode process result frames in an owned reader thread so a producer exiting
  mid-frame cannot freeze the event loop; reap and join before releasing IPC
  resources (PR #39 review F1/F2).

- Move resident worker startup, IPC, completion waiters, and resource disposal into
  a worker-session Module (SPEC-016 Phase 3). Reap failed starts, escalate after a
  timed join if still alive, and unblock the job feeder after its consumer exits.
  Serialize replacement with cleanup even when its caller is cancelled.

- Resolve passthrough requests once under the admission lock, validate that selected
  model before queuing, and return its identity with the transcript (SPEC-016 Phase
  2). Concurrent switches no longer leave response metadata or timestamp gating
  tied to an earlier model. Explicit requests remain pinned and validate immediately.

- Remove the retired three-stage pipeline orchestration from production request
  handling (SPEC-016). Keep independent experimental adapters, worker domains,
  historical evidence, and active native diarization. Replace the broken pipeline
  probe with a retirement notice. A single spawn lock now protects resident model
  selection and enqueue; inference runs after that lock is released.

- Retire the `qwen3-sortformer` public profile: remove discovery and reject
  explicit requests with 400. Standalone `qwen3-asr`, internal pipeline
  infrastructure, historical evidence, and downloaded weights are retained.
- Before retirement, Swagger, README, and the model reference documented
  `moss-transcribe-diarize`, explicit English, the 1,800-second input limit,
  speaker segments, and 400/422 behavior.
- Record the [PureSubs MOSS integration roadmap](docs/plans/2026-09-07-puresubs-moss-integration.md).
  The proposal covered duration-aware chunking and chunk-scoped speaker labels.

These changes require branch review and integration before the running main
service exposes the updated `/docs` and model list.

- Select the startup model with `MODEL_ID` using an alias or full model ID.
  `/health` reports the selected startup model's engine and full model ID.
  `ENGINE_TYPE`, `FUNASR_MODEL_ID` and `MLX_MODEL_ID` still work as deprecated
  fallbacks and will be removed in the next release.

## 2026-09-07 — Runtime upgrades and bounded MOSS merged

- [PR #28](https://github.com/austery/local-asr-service/pull/28): upgrade
  `mlx-audio` from 0.4.3 to 0.5.1 with a frozen dependency baseline.
- [PR #29](https://github.com/austery/local-asr-service/pull/29): upgrade
  FunASR from 1.2.7 to 1.4.14 with NumPy 1.26.4. Preserve the existing
  Paraformer/VAD/punctuation/CAM++ checkpoints and the CAM++ patch.
- [PR #30](https://github.com/austery/local-asr-service/pull/30): add opt-in
  `moss-transcribe-diarize`, using the evaluated pinned checkpoint. Accepted
  scope: English continuous speech up to 30 minutes per request. No automatic
  splitting, cross-recording speaker reconciliation, or default-model change.
- All three PRs merged after Lei confirmed external review acceptance. Main
  reached `55909f1d9eeddc80b6beefcc04bc99f944873464`; local main and its frozen
  environment were synchronized on request. The post-sync unit, integration,
  and reliability suite passed all 353 tests. Previous real-model evidence is
  recorded in the [admission report](.scratch/runtime-upgrades-moss/evidence/2026-09-07-moss-adapter-admission.md).

Local source/environment synchronization did not itself restart the service.
Historical pre-merge evidence reports describe their original execution state;
use this changelog and the [roadmap](docs/plans/2026-09-07-runtime-upgrades-and-moss-evaluation.md)
for current delivery status.
