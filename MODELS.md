# Model Reference

This page says what each model does, when to use it and where its limits are.
Other documents link here and do not repeat it. The aliases, model IDs and
pinned revisions come from the [registry](src/core/model_registry.py), and the
runtime versions from [`uv.lock`](uv.lock). When one of these changes, see
[what to edit](docs/agents/model-dependencies.md#what-to-edit-when-something-changes).

---

## Active Models

| Alias | Engine Contract | Model ID | Diarization | Notes |
|-------|-----------------|----------|:-----------:|-------|
| `paraformer` | FunASR (`funasr.AutoModel` on PyTorch MPS/CPU) | `iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` | ✅ | Mandarin-focused, with CAM++ speaker labels. Startup model when none is configured |
| `qwen3-asr` | mlx-audio (`load_model` + `generate_transcription` on MLX Metal) | `mlx-community/Qwen3-ASR-1.7B-8bit` | ❌ | Transcription of one speaker. See [language values](#language-values) |
| `cohere-transcribe-2b` | mlx-audio on MLX Metal | `CohereLabs/cohere-transcribe-2.0` | ❌ | Experimental opt-in for the `qwen3-asr` repetition-loop fallback. [Incomplete word times](#cohere-transcribe-2b-opt-in-experimental) return HTTP 422. |
| `moss-transcribe-diarize` | mlx-audio on MLX Metal | `OpenMOSS-Team/MOSS-Transcribe-Diarize` | ✅ | Explicit multi-speaker transcription: English and Mandarin up to 5 hours |

## Which model to use

| Recording | Model | Why |
|----------|------------------|--------|
| One speaker, any supported language, including dictation | `qwen3-asr` | The owner prefers how its text reads. It also had the lowest character error on three [Mandarin meeting excerpts](BENCHMARKS.md#recognition-through-the-endpoint). No speaker labels |
| Several speakers, Mandarin or English | `moss-transcribe-diarize` | Lowest speaker-attributed error in the [Mandarin](docs/2026-12-28-moss-dots-mandarin-round4.md) and [English](BENCHMARKS.md#english-meetings) comparisons. It can reject a recording, so the client needs a fallback |
| Mandarin that MOSS rejected, or when speed matters more than speaker accuracy | `paraformer` | Fast, with speaker labels. Much higher speaker error than MOSS |
| English that MOSS rejected | `qwen3-asr` | Keeps the text. No speaker labels |
| A `qwen3-asr` repetition-loop rejection | `cohere-transcribe-2b` | Used only for this retry |

Send the model on every request. `paraformer` is only the startup model when
none is configured. A request without a model uses the last selected model, even if
its worker has exited. MOSS and Cohere are exceptions, described below.

Other tested models are in the [model history](docs/model-history.md).

## Language values

For local models that validate `language`, one shared lookup turns a spelling
into a code. Each model has one table of the codes it accepts and what it needs
for each. Models that validate the value reject region tags beyond `en-US` and
`zh-CN` and their underscore spellings.
[ADR-005](docs/ADR-005-Language-Codes.md) records the reasons.

- `paraformer` ignores `language`.
- `qwen3-asr` accepts `ar cs da de el en es fa fi fil fr hi hu id it ja ko mk ms nl pl pt ro ru sv th tl tr vi yue zh`, their English names in any letter case, or `auto` (the default).
- `cohere-transcribe-2b` accepts `ar de el en es fr it ja ko nl pl pt vi zh` or `auto`.
- `moss-transcribe-diarize` requires `en` for English or `zh` for Mandarin, with the corresponding recording limit.

## Checkpoint revisions

The [registry](src/core/model_registry.py) pins each Hugging Face model to a
commit, in the `*_MODEL_REVISION` constants.

SEACO Paraformer, FSMN VAD, CT-Punc, and CAM++ still use the
ModelScope `master` branch, because
[they cannot be pinned to a commit](docs/agents/model-dependencies.md#models-in-use).

## Bounded MOSS (Opt-in)

Select `moss-transcribe-diarize` or its full model ID on each request and set
`language=en` or `language=zh`. Common variants such as `en-US` and `zh-CN` work
too. Other languages and `auto` return HTTP 400.
Passthrough returns HTTP 400 while the MOSS worker is loaded.
After the worker exits, passthrough starts the configured startup model.
Startup configuration rejects both MOSS identifiers.

| | `en` | `zh` |
| --- | --- | --- |
| Longest recording | 18,000 s | 18,000 s |
| One-pass limit | 1,800 s | 3,100 s |
| Prompt | [Long-form benchmark](docs/plans/2026-12-02-longform-english-benchmark-results.md) | [Round 4](docs/2026-12-28-moss-dots-mandarin-round4.md#prompt-and-early-stop), not the upstream default |
| OS alarm in the worker | 900 s in one pass, else audio length up to 5,700 s | Audio length, between 900 s and 5,700 s |
| MLX cache limit during the job | None in one pass, else 1 GiB | 1 GiB |
| A start earlier than a previous one | Rejected | Sorted up to 0.5 s, else rejected |
| Uncovered tail | One pass: rejected over 30 s. Each part of a split recording: over 30 s triggers the checks at the right | Over 15 s triggers decoded duration and audio level checks, then one confirmation run if needed |

- Send one continuous-speech recording. A longer one returns HTTP 422. If the
  duration probe fails, the request returns HTTP 400. Both checks run before
  worker startup or enqueue. Send the original file. The gateway decodes
  recordings above the one-pass limit to PCM once, then transcribes overlapping
  parts with a 1 GiB cache limit and joins them by time and text. The file must also fit
  the [upload limit](docs/operations.md#configuration).
- Inference uses a 32,768-token budget. If the alarm fires, the worker exits
  and the timed-out request returns HTTP 504 without `Retry-After`. Queued
  requests return HTTP 503 with `Retry-After: 5`.
- **Long recordings can fail.** MOSS sometimes ends early or repeats itself until
  the token budget is gone. In each of two acceptance rounds one of eleven
  Mandarin recordings failed this way with HTTP 422. A long silence after something
  that sounds like an ending can also stop MOSS in the middle. No partial
  transcript is returned. Set up automatic resubmission to a fallback before sending
  Mandarin to MOSS ([ADR-004](docs/ADR-004-MOSS-Mandarin-Multi-Speaker.md)). English
  needs a fallback too.
- The longest Mandarin test in one pass, 51 minutes, peaked at 11.84 GiB over HTTP
  and took up to 18 minutes. Do not run such a recording while another large model
  is loaded on a 64 GiB Mac. The one test of it beside a 22 GiB language model was
  stopped when less than 6 GiB was available.
- Split recordings of 98 minutes to 4 h 39 min (the longest joined from three programmes) peaked at 7.67 to 8.18 GiB on an idle
  Mac ([results](docs/SPEC-020-MOSS-Long-Recordings.md#7-verification)). They were not
  tested beside another large model.
- After a 422, 500 or 504, resubmit Mandarin to `paraformer` and English to `qwen3-asr`,
  which gives no speakers, once no other local job is in flight. Selecting another
  model switches the worker and fails pending jobs.
- JSON returns timestamped `segments` with recording-local `speaker` labels.
  Split JSON results carry `unlinked_speakers`, including an empty list when
  all returned labels link. The listed labels began after the first part and
  may be new people or new labels for people already heard. Text, SRT and
  WebVTT also carry speaker labels. Detectable incomplete output,
  invalid timestamps or speaker data, and an exhausted token budget return HTTP 422.
- An uncovered tail over 15 s in Mandarin, or over 30 s in a part of a split English
  recording, triggers an audio check. A decode failure or a
  decoded end more than 2 s short of the probed duration returns HTTP 422.
  After this check, the tail passes if the last audible sample is at most that long
  after the covered end.
  Otherwise, MOSS checks the last 180 s before the covered end and the remaining
  audio once. The first end must be at 210 s or later and the audible tail at most 600 s.
  A valid second end within 2 s returns the original transcript. An invalid
  or different end, or a tail outside those limits, returns HTTP 422.
  The same deadline covers both runs. In split jobs this check applies to each
  part. A rejected part gets one moved retry. If validation rejects it again,
  HTTP 422 names the time range and the reason. A model error returns HTTP 500.
  Near a join, part of a turn can appear twice, because the join prefers that to losing words. Short
  replies and single words there can still be lost. Two people can share one
  label, as in a recording without a split.
  The check can miss speech in the middle, in a short tail, or after a stop
  repeated by both runs. Silence at the start or in
  the middle is accepted (changed 2026-12-02: the earlier 10-second gap rule
  rejected 10 of 12 real benchmark outputs whose gaps were silence).

See the [split design](docs/SPEC-020-MOSS-Long-Recordings.md), the [Mandarin design](docs/SPEC-019-MOSS-Mandarin-Multi-Speaker.md), the
[original adapter contract](docs/plans/2026-09-07-moss-adapter-contract.md)
and the [duration evaluation](.scratch/runtime-upgrades-moss/evidence/2026-09-07-moss-duration-validation.md).

## Cohere Transcribe 2B (Opt-in, experimental)

Select `cohere-transcribe-2b` or its full model ID on each request. Both are
rejected as startup `MODEL_ID`. Passthrough returns HTTP 400 while its worker
is loaded and uses the configured startup model after that worker exits.
PureSubs uses this alias in `qwen-loop-fallback.ts` to retry a `qwen3-asr`
repetition-loop rejection with `response_format=verbose_json`.

- Set `language` to `ar de el en es fr it ja ko nl pl pt vi zh` or `auto`.
  Use the known language for short clips. With `auto`, the model does not
  report the detected language.
- Decoding uses verbatim mode and requests word timestamps relative to the
  recording. SRT and WebVTT build cues from aligned words. If any chunk
  reports unaligned words, or a gateway chunk has spoken text (letters or digits) but no timed words, the
  gateway returns HTTP 422 for every response
  format, including text and JSON. See the [subtitle coverage evidence](BENCHMARKS.md#cohere-subtitle-coverage).
- The raw model benchmark measured about 5 GB peak MLX memory.
  See the [SPEC-017 evidence and gateway acceptance plan](docs/SPEC-017-Cohere-Transcribe-Experimental-Alias.md).

## Retired Profiles

The Deepgram alias `deepgram-nova-3-diarize` and model ID `nova-3` return HTTP
400. The gateway makes no cloud transcription calls.

`qwen3-sortformer` is no longer registered or requestable. It is omitted from
`GET /v1/models`, and POST requests using this alias return 400. Standalone
`qwen3-asr` remains supported.

The gateway rejects `apple-speech` and `apple-speech:speechTranscriber` with HTTP
400 before submission. Both values fail as startup `MODEL_ID`.
The [Apple Speech Swift CLI](apple-speech-worker/) stays available as a standalone
tool with its [fixture](docs/fixtures/apple-speech-transcribe-en-US.json).

The gateway rejects `sensevoice-small` and `iic/SenseVoiceSmall` with HTTP 400
before submission. Both values fail as startup `FUNASR_MODEL_ID` or `MODEL_ID`
when selected. Use `qwen3-asr` or `paraformer` for transcription. Re-adding
SenseVoice with tag passthrough is tracked in
[#127](https://github.com/austery/local-asr-service/issues/127).

The pipeline's evidence and its independent alignment and diarization adapters are
retained. The gateway has no pipeline orchestration
([SPEC-016](docs/_archive/SPEC-016-runtime-module-deepening.md)).

---

## Runtime Contract Rule

The project registers models by runtime contract, not by vendor name.

- Same runtime API means registry-only: for example, a future Qwen3-ASR model that still works with `mlx_audio.stt.utils.load_model()` and `generate_transcription()` should only need a new `ModelSpec`.
- Different runtime API means a new engine adapter: for example, the independent `parakeet-mlx` package uses `from_pretrained(...).transcribe(...)`, so it should not be hidden inside `MlxAudioEngine` unless an adapter normalizes that contract.
- Same Apple Silicon backend does not imply the same engine: MLX Metal, PyTorch MPS, CoreML/ANE, and CPU have different lifecycle and output contracts.
- The service should wrap proven upstream runtime capabilities rather than
  reimplementing model internals.
- A local model switch fails pending requests before the new worker admits jobs.
  A full queue, a model switch, an idle worker exit, or a MOSS alarm that
  interrupts queued jobs can return HTTP 503 with `Retry-After: 5` (seconds).
  Other worker crashes, startup failures, and unexpected inference errors return HTTP 500.

---

## Model Storage Paths

The two [demo models](docs/operations.md#download-the-demo-models) occupy
about 4.7 GB in the measured caches, excluding the Python environment.
Sizes below use decimal GB and MB. Revisions, extra files and shared blobs
can change actual disk usage.

### FunASR (ModelScope cache)

```
~/.cache/modelscope/hub/models/iic/

Paraformer pipeline (all required):
├─ speech_seaco_paraformer_large_...  (ASR, ~1.00 GB)
├─ speech_fsmn_vad_zh-cn-16k-...     (VAD, ~4 MB)
├─ punc_ct-transformer_cn-en-...     (Punctuation, ~1.19 GB)
└─ speech_campplus_sv_zh-cn-...      (CAM++ speaker diarization, ~29 MB)
```

```bash
du -sh ~/.cache/modelscope/hub/models/iic/*
```

### MLX (HuggingFace cache)

```
~/.cache/huggingface/hub/

Local checkpoints:
├─ models--mlx-community--Qwen3-ASR-1.7B-8bit   (~2.47 GB)
├─ models--OpenMOSS-Team--MOSS-Transcribe-Diarize (~1.83 GB)
└─ models--CohereLabs--cohere-transcribe-2.0    (~4.30 GB)
```

```bash
du -sh ~/.cache/huggingface/hub/models--*
```

### Inspect shared caches

Multiple environments and applications can use the same files. Stopping a
worker frees memory without removing the weights. Check for other consumers
and make sure you can recover the exact revision before removing any files.

```bash
du -sh ~/.cache/modelscope ~/.cache/huggingface
```
