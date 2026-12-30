# Model Reference

> Single source of truth for all supported models. Update this file when adding, removing, or re-evaluating models.
> The authoritative alias table lives in `src/core/model_registry.py`.

---

## Active Models

| Alias | Engine Contract | Model ID | Diarization | Notes |
|-------|-----------------|----------|:-----------:|-------|
| `paraformer` | FunASR (`funasr.AutoModel` on PyTorch MPS/CPU) | `iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` | ✅ | Mandarin-focused default with CAM++ diarization |
| `qwen3-asr` | mlx-audio (`load_model` + `generate_transcription` on MLX Metal) | `mlx-community/Qwen3-ASR-1.7B-8bit` | ❌ | Chinese/English quality-first ASR; language prompts are normalized before inference |
| `cohere-transcribe-2b` | mlx-audio on MLX Metal | `CohereLabs/cohere-transcribe-2.0` | ❌ | Experimental, explicit verbatim transcription with word timestamps |
| `moss-transcribe-diarize` | mlx-audio on MLX Metal | `OpenMOSS-Team/MOSS-Transcribe-Diarize` | ✅ | Explicit multi-speaker transcription: English up to 30 minutes, Mandarin up to 3,100 seconds |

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
- `deepgram-nova-3-diarize` accepts only the exact values `en` and `zh`.

## Checkpoint revisions

The [model registry](src/core/model_registry.py) pins these Hugging Face commits:

- Qwen3-ASR uses `a8379a2e2f9e313c9292cdf1af4055ab56d50d55`, which matches
  the cached snapshot.
- MOSS uses `704aa4a9c304e8520be88901e0d1960158ef5b15`.
- Cohere Transcribe 2B uses `48365bd792a8542f8a833ee468c261106a9dc80d`.

SEACO Paraformer, FSMN VAD, CT-Punc, and CAM++ still use the
ModelScope `master` branch. The 2026-11-29 cache audit found no release tag with
the same complete file manifest for any of these models.

## Deepgram batch diarized transcription (disabled pending acceptance)

`deepgram-nova-3-diarize` is a per-request cloud alias for Nova-3 with
`diarize_model=v1` and `utterances=true`. It never replaces the local current
model and cannot be startup `MODEL_ID`. Existing local/default/passthrough calls
stay local without keys. Limited coordinator probes on 2026-10-29 found two
speaker labels with v1 and only one with v2 on the same owner-confirmed two-voice
60-second fixture. This replaces the original v2 proposal for this slice only;
it does not establish general v1 superiority. The short English v1 gateway test
passed. The original long-recording 502 was fixed, and replay of the captured
response passed. Fresh live testing, broader quality acceptance, and activation
remain pending; see the dated evidence in the acceptance plan. This remains a
default-off backup option, with activation on hold.

After representative real-media acceptance, the operator may set
`DEEPGRAM_ENABLED=true` and `DEEPGRAM_API_KEY` server-side. Both are required;
key presence only means configured, not live-verified. Discovery lists the alias
with `execution_location=cloud`, provider, configured status and a bounded
unavailable reason. It remains `requestable=false` while disabled.

Explicit `language=en` or `language=zh` is required. Nova-3 documents those
individual languages in its [language matrix](https://developers.deepgram.com/docs/models-languages-overview).
This slice rejects `auto`, `multi`, locale variants and other languages; no
Chinese-English code-switching quality claim is made.

Practical limits (official sources checked by the coordinator on 2026-10-31):

| Scope | Limit and consequence |
|-------|-----------------------|
| Gateway upload | Nonempty WAV/MP3/M4A/MP4/FLAC/OGG/WebM only. Size is at most `min(200 MiB, MAX_UPLOAD_SIZE_MB setting)`. The provider's 2 GB limit does not raise this ceiling. |
| Provider file and processing limits | [Pre-recorded audio](https://developers.deepgram.com/docs/pre-recorded-audio) allows files up to 2 GB. Nova/Base/Enhanced requests that take over 10 minutes to **process** return 504. This is processing time, not recording duration. The page states no fixed maximum recording duration. |
| Formats and channels | [Supported audio formats](https://developers.deepgram.com/docs/supported-audio-formats) lists common formats and advises validation with the actual source. The output validator accepts a single-channel provider response; the gateway does not downmix audio or preserve separate stereo channels. |
| Recording duration | The gateway has no duration cap, automatic splitting, or cross-part speaker reconciliation. Actual duration depends on bitrate and encoding; accepted file size does not guarantee completion or quality. |
| Total deadline | `DEEPGRAM_TOTAL_TIMEOUT_SEC` defaults to 1800 seconds and is clamped to 1–1800 seconds. It includes queue waiting and execution; it is not an audio-length limit. |
| HTTP adapter | Connect/write/read/pool limits are 10/60/660/10 seconds. These phase or inactivity limits, and the 16 MiB response ceiling, may end a request before the total deadline. |
| Concurrency and recovery | One cloud request runs at once. Waiting and active requests share the gateway queue bound. No automatic retry or fallback. |

JSON contains validated speaker/start/end/text segments; text retains speaker
labels and optional timestamps; SRT retains overlap and speaker labels. Word
labels/timings are validated internally. Speakers are anonymous and recording
local. Silence may return no segments; missing labels or malformed output return
502 rather than invented labels.

Disabled/missing configuration and admission/rate limiting return 503; bad
language/format input returns 400, oversize 413, provider authentication/service
or output failure 502, and deadline 504. No paid submission retries, fallback,
redirects, or environment proxies are used. Ambiguous failures mean result unknown:
check provider usage/request IDs before any manual resend. Disconnect/shutdown
closes local work before deleting uploads; remote execution/billing may continue.
See [ADR-002](docs/ADR-002-Lightweight-Local-Speech-Gateway-Boundary.md) and the
[acceptance plan](docs/plans/2026-10-29-cloud-diarized-transcription.md).

## Bounded MOSS (Opt-in)

Select `moss-transcribe-diarize` or its full model ID on each request and set
`language=en` or `language=zh`. Common variants such as `en-US` and `zh-CN` work
too. Other languages and `auto` return HTTP 400.
Passthrough returns HTTP 400 while the MOSS worker is loaded.
After the worker exits, passthrough starts the configured startup model.
Startup configuration rejects both MOSS identifiers.

| | `en` | `zh` |
| --- | --- | --- |
| Longest recording | 1,800 s | 3,100 s |
| Prompt | [Long-form benchmark](docs/plans/2026-12-02-longform-english-benchmark-results.md) | [Round 4](docs/2026-12-28-moss-dots-mandarin-round4.md#prompt-and-early-stop), not the upstream default |
| OS alarm in the worker | 900 s | Audio length, at least 900 s |
| MLX cache limit during the job | None | 1 GiB |
| A start earlier than a previous one | Rejected | Sorted up to 0.5 s, else rejected |
| Uncovered tail | Rejected over 30 s | Over 15 s triggers an audio level check, then one confirmation run if needed |

- Send one continuous-speech recording. A longer one returns HTTP 422. If the
  duration probe fails, the request returns HTTP 400. Both checks run before
  worker startup or enqueue. The service sends the whole recording.
- Inference uses a 32,768-token budget. If the alarm fires, the worker exits
  and the timed-out request returns HTTP 504 without `Retry-After`. Queued
  requests return HTTP 503 with `Retry-After: 5`.
- **Long recordings can fail.** MOSS sometimes ends early or repeats itself until
  the token budget is gone. In each of two acceptance rounds one of eleven
  Mandarin recordings failed this way with HTTP 422. No partial transcript is
  returned. Always have a fallback.
- The longest Mandarin test, 51 minutes, peaked at 11.84 GiB over HTTP and took
  up to 18 minutes. Do not run recordings of that length while another large
  model is loaded on a 64 GiB Mac. The one test beside a 22 GiB language model
  was stopped when less than 6 GiB was available.
- After a Mandarin 422, 500 or 504, resubmit to `paraformer` once no other local job is in
  flight. Selecting it switches the worker and fails pending jobs.
- JSON returns timestamped `segments` with recording-local `speaker` labels.
  Text, SRT and WebVTT also carry the speaker labels. Detectable incomplete output,
  invalid timestamps or speaker data, and an exhausted token budget return HTTP 422.
- For Mandarin, a file tail over 15 s can pass if at most 15 s remains audible.
  Otherwise, MOSS checks the last 180 s before the covered end and the remaining
  audio once. The first end must be at 210 s or later and the audible tail at most 600 s.
  A valid second end within 2 s returns the original transcript. An invalid
  or different end, or a tail outside those limits, returns HTTP 422.
  The same deadline covers both runs. A tail decode failure also returns HTTP 422.
  The check can miss speech in the middle, in a short tail, or after a stop
  repeated by both runs. Silence at the start or in
  the middle is accepted (changed 2026-12-02: the earlier 10-second gap rule
  rejected 10 of 12 real benchmark outputs whose gaps were silence).

See the [Mandarin design](docs/SPEC-019-MOSS-Mandarin-Multi-Speaker.md), the
[original adapter contract](docs/plans/2026-09-07-moss-adapter-contract.md)
and the [duration evaluation](.scratch/runtime-upgrades-moss/evidence/2026-09-07-moss-duration-validation.md).

## Cohere Transcribe 2B (Opt-in, experimental)

Select `cohere-transcribe-2b` or its full model ID on each request. Both are
rejected as startup `MODEL_ID`. Passthrough returns HTTP 400 while its worker
is loaded and uses the configured startup model after that worker exits.

- Set `language` to `ar de el en es fr it ja ko nl pl pt vi zh` or `auto`.
  Use the known language for short clips. With `auto`, the model does not
  report the detected language.
- Decoding uses verbatim mode and requests word timestamps relative to the
  recording. SRT and WebVTT build cues from the words in JSON. A segment can
  contain text but no timed words. In [one Mandarin check](BENCHMARKS.md#cohere-subtitle-coverage)
  both subtitle formats contained only six of 1,040 normalized characters.
  Inspect `verbose_json` and compare text before using the subtitles.
- Use it for long multi-speaker Mandarin recordings or retry a request
  explicitly after a Qwen repetition-loop rejection. The raw model benchmark
  measured about 5 GB peak MLX memory. See the
  [SPEC-017 evidence and gateway acceptance plan](docs/SPEC-017-Cohere-Transcribe-Experimental-Alias.md).

## Retired Profiles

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

Historical pipeline evidence and independent alignment/diarization/worker code are
retained. The gateway no longer contains three-stage pipeline orchestration or
resident-model borrow/restore logic (SPEC-016). The former long-form probe exits
with a retirement notice; historical source is available at `d4104f0`.
No model cache or downloaded weights are deleted by this change.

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

## Performance Benchmarks

Start with [the current HTTP measurements](BENCHMARKS.md#gateway-on-python-312)
for repeat timings, memory and accuracy on public recordings. The
[full-length Mandarin study](docs/2026-12-26-dots-scribe-mandarin.md)
compares offline pipelines. The older probes below use different inputs,
versions and timing methods.

### Historical SPEC-014 Phase 3 Long Audio Probe (53m Chinese Session, 2026-07-05)

This historical probe compared Apple Speech, Paraformer and Qwen3-ASR
on a private recording. It measured process-tree RSS and checked SRT cues.
The Apple Speech HTTP entry has since retired. For a current comparison,
use the [dedicated test instance](docs/reproduce.md#measure-a-running-instance).

`qwen3-asr` was rerun with `language=zh` because the live service still had the
pre-fix Qwen3 locale alias bug where `zh-CN` was not normalized to `Chinese`.

| Model | Language | Status | Elapsed | RTF | Realtime | Peak process-tree RSS | Segment/SRT notes |
|-------|----------|--------|---------|-----|----------|------------------------|-------------------|
| `apple-speech` | `zh-CN` | ✅ | 20.77s | 0.0065 | 154.4x | 88.9 MB | 213 JSON segments; SRT valid; JSON segment monotonicity flagged false |
| `paraformer` | `zh-CN` | ✅ | 100.38s | 0.0313 | 31.9x | 6444.6 MB | 1129 JSON segments; SRT valid; monotonic timing |
| `qwen3-asr` | `zh` | ✅ | 237.92s | 0.0742 | 13.5x | 4500.5 MB | 5 JSON segments; SRT probe produced no valid cues |

Early interpretation:

- `apple-speech` had the shortest elapsed time and lowest peak memory use on
  this sample. User review of the full transcript found the output better than
  expected for a familiar long
  Mandarin therapy conversation; mixed English terms were imperfect but
  recognizable.
- `paraformer` remains the structurally safest long-form meeting path when
  timestamp density, SRT correctness, and diarization matter.
- `qwen3-asr` can produce usable long-form text when given the runtime's expected
  language value, but its long-audio segment granularity is too coarse for SRT or
  downstream speaker/timeline workflows in this probe.

### Short Audio (60s, two-speaker English conversation, 2026-02-25)

| Model | RTF | Realtime | Notes |
|-------|-----|----------|-------|
| `paraformer` | 0.13 | 7.6x | Slower on short clips |
| `sensevoice-small` (retired) | ~0.067 | ~15x | No timestamps |
| `qwen3-asr` | 0.028 | 36.3x | Good on short clips |

### Long Audio (23min, bilingual conversation, 2026-02-25)

| Model | RTF | Realtime | Notes |
|-------|-----|----------|-------|
| `paraformer` | **0.015** | **65.3x** | 🏆 Best — FunASR batch processing scales with length |
| `qwen3-asr` | 0.107 | 9.3x | Autoregressive degradation on long sequences |

**Key insight**: Short-audio benchmarks are misleading. Always test with ≥10min samples for production decisions.

---

## Model Selection Guide

| Use case | Recommended model | Reason |
|----------|------------------|--------|
| Mandarin long-form podcast (20-60min) | `paraformer` | Best verified long-audio RTF, CAM++ diarization |
| Chinese/English quality-first single-speaker audio | `qwen3-asr` | MLX-native Qwen3-ASR with explicit language prompt forwarding |
| Local dictation | `qwen3-asr` | Best current local path for low-latency single-speaker voice input through an OpenAI-compatible endpoint |
| English/European-language throughput path | Re-evaluate Parakeet | Candidate after per-engine chunking and runtime validation |
| Mandarin multi-speaker meeting | `paraformer` | Best-verified long-form diarization path with CAM++. `moss-transcribe-diarize` with `language=zh` was more accurate in [round 4](docs/2026-12-28-moss-dots-mandarin-round4.md) and awaits live acceptance |
| English multi-speaker continuous speech up to 30 minutes | `moss-transcribe-diarize` | Lowest speaker-attributed word error rate on the benchmark's three AMI meetings |

The retired Qwen3/forced-alignment/Sortformer experiment preserved stronger
Qwen3 text on earlier samples but had costly, fragmented, incomplete speaker
segments on a real meeting. Historical evidence remains in the evaluation
records; it does not justify advertising that pipeline as a supported model.

---

## FunASR Model Details: Paraformer vs Retired SenseVoice

SEACO Paraformer uses the upstream CIF token timestamp fix in FunASR 1.4.29.
The upgrade retired the local patch and changed voice activity detection (VAD)
and speaker counts on some recordings. See the
[FunASR 1.4.29 upgrade record](docs/2026-12-06-funasr-1429-upgrade.md).

| Dimension | SEACO-Paraformer (default) | SenseVoiceSmall (retired) |
|-----------|--------------------------|-----------------|
| Architecture | Non-autoregressive encoder-decoder + CIF | Non-autoregressive encoder-only |
| Mandarin CER | **1.95%** | 2.96% |
| Mixed CER | 9.65% | **6.71%** |
| Timestamps | ✅ | ❌ |
| Speaker diarization | ✅ (with CAM++) | ❌ |
| Emotion tags | ❌ | ✅ (`<\|HAPPY\|>` etc.) |
| Audio event detection | ❌ | ✅ (`<\|BGM\|>` etc.) |

> In this historical comparison, the gateway stripped SenseVoice tags such as `<|zh|><|NEUTRAL|><|Speech|>`.

---

## Deregistered Models

Models that were evaluated and removed. Kept here as a performance review record.

### qwen3-asr-mini (Qwen3-ASR-1.7B-4bit) — Removed 2026-02-25

- **Short audio**: 36.3x RTF (60s) — looked promising
- **Long audio**: 9.3x RTF (23min) — 4× degradation due to autoregressive token dependencies
- **Verdict**: Inferior to `paraformer` for the primary use case. `qwen3-asr` (8-bit) retained for English short clips with lower memory than paraformer.

### parakeet (parakeet-tdt-0.6b-v2) — Removed 2026-02-25

- **Short audio**: 121.7x RTF (60s) — fastest model tested
- **Long audio**: ❌ Metal OOM crash on >5min audio
- **Root cause**: MLX Metal memory budget exceeded on full-length sequences; chunking threshold (50min) too high for this model
- **Verdict**: Cannot be used in production until OOM is fixed. Re-evaluate if chunking is implemented per-engine.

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
