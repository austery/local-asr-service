---
specId: SPEC-018
title: dots.scribe-mini for Mandarin multi-speaker audio (deferred design)
status: Deferred (not approved)
priority: P3
creationDate: 2026-12-28
relatedSpecs:
  - ADR-002
  - SPEC-010
  - SPEC-015
  - SPEC-016
  - SPEC-017
---

# SPEC-018: dots.scribe-mini for Mandarin multi-speaker audio

## 1. Status and stages

**Deferred on 2026-12-28. Nothing here is approved for implementation.** Paraformer stays
the Mandarin engine for several speakers, with no retirement date. dots.scribe-mini Q8 is a
tracked candidate. This document keeps the design and pins for later.

[Round 4](2026-12-28-moss-dots-mandarin-round4.md) supports dots on meetings: 16.87% pooled
cpCER against 52.73% and a 3.32 GiB peak on eight recordings. On whole interviews, the
owner's main use, it dropped speech on one of three (from the MP3 input,
[not from the original track](2026-12-28-moss-dots-mandarin-round4.md#dots-on-v5-from-the-original-track)) and found an extra person on another.
MOSS was preferred there and is [proposed instead](SPEC-019-MOSS-Mandarin-Multi-Speaker.md).

**Work resumes only when both hold.**

1. On whole interviews of the kind the owner listens to, dots has no more omissions than
   Paraformer, and the owner prefers it. Any new comparison must read the original audio, not
   the 64 kbit/s MP3, because the MP3 caused the known omissions.
2. Metal support is merged into speech.cpp main or supported by `mlx-audio`, or the owner
   explicitly accepts the fork pin.

If work resumes, these are the
stages.

| Stage | Change | Gate |
| --- | --- | --- |
| 1 | Add the opt-in alias `dots-scribe-mini`. Paraformer and all defaults stay. The live service leaves `DOTS_SCRIBE_DIR` unset, so the alias is listed but not requestable | Model-free tests, lifetime tests and a minimal real HTTP run on an isolated instance (section 8), then review |
| 2 | Accept it fully over HTTP, then enable it on the live service | Owner accepts the result |
| 3 | Optional: retire the `paraformer` alias (section 9) | A separate owner decision after stage 2, with PureSubs moved and the section 9 gap settled |

Mandarin with several speakers always has a working engine. Merging and deploying
each stage needs the owner. This document changes no code.

## 2. Boundary exceptions

[ADR-002](ADR-002-Lightweight-Local-Speech-Gateway-Boundary.md) does not allow this today. A new
ADR needs the owner's approval before stage 1 merges. The [impact map](agents/impact-radius.md)
treats these points as owner decisions.

- **Rule 1, stable upstream API: not met.** Metal support is two commits on one
  fork branch, `nemoramo/speech.cpp` `dots-scribe-mini-tm2s`. None of the 100 most
  recent pull requests of `nyosegawa/speech.cpp` mentions it (checked 2026-12-28).
- **Model conversion.** Upstream publishes no Q8 file. The fork's script converts the
  weights once, outside this repository.
- **Speaker matching.** Matching speakers across chunks stays inside the official
  dots SDK. This repository adds no clustering, embedding or label repair.

**Exit condition.** Move to the maintained runtime when dots.scribe is merged into
speech.cpp main or supported by `mlx-audio`. Review by 2027-03-31. If neither has
happened, the owner decides again. The kept source archives allow a rebuild if the
fork disappears.

## 3. Pins

| Part | Pin |
| --- | --- |
| speech.cpp fork | `12b82bf7c4b58b5f62490d011788e8999cf45cb4` |
| ggml submodule | `2e0321200c448d94b3528ff69e432125967a8430` |
| `speech` binary, SHA-256 | `a1bb019e5b6cfd34e2dbdc4a43436d87ee70044ae7a211a676c249584465e1d8` |
| dots SDK (Apache-2.0) | `3caf5215cbf91f8b043c8113f6cac84de777b13b` |
| `dots-studio/dots.scribe-mini` | `4bff64777bedc9154346bfe188262676272f6906` |
| Q8_0 GGUF, SHA-256 | `f327cbb2ff1e989a363ea0e88820e700c1381103a87be5d011460d7431ce973c` |
| `pyannote/wespeaker-voxceleb-resnet34-LM` (CC-BY-4.0) | `837717ddb9ff5507820346191109dc79c958d614` |
| its `pytorch_model.bin`, SHA-256 | `366edf44f4c80889a3eb7a9d7bdf02c4aede3127f7dd15e274dcdb826b143c56` |
| `pyannote/speaker-diarization-community-1` (CC-BY-4.0) | `3533c8cf8e369892e6b79ff1bf80f7b0286a54ee` |
| its `plda/plda.npz`, SHA-256 | `9b77bcd840692710dd3496f62ecfeed8d8e5f002fd991b785079b244eab7d255` |
| its `plda/xvec_transform.npz`, SHA-256 | `325f1ce8e48f7e55e9c8aa47e05d2766b7c48c4b25b8de8dd751e7a4cc5fbe8f` |

- **Build.** A script checks out both commits and runs CMake in Release mode for the
  `speech-cli` target. `GGML_NATIVE` is on, so the binary targets this Mac and a
  rebuild need not match byte for byte. A new binary needs a new pin, the upstream
  `tm2s-constraint-check` and the two-chunk check from round 4.
- **Install.** `DOTS_SCRIBE_DIR` names a directory with the binary and GGUF. The
  gateway never downloads or builds them. The Hugging Face files load offline from
  the pinned cache.
- **Startup.** `load()` compares the binary, the GGUF and the three speaker files with the
  hashes above.
  Hashing the 2.5 GB GGUF took 1 to 5 s here. A mismatch is a `LOAD_ERROR`.

## 4. Runtime design

**Recommendation: a new engine in the existing worker, with one native child per
chunk.**

| Option | For | Against |
| --- | --- | --- |
| **A. Engine in the worker, `speech asr` per chunk** | Reuses the queue, idle exit and session. Same path as rounds 3 and 4 | Native children need cleanup (below) |
| B. Separate Python environment | Isolates SDK dependencies | A second environment and protocol. The lock check shows no conflict |
| C. Resident `speech` HTTP server | Avoids a model load per chunk, about 0.6 s | A second server, port and lifetime |

`src/core/dots_engine.py` implements `ASREngine` with engine type `dots`. It calls the
SDK's `LongAudioTranscriber` with 300 s chunks, no overlap, a 150 s tail threshold and
automatic speaker counts. A pure validator in `src/adapters/dots_output.py` checks each
native result.

**Dependencies.** Resolving the SDK with its `long-audio` extra against our lock added
one package, `dots-scribe`, and changed no existing version. Rounds 3 and 4 ran it in
that environment. `mypy` and `tach` with the new package are unverified.

**One resident model.** The model exists only while a chunk runs. The worker keeps the
SDK and the small speaker model. The serial queue still runs one job at a time.

**Child processes need a new rule.** `ProcessTransport` sends SIGTERM and then SIGKILL
to the worker alone. In a model-free probe on macOS a native child survived both and
would keep its memory. Signaling a process group from the service is not safe either,
because a crashed worker may already be reaped and the group ID reused.

- **Guard.** The worker starts every external command for a job, the ffmpeg decode and each
  `speech` call, through a small guard process. One ownership pipe belongs to each call. Its
  only write end is in the worker, and the guard holds the read end. At EOF the guard kills
  the command and reaps it. The command is the guard's own unreaped child, so its process ID
  cannot have been reused. A dead worker closes the pipe. To end a stuck call, the engine
  closes it and waits for the guard to exit.
- **Proof of disposal.** Worker, guard and command hold the write end of a lifetime
  pipe. `ProcessTransport.close` waits for its EOF after reaping the worker. Without EOF,
  disposal fails and keeps ownership, as today. No replacement starts earlier.
- **Service death.** The current worker does not notice when the service dies, and with
  an idle timeout of zero it would stay. A `dots` worker watches its parent process and
  exits, which triggers the guard.
- **Guard death.** The job fails and the worker exits. The guard also gives each command an
  OS alarm that survives `exec`, 60 s after the limit of that call. It ends a stuck command
  without a guard. Until then the command holds the lifetime pipe, disposal fails and no
  replacement starts. This double failure can block every resident model for up to 21
  minutes.
- Children inherit these two descriptors only, so result EOF stays valid.

Model-free probes used a command that ignores SIGTERM in place of `speech`. After SIGTERM or
SIGKILL of the worker, the parent saw EOF within 0.7 s and no process was left. After SIGKILL
of the service all three were gone. Closing the ownership pipe ended a stuck command while the
caller went on. After SIGKILL of the guard, the alarm ended the command and EOF followed. The
probes do not use the real transport. Stage 1 must prove the same there.

**Audio lifetime.** On cancellation or a model switch the service deletes the upload
directory before inference stops. dots reads files across many chunks, so it cannot use
that directory.

- The transport creates one private scratch directory per worker and removes it only
  after the lifetime EOF.
- The engine first decodes the upload into a job directory there. The SDK's temporary
  files go to the same place. The engine removes the job directory when the job ends.
- If the upload is already gone, the job fails and nobody is waiting for it.
- After SIGKILL of the service the scratch directory stays, as uploads do today.

**Deadlines.**

- *Job:* 60 minutes per audio hour, at least 10 minutes. The slowest meeting took 18.5
  minutes per audio hour, and a busy Splash slowed another by 2.42. That product, about
  45 minutes, is an estimate, and 30 minutes would not cover it.
- The clock starts when the worker takes the job, so queue time is extra. The engine checks one
  absolute deadline before decoding, before each native call, before speaker matching and
  before it returns. A late result is an error, never a success. Speaker matching and process
  start took 10 to 17 s in round 4.
- *Native call:* 1,200 s or the time left for the job, whichever is shorter. On expiry
  the engine closes the ownership pipe and the job fails. The worker and queued jobs continue.
- *Backstop:* an OS alarm 60 s after the job deadline, as MOSS has, for a hang outside an
  external command. It ends the worker, and queued jobs fail. No job runs longer than its
  deadline plus 60 s.

**Other cases.** Cancellation releases the waiter, not the inference, as for every engine.
Idle exit happens only between jobs, when no child exists.

## 5. Request contract

Explicit selection only, like MOSS. Passthrough never selects it, and `main.py` rejects it
as the startup model. `GET /v1/models` lists it with `configured` and `requestable` false
and a reason while `DOTS_SCRIBE_DIR` is unset.

| Input | Result |
| --- | --- |
| `language` other than `zh`, `zh-cn`, `zh_cn`, `cn`, `chinese` | 400 before enqueue |
| `response_format` other than `json`, `verbose_json`, `text`, `txt` | 400 before enqueue |
| `DOTS_SCRIBE_DIR` not set | 400 before enqueue |
| Unreadable audio | 400 before enqueue |
| Longer than the limit | 422 before enqueue |
| Incomplete, untimed, empty, unordered or out-of-range output | 422, no partial text |
| Hash mismatch, native crash or timeout, worker death | 500, logged |
| Queue full, or worker switched | 503, as today |

- **Limit: 2,240 s (37 min 20 s)**, the longest recording with a human reference. A
  51-minute interview finished whole in round 3 but was never scored. See section 10.
- **Whole file.** The caller must not split a recording. Labels hold for one upload.
- **Decoding.** The engine decodes to mono 16 kHz PCM16 WAV with the round 3 ffmpeg
  options. The CLI reads only WAV.
- **No subtitles in the first version.** Segments can last 146 s, with a 21.3 s median on
  one interview, so SRT or VTT cues would be unusable. Support would be a separate change.

## 6. Response mapping

`text`, `segments`, `duration` and `language` use the existing allowlist. Segments are
ordered by start and may overlap. SDK speaker `n` becomes `Speaker n`, the Paraformer
form. Plain text renders `[Speaker 0]: ...`. `model` is `dots-scribe-mini`. No field is
added.

**PureSubs** stores `paraformer` in job and channel settings and hard-codes it for
podcasts. It must send the new alias, `language=zh`, one whole file and a client timeout
above the job deadline plus 60 s and queue time. dots returned 1.3 segments per speaker turn on eight meetings and
Paraformer 5.9, or 5.0 without the meeting where it found one speaker. PureSubs can check
whether it still needs to merge segments. That is a brief for the PureSubs project.

## 7. Files touched in stage 1

`model_registry.py` (alias, revision, limit), `execution.py` (validation), `factory.py`,
`config.py`, `main.py` (startup rejection), `routes.py` (model discovery),
`transcription.py` (duration check beyond MOSS), `model_worker.py` (parent watch,
backstop), `transport.py` (lifetime pipe, scratch directory), the two new modules and the
guard, `pyproject.toml`, `uv.lock`, the adapter allowlist in the fitness tests,
`scripts/upstream_ab.py` and `test_model_dependencies_doc.py` (a new engine type),
`MODELS.md` and the dependency page. The radius is Trunk and Structure is touched.

## 8. Verification

**Model-free, with each guard shown to fail when removed**

- Request table above, passthrough and startup rejection, both alias and model ID.
- Validator: missing times, empty list, reversed or late start, overrun, bad speaker.
- Lifetime with a fake native binary: close during a chunk, child that ignores SIGTERM,
  child crash, both deadlines, worker SIGKILL during decoding and during a chunk, service
  SIGKILL, guard SIGKILL with a hung child, idle exit, switch to another model and back. No
  process may remain. A job that passes its deadline during speaker matching must fail.
- Cancellation and a model switch between two chunks: the job still reads its files, and
  no scratch audio remains after disposal.
- Wrong hash and missing files. Discovery with and without `DOTS_SCRIBE_DIR`.

**Stage 1, minimal real run before merge.** On an isolated instance: R8008_M8013 and
R8007_M8011 equal the round 4 output, one cancellation and one worker SIGKILL during a
chunk leave no process or file, and memory returns after idle exit.

**Stage 2, isolated instance on the Mac, then the live service with approval**

1. Send the eight MP3 files. Decoded PCM hashes, text, times and speakers must equal the
   round 4 output. Any difference stops acceptance.
2. No meeting fails. The peak process tree is at most 4 GiB.
3. V3, V4 and V5 follow the limit chosen in section 10.
4. Soak: 20 requests in a row, mixed with Qwen and MOSS switches and three forced worker
   kills. No leftover process, port, file or memory growth.
5. One request while Splash generates.
6. Repeat the short-interjection check of round 4 on the HTTP output and review misses.

**Rollback.** Stage 1 and 2: stop sending the alias, or unset `DOTS_SCRIBE_DIR`. Stage 3:
revert the retirement commit and restart. Stored transcripts keep their labels.

## 9. Stage 3, reference only: retiring Paraformer

No retirement is planned. This section records what one would involve.

Follow the existing pattern. Remove the entry from `_REGISTRY` and add the alias and its
model ID to `_RETIRED_MODELS`. The registry is searched first, so the second step alone has
no effect. Requests then fail with 400 before submission, and startup fails with
`ValueError`. Test the alias, the full ID, startup and discovery.

| Dependency | Stage 3 |
| --- | --- |
| Alias `paraformer`, its model ID, the retirement message | Rejected. The message names `dots-scribe-mini` and `qwen3-asr` |
| Startup default (`ENGINE_TYPE=funasr`, `FUNASR_MODEL_ID`) and passthrough | Change to `mlx` and `qwen3-asr`. Passthrough then has no speaker labels |
| `funasr_engine.py`, its tests, FunASR 1.4.29 in the lock | Stay. Reachable only for custom paths. Removal is a later owner decision |
| FunASR patches | No local CIF or `distribute_spk` patch exists. The regression tests stay |
| Custom FunASR paths through `ALLOW_CUSTOM_MODELS` | Unchanged. Off by default, and still able to load the engine when on |
| Tests that use `paraformer` as the ordinary alias | Move to `qwen3-asr`. Assertions stay as strong |
| `examples/`, README, `docs/api.md`, `docs/operations.md`, API descriptions | Use `dots-scribe-mini` for Mandarin speakers |
| `MODELS.md` | Entry moves to Retired Profiles, in that change only |
| Dependency page, `model-manifest.json` | The four ModelScope rows move from "Models in use" to a watch list. The manifest stays |
| `upstream_ab.py`, its table test, the monthly check, the Dependabot hold | Keep watching FunASR and the four models. The test must compare models in use and the watch list separately |
| Benchmarks, upgrade records, cached weights | Stay |
| PureSubs stored alias and hard-coded value | Must change first. Old rows keep their text |

**Gap to settle before stage 3.** Paraformer has no duration limit. After it goes, Mandarin
with speakers has no engine above the dots limit. Subtitles are not a reason to keep it.

### Re-evaluating or re-adopting Paraformer

- **Retest when** FunASR or CAM++ announces better handling of overlapping speech or of
  far-field speaker counts, or a new SEACO or CAM++ checkpoint appears.
- **Compare on** the eight AliMeeting recordings, with the MP3 inputs, scorer and hashes of
  [round 3](2026-12-27-dots-moss-paraformer-round3.md) and
  [round 4](2026-12-28-moss-dots-mandarin-round4.md).
- **Numbers to beat, dots:** cpCER 16.87%, CER 21.08%, 24 omissions, no lost meeting.
  Paraformer 1.4.29 had 52.73%, 28.45% and 88.
- **Its advantages to remember:** speed, about 4 minutes per audio hour against 10, and
  short interjections without overlap, 95.6% found against 92.4%.
- **To re-adopt,** it must first beat dots offline on pooled cpCER and omissions and lose no
  meeting. Its peak was 12.14 GiB, so the owner sets a memory limit first. Next, an isolated
  candidate build restores the registry entry, and its HTTP output must equal its own offline
  run. The owner then decides whether to merge the reverted retirement.

## 10. Decisions needed if work resumes

1. A new ADR for the exceptions in section 2, with the exit condition and review date.
2. Duration limit: 2,240 s, or 3,070 s to cover the 51-minute interview on completion
   evidence alone.
3. Whether to retire Paraformer at all, and what happens to recordings above the limit.
