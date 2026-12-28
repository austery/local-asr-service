---
specId: SPEC-018
title: dots.scribe-mini for Mandarin multi-speaker audio, and Paraformer retirement
status: Draft (awaiting owner approval)
priority: P1
creationDate: 2026-12-28
relatedSpecs:
  - ADR-002
  - SPEC-010
  - SPEC-015
  - SPEC-016
  - SPEC-017
---

# SPEC-018: dots.scribe-mini for Mandarin multi-speaker audio

## 1. Decision and stages

The owner decided on 2026-12-28 that dots.scribe-mini Q8 replaces Paraformer for
Mandarin with several speakers, and that its longer run time is acceptable.
Qwen3-ASR stays for one speaker and MOSS for English with several. The evidence is
[round 4](2026-12-28-moss-dots-mandarin-round4.md): 16.87% pooled cpCER against
52.73% on eight meetings, 24 omissions against 88, and a 3.32 GiB peak.

| Stage | Change | Gate |
| --- | --- | --- |
| 1 | Add the opt-in alias `dots-scribe-mini`. Paraformer and all defaults stay | Model-free tests, review |
| 2 | Accept it over HTTP on the Mac (section 8) | Owner accepts the result |
| 3 | Retire the `paraformer` alias (section 9) | Stage 2 passed, PureSubs moved, section 9 gaps settled |

Mandarin with several speakers always has a working engine. Merging and deploying
each stage needs the owner. This document changes no code.

## 2. Boundary exceptions

[ADR-002](ADR-002-Lightweight-Local-Speech-Gateway-Boundary.md) needs an
owner-approved amendment before stage 1 merges. The
[impact map](agents/impact-radius.md) treats these points as owner decisions.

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
| `pyannote/speaker-diarization-community-1`, PLDA (CC-BY-4.0) | `3533c8cf8e369892e6b79ff1bf80f7b0286a54ee` |

- **Build.** A script checks out both commits and runs CMake in Release mode for the
  `speech-cli` target. `GGML_NATIVE` is on, so the binary targets this Mac and a
  rebuild need not match byte for byte. A new binary needs a new pin, the upstream
  `tm2s-constraint-check` and the two-chunk check from round 4.
- **Install.** `DOTS_SCRIBE_DIR` names a directory with the binary and GGUF. The
  gateway never downloads or builds them. The Hugging Face files load offline from
  the pinned cache.
- **Startup.** `load()` compares the binary and all weight hashes with the pins.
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
to the worker alone. In a model-free probe on macOS the native child survived both and
would keep its memory. With the worker in its own process group, signaling the group
ended both.

- For engine type `dots` the worker calls `setpgid(0, 0)` before it starts a child.
- The worker and its children hold the write end of a lifetime pipe. The parent reads
  EOF only when all of them are gone.
- `ProcessTransport.close` signals the group only while that pipe is open. A live member
  keeps the group ID reserved, so the signal cannot reach another process. This matters
  when the worker crashed, because `is_alive` may already have reaped it.
- Disposal then waits for EOF. Without it, disposal fails and keeps ownership, as today.
- Children inherit the lifetime pipe and no queue descriptor, so result EOF stays valid.
- The pipe is a design from this review. Stage 1 must prove it. The probe covered only
  the group signal.
- If the service itself is killed with SIGKILL, a running child can live until its
  chunk ends. This remains a known limit.

**Other lifetime cases.**

- *Cancellation* releases the waiter, not the inference, as for every engine.
- *Idle exit* happens only between jobs, when no child exists.
- *A crashed or stuck child* fails the job. The engine kills it after 1,200 s and the
  worker survives.
- *Job deadline.* 60 minutes per audio hour, at least 10 minutes. The slowest meeting
  took 18.5 minutes per audio hour, and a busy Splash slowed another by 2.42, so 30
  minutes would not cover both. That product, about 45 minutes, is an estimate.
- *Temporary audio.* The SDK writes chunk files to the temporary directory, and a
  killed worker cannot delete them. The engine must place them in the request's upload
  directory, which the service removes in `finally`.

## 5. Request contract

Explicit selection only, like MOSS. Passthrough never selects it, and it cannot be the
startup model.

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
- **Decoding.** The engine first decodes the upload to mono 16 kHz PCM16 WAV with the
  round 3 ffmpeg options. The CLI reads only WAV.
- **No subtitles at first.** Segments can last 146 s, with a 21.5 s median on one
  interview, so SRT or VTT cues would be unusable.

## 6. Response mapping

`text`, `segments`, `duration` and `language` use the existing allowlist. Segments are
ordered by start and may overlap. SDK speaker `n` becomes `Speaker n`, the Paraformer
form. Plain text renders `[Speaker 0]: ...`. `model` is `dots-scribe-mini`. No field is
added.

**PureSubs** stores `paraformer` in job and channel settings and hard-codes it for
podcasts. It must send the new alias, `language=zh`, one whole file and a client timeout
above the job deadline. That is a brief for the PureSubs project.

## 7. Files touched in stage 1

`model_registry.py` (alias, revision, limit), `execution.py` (validation), `factory.py`,
`config.py`, `transcription.py` (duration check beyond MOSS), `model_worker.py` (process
group, deadline), `transport.py` (group disposal), the two new modules,
`pyproject.toml`, `uv.lock`, the adapter allowlist in the fitness tests, `MODELS.md` and
the dependency page. The radius is Trunk and Structure is touched.

## 8. Verification

**Model-free, with each guard shown to fail when removed**

- Request table above, passthrough and startup rejection, both alias and model ID.
- Validator: missing times, empty list, reversed or late start, overrun, bad speaker.
- Lifetime with a fake native binary: close during a chunk, child that ignores SIGTERM,
  child crash, timeout, worker SIGKILL, idle exit, switch to another model and back. No
  process and no temporary audio may remain.
- Wrong hash and missing files.

**Stage 2, isolated instance on the Mac, then the live service with approval**

1. Send the eight MP3 files. Decoded PCM hashes, text, times and speakers must equal the
   round 4 output. Any difference stops acceptance.
2. No meeting fails. The peak process tree is at most 4 GiB.
3. V3, V4 and V5 follow the limit chosen in section 10.
4. Soak: 20 requests in a row, mixed with Qwen and MOSS switches and three forced worker
   kills. No leftover process, port, file or memory growth.
5. One request while Splash generates.
6. The owner listens to the prepared clips.

**Rollback.** Stage 1 and 2: stop sending the alias, or unset `DOTS_SCRIBE_DIR`. Stage 3:
revert the retirement commit and restart. Stored transcripts keep their labels.

## 9. Stage 3: retire Paraformer

Follow the existing pattern: add the alias and its model ID to `_RETIRED_MODELS`, so both
fail with 400 before submission and at startup.

| Dependency | Stage 3 |
| --- | --- |
| Alias `paraformer`, its model ID, the retirement message | Rejected. The message names `dots-scribe-mini` and `qwen3-asr` |
| Startup default (`ENGINE_TYPE=funasr`, `FUNASR_MODEL_ID`) and passthrough | Change to `mlx` and `qwen3-asr`. Passthrough then has no speaker labels |
| `funasr_engine.py`, its tests, FunASR 1.4.29 in the lock | Stay, unreachable by request. Removal is a later owner decision |
| FunASR patches | No local CIF or `distribute_spk` patch exists. The regression tests stay |
| Other FunASR model paths through `ALLOW_CUSTOM_MODELS` | Unchanged, off by default |
| Tests that use `paraformer` as the ordinary alias | Move to `qwen3-asr`. Assertions stay as strong |
| `examples/`, README, `docs/api.md`, `docs/operations.md`, API descriptions | Use `dots-scribe-mini` for Mandarin speakers |
| `MODELS.md` | Entry moves to Retired Profiles, in that change only |
| Dependency page, `model-manifest.json` | The four ModelScope rows leave "Models in use". The manifest stays |
| Monthly upstream check and Dependabot hold | Keep watching FunASR and the four models, reported as re-evaluation input |
| Benchmarks, upgrade records, cached weights | Stay |
| PureSubs stored alias and hard-coded value | Must change first. Old rows keep their text |

**Gaps to settle before stage 3.** Paraformer has no duration limit and renders SRT and
VTT. After it goes, Mandarin with speakers has neither beyond the dots limits.

### Re-evaluating or re-adopting Paraformer

- **Retest when** FunASR or CAM++ announces better handling of overlapping speech or of
  far-field speaker counts, or a new SEACO or CAM++ checkpoint appears.
- **Compare on** the eight AliMeeting recordings, with the MP3 inputs, scorer and hashes of
  [round 3](2026-12-27-dots-moss-paraformer-round3.md) and
  [round 4](2026-12-28-moss-dots-mandarin-round4.md).
- **Numbers to beat, dots:** cpCER 16.87%, CER 21.08%, 24 omissions, no lost meeting.
  Paraformer 1.4.29 had 52.73%, 28.45% and 88. It took 4 minutes per audio hour.
- **To re-adopt,** revert the retirement commit, run stage 2 for Paraformer and get the
  owner's approval.

## 10. Open owner decisions

1. Approve the ADR-002 amendment in section 2, with its exit condition and review date.
2. Duration limit: 2,240 s, or 3,070 s to cover the 51-minute interview on completion
   evidence alone. Recommended: 2,240 s for stage 1, then decide after stage 2.
3. Subtitles: none, or a later change that splits long segments.
4. Recordings above the limit after stage 3: reject them, or delay stage 3.
