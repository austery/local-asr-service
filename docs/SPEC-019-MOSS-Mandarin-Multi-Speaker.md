---
specId: SPEC-019
title: MOSS for Mandarin multi-speaker audio
status: Approved 2026-12-28, acceptance rule changed 2026-12-29. Part 1 passed. In part 2 V5 did not finish beside Splash. Merged and in service since 2026-12-29 (PR 153)
priority: P1
creationDate: 2026-12-28
relatedSpecs:
  - ADR-002
  - ADR-004
  - SPEC-016
  - SPEC-018
---

# SPEC-019: MOSS for Mandarin multi-speaker audio

## 1. Goal

Let the existing `moss-transcribe-diarize` alias accept Mandarin recordings with several
speakers. MOSS already serves English. [Round 4](2026-12-28-moss-dots-mandarin-round4.md)
gives the evidence: 15.84% pooled cpCER on seven meetings against 49.32% for Paraformer. One
listener also compared three interviews without a reference: MOSS came first on two, one of
them only sampled, and the third showed no essential difference.

- **English does not change** in any way (section 6).
- **Paraformer stays** in service and stays the default. Its future is a separate owner
  decision after live acceptance.
- Qwen3-ASR stays for one speaker. No model, weight or package changes.

The owner approved this design on 2026-12-28. Merging and deploying each need the owner again.

## 2. What changes

These are the one-pass rules. See [SPEC-020](SPEC-020-MOSS-Long-Recordings.md) for the
total limits, the split path and its deadline.

One policy per language replaces the fixed English values. Anything not listed is shared.

| Item | `en`, unchanged | `zh`, new |
| --- | --- | --- |
| Accepted `language` | `en`, `en-us`, `en_us`, `eng`, `english` | `zh`, `zh-cn`, `zh_cn`, `cn`, `chinese` |
| Prompt | Fixed English prompt | Our round 4 prompt (section 3) |
| One-pass limit | 1,800 s | 3,100 s |
| Inference deadline | 900 s | 60 min per audio hour, at least 900 s |
| MLX cache limit | None | 1 GiB during the job |
| Start order | Strict | A step back of at most 0.5 s is sorted |
| Uncovered tail | At most 30 s | Over 15 s triggers decoded duration and audio level checks, then one confirmation run if needed |
| `language` in JSON | `en` | `zh` |

`auto` and other languages still fail with 400. Text responses keep returning the `language`
value the caller sent, and SRT has none, as today for English. The alias, model ID and response fields stay,
so no stored name changes.

**Files:** `model_registry.py`, `execution.py`, `transcription.py`, `mlx_engine.py`,
`moss_output.py`, `model_worker.py`, `routes.py` (descriptions), `MODELS.md`, `docs/api.md`, README and tests.
Radius is Trunk and Structure is touched.

## 3. Design

- **Prompt.** Our own Mandarin prompt from round 4, copied exactly and covered by a test. The
  first version of this change used `DEFAULT_PROMPT` from the
  [official repository](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize/blob/79c675f/moss_transcribe_diarize/inference_utils.py).
  With it the model ended V5 early (section 4). Accuracy does not separate them: on the seven
  meetings that finished over HTTP with both, the mean cpCER is 15.01% with the official prompt and
  14.95% with ours.
- **Cache limit.** The engine calls `mx.set_cache_limit` before a `zh` job, and in `finally`
  clears the cache and restores the previous value. The experiment set the limit before the
  model loaded, so acceptance must confirm the same peak when it is set later. This is a public
  MLX call and needs no upstream patch. It cut the V5 peak from 17.45 to 10.54 GiB with identical
  output and 9.2% more time.
- **Memory.** Five limited runs fit 5.06 GiB plus 0.082 GiB per 1,000 tokens. A 3,100 s
  recording that also reaches the output cap would need about 11.1 GiB. That is an estimate.
  V5 later peaked at 11.84 GiB over HTTP, with the gateway process included.
  A 16 GB Mac would have little room left, and this proposal does not claim to support one.
- **One-pass limit.** 3,100 s covers the longest recording tested, V5 at 3,069 s. The longest
  one with a human reference is 2,240 s. A 45-minute limit would exclude V4 and V5, the
  owner's usual material.
- **Deadline.** The present 900 s alarm would kill V5, which needed 904 s without the cache
  limit and 988 s with it. The densest meeting took 28 minutes per audio hour with the limit,
  and a busy Splash slowed MOSS by 1.85. The product, about 52 minutes, is an estimate.
- **Passing the duration.** Today `ExecutionPlan.validate_audio` probes the duration and
  discards it, so the worker cannot scale its alarm. It will return the value.
  `finish_cleanup` returns nothing, so `TranscriptionService.submit` captures the value inside the
  protected coroutine. Cancellation still waits for the probe. The service adds one key,
  `duration_seconds`, to `WorkerJob.params`. For `zh`, a missing or invalid value fails the job.
  English within one pass still needs no duration for its 900 s alarm.
- **Order tolerance.** The validator rejected 2 of 11 Mandarin runs for a start 0.04 s early.
  Other runs reached 0.14 s. The order of steps matters: first check the raw text against the
  segments in their original order. Then check each start against the latest one before it, so that
  small steps cannot add up. Then sort by start with a stable sort and build the text. Wording is never edited. Times change only by the existing clamp of
  an end up to 0.25 s past the audio.
- **Tail.** The longest uncovered tail in the original 16 Mandarin runs was 9.2 s. The 15 s
  limit caught early stops, but also rejected a finished podcast with 20 s of digital silence
  and a finished podcast with about 113 s of closing music. Runs with different starts ended
  within 0.01 s on both recordings. For the music case, a run starting 180 s before the last
  word ended within 0.04 s.
  - First validate tokens, segments, labels, raw text and order. If more than 15 s remains,
    decode from 180 s before the covered end (or from the start) to the end of the audio.
    Use an accurate ffmpeg cut and write a mono 16 kHz signed 16-bit WAV in the request's
    temporary directory. Before checking audio level, reject if the decoded end on the
    recording timeline is more than 2 s short of the probed duration. Containers can round
    and pad slightly. Finished private recordings differed by well under 0.1 s.
    Then accept if the last sample at about −60 dBFS or above is at most 15 s
    after the covered end. This threshold filters out low-level noise.
  - For a longer audible tail, run MOSS once on that clip if that tail is at most 600 s
    and the clip starts at least 30 s into the recording, so the first covered end is at 210 s
    or later. The model is deterministic, and on almost the same input it would repeat an early
    stop and confirm itself. MOSS encodes audio in 30 s windows, so the clip drops at least one. Both passes use the same prompt, options, cache limit and job deadline.
    Validate the clip output with every rule except the tail rule. Accept if its covered end
    on the recording timeline is within 2 s of the first in either direction.
  - Both paths return the original result. The confirmation supplies only an end time.
    Logs record the decision and times without transcript text.

## 4. Failure behavior

**A transcript found to be incomplete is never returned.** Each case fails the whole request.

| Case | Status |
| --- | --- |
| Language, format or unreadable audio | 400 before enqueue |
| Longer than the limit | 422 before enqueue |
| Output reaches 32,768 tokens | 422 |
| Audible tail over 15 s, and one of these: it is over 600 s, the covered end is before 210 s, the confirmation fails validation, or its end differs by more than 2 s | 422 with the original tail message |
| Audio tail decode fails, or the decoded end is more than 2 s short of the probed duration | 422 with the original tail message |
| The model raises an error in either run | 500 |
| No segment markers, as [upstream issue 61](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize/issues/61) reports after near-silence | 422 |
| A larger step back in time, a bad label, empty text, text and segments that disagree | 422 |
| Deadline reached | The worker exits. The timed-out request returns 504 without `Retry-After`. Queued requests return 503 with `Retry-After: 5`. |

- **Dense speech.** The densest meeting used 29,465 tokens in 31 minutes and would reach the
  cap at about 34. V5's density would reach it at about 63.
- **Early stop.** Upstream users report MOSS ending near 16,384 tokens on long recordings
  ([issue 26](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize/issues/26)), and a maintainer
  announced a fix for the next version. With the official prompt V5 ended after 16,385 tokens at
  2,391 of 3,069 s, and the gateway returned 422. The same MP3 through the same gateway code with
  only our prompt gave 26,338 tokens and covered 3,068 s. This is not a fixed cap: seven other
  runs with the official prompt passed 16,384 tokens
  ([counts](2026-12-28-moss-dots-mandarin-round4.md#prompt-and-early-stop)).
- **Loop.** With our prompt R8003_M8001 failed instead: from 1,096 s one character repeated about
  22,900 times until the token cap. The same MP3 failed at the same place twice
  ([numbers](2026-12-28-moss-dots-mandarin-round4.md#prompt-and-early-stop)). The same audio decoded
  by ffmpeg finished and equaled the round 4 output. The two decoded inputs differ in 0.04% of
  the samples, by one 16-bit step each.
- **No setting here removes the defect.** Each prompt failed on one of the eleven recordings, and
  not on the same one. The explicit 422 and the resubmission to `paraformer` are part of the
  design, not an exception. Each job logs output tokens, whether
  the cap was reached, the covered end and the duration, without text.
- **What is not caught.** A stop with up to 15 s of speech left passes. Speech missed in the
  middle also passes. The check can accept a stop that both runs repeat, for example when speech
  resumes after a long musical break. The sample threshold can treat very quiet speech as silence.
  A loop that ends by itself with valid segments would pass too. A check of the ten accepted
  outputs for long repeats found none.

**Fallback above the limit or after a 422**

| Option | Assessment |
| --- | --- |
| **(a) Reject with a clear error, and the caller resubmits to `paraformer`** | **Recommended.** One explicit model per request, as in SPEC-017. Paraformer has no duration limit |
| (b) The gateway switches to Paraformer by itself | Hides which model answered and holds the queue for two jobs |
| (c) Chunks with speaker matching | Ruled out here. ADR-002 excludes speaker reconciliation across chunks. Others do run MOSS in short windows on 16 GB Macs, by their own reports |

**Resubmitting must not hurt other jobs.** Selecting `paraformer` switches the worker, and a
switch fails every job still pending on MOSS with 503, English ones included. The gateway already
behaves this way. The caller therefore resubmits only when it has no other local job in flight.
PureSubs is the only caller and must send local jobs one at a time or grouped by model.

Earlier text must never be placed in the prompt. Another project reports silently lost
sentences from that.

## 5. Boundary and callers

**ADR-002** limits MOSS to English and 30 minutes. [ADR-004](ADR-004-MOSS-Mandarin-Multi-Speaker.md)
supersedes that limit. It adds Mandarin with the limits above and keeps the English limits. No new engine, dependency or speaker logic is
added, so the other rules of ADR-002 hold.

**PureSubs brief**, for its own project:

- Send `moss-transcribe-diarize` with `language=zh` for Mandarin with two or more speakers.
- This one-pass design used a 3,100 s total. See [SPEC-020](SPEC-020-MOSS-Long-Recordings.md)
  for the current PureSubs handoff. The 29-minute split stays for English. V5 as a
  64 kbit/s MP3 is about 23.4 MiB, just under the present 24 MiB split.
- Allow the deadline plus queue time. Do not retry a 422 unchanged. Resubmit to `paraformer`
  once no other local job is in flight.
- Speaker labels are `S01`, `S02`, not `Speaker 0`.
- **Lossless input is an option to test.** MP3 raised cpWER on one English meeting from 9.28%
  to 19.78% and cpCER on one Mandarin meeting from 14.53% to 16.62%. FLAC is already accepted.

## 6. Verification

**Model-free, with each guard shown to fail when removed**

- Both policies: languages, limits at the boundary, prompt text, deadline from duration.
- The cache limit is set for `zh`, restored after success, failure and rejection, and never
  touched for `en`.
- The probed duration reaches the worker's alarm through the real job path.
- A request cancelled during the probe waits for the probe, removes its upload and frees its slot.
  It starts no worker and enqueues nothing, as today.
- Every row of the failure table, a step back of 0.5 s and just over it, and a real alarm.
  Sorting preserves which text belongs to each speaker.
- WAV fixtures cover digital silence, quiet noise, and the audible limit of 15 s and one
  sample over it. Stubbed generation covers both sides of the 2 s agreement limit, the 600 s
  audible tail limit, and the 210 s limit for a distinct start.
- A Xing MP3 and a WebM/Opus file cut to two thirds of their bytes are rejected before
  audio level can accept them. The WebM case uses a stubbed decode if libopus is unavailable.
  The uncut MP3 with a silent ending passes. Stubbed clips cover the exact 2 s shortfall,
  both sides of it, and a decoded end past the probed duration.
- A failed first validation never decodes or confirms. A second validation failure keeps the
  original 422 message. The result stays identical in JSON, text, SRT and WebVTT even when
  the confirmation has different text or speakers.
- Tests check the exact clip start, one confirmation with identical generation options, one
  worker alarm, clip cleanup, cache restoration, and logs without transcript text.

**English unchanged**

- The existing MOSS tests pass without edits, except for tests that reject `zh`.
- A test records the full upstream call for `en`: prompt, budget, temperature, step size, no
  cache-limit call and a 900 s alarm.
- English makes one generation call and skips the tail decode, including on a tail rejection.
- Every English language alias with JSON, text and SRT returns the same body as before.
- One worker serves `en`, then `zh`, then `en`. Both English results are equal, and the cache limit
  is back to its first value.
- One real run of ES2004a from the original WAV over HTTP equals the saved output.

**HTTP acceptance on an isolated instance, then live with approval**

**Tail change, 2026-12-30, commit `7274935`, Splash not running: passed.**

| Case | Result | Time | Peak |
| --- | --- | ---: | ---: |
| Finished podcast with 20 s of digital silence, last 27 minutes | 200 by the audio level. The transcript equals the saved raw output | 342 s | 7.73 GiB |
| Finished podcast with about 113 s of closing music, last 28 minutes | 200 by confirmation. Both runs end within 0.04 s. The transcript equals the saved raw output | 218 s, 15 s of it for the confirmation | 7.50 GiB |
| R8009_M8018-excerpt | 200, equal to main | 30 s | |
| Speech that goes on: V5 cut to 2,900 s, with a claimed end at 2,391 s | Rejected. The second run went on to 2,900 s | 112 s with loading | |

The first three ran over HTTP. The last one called the confirmation directly, because the real early stop
of V5 leaves 678 s and is rejected without a second run.

Part 1: eleven recordings, V3 to V5 and the eight meetings, with Splash not generating. Part 2: V5
and the densest meeting, R8007_M8010, while Splash generates. The owner reduced part 2 from eleven
recordings to these two on 2026-12-29. It covers memory, the deadline and equal output under load.
It does not repeat the other nine recordings or the failure cases under load.

1. **A recording may fail, but it must fail with an explicit error and be recoverable with
   `paraformer`.** The owner decided this on 2026-12-29. Before, any 422 or 500 blocked acceptance.
   The reason: MOSS can end early or loop on a long recording, no setting we tested prevents both,
   and the gateway rejected every such case.
2. Text, times and speakers are the same in both states. R8009_M8019, R8007_M8011 and V3 also equal
   the saved round 4 output, made with the same prompt, after the same sort.
3. On each meeting cpCER is lower than Paraformer's saved score.
4. Peak process tree is at most 14 GiB, available memory stays above 6 GiB, every job ends inside
   its deadline, and memory returns after idle exit.
5. Expected failures are separate cases: one file over the limit, one cancelled request, one worker
   kill. The next request works after each.
6. A Mandarin 422 and its resubmission, first alone, then with an English job pending. The second
   case must show that the caller waits.
7. The owner reviews one new interview.

**Part 1, 2026-12-28, Splash not running, commit `3986b31` with the official prompt: failed.**
Ten of the eleven recordings returned 200. V5 returned 422 because the model ended early. On the
eight meetings cpCER was below Paraformer's. The three saved outputs and the English one were
equal. Peaks were at most 10.49 GiB, available memory never fell below 22.6 GiB, all jobs met
their deadline, and all nine failure checks passed. The prompt has changed since, so all Mandarin
recordings ran again.

**Part 1 repeated, 2026-12-29, commit `a3b8f4e` with our prompt and Transformers 5.25.0: passed
under the new rule 1.** Ten of the eleven recordings returned 200, V5 included. R8003_M8001 returned
422 because of the loop in section 4. On the seven other meetings cpCER was 4.55% to 28.04%, below
Paraformer's on each. The three saved outputs and the English one were equal. Peaks were at most
10.41 GiB, available memory never fell below 23.6 GiB and all jobs met their deadline. The prompt
gives the same token ids on Transformers 5.16.1 and 5.25.0. The failure cases were not repeated,
because only the prompt and the lock had changed.

`paraformer` transcribed R8003_M8001 in round 3 from the same MP3-decoded audio, with a cpCER of
31.02%. The resubmission itself was tested on 2026-12-28 with a recording over the limit, alone and
after an English job.

**Part 2, Splash generating, 2026-12-29, commit `a3b8f4e`: one of two finished.** Splash held a
22 GiB model and generated during every run. Runs started from 12 GiB available, set before the runs
that count. The first plan, 16.5 GiB, was the idle peak plus the 6 GiB floor.

| Recording | Result | Time, idle time | Peak | Lowest available |
| --- | --- | ---: | ---: | ---: |
| R8007_M8010, 31 min | **Passed.** 200, equal to the idle output | 1,397 s, 845 s | 9.55 GiB | 6.69 GiB |
| V5, 51 min | **Not finished.** The test's 6 GiB floor ended it after 873 s | 991 s idle | 10.11 GiB | 5.37 GiB |

- R8007_M8010 was 1.65 times slower and stayed inside its 1,856 s deadline. Swap did not grow. macOS
  reported memory warnings in 14 of 277 samples, and never the critical level. All Splash requests that
  the test sent succeeded.
- **V5 does not meet rule 4 beside a busy Splash** on the 64 GiB Mac with its usual desktop programs
  open. The floor belongs to the test and the gateway has none, so this does not show that MOSS would
  fail there. Without Splash the same recording left 23.9 GiB available. Splash unloads its model after
  ten idle minutes. Run the longest recordings then.
- Three more attempts, two of V5 and one of R8007_M8010, gave way to jobs on the live service and have
  no result.

**English over 30 minutes, 2026-12-29, one trial outside this change.** With the English limit
raised in a scratch copy, MOSS ended the first 51 minutes of the Hoover interview at 1,941 s, after
16,363 tokens and directly after opening a segment. The gateway logic rejected it. The English limit
stays at 1,800 s.

**Rollback**

1. PureSubs stops sending local jobs. Changing the route earlier could switch the worker and fail
   pending English jobs.
2. Wait until no job is pending, then stop the service.
3. Start the previous commit in its retained environment. The lock does not change. Confirm that
   the running process is the old version: a `language=zh` MOSS request must return 400.
4. Check one English MOSS request and one `paraformer` request.
5. PureSubs routes Mandarin to `paraformer` and resumes.

Stored transcripts keep their labels.

## 7. Owner decisions

Approved on 2026-12-28:

1. This change and ADR-004.
2. The `zh` one-pass limit of 3,100 s, as tested.
3. PureSubs resubmits a failed job to `paraformer`.

Approved on 2026-12-29:

1. Acceptance rule 1 as written in section 6, without repeating the eleven recordings.
2. The reduced part 2.

Open:

- Merging and deployment, each on its own. PureSubs must have the automatic fallback in place
  before it sends Mandarin to MOSS.
- Lossless input from PureSubs. It waits until this change is in use.
- What happens to Paraformer after acceptance. It is the fallback here, so it should not be
  retired while option (a) is in use.
