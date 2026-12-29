# MOSS, dots.scribe-mini and Paraformer on Mandarin, round 4

**MOSS is the recommended engine for Mandarin with several speakers, pending a
gateway change and live acceptance.** Nothing was switched. Paraformer stays in
service until then, and dots.scribe-mini Q8 is a tracked candidate.

The frozen rules first chose dots, because MOSS failed the limits on memory and
speed. Two later results changed the recommendation. A cache limit cut MOSS's peak on
the longest interview from 17.45 to 10.54 GiB with identical output. One listener
compared three interviews without a reference and ranked MOSS first on two, one of them
only sampled. The third showed no essential difference. The speed rule is still missed on
the densest meeting.

[Benchmark index](../BENCHMARKS.md) · [Round 3](2026-12-27-dots-moss-paraformer-round3.md) · [MOSS proposal](SPEC-019-MOSS-Mandarin-Multi-Speaker.md) · [Deferred dots design](SPEC-018-Dots-Scribe-Mandarin-Multi-Speaker.md)

## Question and setup

Should MOSS or dots replace Paraformer for Mandarin recordings with several
speakers? Qwen3-ASR stays for one speaker and MOSS for English with several.

All runs were local on one 64 GiB M4 Pro with macOS 27.3.1 on December 28, 2026,
with no paid calls. MOSS used the round 3 model, MLX Audio 0.6.12, prompts and
options. dots and Paraformer were not rerun for the decision. Their round 3
scores were used. Inputs were the same decoded 64 kbit/s MP3 files. MOSS read
every recording whole. Each unit ran once in a cold process.

## Frozen rules

The plan and scorer were hashed before the first unit. MOSS had to pass all four.

| Rule | MOSS | dots | Result |
| --- | ---: | ---: | --- |
| 1. Pooled cpCER on seven meetings at most 1.0 point above dots | 15.84% | 16.90% | pass |
| 2. V3, V4 and V5 finish whole with a complete timeline | 3 of 3 | | pass |
| 3. Failures and rejections no more than dots, or the excess safely relaxable | 2, both relaxable | 1 | pass |
| 4. Peak at most 16 GiB and at most 20 min per audio hour | 17.45 GiB, 25.5 min | | **fail** |

Paraformer scored 49.32% on the same seven meetings. The pool includes three
MOSS outputs from round 3. Two of the seven outputs, R8009_M8019 and R8007_M8010,
were rejected by the gateway validator because one start went back by 0.04 s.
The rules allowed a relaxed score for a step back of at most 1.0 s. On the five
accepted outputs alone MOSS scored 14.37% and dots 14.90%.

Pooled DER was 8.07% for MOSS, 8.27% for dots and 32.74% for Paraformer.
Omissions were 37, 24 and 87.

## MOSS per file

Time is minutes per hour of audio for a cold process. Memory is the sampled peak
process-tree physical footprint in GiB. V3 to V5 have no reference, so they
support no accuracy claim.

| Recording | MOSS CER | MOSS cpCER | dots cpCER | Paraformer cpCER | MOSS DER | People | MOSS omissions | Time | Memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R8001_M8004 | 31.71% | 28.67% | 26.67% | 46.45% | 13.21% | 4/4 | 17 | 13.8 | 10.62 |
| R8003_M8001 | 17.09% | 13.14% | 13.38% | 31.02% | 8.54% | 4/4 | 3 | 14.5 | 12.97 |
| R8007_M8010 (relaxed) | 32.63% | 24.42% | 27.48% | 104.48% | 15.60% | 4/4 | 14 | 25.5 | 14.25 |
| R8008_M8013 | 18.41% | 16.62% | **failed** | 80.26% | 9.29% | 3/3 | 2 | 13.0 | 12.82 |
| R8009_M8018 | 8.07% | 6.66% | 7.25% | 17.13% | 3.42% | 2/2 | 0 | 14.2 | 10.92 |
| V3 | | | | | | 3 | | 9.2 | 11.86 |
| V4 | | | | | | 2 | | 11.9 | 14.44 |
| V5 | | | | | | 3 | | 17.8 | 17.45 |

Memory exceeded the limit on V5 and speed on R8007_M8010. Lower memory would not
fix the speed. R8007_M8010 also used 29,465 of 32,768 output tokens. Reaching that
cap is a failure. Six of these eight recordings exceed the gateway's 30-minute
MOSS limit.

## MOSS memory

The harness reset the MLX peak counter between audio encoding and generation. A
short clip gave identical text with and without that instrumentation.

| Recording | Prompt and output tokens | Encoding, GiB | Generation, GiB | MLX active peak in generation, GiB |
| --- | ---: | ---: | ---: | ---: |
| R8001_M8004 | 37,539 | 8.25 | 10.62 | 6.18 |
| R8003_M8001 | 46,912 | 8.91 | 12.97 | 7.32 |
| R8007_M8010 | 54,047 | 9.10 | 14.25 | 8.05 |
| R8008_M8013 | 47,038 | 10.44 | 12.82 | 7.32 |
| R8009_M8018 | 38,801 | 8.65 | 10.92 | 6.34 |
| V3 | 41,010 | 10.12 | 11.86 | 6.62 |
| V4 | 53,925 | 12.01 | 14.44 | 8.05 |
| V5 | 67,208 | 13.07 | 17.45 | 9.61 |

Every unit peaked during generation, near its end. Smaller encoding batches alone
are therefore unlikely to lower the peak. We did not test that, or whether buffers
kept from encoding add to it. Over all 11 units the footprint follows 2.73 GiB plus
0.216 GiB per 1,000 prompt and output tokens (R² 0.995). It passes 16 GiB near
61,400 tokens. This fit was made after the runs.

MLX's active memory grew by 0.12 GiB per 1,000 tokens, close to the 0.107 GiB that a
16-bit key-value cache needs. The other half was memory that MLX had freed and kept.
MLX Audio's cache grows every 256 tokens by copying each layer into a larger buffer.
The old buffers are too small to reuse and are cleared only every 256 tokens.

### Cache limit

`mx.set_cache_limit` was set to 1 GiB in the harness, with the same prompt and options.
The pass conditions were fixed first: identical output, at most 14 GiB and at most 10%
more inference time.

| Recording | Peak without, GiB | Peak with, GiB | Text, times, speakers | Inference time | Result |
| --- | ---: | ---: | --- | ---: | --- |
| V5, 51.2 min | 17.45 | 10.54 | identical | +9.2% | pass |
| R8007_M8010, densest | 14.25 | 9.67 | identical | +10.1% | **time missed** |

Splash was in use during the second run, so its time is not a clean measurement. It is
still recorded as a miss. A planned 2 GiB comparison was dropped for the same reason.
Over the five runs with the limit, the peak follows 5.06 GiB plus 0.082 GiB per 1,000
tokens, with a worst residual of 0.2 GiB. Another project,
[speech-swift](https://github.com/soniqo/speech-swift/pull/525), reports the same remedy
for MOSS on MLX.

### Output length

An open [upstream issue](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize/issues/26) describes MOSS ending by itself near 16,384 output tokens on
long recordings. Our 20 earlier runs did not show it. Eleven passed that count, and
every run ended with the end token. The largest uncovered tail was 33 s, on IS1009a,
without reference speech in it. The weight file is the same as upstream's current one. All 20
used our own prompts. A later run with the official one did stop early, see
[below](#prompt-and-early-stop).

### Official prompt

Upstream does ship a Mandarin prompt, as its default. Our reports said it did not. Three
recordings were rerun with it, under the cache limit.

| Recording | Official cpCER | Our cpCER | Official DER | Our DER | People | Validator |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| R8009_M8019 | 9.43% | 9.39% | 2.31% | 2.50% | 2/2 | order, 0.14 s |
| R8007_M8011 | 15.18% | 15.02% | 7.38% | 7.27% | 4/4 | accepted |
| V3 | | | | | 3 | accepted |

Pooled over the two meetings, cpCER was 12.73% with the official prompt and 12.62% with
ours. On V3 the texts differ by 0.2%. The rule fixed beforehand was to use the official
prompt unless it was more than 1.0 point worse, found a wrong number of people where ours
was right, or returned output that no relaxation covers. None applied, so the proposal
first used it. **That recommendation was wrong.** The three recordings were at most 36 minutes
long, and the longest one, V5, was not among them. Apart from this section and the
next one, all MOSS Mandarin scores in this report come from our prompt.

### Prompt and early stop

The first HTTP acceptance run, on the evening of the same day, used the official prompt. V5
ended early and was rejected. One control changed only the prompt: same MP3, same gateway code.

| V5, 3,069 s | Output tokens | Covered until | Request time | Result |
| --- | ---: | ---: | ---: | --- |
| Official prompt | 16,385 | 2,391 s | 587 s | 422, incomplete or unparsed text |
| Our prompt | 26,338 | 3,068 s | 1,066 s | 200 |

The 422 body named incomplete or unparsed text. The end token itself was not logged. The budget
was 32,768 tokens, and the MLX Audio 0.6.12 code leaves its loop only at the budget or at an end
token, so the model must have ended V5 by itself. There is no fixed cap at 16,384. Seven other runs with
the official prompt went past it and finished:

| Recording | Tokens, official, HTTP | Tokens, ours, harness PCM | Covered until, official | Duration |
| --- | ---: | ---: | ---: | ---: |
| R8009_M8018 | 16,869 | 16,904 | 1,651.7 s | 1,654.7 s |
| R8001_M8004 | 16,917 | 16,716 | 1,572.9 s | 1,573.9 s |
| R8009_M8019 | 17,208 | 16,300 | 1,965.4 s | 1,974.0 s |
| R8008_M8013 | 17,545 | 17,363 | 2,235.7 s | 2,239.5 s |
| R8003_M8001 | 19,565 | 19,516 | 2,067.9 s | 2,068.0 s |
| R8007_M8011 | 20,134 | 20,778 | 1,859.0 s | 1,861.6 s |
| R8007_M8010 | 29,549 | 29,465 | 1,853.9 s | 1,856.4 s |

The two token columns come from different paths, and mostly from different decoders, so they do not
compare the prompts. For that, seven meetings finished over HTTP with both prompts and the same
uploaded files, five as MP3 and two as PCM: the mean cpCER is 15.01% with
the official one and 14.95% with ours (the second on Transformers 5.25.0, with the same prompt
token ids). Accuracy gives no reason to prefer either. **The proposal now uses our prompt.** One recording
shows the effect, each prompt ran on it once through the gateway, and the model defect stays. The
raw text of the stopped run was not kept, so what stands at its end is unknown.

**Update, 2026-12-29.** With our prompt and Transformers 5.25.0, V5 finished again, with the same
segments as in the control. R8003_M8001 now failed. It had finished with the official prompt.

| R8003_M8001, 2,068 s, our prompt | Output tokens | Covered until | Request time | Result |
| --- | ---: | ---: | ---: | --- |
| MP3, acceptance | 32,768 (cap) | 1,096 s | 952 s | 422 |
| Same MP3 again | 32,768 (cap) | 1,096 s | 994 s | 422 |
| Same audio as ffmpeg PCM | 19,516 | 2,068 s | 499 s | 200, equal to the output in this report |

In the second run, the only failed one whose raw text was kept, one character repeated 22,940 times
from 1,096 s to the cap. The gateway decodes MP3 with another decoder. For this
recording its samples differ from ffmpeg's in 0.04% of the positions, by one 16-bit step each.
The last two runs used the same code, prompt and package versions, and each ran once. So the prompt is not a cure, and neither is the
decoder: an English interview ended early from a WAV file. [SPEC-019](SPEC-019-MOSS-Mandarin-Multi-Speaker.md#6-verification)
has both acceptance rounds and the English trial.

## Lossless input

| Recording | Input | CER or WER | cpCER or cpWER | DER | People | Validator |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| ES2004a | MP3 | 12.93% | 19.78% | 21.39% | 5/4 | accepted |
| ES2004a | original | 13.86% | 9.28% | 16.28% | 4/4 | accepted |
| R8009_M8019 | MP3 | 13.31% | 9.39% | 2.50% | 2/2 | order, 0.04 s |
| R8009_M8019 | original | 13.54% | 9.11% | 2.24% | 2/2 | order, 0.14 s |
| R8008_M8013 | MP3 | 18.41% | 16.62% | 9.29% | 3/3 | accepted |
| R8008_M8013 | original | 16.29% | 14.53% | 6.58% | 3/3 | accepted |

**The MP3 round trip caused the poor ES2004a result in round 3.** The original WAV,
run with the same worker and versions, gave the same text as on December 2. The
two Mandarin meetings also had a lower cpCER without MP3, but the ordering rejection
stayed. Both R8009_M8019 rows use relaxed scores.

## Coexistence with a local language model

Splash 1.9.2 kept a 35B mixture-of-experts model (4-bit, 22 GiB) generating
without pause while one recording was transcribed.

| Phase | Splash tokens/s | Transcription, s (alone) | Slowdown | Lowest available, GiB |
| --- | ---: | ---: | ---: | ---: |
| Splash alone | 121 | | | 16.0 |
| MOSS, 28.6 min of English | 62 | 622 (336) | 1.85 | 9.5 |
| Splash alone | 124 | | | 19.8 |
| dots, R8007_M8011 | 84 | 916 (379) | 2.42 | 11.1 |
| Splash alone | 125 | | | 16.4 |

All 72 Splash requests succeeded, swap stayed flat and both transcripts equaled
the runs without Splash. dots ran on our own patched build, described below, and
needed 29.5 minutes per audio hour. Each case ran once. Splash grew from 22 to
26 GiB, and longer use was not tested.

## dots with the upstream fix

Round 3 lost R8008_M8013 because one segment ended 0.01 s after its chunk. The
fork's
[12b82bf7](https://github.com/nemoramo/speech.cpp/commit/12b82bf7c4b58b5f62490d011788e8999cf45cb4)
clips ends up to 1 s late and still refuses larger overruns and starts at or after
the audio end. The change touches that rule, its tests and two documents. The old
binary fails on the affected chunk and the new one returns all 52 segments. A
normal chunk is byte-identical on both. An equivalent patch of our own gave the
same output on the two meetings it finished.

All three conditions, frozen before the eight-meeting rerun, passed.

1. No meeting failed as a whole.
2. Peak footprint stayed at or below 4 GiB. The highest was 3.32 GiB.
3. The seven meetings that finished in round 3 were identical in text, times,
   speakers and scores.

| Meeting | CER | cpCER | Paraformer cpCER | DER | People | Omissions | Time | Memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R8008_M8013 | 18.01% | 16.68% | 80.26% | 9.97% | 3/3 | 0 | 8.4 | 3.32 |
| R8007_M8011 | 19.47% | 18.22% | 65.22% | 8.13% | 4/4 | 3 | 12.4 | 3.24 |
| R8009_M8019 | 16.75% | 10.05% | 23.96% | 6.02% | 2/2 | 0 | 6.2 | 3.21 |
| R8009_M8020 | 7.93% | 5.02% | 15.20% | 3.63% | 2/2 | 0 | 7.0 | 3.27 |
| R8009_M8018 | 11.52% | 7.25% | 17.13% | 6.23% | 2/2 | 0 | 8.3 | 3.20 |
| R8007_M8010 | 35.81% | 27.48% | 104.48% | 13.70% | 4/4 | 14 | 18.5 (affected) | 3.25 |
| R8001_M8004 | 30.23% | 26.67% | 46.45% | 9.91% | 4/4 | 6 | 12.6 | 3.24 |
| R8003_M8001 | 17.08% | 13.38% | 31.02% | 7.79% | 4/4 | 1 | 10.4 | 3.22 |

Pooled over eight meetings, cpCER was 16.87% for dots and 52.73% for Paraformer,
CER 21.08% and 28.45%, and omissions 24 and 88. No meeting took over 20 minutes
per audio hour. Splash loaded its model during R8007_M8010, so that time is marked.
On R8008_M8013, which is outside the rule 1 pool because dots lost it in round 3,
MOSS scored 16.62% and dots 16.68%.

## Segments and short interjections, post hoc

These figures come from the saved outputs and enter no rule. A **turn** is a run of
consecutive segments of one speaker in start order.

| Recording | dots segments | Paraformer segments | dots per turn | Paraformer per turn |
| --- | ---: | ---: | ---: | ---: |
| Eight meetings | 3,854 | 6,576 | 1.3 | 5.9 |
| R8009_M8019 | 242 | 730 | 1.6 | 6.5 |
| V3 | 307 | 1,231 | 1.6 | 10.5 |
| V4 | 82 | 1,207 | 1.3 | 20.8 |
| V5 | 774 | 1,415 | 1.8 | 8.2 |

Paraformer found one speaker on R8007_M8010, so that whole meeting counts as one
turn. Without it the meetings give 1.3 and 5.0. dots also returns overlapping
segments, which shortens its turns.

An **interjection** is a reference segment of at most 1.5 s with at least two
normalized characters. It counts as found when the output within 1 s on either side
recovers at least half of its characters in order, from any speaker. Output
characters are spread evenly over their segment. It is overlapped when another
reference speaker talks for more than 0.2 s of it.

| Interjections in eight meetings | Count | dots | Paraformer |
| --- | ---: | ---: | ---: |
| Overlapped | 1,097 | 70.1% | 41.6% |
| Not overlapped | 617 | 92.4% | 95.6% |

## Interviews, post hoc

V3 to V5 are the owner's usual material. **None has a human reference**, so nothing
here is an error rate.

- **Speech one engine lacks.** Each interview was cut into 8 s pieces, and pieces with
  under 10 normalized characters were left out. A piece counts as lacking when one other
  engine supplies it, the third recovers at least 70% of its characters and this one under
  half. The search covers at least 12 s on either side, and more where dots returned long
  segments. dots lacked three pieces, all in V5, at 7:52, 9:28 and 9:36.
  MOSS and Paraformer lacked none. The MP3 input caused this, see
  [below](#dots-on-v5-from-the-original-track).
- **Blind listening.** The owner heard eight 24 s clips and preferred Paraformer on
  five, dots on one, and called two ties. The clips were chosen for the largest
  disagreement between dots and Paraformer, so they do not represent the recordings.
  Clip 3, a vote for Paraformer, is void: the page cut a 132 s dots segment at the wrong
  place. That leaves four, one and two. On the four valid interview clips it is two, one
  and one, so this is weak evidence about interviews.
- **The three meeting clips have references.** dots had the lower cpCER on each: 27.0%
  against 43.7%, 38.2% against 87.5%, and 6.1% against 29.0%. The owner preferred
  Paraformer on the first two and called the third a tie.

### Whole interviews

The owner then compared the complete transcripts side by side, with aligned audio and
hidden engine names. The column order changed for each interview.

| Interview | Order | Main reasons given |
| --- | --- | --- |
| V3, three hosts, informal | MOSS, dots, Paraformer | Paraformer had many wrong words. dots found a fourth person |
| V4, professional | no essential difference | The few speaker errors were Paraformer's |
| V5, many interjections | MOSS, Paraformer, dots | dots dropped speech (from the MP3). Paraformer had many wrong words |

The remarks that could be checked against the outputs held. On V3 dots had four speaker
labels and the others three. MOSS wrote the product name Opus correctly all five times,
dots once and Paraformer never. On V5 dots lacked 12.5 s from 7:50. dots alone
wrote TikTok correctly on V3.

This is one listener, and V5 was sampled, not heard in full. Segment length can hint at the
engine. No reference exists, so no error rate follows.

### dots on V5 from the original track

dots then read V5 decoded from the original YouTube track (Opus, 48 kHz stereo, about
108 kbit/s for the file) instead of the 64 kbit/s MP3. The 8 s check used the same MOSS and
Paraformer results as before.

| Input, dots `12b82bf7` | Pieces lacking | Characters from 7:50 to 8:03 (MOSS: 68) |
| --- | --- | ---: |
| MP3, 64 kbit/s | 7:52, 9:28, 9:36 | 10 |
| Original Opus track | none | 69 |

The MP3 run equals the round 3 result from the older binary, so the binary is not the reason.
**On V5 the dropped speech was an input effect, not a general weakness of dots on interviews.**
Every engine in the interview comparison read the MP3, and MOSS and Paraformer kept these
passages from it. The listening order above therefore holds for MP3 input only. V3, V4 and the
other engines have not been compared on the original tracks. Each input ran once in this check.

## Deviations

- The unit time limit was raised from 25 to 60 minutes before the plan was frozen,
  so that a limit could not decide the result for V5.
- Coexistence was planned with V5. It was changed to the 28.6-minute interview part
  and one dots meeting, because V5 with Splash would probably have hit the memory
  stop. It enters no rule.
- The first plan for the dots rerun waited for Splash to be idle. A fallback that
  would run beside a busy Splash was added and never needed.
- The cache limit, the official prompt and the whole-interview listening came after the frozen
  rules. They change the recommendation, not the recorded rule results.
- An interim score was computed after nine of eleven MOSS units, with the frozen
  scorer. Nothing was changed after it.

## Limits

- Seven meetings decide rule 1. AliMeeting contributed to upstream speaker tuning
  of dots, and five of the meetings were used in earlier rounds.
- The MOSS Mandarin runs behind the frozen rules used our own prompt, not the official one.
- The interview comparison used MP3 input for every engine.
- The longest scored recording is 37.3 minutes. dots also finished a 51-minute
  interview in round 3, without a reference.
- dots segments can be long. The median was 21.3 s and the longest 146 s on V4.
- The first listening page was faulty: it interleaved overlapping speech character by
  character, so dots looked fragmented. Remarks made on it are void. The listening result
  above comes from the corrected page.
- Meetings have references and interviews do not.
- The MOSS scores behind the frozen rules come from ffmpeg PCM in a harness. The live gateway decodes MP3 itself, and one
  recording that finished here failed there.

## Fingerprints

The MP3-decoded inputs have the PCM hashes listed in
[round 3](2026-12-27-dots-moss-paraformer-round3.md#input-fingerprints). The files
below are the original recordings. The dots binary built from `12b82bf7` has
SHA-256 `a1bb019e5b6cfd34e2dbdc4a43436d87ee70044ae7a211a676c249584465e1d8`.

```text
ID                    WAV SHA-256
ES2004a-lossless      3e2560b19bee6952c7c7ce041b0f1ea8a7ea9468044c4eea79d2a2c67e24ab0f
R8009_M8019-lossless  8fc9bc2f43c1e26db99bd0cf707271b0d82b9fc6d7020c44ddfcdb59fcc8d4bc
R8008_M8013-lossless  303e73615378469b9a35c7ca7fd32d9f6c42f5afec6dc163e79789b4d315b4a1

Study files and SHA-256
plan.md a3de0852e444f1c3e848596678723f800133a527eca02643c7b092ed435d3bd7
harness/score4.py 07db75d3604f55c1fe9da074a70757e2b6ab2eafbae4013c4e43a244740c29c0
harness/score.py c872736890f76abc4211078187d0e68ae0c3a412950d02fc7f88e8cb7a0f07e5
harness/run.py 5b54e08d15d330687d604911d67a117a64760b37ab9617122be68adc639b7096
harness/worker_m.py cbbf64ba296b293c8b05f4546be2427781ddf0b164bade14f692678388f45adb
dots-upstream/plan.md b23bbf2c03df732d3c5e24764c2e339d558b03722a489aaae881b0cebcf9fb2c
dots-upstream/score_rerun.py dbf8a15ddf69087225cd066e37c1b98d363ab2eff5cd107a5c4a24976f4f3f40
```

This report does not distribute recordings, transcripts or the private harness.
