# Local ASR benchmark evidence

Run `python3.12 -m examples.report` from this checkout to recalculate the
timing and meeting tables offline. The [HTTP measurements](docs/benchmarks/http.json),
[Mandarin counts](docs/benchmarks/mandarin.csv) and
[English counts](docs/benchmarks/english.csv) contain no transcripts.
See [reproduction](docs/reproduce.md) to verify inputs, score saved responses
or measure your own Mac. Check [model capabilities](MODELS.md) before
selecting an alias.

## Gateway on Python 3.12

We measured one Mac with an Apple M4 Pro, 64 GiB, macOS 27.3.1 and
Python 3.12.15. Gateway `d816245` used FunASR 1.4.29, MLX 0.33.0 and
MLX Audio 0.6.12. The [run data](docs/benchmarks/http.json) records the
lock hash, weights, versions and individual requests. Results describe this
setup. Paraformer and MOSS assign speakers. Qwen and Cohere transcribe text.
The [Cohere subtitle coverage checks](#cohere-subtitle-coverage) document
the alignment failures behind the gateway's HTTP 422 rule.

### HTTP latency

Each row starts with cached model files and an unloaded worker. **First**
includes loading the model. **Warm** is the median of three more requests
to the same process. The range covers those three. **RTF** divides warm
seconds by recording seconds. An RTF of 0.05 means 20 times real time.
**RSS** is the peak resident memory observed in the model subprocess
across all four requests. Lower values mean less time or memory.

| Sample | Model | Audio s | First s | Warm s | Warm range s | RTF | RSS GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zh | paraformer | 20.98 | 32.75 | 1.46 | 1.44–1.47 | 0.070 | 3.32 |
| zh | qwen3-asr | 20.98 | 6.85 | 0.76 | 0.75–0.78 | 0.036 | 2.82 |
| en | qwen3-asr | 7.39 | 5.92 | 0.37 | 0.37–0.38 | 0.050 | 2.80 |
| en | moss-transcribe-diarize | 7.39 | 6.33 | 0.59 | 0.58–0.60 | 0.080 | 2.33 |
| R8009_M8018 | paraformer | 290.71 | 33.88 | 16.50 | 16.01–16.80 | 0.057 | 3.09 |
| R8009_M8018 | qwen3-asr | 290.71 | 19.63 | 14.50 | 13.93–14.85 | 0.050 | 3.18 |
| ES2004a | qwen3-asr | 1049.35 | 76.24 | 71.17 | 69.38–72.01 | 0.068 | 4.11 |
| ES2004a | moss-transcribe-diarize | 1049.35 | 163.02 | 147.49 | 146.76–148.41 | 0.141 | 3.36 |
| zh | cohere-transcribe-2b | 20.98 | 2.51 | 0.52 | 0.52–0.54 | 0.025 | 4.31 |
| en | cohere-transcribe-2b | 7.39 | 1.40 | 0.23 | 0.23–0.24 | 0.031 | 4.19 |
| R8009_M8018 | cohere-transcribe-2b | 290.71 | 8.22 | 6.81 | 6.81–6.85 | 0.023 | 4.86 |
| ES2004a | cohere-transcribe-2b | 1049.35 | 22.01 | 21.30 | 20.88–21.59 | 0.020 | 6.55 |

The `zh` and `en` clips are the [generated examples](examples/README.md).
R8009_M8018 is a Mandarin meeting excerpt. ES2004a is a complete English
meeting. All 48 timed requests succeeded and returned segments with ordered
starts and timestamps within the allowed bounds. Each used `verbose_json`,
an explicit language and an otherwise idle test server. Timing includes
upload, inference and response validation.
It excludes preparing audio, downloading models and waiting for idle exit.
The 15-second idle setting applied only to this timing run.

Rows ran in order on one Mac. After the first seven rows, the external
monitor lost permission to inspect an exiting process during the idle
wait. The 28 timed requests had completed. We started a fresh test server
for the eighth row. The experimental Cohere measurements used their own
instance with the same gateway settings. File and compiler caches could carry over.
Other applications were not controlled. RSS was sampled about every 250 ms
and after each response. Short peaks and device allocations can be missed.
RSS excludes the client and server parent. Three repeats cannot predict
tail latency or size a different Mac.

### Recognition through the endpoint

These are separate scoring requests with the default 60-second idle timeout.
Each model received the same input bytes once per recording, with a known
language and no speaker-count hint. The first result column uses Paraformer
for Mandarin and MOSS for English. Qwen and Cohere return no speaker labels.
All columns here measure text errors only. Lower is better.

| Recording | Text error | Paraformer or MOSS | Qwen | Cohere |
| --- | --- | ---: | ---: | ---: |
| R8009_M8018 | CER | 10.78% | 8.22% | 11.40% |
| R8008_M8013 | CER | 16.53% | 9.52% | 11.05% |
| R8007_M8010 | CER | 53.71% | 41.75% | 45.44% |
| ES2004a | WER (verbatim) | 15.75% | 19.55% | 16.45% |
| ES2004a | WER (no-fillers) | 13.86% | 16.58% | 14.47% |

Saved responses reproduced the same scores offline. See the
[Mandarin](#mandarin-meetings--december-26-2026) and
[English](#english-meetings) metric definitions below.

Qwen had the lowest character error on these three Mandarin excerpts.
All three models exceeded 40% on the four-speaker excerpt. Cohere had
the shortest warm times on the two timed meetings. Its word alignment
failed to cover most of one different excerpt. Scores apply only to
the tested inputs and do not establish a general ranking.

- **Mandarin.** Paraformer ran on the three AliMeeting excerpts in the
  order shown below, reusing one worker. Mean character error (CER) was
  **27.01%**, speaker-attributed character error (cpCER) **33.22%** and
  diarization error (DER) **25.62%**. It returned 2, 4 and 3 speakers
  against reference counts of 2, 3 and 4.
- **English.** MOSS returned four speakers on ES2004a. Against 2,578 words
  it scored **15.7% WER / 10.9% cpWER**. Removing fillers from both sides
  left 2,467 reference words and **13.9% / 9.3%**. The counts match the
  [earlier English experiment](#english-meetings). ES2004b was longer than
  the 30 minutes that the endpoint accepted then.

**The same text can have different speaker labels.** We also ran
R8007_M8010 alone three times per interpreter, with a fresh worker for
request one. On both Python 3.12.15 and the previous 3.11.14 environment,
cpCER was 62.54% on the first request and 62.20% on both repeats. DER
changed from 48.77% to 48.89%. Text and segment boundaries stayed identical.
The speaker grouping changed between the first and second requests and
matched across interpreters at each position. This small check does not
identify the cause or establish stability on other recordings.

### Cohere subtitle coverage

In the original HTTP run at `d816245` on R8008_M8013
(296.84 seconds), Cohere returned 1,040 normalized characters with 11.05%
CER. Only five word entries had timestamps. Seven of ten segments contained
text but no words. SRT and WebVTT both succeeded, yet each contained just
**three cues and six normalized characters**. Both matched the timed words.
The [subtitle renderer](src/adapters/cohere_output.py) builds cues from
those words. Valid times alone cannot establish coverage.

We also [checked the model output directly](docs/benchmarks/cohere-alignment.csv)
on the same three inputs. Before gateway processing, MLX Audio 0.6.12
reported **994 unaligned entries** and five timed entries on R8008_M8013.
The other two recordings had no unaligned entries. The gateway preserved
the transcript and all available timed words in each case. Its JSON omitted
the upstream alignment warning. A word entry can contain more than one
character. This comparison locates the missing timings before subtitle
rendering. It does not explain why the aligner failed.

To check this separately, we sent four requests per excerpt to one fresh
worker in the order `verbose_json`, `srt`, `vtt`, `verbose_json`. Both JSON
responses agreed on normalized text and timed word content for each file.
On the other two excerpts both subtitle formats matched the text in full.
R8009_M8018 had 1,373 normalized characters in 48 cues and R8007_M8010 had
1,544 in 50 cues. These checks compare text across formats. They cannot
show that cues align with the speech or that the transcript is accurate.
See the [reproduction command](docs/reproduce.md#compare-mandarin-subtitles)
and `subtitle_check` in the [run data](docs/benchmarks/http.json).

**2026-12-30 recheck.** HTTP gateway at `7a95061`, with `mlx-audio` 0.6.12
from `uv.lock`. The error-rate comparisons use public audio references.

| Reference | Metric | `qwen3-asr` | `cohere-transcribe-2b` |
| --- | --- | ---: | ---: |
| R8009_M8018-excerpt | CER | 8.22% | 11.40% |
| ami-a-180 | WER (verbatim / no fillers) | 15.61% / 15.03% | 9.30% / 8.39% |
| ES2004a | WER (verbatim / no fillers) | 19.55% / 16.58% | 16.45% / 14.47% |

Neither model triggered the repetition-loop guard on these public samples.
On a private 53-minute (3,207-second) Mandarin recording, MLX Audio reported
2,370 unaligned words, and word timing stopped after about 2,570 seconds while
the text still covered the recording. The gateway returned HTTP 200 at
`7a95061`. It now returns HTTP 422 for every response format when any chunk
reports unaligned words or a gateway chunk has spoken text (letters or digits) but no timed words. Unit tests cover
this rule. On 2026-12-31 at `e287da8`, the same recording returned HTTP 422
(2,370 unaligned words), and ami-a-180, ES2004a and R8009_M8018-excerpt
returned HTTP 200 with output byte-identical to the `7a95061` run.

## Mandarin meetings · December 26, 2026

This earlier offline experiment used Python 3.11.14. Three held-out AliMeeting
excerpts have human text and speaker annotations. Each starts at zero and
ends in an annotation gap. Each system ran once per excerpt without a
speaker-count hint. These are complete local pipelines on Apple Silicon.
Paraformer + CAM++ used FunASR 1.4.29 and UMAP 0.5.9.post2. The experimental
dots.scribe-mini conversions (source `4bff6477`) used speech.cpp `a25de98e`
on Metal. Neither conversion is a gateway alias.

| System | Mean CER | Mean cpCER | Mean DER | Correct speaker count |
| --- | ---: | ---: | ---: | ---: |
| Paraformer + CAM++ | 27.01% | 33.34% | 25.58% | 1 / 3 |
| dots Q8_0 | 16.31% | 12.50% | 6.94% | 3 / 3 |
| dots F16 | 16.76% | 12.14% | 6.49% | 2 / 3 |

Each excerpt carries equal weight. Lower error rates are better. CER compares
time-ordered characters after markup removal, NFKC normalization, lowercasing
and filtering to Han characters, Latin letters and digits. cpCER groups text
by speaker and minimizes edits over speaker mappings. Overlapping speech can
change the ordering, so cpCER can be lower than CER. DER measures missed,
extra and confused speaker time, including overlap, with 0.125 seconds
excluded on each side of each reference boundary.

Per excerpt, **CER / cpCER / DER** in percent.

| AliMeeting ID | Seconds | Speakers | Paraformer | dots Q8_0 | dots F16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| R8009_M8018 | 290.71 | 2 | 10.78 / 17.35 / 12.16 | 9.26 / 5.39 / 3.47 | 9.33 / 5.53 / 3.70 |
| R8008_M8013 | 296.84 | 3 | 16.53 / 20.13 / 15.81 | 8.36 / 8.00 / 3.52 | 8.45 / 7.82 / 2.96 |
| R8007_M8010 | 314.715 | 4 | 53.71 / 62.54 / 48.77 | 31.31 / 24.10 / 13.82 | 32.50 / 23.08 / 12.82 |

Both dots variants reduced all three error rates on each excerpt. The
four-speaker clip included 176.56 seconds of overlap and had the highest
CER for every system. Three excerpts cannot establish a general ranking.
Background activity also limits timing comparisons.

**Long recordings remain a risk.** Five separate Mandarin interviews
(169 min 53 s total) had listening checks and prior transcripts only.
They are excluded from the table. On one 51-minute interview the Q8 path
missed stretches of speech and returned the last 16 min 41 s without
speaker labels. In this initial study F16 ran only on the annotated excerpts.

### Full meetings and long interviews

The [follow-up study](docs/2026-12-26-dots-scribe-mandarin.md) evaluated the
same **three complete meetings** (95 min 50 s, 32,002 reference characters)
offline with Python 3.11.14. It pooled edits and speaker time over the files.
The earlier table averages excerpts equally. The two sets overlap and
must stay separate.

On the full meetings, Paraformer scored 35.98% CER, 61.81% cpCER and 39.03%
DER. Five-minute dots Q8 windows with experimental WeSpeaker voice matching
scored 23.56%, 19.26% and 9.88%. Three additional interviews had targeted
checks only. The five-minute path missed a closing invitation on the longest
interview even though the final segment ended 0.52 seconds before the end.
These results do not test the Python 3.12 gateway. Paraformer remains the
default. The gateway has no dots alias.

The [Python 3.12 long-audio study](docs/2026-12-27-dots-scribe-python312.md)
tested the upstream SDK on five complete Mandarin meetings and three
interviews. Four meetings had matched Paraformer results. It separates
fresh runs from tail experiments with reused prefixes and records the remaining
omissions and speaker errors.

[Round 3](docs/2026-12-27-dots-moss-paraformer-round3.md) compared dots Q8 with
Paraformer on eight Mandarin meetings and with MOSS on English recordings, all
from client-encoded MP3. dots had clearly lower speaker errors than Paraformer
but lost one whole meeting to a timestamp check. It missed two English criteria
against MOSS. No model was switched.

[Round 4](docs/2026-12-28-moss-dots-mandarin-round4.md) compared MOSS with dots on
Mandarin. Pooled cpCER on seven meetings was 15.84% for MOSS, 16.90% for dots and
49.32% for Paraformer. MOSS first exceeded the memory and speed limits. An MLX cache
limit then cut its peak on a 51-minute interview from 17.45 to 10.54 GiB with identical
output. One listener compared three interviews without a reference and preferred MOSS on
two, one of them only sampled. The gateway has accepted Mandarin on MOSS since
2026-12-29 ([design and acceptance](docs/SPEC-019-MOSS-Mandarin-Multi-Speaker.md)) and
recordings up to 5 hours since 2026-12-30 ([results](docs/SPEC-020-MOSS-Long-Recordings.md#7-verification)).
Paraformer is the fallback. dots is a tracked candidate with a
[deferred design](docs/SPEC-018-Dots-Scribe-Mandarin-Multi-Speaker.md).

## Historical English results

### English meetings

The [December 2 report](docs/plans/2026-12-02-longform-english-benchmark-results.md)
used AMI manual annotations v1.6.2 on an M4 Pro with 64 GB RAM. IS1009a
was used to tune Sherpa. The two four-speaker meetings below were held out.
Each cell gives **text WER / speaker-attributed cpWER**, in percent, with
fillers removed from both sides. Lower is better. WER compares the word
sequence. cpWER concatenates words by speaker and finds the best speaker
mapping. The different ordering means cpWER can fall below WER.

| Experimental system | ES2004a (17.5 min) | ES2004b (39.1 min) |
| --- | ---: | ---: |
| MOSS, explicit English | 13.9 / 9.3 | 13.2 / 9.0 |
| Qwen3-ASR + aligner + Sherpa | 16.4 / 23.0 | 13.3 / 20.0 |
| Whisper large-v3-turbo + Sherpa | 22.1 / 27.3 | 17.8 / 23.5 |

With fillers retained, the same two meetings give the following verbatim
WER / cpWER percentages.

| Experimental system | ES2004a (17.5 min) | ES2004b (39.1 min) |
| --- | ---: | ---: |
| MOSS, explicit English | 15.7 / 10.9 | 14.1 / 9.5 |
| Qwen3-ASR + aligner + Sherpa | 19.7 / 25.8 | 16.5 / 22.8 |
| Whisper large-v3-turbo + Sherpa | 24.5 / 29.9 | 21.0 / 26.2 |

Sherpa used English embeddings at threshold 0.90 without a supplied speaker
count. On ES2004b, Qwen and MOSS differed by just 0.1 percentage point on
text and 11 points with speaker attribution. The Sherpa combinations are
experimental. The current MOSS endpoint requires explicit selection and
English or Mandarin. ES2004b ran outside HTTP, because the gateway had no MOSS
at that time. The gateway now takes up to 5 hours, in [parts](docs/SPEC-020-MOSS-Long-Recordings.md).

### Clean studio interview

On the first 30 minutes of the [same report's round 5](docs/plans/2026-12-02-longform-english-benchmark-results.md#round-5-public-interview-with-human-captions)
(YouTube ID `bY3ZMOn9mHQ`), verbatim WER against uploaded English captions
was 9.9% for Whisper + Sherpa, 10.6% for MOSS and 12.4% for Qwen + Sherpa.
This single interview had no time-aligned speaker reference for scoring.
Keep it separate from AMI and its filler normalization.

### Inference cost on ES2004b

Single runs from the December 2 cost table, excluding load. RTF divides
inference time by audio duration. Sherpa ran separately on one CPU thread.
The Qwen and Whisper rows exclude that stage. Peak MLX allocation and process
resident memory (RSS) overlap and should never be added.

| Component | Seconds | RTF | Peak MLX GB | Peak RSS GB |
| --- | ---: | ---: | ---: | ---: |
| MOSS | 614 | 0.26 | 8.5 | 4.7 |
| Qwen + aligner | 112 | 0.05 | 5.4 | 4.5 |
| Whisper | 80 | 0.03 | 3.7 | 3.2 |
| Sherpa | 336 | 0.14 | — | 0.9 |

## Python 3.11 and 3.12 compared

We compared the engines directly on one M4 Pro with the same weight files
and 130 matching package versions. Of 33 planned pairs, **31 had results
on both interpreters**. These included 7 Paraformer, 9 Qwen, 4 MOSS and
11 Cohere pairs. All 31 returned identical JSON values, including text,
segment times and any speaker labels or word timings. The inputs overlap.
Identical transcripts can contain the same errors.

The first Qwen English process on each interpreter hit the test's **8 GiB
MLX allocation limit**. Two pairs lacked a result on at least one side.
The gateway itself does not impose this cap. In a separate check with a
16 GiB limit, both pairs completed with identical results across versions.
Peak MLX allocation reached **11.56 GiB** on the full ES2004a meeting on
both interpreters. Peak process RSS in that check was only 4.10–4.11 GiB.
These measurements overlap. Never add them together.

Paraformer returned one speaker label on a single-speaker minute and two
on the same audio with three seconds of leading silence, on both versions.
The inputs came at different points in the request sequence, so this check
cannot isolate the cause. See the [comparison method](docs/reproduce.md#interpreter-comparison)
for the fixtures, repeat counts and limitations.

## Evidence with narrower uses

| Record | What it supports | Limit |
| --- | --- | --- |
| [October 26 Nemotron](docs/plans/2026-10-26-nemotron-diarization-results.md) | Speaker segmentation experiments and failure cases | One long comparison stopped for resources. Keep missing scores missing. |
| [December 1 Mandarin](docs/2026-12-01-qwen-long-audio-evaluation.md) | Qwen timestamp overrun and memory investigation on 53 minutes | Different writers, one run each, no human transcript. |
| [December 6 FunASR](docs/2026-12-06-funasr-1429-upgrade.md) | Paraformer 1.4.29 completed 52 minutes without the local CIF patch in 137.7 s of inference (RTF 0.044) | Private input. Changes between machine transcripts measure drift. |
| [January 1 FunASR](docs/2027-01-01-funasr-150-upgrade.md) | Paraformer 1.5.0 against 1.4.29 on 12 Mandarin recordings, with fewer extra speakers | Speed was measured beside other work. The tables above still show 1.4.29. |
| December 7 AliMeeting pilot, local only | SEACO and Nano tuning on R8001_M8004 | No frozen Nano candidate or complete held-out results. Exclude tuning scores from headline accuracy. |
| December 8 MLX Audio 0.6.8 to 0.6.10, local only | Qwen upgrade consistency across six clips | Agreement with previous output cannot establish correctness. Chinese spot-check drafts depend on model agreement. |
| [Cohere alias experiments](docs/SPEC-017-Cohere-Transcribe-Experimental-Alias.md) | Full-length recordings, repetition failures and model selection | Separate model experiments. They do not verify the completeness of gateway subtitles. |

## What to measure next

1. **Mandarin coverage.** Add independent meetings and a clean dictation set.
   Check missed words at chunk boundaries and speaker continuity. Preserve
   both first-request and resident-worker scores.
2. **Other workloads.** Add a code-switching test, a word-timing reference for
   Cohere and longer inputs for models that accept them. Measure timeouts
   and omissions separately.
3. **Cross-device checks.** Repeat the [demo](examples/README.md) on another
   chip and memory size. Keep first-use downloads separate from cached loads.
