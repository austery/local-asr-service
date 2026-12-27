# Long Mandarin conversations with dots.scribe-mini on Python 3.12

**The official long-audio SDK is a viable starting point for a single
recognizer on Apple Silicon.** It substantially reduced speaker errors on
the tested meetings. It still delivered incomplete answers and combined
different voices in one turn. This offline study leaves Paraformer in place.
There is no gateway alias, deployment or HTTP acceptance for dots.

[Benchmark index](../BENCHMARKS.md) · [Previous Python 3.11 study](2026-12-26-dots-scribe-mandarin.md)

## What the caller supplies

A caller supplies one recording. FunASR already handles speech detection,
batching and CAM++ speaker processing for the Paraformer baseline. For dots,
the [upstream SDK](https://github.com/studio-dots-ai/dots.scribe/blob/3caf5215cbf91f8b043c8113f6cac84de777b13b/src/dots_scribe/long_audio.py#L606-L705)
selects pauses, prepares inputs, invokes a recognition callback, reconciles
local speakers and returns one timeline. The callback runs the
[Metal backend](https://github.com/nemoramo/speech.cpp/tree/a25de98e03b7a4e26e3b46c58c22d773dc350401)
serially with speaker labels, timestamps and JSON enabled. It checks the exit
status, completeness, labels, times and text before returning structured
turns. Neither upstream tree needed a patch. No second ASR supplied missing
words. A single Mini input has a 1,200 s ceiling on this backend.

The December 27 run used a 64 GiB M4 Pro, Python 3.12.15, the isolated
gateway engine at `6ae8e293`, FunASR 1.4.29, dots.scribe `3caf5215`,
speech.cpp `a25de98e` and ggml `2e032120`. The
[Mini checkpoint](https://huggingface.co/dots-studio/dots.scribe-mini/tree/4bff64777bedc9154346bfe188262676272f6906)
was converted to Q8_0. Official matching used WeSpeaker ResNet34-LM,
[Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
PLDA parameters and VBx with automatic speaker counts. Binary, Q8 and
speaker assets totaled 2.55 GB excluding Python, SDK, caches and audio.
The comparison with the previous study cannot isolate the Python version.

## Matched results

Eight full mono 16 kHz recordings totaled 4 h 49 min 54 s. Five AliMeeting
recordings have human references. Three interviews support targeted listening
only. R8009_M8018, R8008_M8013 and R8007_M8010 overlap the earlier study.
R8001_M8004 and R8003_M8001 were additional meetings. AliMeeting contributed
to upstream speaker tuning, so these are descriptive results on a small sample.

CER pools character edits in time order after markup removal, NFKC,
lowercasing and filtering to Han characters, Latin letters and decimal digits.
cpCER concatenates text by speaker and minimizes edits under a single
recording-wide one-to-one assignment. DER divides missed, extra and confused
speaker time by reference speaker time, including simultaneous speech and
excluding 125 ms on each side of reference boundaries. Lower is better.
Counts show files with the correct number of people.

The four recordings with both engines available contain 43,969 reference
characters. R8008_M8013 lacked a Paraformer result after a memory stop.
The five-minute baseline improved all three error rates on each paired file.

| Four matched meetings | CER | cpCER | DER | Counts |
|---|---:|---:|---:|---:|
| Paraformer | 36.71% | 60.30% | 39.91% | 0/4 |
| Q8, 300 s | 24.97% | 19.53% | 9.17% | 3/4 |
| Q8, 300 s with 100 ms overlap | 25.00% | 19.22% | 8.90% | 4/4 |
| Q8, 240 s | 25.50% | 20.76% | 10.09% | 2/4 |
| Q8, 300 s with 150 s tail threshold, derived | 24.91% | 19.50% | 9.15% | 4/4 |

The next table includes R8008_M8013 for 52,912 reference characters.

| Five meetings, Q8 only | CER | cpCER | DER | Counts |
|---|---:|---:|---:|---:|
| 300 s | 23.60% | 18.89% | 8.96% | 4/5 |
| 300 s with 100 ms overlap | 23.72% | 18.62% | 8.90% | 4/5 |
| 240 s | 24.03% | 19.88% | 9.41% | 3/5 |
| 300 s with 150 s tail threshold, derived | 23.52% | 18.84% | 8.96% | 5/5 |

Targets allow a 15 s pause search. Standalone runs used a 60 s tail
threshold and zero overlap unless indicated. The primary contrast added
50 ms on either side. It yielded the lowest pooled speaker errors but raised
chronological CER on four of five meetings.

The **derived** rows apply one rule across the suite. A 150 s threshold
changed the input plan for all three interviews and only R8008_M8013 and
R8001_M8004 among meetings. For each changed file the SDK reused identical
prefix results, decoded the last two parts together once and rematched
speakers. Other files kept the baseline output. Only R8001_M8004 changed
in the four-file comparison. Its count fell from six to four and a late
interjection at 1533 s went to the correct speaker. Its annotation ends
22.897 s before the WAV ends. The full-file score counts returned speech
beyond that boundary as extra. These rows have no independent speed result.

## What failed and where

- **Across inputs.** On the five meetings, treating local numbers as global
  gave 57.92% cpCER. Official matching on the same five-minute turns gave
  18.89%. On seven complete five-minute files, constrained matching and
  centroid cosine assignment each left all 3,273 turn owners unchanged
  after label alignment. The longest interview lacked a complete baseline
  for those two replays.
- **Inside an input.** All 11,222 returned turns survived the 23 complete
  primary Q8 jobs. Six inspected losses were already present in native
  responses, 7.64 to 108.04 s from the nearest input edge. Simultaneous
  speech accounted for 91% of missed speaker time on the five-minute meeting
  baseline. A label permutation cannot split two speakers sharing one turn.
- **At the end.** Moving only the start of an 87 s interview excerpt 800
  samples earlier changed recovery of a closing invitation from zero of
  three trials to three of three. The thanks survived all six. In the
  51-minute interview the longer final input preserved both. Earlier
  recovered passages were in the unchanged prefix. The result still
  assigned an interruption to the wrong person at 25:16.
- **At the matching threshold.** One of 649 local identities had exactly
  8,000 isolated samples but the floating-point interval sum fell just below
  0.5 s. Its 25 turns stayed separate in the four-minute path. Reproduce
  the rounding with `(31.83 - 31.45) + (53.83 - 53.71)`. Correcting the
  comparison would allow extraction. The resulting match remains untested.

## Cost and exclusions

Six identical cold pairs (two interviews and four meetings, 12,084.94 s)
include startup, decoding and speaker work. One hour of audio took 3.87 min
with Paraformer and 9.64 min with five-minute Q8. Sampled peak process-tree
physical footprint was 9.80 and 3.26 GiB respectively. Peak summed RSS was
3.50 and 3.23 GiB. Median per-file RSS rose 4.45% for Q8. These measures
are distinct. Resident HTTP latency and dedicated GPU peaks were unmeasured.

The offline run took 3 h 27 min 55 s with no paid calls. It charged 230
recognition slots including 18 controls, with 227 responses and 42 completed
voice stages. Of 32 primary jobs, 30 delivered. Competing local inference
coincided with two interruptions. The Q8 baseline on the longest interview
stopped after nine of eleven five-minute responses and the exact trigger was lost. The
Paraformer stop recorded 18.953 GiB available against a 20 GiB reserve.
Both are excluded from completed comparisons without retry or substitution.
Remaining timings include background activity. The longer-tail replay used
the nine verified prefix outputs and a different final input.

## Starting point for another study

Run a fresh whole-file pass with `chunk_duration_s=300`,
`chunk_overlap_s=0`, `min_tail_chunk_s=150` and automatic matching.
Keep the 60 s threshold and the short-overlap run as controls. Test the
actual client encoding and HTTP boundary separately from PCM. Check the
invitation, the 25:16 speaker change and the order of a currency correction
around 12:42 in a second interview. Include new annotated interruptions.
Report omissions and incorrect owners alongside pooled errors and cost.
Correct headcount alone did not establish correct attribution.
