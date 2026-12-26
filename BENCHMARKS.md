# Local ASR benchmark evidence

Run `python3 -m examples.report` from this checkout to recalculate the meeting
tables offline. The [Mandarin counts](docs/benchmarks/mandarin.csv) and
[English counts](docs/benchmarks/english.csv) contain no transcripts.
See [reproduction](docs/reproduce.md) to verify the source files, score a
saved response or measure HTTP latency. Check [model capabilities](MODELS.md)
before selecting an alias.

## Mandarin meetings · December 26, 2026

**Local draft pending publication approval.** Three held-out AliMeeting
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
speaker labels. F16 was evaluated only on the annotated excerpts.
Paraformer remains the default.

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
English and accepts at most 30 minutes. ES2004b ran outside that HTTP limit.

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

## Evidence with narrower uses

| Record | What it supports | Limit |
| --- | --- | --- |
| [October 26 Nemotron](docs/plans/2026-10-26-nemotron-diarization-results.md) | Speaker segmentation experiments and failure cases | One long comparison stopped for resources. Keep missing scores missing. |
| [December 1 Mandarin](docs/2026-12-01-qwen-long-audio-evaluation.md) | Qwen timestamp overrun and memory investigation on 53 minutes | Different writers, one run each, no human transcript. |
| [December 6 FunASR](docs/2026-12-06-funasr-1429-upgrade.md) | Paraformer 1.4.29 completed 52 minutes without the local CIF patch in 137.7 s of inference (RTF 0.044) | Private input. Changes between machine transcripts measure drift. |
| December 7 AliMeeting pilot, local only | SEACO and Nano tuning on R8001_M8004 | No frozen Nano candidate or complete held-out results. Exclude tuning scores from headline accuracy. |
| December 8 MLX Audio 0.6.8 to 0.6.10, local only | Qwen upgrade consistency across six clips | Agreement with previous output cannot establish correctness. Chinese spot-check drafts depend on model agreement. |

## What to measure next

1. **Mandarin coverage.** Check speech omissions and speaker continuity
   across chunk boundaries on full meetings. Score these separately from
   the excerpts above. Add a clean single-speaker set for dictation.
2. **Current gateway performance.** Use the same permitted short and long
   clips across eligible models on an idle Mac. Separate cached-weight first
   requests after worker exit from three warm requests per model. Record each
   HTTP time, median warm RTF, failures, worker peak RSS and timestamp bounds.
   Verify the worker stayed resident for warm runs. Keep MOSS within 30 minutes.
3. **Cross-device checks.** Repeat the [demo](examples/README.md) on another
   chip and memory size. Keep first-use downloads separate from cached loads.
