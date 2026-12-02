# Long-form English multi-speaker benchmark: results

Date: 2026-12-02. Apple M4 Pro, 64 GB. Proposal:
[next-step reconciliation](2026-12-02-next-step-reconciliation-and-sherpa-poc.md).
Procedure: [model A/B evaluation](../agents/model-ab-evaluation.md).
The 50700 service kept running. No gateway alias, endpoint or dependency changed.

## Result

MOSS-Transcribe-Diarize had the lowest speaker-attributed word error rate
(cpWER) on all three AMI meetings. It found the correct speaker count (4)
without help. It completed the 39-minute meeting with 99.7% timestamp
coverage and did not reach its token cap. It is also the slowest candidate.

MOSS is retired from the gateway (PR #107). This result is evidence for a
separate owner decision. It does not restore MOSS.

## Inputs

- AMI meetings with manual annotations v1.6.2: IS1009a (14.0 min, tuning
  recording), ES2004a (17.5 min, held-out) and ES2004b (39.1 min, held-out).
  All have 4 speakers. Audio and RTTM references come from the retained
  [Nemotron PoC corpus](2026-10-26-nemotron-diarization-results.md).
- Word references: AMI `words.xml`. Two normalizations: verbatim, and
  no-fillers (fillers such as "um", "uh" and "mm" removed from both sides).
  Qwen3-ASR and Whisper drop most fillers by design.
- All weights are in the Hugging Face cache, pinned by revision. sherpa-onnx
  2.0.3 runs in its own uv environment on CPU with one thread.

## Candidates

| Name | Text | Speakers |
| --- | --- | --- |
| MOSS | MOSS-Transcribe-Diarize, whole file, explicit English prompt | Same model |
| Qwen + Sherpa | Qwen3-ASR 1.7B 8-bit + Qwen3-ForcedAligner word times | sherpa-onnx turns, largest overlap per word |
| Whisper + Sherpa | Whisper large-v3-turbo, native word times | sherpa-onnx turns |
| Sherpa | Diarization only | pyannote segmentation 3.0 + 3D-Speaker ERes2Net |

Sherpa's default clustering threshold (0.5) found 32 to 62 speakers. The
threshold was swept on IS1009a only and frozen at 0.90 (English embedding)
and 1.10 (Chinese embedding) before the held-out meetings were scored. Rows
marked "oracle" received the true speaker count and are not a fair comparison.

## Speaker-attributed accuracy

cpWER, no-fillers normalization. Lower is better.

| System | IS1009a (tuning) | ES2004a | ES2004b |
| --- | ---: | ---: | ---: |
| MOSS | **16.3%** | **9.3%** | **9.0%** |
| Qwen + Sherpa en 0.90 | 32.2% | 23.0% | 20.0% |
| Whisper + Sherpa en 0.90 | 36.1% | 27.3% | 23.5% |
| Qwen + Sherpa en, oracle 4 | 33.4% | 22.4% | 18.8% |

Text-only WER, no-fillers: MOSS 18.9 / 13.9 / 13.2%, Qwen 17.9 / 16.4 / 13.3%,
Whisper 22.9 / 22.1 / 17.8%. Qwen's text is close to MOSS. MOSS's
advantage is mostly speaker attribution.

## Diarization error rate

DER at a 0.25 s collar, overlap included.

| System | IS1009a (tuning) | ES2004a | ES2004b |
| --- | ---: | ---: | ---: |
| MOSS | 15.2% | 16.3% | 9.6% |
| Sherpa en 0.90 | 17.6% (7 speakers) | 15.4% (5) | 9.6% (7) |
| Sherpa zh-cn 1.10 | 20.7% (3) | 23.7% (3) | 9.0% (4) |
| Sherpa en, oracle 4 | 20.9% | 14.7% | 8.6% |
| Nemotron 3 (2026-10-26) | n/a | 25.3% | 19.9% |

Sherpa's DER is good, but its speaker count drifts. Extra speakers raise
cpWER because each extra label's words count as errors.

## Cost

ES2004b, 39.1 min. Load time excludes inference.

| System | Inference | RTF | Peak MLX | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| MOSS | 614 s | 0.26 | 8.5 GB | 4.7 GB |
| Qwen + aligner | 112 s | 0.05 | 5.4 GB | 4.5 GB |
| Whisper | 80 s | 0.03 | 3.7 GB | 3.2 GB |
| Sherpa (CPU, 1 thread) | 336 s | 0.14 | n/a | 0.9 GB |

These are single runs. The order was not reversed, so do not use small
speed differences for a decision.

## Limits

- One meeting corpus (AMI, scenario meetings, far-field mixed headset audio).
  The owner's podcasts and interviews were not tested.
- Single runs; no listening review.
- MOSS used the explicit English prompt. Issue #42 (Spanish translation with
  the default prompt) was not retested.
- The default 50-minute HTTP trial and issue #99 are outside this run.

## Evidence

Local, not committed: `.runtime-validation/longform-en-bench/`, including
`REPORT.md`, `report.json`, `results/`, `logs/`, `model-sha256.txt` and
`notes/sherpa-threshold-tuning.md`. Scripts: `benchmarks/*longform*`,
`benchmarks/*_bench.py`, `benchmarks/word_metrics.py`,
`benchmarks/score_words.py`, `benchmarks/reattribute_words.py`.

<!-- round4-metrics-start -->

## Round 4 — MOSS and FunASR on English

### AMI with human references

SenseVoice supplies text alone. DER and cpWER are unavailable for it. DER includes overlap at both collar settings.

| AMI | Candidate | DER 0.25 s | DER 0 s | WER | WER no fillers | cpWER | cpWER no fillers |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ES2004a | moss | 16.3% | 20.8% | 15.7% | 13.9% | 10.9% | 9.3% |
| ES2004a | funasr-paraformer | 41.1% | 44.4% | 38.1% | 35.9% | 44.8% | 42.9% |
| ES2004a | funasr-sensevoice | n/a | n/a | 27.3% | 24.3% | n/a | n/a |
| IS1009a | moss | 15.2% | 20.3% | 19.9% | 18.9% | 17.2% | 16.3% |
| IS1009a | funasr-paraformer | 32.7% | 37.6% | 36.0% | 33.2% | 43.5% | 41.4% |
| IS1009a | funasr-sensevoice | n/a | n/a | 30.3% | 27.3% | n/a | n/a |
| ES2004b | moss | 9.6% | 13.7% | 14.1% | 13.2% | 9.5% | 9.0% |
| ES2004b | funasr-paraformer | 25.4% | 30.0% | 32.0% | 29.8% | 36.1% | 34.1% |
| ES2004b | funasr-sensevoice | n/a | n/a | 23.2% | 20.2% | n/a | n/a |
| ami-a-180 | moss | 15.7% | 18.9% | 10.0% | 9.1% | 10.6% | 9.8% |
| ami-a-180 | funasr-paraformer | 36.2% | 39.4% | 37.2% | 35.3% | 43.5% | 41.6% |
| ami-a-180 | funasr-sensevoice | n/a | n/a | 22.6% | 19.2% | n/a | n/a |

### Local recordings without human references

Coverage is the last timed endpoint divided by audio duration. Repeat flags an exact 15–400 character passage repeated three times after whitespace normalization. Word counts and edit deltas use the verbatim normalization. The delta is directional and divides by the MOSS word count. The ASCII share counts multi-letter ASCII words among lexical tokens, including single ASCII letters, CJK characters and other letters.

| Recording | Candidate | Audio s | Speakers | Coverage | Repeat | Words/min | Delta vs MOSS | ASCII share (words/single/CJK/other) | Load s | Inference s | RTF | Peak RSS GB | Peak MLX GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| private-1on1-37m | moss | 2197.2 | 2 | 99.7% | no | 148.1 | n/a | n/a | 2.8 | 405.7 | 0.185 | 4.58 | 7.31 |
| private-1on1-37m | funasr-paraformer | 2197.2 | 3 | 99.8% | no | 127.7 | 41.5% | 90.4% (4395/306/159/0) | 14.1 | 109.1 | 0.050 | 3.76 | n/a |
| private-1on1-37m | funasr-sensevoice | 2197.2 | n/a | n/a | no | 135.6 | 23.8% | n/a | 11.3 | 47.9 | 0.022 | 3.47 | n/a |
| private-call-24m | moss | 1429.6 | 2 | 99.9% | no | 147.5 | n/a | n/a | 2.7 | 204.2 | 0.143 | 3.82 | 5.53 |
| private-call-24m | funasr-paraformer | 1429.6 | 3 | 99.9% | no | 112.0 | 53.3% | 91.8% (2520/163/63/0) | 11.8 | 59.2 | 0.041 | 3.76 | n/a |
| private-call-24m | funasr-sensevoice | 1429.6 | n/a | n/a | no | 121.5 | 37.9% | n/a | 10.8 | 27.6 | 0.019 | 3.47 | n/a |
| public-podcast-32m | moss | 1929.5 | 5 | 99.4% | no | 162.6 | n/a | n/a | 1.9 | 406.2 | 0.211 | 4.31 | 7.20 |
| public-podcast-32m | funasr-paraformer | 1929.5 | 7 | 99.4% | no | 163.0 | 12.2% | 95.5% (5022/221/18/0) | 10.9 | 84.4 | 0.044 | 3.76 | n/a |
| public-podcast-32m | funasr-sensevoice | 1929.5 | n/a | n/a | no | 164.2 | 5.0% | n/a | 10.4 | 38.7 | 0.020 | 3.48 | n/a |
| private-1on1-53m-split-part1 | moss | 1593.0 | 2 | 100.0% | no | 193.7 | n/a | n/a | 2.0 | 216.1 | 0.136 | 4.13 | 5.80 |
| private-1on1-53m-split-part1 | funasr-paraformer | 1593.0 | 2 | 100.0% | no | 181.2 | 29.0% | 95.2% (4605/217/14/0) | 11.6 | 74.0 | 0.046 | 3.76 | n/a |
| private-1on1-53m-split-part1 | funasr-sensevoice | 1593.0 | n/a | n/a | no | 185.7 | 15.2% | n/a | 12.4 | 31.9 | 0.020 | 3.47 | n/a |
| private-1on1-53m-split-part2 | moss | 1576.0 | 2 | 99.9% | no | 195.3 | n/a | n/a | 2.2 | 254.7 | 0.162 | 3.97 | 5.99 |
| private-1on1-53m-split-part2 | funasr-paraformer | 1576.0 | 2 | 99.9% | no | 188.5 | 24.1% | 94.9% (4721/237/17/0) | 10.8 | 64.7 | 0.041 | 3.77 | n/a |
| private-1on1-53m-split-part2 | funasr-sensevoice | 1576.0 | n/a | n/a | no | 191.7 | 12.7% | n/a | 10.1 | 34.4 | 0.022 | 3.47 | n/a |
| private-1on1-53m-split | moss-linked | 3169.0 | 2 | 99.9% | no | 194.5 | n/a | n/a | 4.4 | 472.5 | 0.149 | 4.13 | 5.99 |
| private-1on1-53m-split | funasr-paraformer | 3169.0 | 3 | 99.9% | no | 184.4 | 26.9% | 95.2% (9306/449/19/0) | 10.5 | 137.0 | 0.043 | 3.76 | n/a |
| private-1on1-53m-split | funasr-sensevoice | 3169.0 | n/a | n/a | no | 187.4 | 13.9% | n/a | 9.9 | 66.8 | 0.021 | 3.47 | n/a |

The cut was at 1592.992 s. The MOSS speaker count went from 4 part-local labels to 2 linked labels. The fixed ERes2Net cosine threshold was 0.65. It has no labeled calibration on these recordings. Linked timings sum the two MOSS runs and the linking run. Peak memory is the maximum across those serial stages. Listening review is pending.

<!-- round4-metrics-end -->

## Round 5: public interview with human captions

Source: Hoover Institution "Uncommon Knowledge", YouTube `bY3ZMOn9mHQ`,
57:17, studio audio, host and three guests. The uploaded (not automatic)
English captions are a clean-verbatim word reference, so only WER is scored.
The full file was also cut by time at 1716.6 s into two parts for MOSS, and
the parts were joined with ERes2Net speaker linking.

| Input | Candidate | WER | Speakers (ref 4) | RTF | Peak MLX GB |
| --- | --- | ---: | ---: | ---: | ---: |
| First 30 min | Whisper large-v3-turbo + Sherpa | 9.9% | 4 | 0.031 | 3.3 |
| First 30 min | MOSS | 10.6% | 4 | 0.199 | 6.8 |
| First 30 min | Qwen3-ASR + Sherpa | 12.4% | 4 | 0.050 | 5.4 |
| First 30 min | SenseVoice | 15.9% | n/a | 0.019 | n/a |
| First 30 min | Paraformer | 28.4% | 5 | 0.043 | n/a |
| Full 57 min, 2 parts | MOSS linked | 9.7% | 5 | 0.195 | 6.6 |
| Full 57 min | Paraformer | 28.8% | 6 | 0.042 | n/a |

WER is verbatim; the captions contain almost no fillers, so the no-fillers
score is within 1.1 points. On clean studio speech the three strong ASR
models are close, and Whisper is slightly best. MOSS's lead on AMI comes from
noisy, overlapping meeting speech. The MOSS fifth speaker may be the short
narrator excerpt; this needs listening. One 15-character repeat was flagged
in MOSS part 2; it is probably real speech and is not an issue #99 loop.
Paraformer is not suitable for English: about a quarter to a third of the
words are wrong, and its output mixes in Chinese characters.

## Updated conclusion

- Meetings with overlap and far-field audio: MOSS is clearly best on words
  and speakers.
- Clean interviews and podcasts: Whisper, MOSS and Qwen are within 2.5 WER
  points; MOSS still needs no separate diarizer.
- Paraformer and SenseVoice are fast but not competitive on English.
- Splitting by time at about 30 minutes and linking speakers works for MOSS
  on both 53- and 57-minute files. The linking threshold (0.65) is not
  calibrated.

## Round 6: community INT8 MOSS build

Candidate: `efficient-speech/MOSS-Transcribe-Diarize-MLX-INT8` @ `5f576b1`
(Apache-2.0, 1.27 GB), run with `moss_longform_bench.py --variant int8`, the
same prompt and the same nine inputs as BF16 MOSS.

| Input | Measure | BF16 | INT8 |
| --- | --- | ---: | ---: |
| AMI IS1009a | cpWER no fillers | 16.3% | 16.2% |
| AMI ES2004a | cpWER no fillers | 9.3% | 19.4% |
| AMI ES2004b | cpWER no fillers | 9.0% | 8.9% |
| AMI ES2004a | DER, 0.25 s collar | 16.3% | 21.7% |
| Hoover first 30 min | WER | 10.6% | 10.3% |

- Words: equal on three of four referenced inputs.
- Speakers: on ES2004a, INT8 split one reference speaker (76 s) into two
  labels and reported 5 speakers. The other inputs kept the BF16 speaker count.
- Plain WER on AMI is higher for INT8 (for example 18.9% against 27.1% on
  IS1009a) while cpWER is equal. Plain WER joins all speakers in time order, so
  it is sensitive to segment order in overlapping speech; cpWER is the better
  word measure here.
- Cost: inference RTF is 10–30% lower and peak MLX memory is about 0.55 GB lower
  (for example 8.5 against 7.9 GB on ES2004b). Activations, not weights, set
  the peak.

Decision (owner, 2026-12-02): keep the BF16 checkpoint. The speed and memory
gains are small, and a speaker split matters more than a small word gain for
the multi-speaker channels MOSS serves.
