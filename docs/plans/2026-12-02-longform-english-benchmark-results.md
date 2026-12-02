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
