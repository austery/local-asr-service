# Local ASR benchmark evidence

Reviewed 2026-12-26. These are historical experiments. For current HTTP
timings, follow the [gateway procedure](README.md#benchmark). Check
[model capabilities](MODELS.md) before selecting an alias.

## Results ready to cite with their scope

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

1. **Mandarin accuracy.** Freeze Paraformer and Qwen settings before scoring
   AliMeeting R8009_M8018, R8008_M8013 and R8007_M8010 against human references.
   Keep R8001_M8004 for tuning. Record channel, overlap policy, normalization
   and character error rate per meeting. Report speaker errors only for
   systems returning speakers. Add a separate clean single-speaker set for dictation.
2. **Current gateway performance.** Use the same permitted short and long
   clips across eligible models on an idle Mac. Separate cached-weight first
   requests after worker exit from three warm requests per model. Record each
   HTTP time, median warm RTF, failures, worker peak RSS and timestamp bounds.
   Verify the worker stayed resident for warm runs. Keep MOSS within 30 minutes.
3. **Reproduction package.** Preserve corpus IDs, input hashes, preparation
   and scoring commands, model revisions, commit, lock hash, machine and
   per-run metrics following the [playbook](docs/agents/benchmark-playbook.md).
   Check redistribution terms before sharing any inputs. Publish aggregate
   metrics without private recordings, paths, captions or transcript previews.
