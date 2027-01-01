# Model history

Models that were measured and retired, and older probes of models still in use.
Nothing here describes current behavior or a current recommendation. See the
[model reference](../MODELS.md) for those and the
[benchmarks](../BENCHMARKS.md) for current measurements.

The probes used different inputs, versions and timing methods. Do not compare
their numbers with each other or with later runs. Since 2027-01-01 new
model-selection reports are kept in a separate
[evaluation repository](agents/model-ab-evaluation.md).

## FunASR behavior by version

- 1.4.29 contains the upstream fix for SEACO Paraformer token timestamps, which
  retired the local patch. It also changed voice activity detection and speaker
  counts on some recordings. [Upgrade record](2026-12-06-funasr-1429-upgrade.md)
- 1.5.0 skips merged segments without speech and no longer adds a speaker for
  leftover chunks of long recordings. [Upgrade record](2027-01-01-funasr-150-upgrade.md)

## Removed aliases

### qwen3-asr-mini (Qwen3-ASR-1.7B-4bit), removed 2026-02-25

It looked fast on 60 s of audio but was slower than the 8-bit model on a 23-minute
recording, so it had no use of its own.

### parakeet (parakeet-tdt-0.6b-v2), removed 2026-02-25

The fastest model on 60 s of audio. It ran out of Metal memory on recordings over
5 minutes, because the 50-minute split threshold was too high for it. A new trial
would need a split length per engine.

## Paraformer and SenseVoice

SenseVoice Small was retired on 2026-12-08.

| Dimension | SEACO-Paraformer | SenseVoiceSmall (retired) |
|-----------|--------------------------|-----------------|
| Architecture | Non-autoregressive encoder-decoder + CIF | Non-autoregressive encoder-only |
| Timestamps | ✅ | ❌ |
| Speaker diarization | ✅ (with CAM++) | ❌ |
| Emotion tags | ❌ | ✅ (`<\|HAPPY\|>` etc.) |
| Audio event detection | ❌ | ✅ (`<\|BGM\|>` etc.) |

> In this historical comparison, the gateway stripped SenseVoice tags such as `<|zh|><|NEUTRAL|><|Speech|>`.

## Early speed probes

### SPEC-014 Phase 3 Long Audio Probe (53m Chinese Session, 2026-07-05)

This historical probe compared Apple Speech, Paraformer and Qwen3-ASR
on a private recording. It measured process-tree RSS and checked SRT cues.
The Apple Speech HTTP entry has since retired. For a current comparison,
use the [dedicated test instance](reproduce.md#measure-a-running-instance).

`qwen3-asr` was rerun with `language=zh` because the live service still had the
pre-fix Qwen3 locale alias bug where `zh-CN` was not normalized to `Chinese`.

| Model | Language | Status | Elapsed | RTF | Realtime | Peak process-tree RSS | Segment/SRT notes |
|-------|----------|--------|---------|-----|----------|------------------------|-------------------|
| `apple-speech` | `zh-CN` | ✅ | 20.77s | 0.0065 | 154.4x | 88.9 MB | 213 JSON segments; SRT valid; JSON segment monotonicity flagged false |
| `paraformer` | `zh-CN` | ✅ | 100.38s | 0.0313 | 31.9x | 6444.6 MB | 1129 JSON segments; SRT valid; monotonic timing |
| `qwen3-asr` | `zh` | ✅ | 237.92s | 0.0742 | 13.5x | 4500.5 MB | 5 JSON segments; SRT probe produced no valid cues |

Early interpretation:

- `apple-speech` had the shortest elapsed time and lowest peak memory use on
  this sample. User review of the full transcript found the output better than
  expected for a familiar long
  Mandarin conversation; mixed English terms were imperfect but
  recognizable.
- `paraformer` was the safest choice then for timestamps, SRT and speaker labels.
- `qwen3-asr` gave usable text, but its segments were too long for SRT in this probe.

### First speed comparison, 2026-02-25

Speed in multiples of real time, on an M1 Max, without model loading. From
[SPEC-008](_archive/SPEC-008-Dynamic-Model-Switching.md), section 12.2.

| Model | 60 s, mixed Chinese and English | 29 min, English | 23 min, mixed |
| --- | ---: | ---: | ---: |
| `sensevoice-small` | 58.9 | 79.1 | 83.3 |
| `paraformer` | 49.4 | 65.3 | 64.9 |
| `qwen3-asr` (8-bit) | 26.2 | 15.3 | 13.0 |
| `qwen3-asr-mini` (4-bit) | 36.3 | 21.5 | 9.3 |
| `parakeet` | 121.7 | out of memory | out of memory |

Short clips were misleading: both Qwen models slowed down on long audio, Parakeet ran
out of memory, and the FunASR models did not slow down.

### Qwen3-ASR with forced alignment and Sortformer

The retired pipeline kept stronger Qwen3 text on earlier samples but had costly,
fragmented and incomplete speaker segments on a real meeting.
