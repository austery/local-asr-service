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

### qwen3-asr-mini (Qwen3-ASR-1.7B-4bit) — Removed 2026-02-25

- **Short audio**: 36.3x RTF (60s) — looked promising
- **Long audio**: 9.3x RTF (23min) — 4× degradation due to autoregressive token dependencies
- **Verdict**: Inferior to `paraformer` for the primary use case. `qwen3-asr` (8-bit) retained for English short clips with lower memory than paraformer.

### parakeet (parakeet-tdt-0.6b-v2) — Removed 2026-02-25

- **Short audio**: 121.7x RTF (60s) — fastest model tested
- **Long audio**: ❌ Metal OOM crash on >5min audio
- **Root cause**: MLX Metal memory budget exceeded on full-length sequences; chunking threshold (50min) too high for this model
- **Verdict**: Cannot be used in production until OOM is fixed. Re-evaluate if chunking is implemented per-engine.

## Paraformer and SenseVoice

SenseVoice Small was retired on 2026-12-08.

| Dimension | SEACO-Paraformer | SenseVoiceSmall (retired) |
|-----------|--------------------------|-----------------|
| Architecture | Non-autoregressive encoder-decoder + CIF | Non-autoregressive encoder-only |
| Mandarin CER | **1.95%** | 2.96% |
| Mixed CER | 9.65% | **6.71%** |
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
- `paraformer` remains the structurally safest long-form meeting path when
  timestamp density, SRT correctness, and diarization matter.
- `qwen3-asr` can produce usable long-form text when given the runtime's expected
  language value, but its long-audio segment granularity is too coarse for SRT or
  downstream speaker/timeline workflows in this probe.

### Short Audio (60s, two-speaker English conversation, 2026-02-25)

| Model | RTF | Realtime | Notes |
|-------|-----|----------|-------|
| `paraformer` | 0.13 | 7.6x | Slower on short clips |
| `sensevoice-small` (retired) | ~0.067 | ~15x | No timestamps |
| `qwen3-asr` | 0.028 | 36.3x | Good on short clips |

### Long Audio (23min, bilingual conversation, 2026-02-25)

| Model | RTF | Realtime | Notes |
|-------|-----|----------|-------|
| `paraformer` | **0.015** | **65.3x** | 🏆 Best — FunASR batch processing scales with length |
| `qwen3-asr` | 0.107 | 9.3x | Autoregressive degradation on long sequences |

**Key insight**: Short-audio benchmarks are misleading. Always test with ≥10min samples for production decisions.

### Qwen3-ASR with forced alignment and Sortformer

The retired pipeline kept stronger Qwen3 text on earlier samples but had costly,
fragmented and incomplete speaker segments on a real meeting.
