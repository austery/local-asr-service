# Gateway audit decisions

## Qwen on the 53-minute Mandarin recording

The [Phase 3 recording](_archive/SPEC-014-Apple-SpeechAnalyzer-Integration.md)
contains 3,206.752 seconds of audio. Both measurements used the cached
Qwen3-ASR 1.7B 8-bit checkpoint and mlx-audio 0.6.8. The service was stopped.
Each run used a fresh process. Inference time excludes model loading.

| Path | Output | Seconds | Peak RSS (MiB) | Peak MLX allocation (MiB) | Last segment end (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Upstream, whole file | SRT | 197.5 | 5,128 | 13,430 | 3,206.752 |
| Previous gateway, overlapping windows | JSON | 194.1 | 4,498 | 3,723 | 3,236.768 |

These are single runs with different output writers. Neither memory counter
measures total unified-memory use. After removing whitespace, the two transcripts differed by 537 character edits.
Their first 60 characters matched. Their last 60 characters differed. There is
no human reference for this comparison. The whole-file result had three timed
segments. The previous gateway made three upstream calls and returned five
segments. The final timestamp alone does not establish recognition accuracy.

Retain bounded windows for long recordings. The retired CHUNK_OVERLAP_SECONDS
setting has no effect. Use contiguous source intervals
and add each source cut point to the timestamps within that window.
Use the same source offsets for structured JSON and subtitle cues. Revisit the
outer split if an upstream version produces complete output at a comparable
memory cost on the same recording.

## HTTP compatibility and deferred work

PureSubs requests verbose JSON and reads its segments. Keep the existing JSON
envelope for text. Return WebVTT for VTT requests and null for unknown duration.
PR #107 retired the MOSS and Apple Speech HTTP entries. PR #108 restored timed SRT for Qwen.

The upload copy can block the event loop under a slow reader. Measure latency
on a real batch before changing that path. The [FunASR patch retirement
conditions](SPEC-010-Dependency-Management-And-Dependabot.md#5a-when-a-runtime-upgrade-is-worth-doing)
remain open.
