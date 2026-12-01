# Qwen long-audio evaluation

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

## Candidate verification

At the default 50-minute ceiling, the candidate split the 3,206.752-second
recording at a detected silence at 2,443.9271875 seconds. Rejoining both files
restored all 51,308,031 source PCM frames byte-for-byte. A separate test with
a nonintegral sample boundary failed when one sample was removed at each cut.

An isolated HTTP run used a five-minute ceiling to exercise eleven windows
while the foreground service retained its memory reserve. Qwen returned a
WebVTT document with eleven nonempty cues and a final end at 00:53:26.752.
One pair of rendered cues overlapped by one millisecond. Both starts remained
ordered. The source windows share no samples. The 60-second English fixture
also returned timed SRT. The five-minute run returned eleven structured JSON
segments and a final end of 3,206.7519375 seconds. A separate 60-second
Paraformer HTTP run returned 20 timed segments and a null recording duration. The default-ceiling long HTTP trial was interrupted
by the reserve monitor before completion.

## HTTP compatibility and deferred work

PureSubs requests verbose JSON and reads its text and segments in
`LocalWhisperService.ts`. It times its own requests and does not consume the
response duration. Newly stored transcripts can change around a cut point.
A code revert affects subsequent requests. Existing transcripts require
retranscription to replace them. Keep the existing JSON
envelope for text. Render WebVTT from model segments so spoken subtitle syntax
stays in the cue text. Reject unrepresentable intervals with HTTP 422, including
intervals whose endpoints round to the same millisecond. Return null for unknown duration.
On December 1 the owner chose null for Paraformer even when every sentence
has a known endpoint. The pinned upstream result provides sentence times
without a recording duration. A trailing silence can extend past the last word.
PR #107 retired the MOSS and Apple Speech HTTP entries. PR #108 restored timed SRT for Qwen.

The upload copy can block the event loop under a slow reader. Measure latency
on a real batch before changing that path. The [FunASR patch retirement
conditions](SPEC-010-Dependency-Management-And-Dependabot.md#5a-when-a-runtime-upgrade-is-worth-doing)
remain open.
