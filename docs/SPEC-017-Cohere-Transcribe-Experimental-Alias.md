---
specId: SPEC-017
title: Experimental Cohere Transcribe 2.0 alias
status: Implemented (PR 125). Since PR 187 a result without complete word times returns HTTP 422
priority: P2
creationDate: 2026-12-08
relatedSpecs:
  - SPEC-010
  - SPEC-016
dependsOn: mlx-audio 0.6.10 (PR #124)
---

# SPEC-017: Experimental Cohere Transcribe 2.0 alias

## Status update (2026-12-30)

The owner retained `cohere-transcribe-2b` as an explicit opt-in for the
`qwen3-asr` repetition-loop fallback only. It is ineligible as a default.
PureSubs uses `qwen-loop-fallback.ts` to retry with
`response_format=verbose_json`. If any chunk reports unaligned words,
or a gateway chunk has spoken text (letters or digits) but no timed words, the gateway returns HTTP 422 for all
response formats.

The HTTP recheck at `7a95061` used `mlx-audio` 0.6.12 from `uv.lock`.
On R8009_M8018-excerpt, CER was 8.22% for Qwen and 11.40% for Cohere.
On ami-a-180, WER (verbatim / no fillers) was 15.61% / 15.03% for Qwen
and 9.30% / 8.39% for Cohere. On ES2004a, it was 19.55% / 16.58% for
Qwen and 16.45% / 14.47% for Cohere. Neither model triggered the loop guard
on those public references. On a private 53-minute Mandarin recording,
MLX Audio reported 2,370 unaligned words, and word timing stopped after about
2,570 of 3,207 seconds. The gateway returned HTTP 200 there; the new rule
rejects that output with HTTP 422, confirmed on the same recording at
`e287da8` (2026-12-31); the three public references still returned HTTP 200
with byte-identical output. See the [subtitle coverage recheck](../BENCHMARKS.md#cohere-subtitle-coverage).

## 1. Decision question

Should the gateway offer `CohereLabs/cohere-transcribe-2.0` (2B) as an
explicit, opt-in alias for two uses only?

1. Long multi-speaker or far-field recordings that do not go to MOSS
   (for example Mandarin meetings), where Qwen3-ASR loops.
2. A retry after the gateway rejects a Qwen3-ASR request for a repetition
   loop (as SOU7LLWCvd8 was on 2026-12-02, issue #99), instead of falling back
   to Paraformer.

Owner decision 2026-12-08: `qwen3-asr` stays the default for single-speaker
Mandarin and English. On his own near-field clips the owner judged Qwen's
text better, and on a 26.7-minute single-speaker YouTube recording
(53vlCZS-2zY) Qwen and 2B differed by 1.68% with no loop. The alias must not
change the passthrough default, MOSS routing, or any stored PureSubs alias.

## 2. Evidence so far (2026-12-08, Mac mini, mlx-audio 0.6.10)

Receipt: `~/asr-bench-runs/mlx-audio-0610-20261208/SUMMARY.md` (private).
Candidate revision: `CohereLabs/cohere-transcribe-2.0` commit `48365bd7…` (record the full SHA from the receipt when pinning).
Raw mlx-audio calls, not the gateway engine.

| Sample | Qwen3-ASR 1.7B 8-bit | Cohere 2B BF16 | Cohere Nano BF16 |
| --- | --- | --- | --- |
| ami-a-180 WER verbatim (no-fillers) | 15.61% (15.03%) | 9.30% (8.39%) | 10.63% (10.14%) |
| ES2004a WER verbatim (no-fillers) | 19.55% (16.58%) | 16.45% (14.47%) | 16.95% (15.20%) |
| AliMeeting R8001_M8004 CER (human ref) | rejected by the loop guard after 8.5 min | 36.63%, no loop | 45.01%, 4 short loops |
| zh 60 s / 300 s CER delta vs Qwen | baseline | 1.60% / 5.86% | 2.40% / 10.51% |
| Warm RTF | 0.058–0.104 | 0.043–0.058 | 0.014–0.031 |
| Peak MLX memory | 4.1–12.4 GB | 4.5–5.0 GB | 1.1–1.2 GB |

Round 3 (same day, human references, k=1):

| Sample | Qwen3-ASR | Cohere 2B | Cohere Nano |
| --- | --- | --- | --- |
| AliMeeting R8007 (31 min, 4 spk) CER | loop, rejected after 6.2 min | 46.98% | crashed (word alignment error) |
| AliMeeting R8008 (37 min, 3 spk) CER | **19.79%** | 21.00% | 27.25% |
| AliMeeting R8009 (28 min, 2 spk) CER | **9.66%** | 11.70% | 13.75% |
| AMI ES2004b (39 min) WER / no-fillers | loop, rejected after 4.4 min | 14.30% / 13.20% | 13.71% / 12.56% |

Across 7 long recordings (4 AliMeeting, 3 AMI), the production Qwen path
rejected 3 for repetition loops (R8001, R8007, ES2004b), after 4–8.5 minutes
each. 2B finished all 7 with no loop flag, peak MLX 4.7 GB versus 14 GB for
Qwen. When Qwen finished far-field Mandarin, it was 1.2–2.0 points more
accurate than 2B. Reliability favors 2B more than accuracy does.

Known gaps: English evidence is one meeting (ami-a-180 is the first 3 minutes
of ES2004a). Near-field Mandarin has no human reference. SOU7LLWCvd8 was not
run. Code-switching (Cohere card: SwitchLingua 7.05% for 2B) was not measured.
Chinese word timing is not evaluated by Cohere (card: en, fr, nl only).

Nano gets no alias. Its only advantage is speed and memory, and its Chinese
and code-switching quality are weaker.

## 3. Scope

In scope:

- Registry entry `cohere-transcribe-2b` (engine `mlx`), pinned to a full HF
  commit in `_MODEL_REVISIONS`. Capabilities: `timestamp=True`,
  `diarization=False`, `emotion_tags=False`, `language_detect=False`
  (upstream `auto` does not report the detected language).
- An engine path in `MlxAudioEngine` for this model, parallel to `_transcribe_moss`.
- Request validation in `src/services/execution.py`.
- `MODELS.md` entry and model-free tests. The Hugging Face pin lives in the
  registry and model reference. The upstream A/B manifest tracks ModelScope
  FunASR checkpoints.

Loop retry is caller-side (recommended): PureSubs resubmits the same audio
with `model=cohere-transcribe-2b` after a 422 whose error names a repetition
loop. The gateway keeps one explicit model per request; it does not switch
models inside a request. The PureSubs change goes to the PureSubs project as a
brief. Gateway-side automatic fallback stays an open owner option.

Out of scope: changing the default model, MOSS, Nano, diarization pairing,
cohere-metal (issue #123), PureSubs changes (a brief goes to the PureSubs
project instead).

## 4. Request contract

- Explicit only. Passthrough (`None`, `""`, `whisper-1`) never selects it.
  Reuse the MOSS pattern in `ExecutionPlan.validate(explicit=...)`.
  Reject both Cohere identifiers as startup models.
- `language`: one of the 14 Cohere codes (`ar de el en es fr it ja ko nl pl pt
  vi zh`) or `auto`. Map `zh-cn`, `zh_cn`, `cn`, `chinese` to `zh`, and
  `en-us`, `en_us`, `eng`, `english` to `en`. Reject anything else with `TranscriptionInputError`
  before startup or enqueue.
- `auto` is allowed but documented as weaker on short clips. Callers that know
  the language must pass it.
- Output formats: `txt`, `json`/`verbose_json`, `srt`, `vtt`.
- Duration: no new cap beyond the gateway's existing upload and duration limits.

## 5. Engine behavior

1. Call `generate_transcription(..., language=<code>, transcript_mode="verbatim",
   word_timestamps=True)` per gateway chunk. Cohere then splits each chunk into
   ~35 s windows at quiet points.
2. Keep the existing repetition guard (`_reject_repetition_loop`) on every
   gateway chunk.
3. **Subtitle cues come from words, not segments.** Upstream segments are
   35 s windows whose start/end are window bounds, so upstream SRT/VTT export
   would give 35 s cues. Build cues from `segment["words"]`:
   - end a cue at sentence punctuation (`。！？.!?`), at a pause of at least
     0.8 s between words, or when the cue reaches 7 s or 42 characters
     (CJK) / 84 characters (Latin);
   - never start a cue before the previous cue ends;
   - offset by `chunk.start_seconds`, as Qwen does today.
   Keep each aligned word intact. Give a cue a one-millisecond display
   interval if rounding or overlap would leave it with no duration.
   Tune the grouping thresholds on the tuning clip only.
4. JSON keeps the upstream `segments` and adds per-segment `words`
   (`word`, `start`, `end`, in seconds from the start of the recording).
5. Join segment and chunk texts at each boundary with the rule that Qwen also
   uses ([issue 164](https://github.com/austery/local-asr-service/issues/164)):
   no space next to CJK or fullwidth punctuation, or when the nearest letter or
   digit on both sides is Han or kana. Use one space otherwise. Spacing between
   words inside a cue keeps its rule: no separator for `zh`/`ja` or for `auto`
   when most letters are CJK, and a space otherwise.
6. Output contract checks, raising `TranscriptionOutputError`: word times
   finite, `0 <= start <= end <= duration + 0.05`, non-decreasing; text present
   but no words when subtitles are requested.

## 6. Residency and resources

One resident model as today. Switching between Qwen and Cohere reloads the
worker (~1.5 s Cohere load, warm). Peak MLX ~5 GB for 2B. No change to
`workers=1`, admission, or idle exit.

## 7. Acceptance before activation

Run with the [model A/B procedure](agents/model-ab-evaluation.md) through the
gateway path (not raw mlx-audio), the medium recordings for this alias in the
[sample registry](agents/benchmark-suites.json) plus:

- Near-field Mandarin with a human reference. Proposed public set: FLEURS
  `cmn_hans_cn` test (CC BY 4.0, small). Optional: one private clip of Lei's
  typical content with a hand-corrected reference.
- SOU7LLWCvd8 (Qwen loop case #99). This medium recording may wait until the audio
  is on disk.
- One natural Chinese–English code-switching clip.
- A second English meeting (ES2004b).
- Subtitle listening: 5 clips per language, each starting 5 s early.

Proposed thresholds (owner to confirm):

| Measure | Limit |
| --- | --- |
| Near-field zh CER | ≤ Qwen + 5% relative |
| English WER (no-fillers), each meeting | ≤ Qwen |
| Repetition loops | 0 |
| Uncovered speech tail | ≤ 2 s |
| Word timestamp bounds | 0.05 s, monotonic |
| Cue length | ≤ 7 s, none empty |
| Peak MLX | ≤ 8 GB |
| Warm RTF | ≤ Qwen |

## 8. Tests (model-free)

- Registry: alias resolves, revision pinned, passthrough never selects it.
- Validation: unsupported language and missing explicit model rejected before
  startup or enqueue.
- Cue builder: punctuation split, pause split, 7 s cap, CJK vs Latin length,
  chunk offset, monotonic output, text-without-words error.
- Output contract: non-finite, negative, out-of-range and decreasing word
  times are rejected (fault injection).
- Loop guard still fires on a planted loop for this model.

## 9. Impact radius and rollback

Touches Trunk (`mlx_engine.py`, `execution.py`) and the registry (model ID and
weights stay with the owner). Two-way: remove the alias and revision row.
Rollback leaves Qwen and MOSS untouched.

## 10. Order of work

1. Ship with the mlx-audio 0.6.10 upgrade (PR #124); the alias needs 0.6.10.
2. Codex implements on the Mac; Claude reviews.
3. The alias is explicit and opt-in, so it can be served before the section 7
   acceptance run. The thresholds in section 7 still decide any wider use.
