# Local ASR benchmark playbook

Use this playbook when a model, runtime, prompt, configuration, or pipeline change
could affect transcript quality, resource use, or failure behavior. Follow the
[model A/B procedure](model-ab-evaluation.md) for experiment isolation and
measurements. Use the [upstream A/B tool](upstream-ab.md) for upstream checks and
staging. This playbook defines what to freeze, score, and record.

## Triggers and axes

Choose exactly one axis. Change its identity between baseline and candidate.
Pin the other three to the same identities. Record the intended identities and
the actual identities from each run. Record source commits for both sides.
If the commits differ, check that the diff changes only the selected axis.

| Axis | Identity |
| --- | --- |
| Model | Primary and auxiliary model IDs, source, loaded weight digests, and precision such as BF16 or INT8. Record the full Hugging Face revision and loaded file hashes. For FunASR, record the ModelScope ref and local file hashes. ModelScope snapshot refs can move. Compare the [model manifest](model-manifest.json) before running and record any drift. |
| Runtime | Lockfile hashes, Python, backend, hardware, and installed package versions, including `mlx`, `mlx-audio`, and `funasr`. Give a reason for each package that does not apply. |
| Prompt or configuration | Exact prompt or prompt hash, language, seed, decoding settings, and response format. |
| Design | Pipeline stages, audio preparation, `chunk_duration`, split trigger and split rule for audio over 30 minutes, overlap, and timestamp offset policy. Record the actual trigger, including when it is over 50 minutes or splitting is disabled. |

Treat chunking and splitting as design changes. To test new weights and a
different split rule, run two comparisons with one change each.

## Run profiles

| Profile | Budget and execution |
| --- | --- |
| `production` | Use the effective gateway settings for the tested revision. Read upload, audio-duration, queue, and residency settings from [src/config.py](../../src/config.py) and record effective overrides. Record any applicable model-specific caps and deadlines from the gateway too. Apply the same production admission, timeout, and retry behavior on both sides. Record budgets the gateway does not impose as absent. The benchmark wall-clock limit still applies. |
| `strict` | Give both sides the same explicit per-attempt ceilings and memory reserve. Use one attempt per repeat, with no retries or fallback. Stop an attempt at its first cap and keep its failure in the results. |

Record the full-run wall-clock limit in seconds. Use it in place of a money
budget for local runs. Start the clock before warmup and count setup, cold
loads, warmups, and inference. At the limit, stop only run-owned processes,
keep completed measurements, and record which attempts did not run.

## Repeats and order

- Run each smoke or standard sample three times per side. Report all results,
  the median, and the spread. Three repeats help show whether a result is stable.
- Report `pass@1` (share of attempts that pass) and `pass^k` (all k attempts of
  a sample pass) per sample and side. Greedy MLX decoding is close to
  deterministic, so repeats mainly expose warm-up, thermal and memory effects;
  a single failing repeat still counts against `pass^k`.
- Run each extended sample once per side to bound elapsed time. A sample of
  50 minutes or more also gets one repeat if selected for a shorter suite.
  State the reason in the plan and label single-run timings as observations.
- Alternate which side runs first. For three repeats use baseline/candidate,
  candidate/baseline, then baseline/candidate. Reverse the starting order for
  the next sample. This also balances order across single-repeat samples.

## Failure classes

Record the first causal failure as the primary class. Record other contributing
classes in event order, with the stage and evidence for each. When two events
cannot be ordered, record that. Give `environment` first precedence, followed by
`budget_exhausted`, `runtime`, `output_contract`, and `content_check`.

| Class | Evidence |
| --- | --- |
| `none` | The attempt completed and all required checks ran and passed. |
| `runtime` | The runner or backend failed, such as a crash or an execution error. |
| `output_contract` | The response violates the expected protocol, such as malformed JSON, missing required fields, or invalid timestamps. |
| `budget_exhausted` | A deadline, token cap, or run memory ceiling stopped the attempt. Record the configured limit and observed value. |
| `environment` | The host or test setup invalidated the attempt, such as missing input, model drift, competing load, or unavailable hardware. |
| `content_check` | The transcript missed a required semantic check, such as speech lost at the tail, a repetition loop, or an error rate beyond the plan limit. |

Keep unmapped errors visible with the original sanitized error code and stage.
Hold the verdict if classification or evidence is incomplete. For example,
when a deadline kills a worker and the response is missing, record the deadline
as primary and the worker/response failures as contributing where observed.
These labels are for benchmark evidence only. Keep them out of production retry,
fallback, and retention decisions.

## Protocol and semantic checks

Check status, output shape, required fields, speaker-label format, and timestamp
order and bounds before scoring content. Use the
[existing upstream limits](upstream-ab-thresholds.json) as a source when setting
thresholds. The existing 0.05 s timestamp tolerance is for protocol bounds.
For drift, compare aligned words or segments against pinned reference times.
Record the matched fraction and the drift limit. Label A/B-only measurements as
baseline-relative deltas.

| Measure | Method |
| --- | --- |
| Chinese text | Character error rate (CER) against a human reference. Freeze character normalization and reuse [the upstream edit distance](../../scripts/upstream_ab.py). |
| English text | Word error rate (WER) and concatenated minimum-permutation WER (cpWER), in both verbatim and no-fillers forms. Use [word metrics](../../benchmarks/word_metrics.py) and [saved-transcript scoring](../../benchmarks/score_words.py). |
| Speaker attribution | Diarization error rate (DER) with the [RTTM/UEM scorer](../../benchmarks/diarization_metrics.py). Use the collars and scoring regions in the [model A/B procedure](model-ab-evaluation.md#4-score-and-measure-both-sides). Report both speaker counts. |
| Repetition or loop | Use the [saved-result repetition check](../../benchmarks/private_longform_analysis.py) as a screen. Record the repeat span, repetitions, and whether speech after it is covered. Listen to resolve legitimate repetition. |
| Tail coverage | Record the last valid timestamp and elapsed audio since it. Check the final speech window against reference timing or listening. Leading, interior, and trailing silence can be valid. A timer reaching the end does not prove the final words were transcribed. |

Report missing references, unmatched timestamps, and unavailable scores with
reasons. Use speech coverage and timing together when investigating truncation.

## Grader self-tests

Before grading a run, exercise each changed check on small, model-free
fixtures. Include a clean output and a fault the check must catch. Cover invalid
protocol fields, a timestamp outside its limit, a planted loop, a missing speech
tail, legitimate silence, and a speaker label swap. For a speaker label swap,
verify that permuting consistent labels preserves the score and incorrect
attribution changes it. Record expected and observed results. Hold use of a
grader that misses the fault or rejects the clean control.

## Suites

Use the [sample registry](benchmark-suites.json). A missing hash means the audio
is not ready to run. Pin the exact audio bytes, duration and excerpt offsets
before execution. Some registry durations are rounded from the source records.
Keep tuning and held-out recordings separate. An excerpt from a held-out
recording remains held-out even when it appears in a different suite.

| Suite | Use |
| --- | --- |
| Smoke | Short controls for the selected execution surface, from Mandarin single-speaker audio and the English AMI excerpt. |
| Standard | English multi-speaker AMI meeting for MOSS, Mandarin single-speaker speech, Mandarin speaker handoffs, the [silence false reject](https://github.com/austery/local-asr-service/pull/118), and YouTube [SOU7LLWCvd8](https://www.youtube.com/watch?v=SOU7LLWCvd8), the [Qwen loop case](https://github.com/austery/local-asr-service/issues/99). |
| Extended | Standard cases plus stride controls, a longer AMI meeting and a private recording over 50 minutes. Use it when long inputs, boundaries, or resource ceilings are part of the decision. |

Respect the selected model's supported language and duration. Record inapplicable
rows and why. For example, use a standalone benchmark for an approved MOSS trial
outside its HTTP duration limit. Keep its results separate from HTTP results.
Missing required hard-case results leave the comparison incomplete.

## Baselines and plans

Keep baseline records in Git as metrics and provenance only. Include scope,
sample IDs and hashes, revisions, grader identity, thresholds, measured values,
units, and verdicts. Retain a failed baseline as evidence. Rerun from a valid
baseline before judging the candidate.

Copy the template for the changed axis and fill it outside the worktree.

| Plan | Template |
| --- | --- |
| Model | [model.json](benchmark-plans/model.json) |
| Runtime | [runtime.json](benchmark-plans/runtime.json) |
| Prompt or configuration | [prompt-or-config.json](benchmark-plans/prompt-or-config.json) |
| Design | [design.json](benchmark-plans/design.json) |

Fill both changed-axis identities under `comparison` and the other three under
`pinned`. Resolve every `null` and the run-directory placeholder before starting.
For any inapplicable field, record an explicit reason in the run plan. Owner
thresholds, including any reused limits, need confirmation before the run.
Choose a run-specific private evidence directory and set the wall-clock limit.
Record the operational ceilings under `attempt_limits`, with the commands and
any 50-minute repeat exception in the run manifest.

## Run hygiene

1. Keep port 50700 running unless the owner's approval card authorizes a stop
   for this run. If stopping is approved, record the serving revision and
   restoration command first. Arrange automatic restart on success, failure,
   or cancellation. Run the approved smoke check after restart. Record the
   restart and smoke results, and make a restoration failure visible.
2. Put run outputs and intermediate transcripts in a private directory outside
   the worktree. Use `~/asr-bench-runs` or set `ASR_BENCH_ROOT` to a private
   root. The affected writers create new directories with mode `0700`.
   Evidence from runs before 2026-12-06 lives in
   `~/asr-bench-runs/legacy-runtime-validation`. To rebuild an old report,
   set `ASR_BENCH_ROOT` to that directory.
3. Use run-owned scratch directories for raw outputs and intermediate
   transcripts. Set up automatic cleanup when grading finishes or the run
   exits early, including on a handled failure or cancellation. Export the
   sanitized receipt before cleanup.

## Reference transcripts

Curated, human-checked references for public audio such as AMI and public
YouTube recordings may live in Git for before/after scoring. Pin their versions
and hashes. Keep references for private audio in a private directory outside
Git. Keep machine transcripts, intermediate transcripts, and raw run outputs
outside the worktree.

## Optional judge

Use an LLM judge only for pairwise comparison on long audio with no human
reference, after deterministic checks. Blind the side names and reverse order
to check position bias. Use human decisions on listening clips as calibration
labels. Start the clips at least 5 s before the compared region. Record the
judge identity, prompt hash, order, rubric, agreement with listeners, and
unresolved disagreements. Use the result to locate audio for review. Keep
human listening and deterministic evidence as the basis for the verdict.

## Decision

Use PASS, REVIEW, FAIL, and BASELINE_INVALID as defined in the
[A/B procedure](model-ab-evaluation.md#5-save-evidence-and-record-the-decision)
and the [upstream verdict guide](upstream-ab.md#verdict-and-recorded-inputs).
Apply the frozen thresholds to individual samples and repeats. Hold the
decision on missing evidence or an unresolved disagreement. Record the
measured trade-offs and the exact conditions of the result. Promotion is a
separate owner decision.
