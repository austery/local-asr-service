# Local ASR benchmark playbook

Use this playbook when a model, runtime, prompt, configuration, or pipeline change
could affect transcript quality, resource use, or failure behavior. Follow the
[model A/B procedure](model-ab-evaluation.md) for experiment isolation and
measurements. Use the [upstream A/B tool](upstream-ab.md) for upstream checks and
staging. This playbook defines how much to run, and what to freeze, score, and record.

## How much to run

Match the run to the change. Take the smallest tier that covers it, and test
only the aliases and languages the change can affect. The tiers choose recordings
and repeats. They do not replace the HTTP request or isolated run that
[AGENTS.md](../../AGENTS.md) and the [impact radius map](impact-radius.md) ask for.
The [upstream A/B tool](upstream-ab.md) keeps its own rules: approval and a stopped
service. It runs the old and the new side once each.

For an upgrade of a runtime package or of model weights, choose the test in
[Upgrades](#upgrades-of-runtime-packages-and-weights) first. The tiers below are for
changes in this repository.

| Tier | Use it for | Budget per alias | MOSS, from measured recordings |
| --- | --- | ---: | ---: |
| None | Changes that cannot alter the audio, prompt, options, weights, runtime or worker job. A change to output parsing or validation may replay saved raw output if that covers all changed behavior. Send one HTTP request too if the response or status can change | 0 | 0 |
| Small | Engine, worker or gateway code that should leave the output identical | 10 min | about 5 min |
| Medium | Prompt, decoding options, audio preparation, chunking, or limits on duration, tokens or memory | 45 min | about 40 min |
| Full | New weights or precision, or an alias opened to a new language or kind of recording | 180 min | about 2 h |

The recordings are in the [sample registry](benchmark-suites.json), in run
order. Paraformer, Qwen and Cohere need about 10 minutes for medium. A unit test
rejects a list that exceeds its budget. MOSS times are estimated from single recordings in the
December 28 acceptance runs for [PR 153](https://github.com/austery/local-asr-service/pull/153)
and the [HTTP timings](../../BENCHMARKS.md). The rest are estimates from the planning
rates, which are set high on purpose. For MOSS they give 9, 38 and 162 minutes.
The budget covers one pass of the candidate. Add time for setup and for any
baseline or repeat to the wall-clock limit of the run.

**Stop as soon as the answer is known.** Every attempt must first pass the protocol
checks and the frozen limits below, including memory where the change affects it.

1. Run the recordings most likely to fail first. A failure that the saved baseline
   does not have ends the run.
2. Compare each output with the saved baseline. If text, times and speakers are
   all identical, the quality comparison passes. It needs no scoring or listening unless
   the plan requires it. The tier passes when all other required checks are done too.
3. If a small run differs, go to medium. If a medium run differs, score the
   recordings that have a reference and listen to the changed ranges in the others.
   Unless the plan froze a stricter limit, accept up to 1.0 point more cpCER, cpWER,
   CER or WER on each recording, with no new failure, lost speech or wrong speaker
   count. Beyond that, reject the change or run the full tier.
4. A full run starts with the medium recordings. If the candidate fails there, skip the rest.

**Do not rerun the baseline** while its weights, Python and package versions, prompt, options, audio
preparation, chunking, limits, execution path, backend, hardware and input hashes
match the saved ones. A new source commit alone does not count as a difference if its
diff touches none of these and none of the checks whose results are reused. If one differs, rerun the baseline only on
the recordings needed. If only the reference or grader changed, rescore the saved
output instead of rerunning. Compare a new model with the saved output of the model it
would replace.

### Upgrades of runtime packages and weights

Choose the row before you plan anything. Read the source and lock-file differences between
the two versions. The version number and the release notes are not enough.

| Situation | Test |
| --- | --- |
| The new version has nothing that we need | Skip the upgrade |
| It does not touch code that we use | Unit tests only. The service keeps running |
| It touches one or two places in transcription | One recording for each changed behavior and one real meeting, about 10 minutes |
| New weights, or a large change in inference code | The full tier, when the Mac is idle and at a time that the owner chooses |

- **Real-model rows:** the last two rows compare the old and the new version on the same
  recordings. Use [`upstream_ab.py`](upstream-ab.md). It does not accept every package. For
  the others, such as PyTorch, follow the [model A/B procedure](model-ab-evaluation.md) with
  one environment for each version. The choice of the row stays the same.
- **Do not skip** a security fix, or a version that another needed upgrade depends on.
  Choose one of the other rows for it.
- **Unclear effect:** choose the next larger test. This comes first, for every model.
- **Fallback models:** they need less than a default model. If you know what changed and two
  rows fit, choose the smaller test.
- **Shared packages:** if the lock-file difference changes a package that inference shares,
  such as PyTorch, and the row says unit tests only, also run one short recording and compare
  it with a saved output, in a separate environment. That run loads a model, so it needs
  the owner's approval. If the package changes how our models compute, this is not enough:
  choose one of the last two rows.
- **Cost:** count the service downtime and the preparation too, not only the run time.
- **A difference in a small run:** extend the run only when you cannot explain the difference
  from the code or a reference. For upgrades this replaces step 3 above, but its limits for
  accuracy still apply.
- **Repeats of the old version:** run it against itself only when its known variation could
  change the verdict. With FunASR 1.4.29, Paraformer runs of the same six recordings varied
  by 0.00 points in CER and by at most 0.13 points in cpCER on 2027-01-01
  ([record](../2027-01-01-funasr-150-upgrade.md)). Measure other models before you rely on
  such a number.

### What each hard case is for

| Recording | What it showed | Shorter audio shows it |
| --- | --- | --- |
| V5, 51 min | MOSS ended at 40 minutes with the official prompt, while ten other recordings passed. It also has the highest memory peak | No. Both grow with output length |
| R8007_M8010, 31 min | Closest to the MOSS token cap (29,549 of 32,768), slowest per audio hour, most overlap | No for the cap |
| R8003_M8001, 34 min | With our prompt and the uploaded MP3, MOSS covered nothing after 18:16, reached the token cap and returned 422, twice. The saved raw text of the second run shows one character repeated to the cap. Conditional, see below | Not tested |
| ES2004a, 17 min | English control. One run on MP3 input split a speaker | Not tested |
| ami-a-180, 3 min | A false rejection around silence | It is the short clip |
| SOU7LLWCvd8, 34 min | Qwen repetition loop. The video is private now, see below | Not tested |
| phase3-zh-long, 53 min | Qwen and Cohere joins and coverage on long input | No |

In rounds 3 and 4 the other seven Mandarin meetings did not change the ranking: MOSS had a lower
cpCER than Paraformer on every one of the eight. They matter when two models are close,
so they are in the full tier only.

**SOU7LLWCvd8 cannot be fetched.** On 2027-01-01 the video was private, and a search by file
name found no copy of the audio on the owner's Mac. Until the owner chooses a replacement,
the medium and full tiers for Qwen and Cohere do not cover this loop. State that in the plan
and in the result.

**Two of them run on condition,** outside the medium budget. The plan names the prompt,
the input file or files and the expected outcome. Skip them for an alias or revision
that does not accept Mandarin.

- **R8003_M8001, for a change to the MOSS prompt or to audio decoding.** Upload the MP3
  over HTTP, because the registered PCM file
  [finished without the loop](../2026-12-28-moss-dots-mandarin-round4.md#prompt-and-early-stop).
  Accept a complete transcript or an explicit 422, even if the baseline finished. Here such
  a 422 is an expected outcome, not a new failure: it does not end the run or reject the
  change. Still record its failure class and keep the raw output. A 200 with a loop or
  missing speech fails. Expect about 9 minutes, estimated from the PCM run, or the measured
  16 to 17 if it loops. The official prompt failed on V5
  and finished here, and ours did the reverse, so a new prompt can move the failure to
  yet another recording.
- **R8009_M8019, for a change to the order tolerance or the audio encoding.** It adds
  about 12 minutes on MOSS. With our prompt, one start stepped back 0.04 s on the
  registered MP3 decode and 0.14 s on the original WAV.

Add a recording to small or medium only if it catches a fault the present ones miss,
and stay within the budget.

### What each tier cannot show

- **Small:** early stops, token caps, memory growth, loops on long audio, and small accuracy changes.
- **Medium:** a fault that appears only on some other recording, and an average accuracy change
  across meetings. Two long recordings cannot represent all speech. The R8003_M8001 loop
  was such a fault.
- **Full:** conditions outside the set, such as heavy noise, other accents or languages.

### Keep the Mac usable

- **Each recording is one unit.** Save its result before the next one starts. A
  runner must be able to stop after the current recording and later continue
  without repeating finished ones. The longest MOSS unit takes about 18 minutes.
- **Quality runs do not need an idle Mac.** Start when available memory covers the
  saved peak plus 6 GiB, and stop the run-owned process below 6 GiB. In one
  [English test](../2026-12-28-moss-dots-mandarin-round4.md#coexistence-with-a-local-language-model)
  a busy local language model made MOSS 1.85 times slower and left the transcript
  unchanged. Do not judge speed or peak memory from such a run. Run V5 on MOSS only
  when no local language model is loaded: beside a busy one it
  [fell below 6 GiB](../SPEC-019-MOSS-Mandarin-Multi-Speaker.md#6-verification) and was stopped.
- **Speed and memory claims need an idle Mac.** Ask the owner for a time window and
  name its length. Behavior under load needs a run only if the change affects
  memory or deadlines, and then only R8007_M8010.
- **Run small at any time.** Tell the owner before medium. Run full overnight,
  or in pieces when the owner agrees. The rule on port 50700 below still applies.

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

- Run each recording once. Greedy decoding is close to deterministic, so
  repeats mostly show warm-up, heat and memory effects. After an unexpected
  result, stop the tier. That recording may then run once more to find the cause.
  The first result stands, and both are reported.
- Run a recording three times per side only to support a speed or memory claim.
  Report all results, the median, and the spread. Use recordings under 50 minutes
  for this. Label single-run timings as observations.
- Report a recording that failed in any attempt as failed.
- When both sides run, alternate which side runs first. For three repeats use baseline/candidate,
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
| `environment` | The host or test setup invalidated the attempt, such as missing input, model drift, load that breaks a speed or memory measurement, or unavailable hardware. |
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

The registry lists the small, medium and full recordings of each alias. They
replace the earlier smoke, standard and extended suites. The hashes of the
whole Mandarin meetings, the interviews and IS1009a are those of the decoded PCM16 files in the
[round 3 record](../2026-12-27-dots-moss-paraformer-round3.md#input-fingerprints).
Record the hash of the uploaded file as well when a run sends MP3. V3 to V5
have no reference. The ES2004a hash is the original WAV, the English control. The
ES2004b hash is the decoded MP3 of round 3. Compare results
across input variants only in a declared encoding test that pins both files, changes only
the encoding and holds everything else fixed.

Respect the selected model's supported language and duration. Record inapplicable
rows and why. Mandarin MOSS rows need a revision that accepts Mandarin. For an
English-only MOSS change, V5, R8007_M8010 and R8009_M8018-excerpt do not apply. Keep
ami-a-180 and ES2004a. At medium, also run ES2004b over HTTP. It exceeds one English pass of 30 minutes, so
it tests the split path. A standalone run of it compares one pass only. Use a standalone benchmark for an approved MOSS trial
outside its HTTP duration limit. Keep its results separate from HTTP results.
If a listed recording is not on disk, skip it, name it in the report and state which
fault was therefore not tested. Any other missing hard-case result leaves the
comparison incomplete.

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
any diagnostic or measurement repeats in the run manifest.

## Run hygiene

[ADR-007](../ADR-007-Audio-And-Transcript-Privacy.md) sets the privacy rules for recordings,
transcripts and what cloud agents may read.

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
   Keep one accepted baseline output per alias and recording, with its raw model
   output, in the private root. Keep the raw output of a failed recording too.
   Small and medium runs depend on them.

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
unresolved disagreements. For private recordings, a cloud judge gets only the
doubtful transcript text and never audio, as [ADR-007](../ADR-007-Audio-And-Transcript-Privacy.md) requires.
Use the result to locate audio for review. Keep
human listening and deterministic evidence as the basis for the verdict.

## Decision

Use PASS, REVIEW, FAIL, and BASELINE_INVALID as defined in the
[A/B procedure](model-ab-evaluation.md#5-save-evidence-and-record-the-decision)
and the [upstream verdict guide](upstream-ab.md#verdict-and-recorded-inputs).
Apply the frozen thresholds to individual samples and repeats. Hold the
decision on an unresolved disagreement or on missing evidence that is still required
after the documented skips. Record the
measured trade-offs and the exact conditions of the result. Promotion is a
separate owner decision.
