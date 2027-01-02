# Model and runtime A/B evaluations

Use this procedure to verify a model, configuration, or runtime change in this
gateway, and to measure a candidate on its code and scorers.

Since 2027-01-01 the owner chooses new models and runtimes in a separate private
repository, `local-model-eval`. It decides whether a candidate is worth a run, sets
the priorities for each use, and keeps the verdict and the conditions for a retest.
New selection reports go there. Reports already in this repository stay here, and
this page is complete without access to the other one.

For upstream runtime and weight upgrades, first choose the test in the
[upgrade table](benchmark-playbook.md#upgrades-of-runtime-packages-and-weights). If it
compares both versions of a package or model that the tool accepts, use
[`scripts/upstream_ab.py`](../../scripts/upstream_ab.py) as described in the
[upstream A/B guide](upstream-ab.md) and follow
[SPEC-010 §5a](../SPEC-010-Dependency-Management-And-Dependabot.md#5a-when-a-runtime-upgrade-is-worth-doing).
For the other packages, such as PyTorch, use the procedure on this page with one
environment for each version. For other changes, first choose the [run size](benchmark-playbook.md#how-much-to-run). It decides
which recordings to run and whether a saved baseline can be used.

## 1. Freeze the comparison

- Write the decision as a question. Name the baseline, candidate, affected
  aliases, and expected benefit. Set quality, performance, and resource limits
  before the run. Record what evidence will permit adoption.
- Freeze the source commits, lockfile hashes, Python and installed package
  versions, backend, seed, and inference options. Record all intentional
  differences between the two sides.
- Pin all model weights for model evaluations in the Hugging Face (HF) cache
  by full commit revision. Include aligners, diarizers, and auxiliary models.
  Record repository IDs, revisions, and loaded file hashes. Pin processor files
  too. Stage them before the run and resolve the pinned snapshots offline.

## 2. Pin the inputs and tuning

- Use the same approved audio bytes and reference files for both sides. The one
  exception is a declared encoding test, which pins both input files. Record
  SHA-256 hashes, language, duration, and source offsets for excerpts. Hash
  human word references, speaker timelines (RTTM), and scoring regions (UEM).
  Record any full-recording fallback when a UEM is unavailable.
- Cover short clips, representative long audio, and the affected conditions.
  Select controls such as silence, overlap, speaker handoffs, or a chunk
  boundary as needed. Check the end of long recordings as well as the start.
- Declare a tuning clip and held-out recordings before tuning. Tune prompts,
  chunking, thresholds, and clustering on the tuning clip. Freeze the settings
  before scoring the held-out recordings. If settings change, record a new
  comparison and use fresh held-out evidence.
- Use automatic speaker counts for the main comparison. Report runs given the
  true speaker count as separate oracle rows. Use those rows to measure the
  effect of known counts.

## 3. Isolate the run and set resource guards

- Use a dedicated worktree and a separate `uv` environment for each side.
  Give each side its own output and temporary paths. Follow the upstream A/B
  guide for runtime staging and cache isolation.
- Leave the service on port 50700 alone unless an owner decision card
  authorizes a stop for this run. If the card authorizes a stop, restart the
  service after success or failure and record the restoration check.
- Run one fresh inference process at a time. Set a deadline, a minimum host
  memory reserve, and applicable RSS and MLX allocation ceilings per candidate.
  Measure the reserve before launch and during inference. Other local apps can
  hold enough memory to block a run.
- Refuse to start below the reserve. If a guard fires during the run, stop
  the owned process. Save the limit, observed value, candidate, clip, and stop
  reason. Keep metrics from completed clips.
  [Existing guard example](../../benchmarks/diarization_poc.py)

## 4. Score and measure both sides

- Score diarization error rate (DER) with the
  [existing RTTM/UEM scorer](../../benchmarks/diarization_metrics.py). Use 0.25 s
  and 0 s total centered collars, include overlap, and use one speaker mapping
  per recording. Report reference and hypothesis speaker counts.
- Score word error rate (WER) and concatenated minimum-permutation WER (cpWER)
  against human references with [word metrics](../../benchmarks/word_metrics.py).
  Freeze normalization and the scoring window. Use
  [`score_words.py`](../../benchmarks/score_words.py) to score saved AMI
  transcripts. Report both the verbatim and the no-fillers normalization.
  Some models drop filler words such as "um" by design, and verbatim scoring
  counts each one as a deletion. Record a reason for each unavailable score. Label edit rates
  between two machine transcripts as baseline-relative deltas.
- Time cold model load in a fresh process. Time warmed inference separately
  with the same warmup on both sides. Report any HTTP elapsed time separately.
  Compute real-time factor (RTF) as inference seconds divided by audio seconds.
  Repeat with the candidate order reversed before making a performance decision.
- Record peak resident set size (RSS) and its scope, either process or process
  tree. Record peak MLX allocation separately where applicable. Record units
  and any warmup included in the peaks.
- Check output errors, repetition, timestamp bounds, token caps, and coverage.
  Listen to changed ranges, handoffs, and the tail. Start each listening
  clip at least 5 s before the first compared segment, so a clip does not cut
  a sentence that one model times earlier than the other. Record timestamps and the
  listening decision without copying private transcript text.

## 5. Save evidence and record the decision

- Use the [benchmark playbook](benchmark-playbook.md) to select a plan and
  private workspace outside Git. The default evidence root is
  `~/asr-bench-runs`. Set `ASR_BENCH_ROOT` to use another private root.
  Save a manifest with the frozen comparison, commands, inputs, revisions,
  and thresholds. Keep metric sidecars, guard stops, and listening notes with
  the run receipt. Follow the playbook for raw output retention and cleanup.
- For the long-form English matrix, run
  `uv run --no-sync python -m benchmarks.longform_report`. Pass
  `--run-root` for a different run directory outside Git. The command reads
  existing score sidecars and writes `REPORT.md` and `report.json`.
  Keep historical evidence in place. The long-form tools look for corpus
  inputs under the selected root. To reuse historical inputs, point private
  input paths such as `nemotron-diarization-poc/media` and
  `nemotron-diarization-poc/references` at the retained corpus. For report
  reads, `--poc-results` accepts the retained diarization sidecar directory.
  For runtime upgrades, keep the report of the upstream A/B tool if the upgrade needed one.
- Record the verdict as PASS, REVIEW, FAIL, or BASELINE_INVALID. Compare the
  results against the frozen limits. Record open reviews, stops, missing
  evidence, and the condition that would resolve each hold. Link the run receipt
  from a sanitized decision summary.
- Record merge, activation, and live acceptance as separate events. Keep the
  rollback reference and any service restoration evidence with the decision.
