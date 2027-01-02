# Isolated upstream A/B

Use this tool to find and test upstream runtime and model-weight updates.
Follow the decision policy in
[SPEC-010 §5a](../SPEC-010-Dependency-Management-And-Dependabot.md#5a-when-a-runtime-upgrade-is-worth-doing).

1. The scheduled job runs `scripts/upstream_monthly.py`. It checks upstream
   metadata from a fresh export of `origin/main` using GET requests.
   It opens `Upstream candidates YYYY-MM` for candidates and
   `Upstream check failed YYYY-MM` for failures. A failed request produces an
   error for that item and a nonzero exit status.
   Read the dated JSON and Markdown reports and the run log in
   `~/Library/Logs/local-asr-service/upstream-check`.
   Use `--dry-run` to run the check and list open issues, then print any
   issue that would be opened.
   ModelScope reports additions, removals and changes in file size, SHA-256
   or per-file commit. The report lists paths whose upstream SHA-256 is
   unavailable. Both manifest generation and the ModelScope check exclude
   `.gitattributes`. Other changes confined to docs, images, examples or Git
   metadata do not produce a candidate. PyPI ordering includes non-yanked
   prereleases.
2. Choose the test for the upgrade in the
   [benchmark playbook](benchmark-playbook.md#upgrades-of-runtime-packages-and-weights).
   Continue here only if it asks for a comparison of both versions.
3. Pick a candidate from the printed `ab --candidate` commands. Use
   `ms:vad@master` for a ModelScope branch or tag, `hf:<repo>@<commit>`
   for a full Hugging Face commit, or `pkg:funasr==X.Y.Z` for a package
   version. Repeat `--candidate` to test a combined change. ModelScope refs
   can move between `check` and `ab`. Review the loaded file hashes.
4. Get explicit approval from the owner for each A/B run that stops the
   service. Stop the service before starting A/B and keep it stopped until
   both sides finish. Restart it when the run ends, even if it fails. Use an
   empty output directory on the volume that holds the main model caches.
   Run the tool from a provisioned environment, or call it with the primary
   checkout's Python interpreter.

   ```sh
   uv run --no-sync python scripts/upstream_ab.py ab \
     --candidate pkg:funasr==X.Y.Z \
     --clips APPROVED_CLIP_DIR --clips DERIVED_CLIP_DIR \
     --out "$HOME/asr-bench-runs/AB_DIR"
   ```

   Keep the output directory outside any Git worktree.

5. Read `report.md` and `report.json`. Read the runner logs and raw JSON
   under `baseline/<alias>/` and `candidate/<alias>/` for transcript and
   snapshot evidence. Proceed on PASS. Hold the update on FAIL or while a
   REVIEW is unresolved. Listen to changed audio ranges and check the runner
   evidence to resolve REVIEW. Fix an invalid baseline and rerun the comparison.

   For private clips, an agent does not open the raw JSON as a whole. It extracts metrics with a
   local script and reads only the doubtful passage. A person does the listening. See
   [ADR-007](../ADR-007-Audio-And-Transcript-Privacy.md).

Use `--only CLIPNAME` to run a smaller sample. Pass `--models ALIAS ...` to
override the selected aliases. Overrides for FunASR, VAD, punctuation, and
CAM++ select Paraformer. An MLX package override selects Qwen3-ASR.

The clip list uses `zh-` and `en-` prefixes for language. The committed clips
are Mandarin. To compare on English audio, supply an owner-approved clip list
with `--clip-manifest` using the same fields and `en-` file names. The runner
checks each selected clip against the recorded SHA-256.

## Schedule

A per-user LaunchAgent on the owner's Mac runs at 09:00 on the first day
of each month. It runs `uv run --no-project python scripts/upstream_monthly.py`
with the primary checkout as its working directory. It uses an absolute
`uv` path and keeps its own stdout and stderr outside the repository. Update
the primary checkout before pointing the LaunchAgent at the script. If GitHub
is unreachable, the run exits nonzero and leaves only the local log. Run it
again by hand.

## Test a Paraformer package upgrade

Choose a test size using the [upgrade table](benchmark-playbook.md#upgrades-of-runtime-packages-and-weights).
Run the command without `--go` to check local inputs and host availability. Add `--go`
to run the selected recordings in sequence.

```sh
uv run --no-sync python scripts/upgrade_test.py run pkg:funasr==X.Y.Z \
  --size small --data /path/to/data --out /path/to/private-output --control
```

The data directory holds `audio/` and `refs/`. Use `--size small`, `--size medium`,
or `--list LOCAL.json` with the upstream clip-manifest format. Clips absent from
the recording registry (`docs/agents/upgrade-test-data.json`) get only the upstream comparison.
Choose an empty or new output directory outside Git worktrees. The command sets its
mode to `0700`. An interrupted run needs a fresh output directory for the next attempt.

The main run requires a target version different from the installed baseline.
With `--control`, the tool runs the baseline version against itself on the
selected recordings with references. Recorded variation requires matching Python
and package versions, audio and reference hashes, and complete metrics. The
registry pins audio and reference hashes under `recordings` in each variation entry.
Use `--control` if no recorded variation matches. With `--accuracy-only`,
the verdict covers accuracy, structure and provenance. Speed and memory are
unjudged. HTTP requires separate evidence.

Replay a saved A/B with `score --main DIR [--control DIR] --data DIR [--out DIR]`.
Pass the upstream A/B directories, such as `OUT/main` and `OUT/control`.
Replay verifies input hashes again. An incomplete step or older output without
wheel proof requires REVIEW. PASS requires at least one recording judged by CER.
An omission that no old run has requires REVIEW, even if the total omission time did not rise.
The upgrade reports contain metrics and verdicts. The upstream A/B logs and raw
results can contain transcripts. Keep them inside the private output directory.

Exit codes are 0 for PASS, 1 for REVIEW, 2 for FAIL and 3 for refusal. A clear
dry run returns 1 because it has no measured verdict.

## Isolation

- In normal mode the command probes TCP port 50700 and the ports from the primary checkout
  and worktree service config on `127.0.0.1`. It sends no HTTP request.
  It checks again before each runner. Keep the service stopped throughout
  the run because a TCP probe is a point-in-time check.
- The baseline uses the primary checkout's `.venv/bin/python` unless
  `--baseline-python` selects another interpreter. A package candidate
  creates a run-local venv with the same Python. It exports frozen production
  requirements with `uv export --frozen --no-hashes --no-emit-project --no-dev`,
  replaces the requested versions and installs the result into that venv.
  If package pins conflict, select compatible versions together. The raw
  records include the installed versions on each side.
- Each side gets its own cache roots, home, and temporary directory. The
  tool clones only the selected model trees. It uses the macOS
  `clonefile` call for each regular file. This is the same copy-on-write
  mechanism as `cp -c -R`, which can fall back to a full copy. The system
  call reports unsupported volumes as errors. A Hugging Face snapshot may
  retain its relative links to blobs inside the cloned tree.
- The candidate downloads each ModelScope override into a fresh model
  directory and stages each Hugging Face override at its specified commit.
  Downloads use the candidate interpreter and explicit cache destinations.
  Both inference sides use the production registry and engine factory.
  Runner-local hub wrappers enforce local reads and select the staged Hugging
  Face commit even when the registry has a different pin.
- The tool runs each side and alias in a fresh subprocess. It runs them
  sequentially, fixes the random seeds and requires MPS for FunASR. It
  uses MLX GPU for Qwen3-ASR. The runner warms up once on the first
  clip, then times every clip including the first. It records load time
  separately and measures peak RSS before hashing the isolated snapshots.
- The main cache comparison lists paths, sizes and nanosecond modification
  times, including hidden metadata. The tool writes both inventories even
  when a runner fails. The inventories can detect changes in those fields.
  A/B hashes are computed only in the run-local model trees. The tool
  removes the temporary venv and cache clones when the run exits normally.

## Hub behavior in the installed runtime

Checked on 2027-01-01 against the source of FunASR 1.5.0 and ModelScope 1.32.0. Check it
again when one of them changes.

- FunASR `download_from_ms` (`funasr.download.download_model_from_hub`) maps the aliases
  `fsmn-vad`, `ct-punc` and `cam++` to ModelScope repository IDs with `name_maps_ms`. Its
  helper `get_or_download_model_dir` calls ModelScope's `snapshot_download` with a revision
  and a user agent. `AutoModel.__init__` builds separate VAD, punctuation and speaker models
  and passes a revision for each only if the caller sets one. Otherwise `download_from_ms`
  uses `master`. The project engine sets VAD and punctuation for FunASR models and CAM++ for
  Paraformer. [FunASR engine](../../src/core/funasr_engine.py)
- ModelScope `get_model_cache_root` returns `MODELSCOPE_CACHE` plus `models/`. All three
  auxiliary aliases use this directory. `create_temporary_directory_and_cache` uses an
  explicit `cache_dir` directly, so the runner passes the `models/` directory for the same
  layout.
- `FUNASR_MODELSCOPE_LOCAL_ONLY=1` makes `download_from_ms` read only the local cache, and a
  missing snapshot is an error. FunASR's `disable_update` only skips its package version
  check. The runner does not use this variable. It passes `local_files_only=True` to the
  ModelScope and Hugging Face `snapshot_download` calls and a fixed cache directory, so older
  versions work too. It also sets `HF_HUB_OFFLINE=1`. ModelScope can still write cache
  metadata such as `.mdl` during offline lookup. The clone contains those writes.
- ModelScope `get_valid_revision_detail` accepts branches and tags as snapshot revisions. The
  metadata endpoint also accepts a commit SHA, which does not make it a valid snapshot ref.
  The MLX loader passes its HF revision through `load_model` in `mlx_audio.stt.utils` to
  `get_model_path` in `mlx_audio.utils`. The runner retains the production model ID so the
  engine keeps its alias-specific behavior.

## Verdict and recorded inputs

CER and WER report the edit rate between the two machine transcripts.
They use the baseline's normalized text length or word count, with a minimum
denominator of one. WER is most informative for English. These measures use
no ground-truth transcript. Speaker counts can agree even when attribution
changes. Use the tail-gap flag to locate possible missing end speech, then
listen to that part of the recording.

PASS means the selected clips met the recorded thresholds. It covers the
measured configuration and samples. REVIEW means a metric crossed its limit
or there were no compatible clips. FAIL indicates a candidate error, broken
output structure or a change in the main cache inventory. BASELINE_INVALID
means the baseline did not provide valid evidence for the comparison.
The report uses the worst model or clip verdict.

- [Model manifest](model-manifest.json) records the five cached FunASR model
  trees from the provenance audit, with `master` as the comparison ref.
  It includes the retired SenseVoice Small snapshot. The check and A/B commands
  use the active model keys in the script. To generate a fresh manifest for
  active models, pass `PROVENANCE_JSON` to
  `uv run --no-sync python scripts/upstream_ab.py manifest-from-provenance`
  and write it to a separate path with `--out`.
- [Clip list](upstream-ab-clips.json) records two approved Mandarin clips
  and three controls for stride boundaries and leading silence.
- [Thresholds](upstream-ab-thresholds.json) set a 2% CER change limit,
  a 25% RTF and peak RSS increase limit, and a 0.05-second timestamp
  tolerance. The report shows the load time for each side. A candidate load
  triggers REVIEW if it exceeds twice the baseline and adds more than 2 seconds.
  If the baseline load is zero or missing, REVIEW a candidate load over 2 seconds.
  The load check cannot compare a missing candidate time. A speaker-count
  change also triggers REVIEW.
