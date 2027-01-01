# Impact radius map

The owner's global `PERSONAL-REPO-AUTOMATION.md` defines Door (Two-way /
One-way), Radius (Leaf / Branch / Trunk), Structure, the controlled-Branch
evidence, and the execution gates. This file maps those terms onto
local-asr-service and sets the review depth for each class. Use the changed
behavior and its failure paths to assess Radius. Static imports help find
consumers. Assess Door, Structure and Always stop separately.

## North Star

`/Users/leipeng/Documents/research-notes/05-archive/2026-07-06_local-asr-service_project-origin-and-early-evolution.md`

Read only its `## Current core` section. The North Star lives outside this
repository because the service has already been rebuilt on another base once
and the intent outlived it. The owner confirmed `## Current core` on
2026-11-08; recheck the Trunk split and the examples below whenever it changes.

Supporting sources, not the North Star:
[ADR-002](../ADR-002-Lightweight-Local-Speech-Gateway-Boundary.md) (the
in-repository implementation) and
`/Users/leipeng/Documents/research-notes/05-archive/2026-05-19_local-asr-service_boundary-creep-and-fitness-functions.md`
(the boundary decision and fitness functions).

**Trunk follows from the thin layer** that `## Current core` names as the
product form. Each responsibility below is Trunk in the Radius table:

| Thin-layer responsibility | Trunk paths |
| --- | --- |
| HTTP API (OpenAI-compatible) | `src/api/routes.py`, `src/main.py`. PureSubs' `LocalWhisperService.ts` sends the model and response format and reads the transcript segments |
| Queue and single-worker resource isolation | `src/services/transcription.py`, `execution.py`, `worker_session.py`; `src/workers/model_worker.py`, `src/workers/transport.py`. See the Radius table for the worker package initializer |
| Model aliases and capability gates | `src/core/model_registry.py`, `base_engine.py`, `factory.py`, `src/config.py` |
| Response normalization | `src/services/execution.py`, `_coerce_transcription_result` in `src/services/transcription.py`, and the production default producer `src/core/funasr_engine.py`. Other transcript producers are Structure paths; their radius is in the Radius table |

**`north_star_conflict` examples.** A task that does any of these is a product
decision for the owner, not an implementation detail, whatever its radius. The
source of each is in brackets.

- port or reimplement a model architecture, or vendor a fork of upstream model
  code [Current core; ADR-002 Decision];
- add inference kernels or model conversion pipelines [Current core; ADR-002
  Decision];
- add speaker embedding fallback, clustering, cross-chunk speaker
  reconciliation, or other diarization post-processing beyond the existing
  minimal logic [Current core; ADR-002 Decision];
- add a new job domain or a general multi-model orchestration path, for example
  restoring the retired `qwen3-sortformer` pipeline [ADR-002 Decision and
  Fitness Functions; SPEC-016];
- make an experimental alias the default model [ADR-002 Experimental
  Reachability], or introduce a cloud backend, paid call, or provider secret
  without an owner-approved ADR, or make a cloud backend default-on or implicit
  [Current core; AGENTS.md];
- turn the service into a dictation app: app UI, microphone capture, streaming
  voice input, or Swift-native runtime code inside the gateway
  [Current core; ADR-002 Decision];
- add local complexity for a capability upstream already provides, instead of
  deleting local code [Current core];
- offer the service to other people: multi-user accounts, public or shared
  hosting, or access control and quotas for other users [Current core: "for my
  own use only"].

Each change is classified on three separate axes:

1. **Door:** can the change and its effects be undone?
2. **Radius:** if the change is wrong, how far does the failure spread?
3. **Structure:** does the change touch a structure path (below)? The changed
   file paths decide this, not judgment.

Keep Radius and Structure apart. This service has no database, job store or
result cache: it keeps request state in memory and writes uploads to temporary
directories that it deletes (`src/services/transcription.py`). Its long-lived
structure is what other systems store or depend on: the HTTP contract and the
transcript text formats that PureSubs stores, the model aliases that PureSubs
stores, the model identities that decide multi-gigabyte cache downloads, the
worker IPC messages, and the dependency lock. The standalone Apple Speech
Swift CLI has its own command and output contracts and manages OS speech assets.

## Structure paths

A change that adds, modifies or deletes any of these files has
**Structure = touched**. The whole file counts; the reasons name the parts that
make it structure.

- `src/api/routes.py`: request form fields, `ALLOWED_AUDIO_TYPES` (PureSubs sends
  `audio/mpeg`), the response models (`Segment`, `TranscriptionResponse`,
  `ModelInfo`, `ModelsResponse`), the segment mapping, the error-status mapping,
  and the `/v1/models/current` keys.
- `src/core/base_engine.py`: the accepted output format names
  (`parse_output_format`) and subtitle rendering (`render_srt`, `render_webvtt`).
- `src/main.py`: the `/health` response keys. PureSubs setup docs check
  `curl http://localhost:50700/health` (`LOCAL_WORKER_SETUP.md`).
- Transcription run record format in [SPEC-021](../SPEC-021-Run-Records.md#2-record-format)
  and its implementation in `src/services/run_records.py` (schema, privacy filters and storage)
  and `src/services/job_metrics.py` (accepted worker metric names).
- Response normalization: `src/services/execution.py` (`TranscriptionResultDict`,
  `TranscriptionResult`) and `src/services/transcription.py`
  (`_coerce_transcription_result`, an allowlist that keeps only `text`,
  `segments`, `duration`, `language` and `unlinked_speakers`; it also builds `WorkerJob`).
- Transcript text producers, whose output PureSubs stores as
  `[<speaker>]: <text>` (`LocalWhisperService.ts`, lines ~238-244):
  `src/core/funasr_engine.py` (`Speaker N` labels, txt rendering, subtitle cues),
  `src/core/mlx_engine.py` (`qwen3-asr` txt rendering, subtitle cues, chunk merge,
  speaker attributes; `qwen3-asr` is a stored PureSubs alias),
  `src/adapters/moss_output.py` (recording-local speaker labels, subtitle cues),
  `src/adapters/moss_join.py` (split-recording timeline and speaker labels),
  `src/adapters/cohere_output.py` (word cues), and `src/adapters/text.py`
  (transcript joining for the shared MLX engine).
- `src/core/model_registry.py`: aliases, model IDs, and checkpoint revisions.
  PureSubs stores alias strings in its database (`schema.prisma`, line ~49), in
  its dashboard list (`channel-dialog.component.ts`, `knownAsr`), in job metadata
  (`userSelectedModel`), and hard-codes `paraformer`
  (`src/infrastructure/podcast/audio-material.ts`).
- Model identity and cache layout: `src/config.py` (`FUNASR_MODEL_ID`,
  `MLX_MODEL_ID`), the FunASR auxiliary models
  `fsmn-vad`, `ct-punc` and `cam++` in `src/core/funasr_engine.py`, and the load
  options in `src/core/mlx_engine.py` (including the pinned revisions). These
  decide what is downloaded into `~/.cache/modelscope/hub/` and
  `~/.cache/huggingface/hub/`.
- Worker IPC: `src/workers/model_worker.py` (the `WorkerJob` dataclass and the
  result tuples), `src/workers/transport.py` (framing), and the parent-side
  decoder in `src/services/worker_session.py` (`READY`, `IDLE_EXIT`, `METRICS`, result and
  typed-error tuple sizes). Parent and child must agree on them.
  `transport.py` uses a bare `multiprocessing.Process`, so on macOS Python's
  default `spawn` start method applies, and a worker started after a code change on disk runs new
  code while the parent still runs old code.
- Standalone Apple Speech CLI command and output contracts:
  `apple-speech-worker/Package.swift` (product name),
  `apple-speech-worker/Sources/apple-speech-worker/main.swift` (stdout line,
  exit codes), `apple-speech-worker/Sources/AppleSpeechWorkerCore/WorkerModels.swift`,
  `WorkerCommands.swift`, and the fixture
  `docs/fixtures/apple-speech-transcribe-en-US.json`.
- Apple Speech OS state:
  `apple-speech-worker/Sources/AppleSpeechWorkerCore/LiveAppleSpeechRuntime.swift`,
  which prepares assets before transcription and calls
  `AssetInventory.reserve(locale:)` when the asset status is supported.
- Model identity in the retired decoupled-diarization path:
  `src/core/diarization_registry.py`, `src/core/alignment_registry.py`,
  `src/core/mlx_sortformer_diarizer.py`, `src/core/mlx_qwen_forced_aligner.py`.
  `model_worker.py` still consumes these registries, and the adapters still load
  their models.
- Dependencies: `pyproject.toml`, `uv.lock`, and `.python-version` (the
  interpreter `uv.lock` installs into). A runtime upgrade can change
  transcript output for the same weights. On 2026-11-07 a local isolated A/B
  (kept outside the repository) found that FunASR 1.4.23 changed segmentation
  and the speaker count on the same clip compared with 1.4.19.
- Architecture decision records: `docs/ADR-*.md` (today `ADR-001.md`,
  `ADR-002-Lightweight-Local-Speech-Gateway-Boundary.md`,
  `ADR-003-Cloud-Diarization-Experimental-Baseline.md`,
  `ADR-004-MOSS-Mandarin-Multi-Speaker.md`, `ADR-005-Language-Codes.md` and
  `ADR-007-Audio-And-Transcript-Privacy.md`). New ADRs go in
  `docs/` with the same `ADR-<number>-<title>.md` name. A new ADR needs the
  owner's approval (`~/Documents/global-skills/agents/DOC-LIFECYCLE.md`, "Task
  closeout"); listing the path here makes it stop.
- Policy fallback globs: `**/migrations/**`, `**/*.prisma`, `**/schema.*`,
  `**/*.sql`. None exists today; adding one is a new data model and needs a
  design.

Structure = touched means:

- The change must match a design the owner approved before implementation that
  names each request field, response field, text format, alias, model ID or
  revision, IPC field, CLI message, OS reservation or dependency it adds or
  alters. Anything not named there stops and waits for the owner.
- A contract, text-format or alias change also states its PureSubs impact and
  whether PureSubs needs a coordinated change. Request fields, rendered results,
  and the runtime loader's model ID and revision help locate affected consumers.
- A change to an inference runtime in `uv.lock` (`funasr`, `torch`,
  `torchaudio`, `mlx`, `mlx-audio`, `mlx-metal`) attaches the test that the
  [upgrade table](benchmark-playbook.md#upgrades-of-runtime-packages-and-weights) asks for.
  A real-model A/B uses the owner-approved clips. A dev-tool change (`ruff`, `tach`, `pytest`, `mypy`) is
  also a verifier change (see Always stop).
- The PR records the recovery method, its evidence and its cost (policy:
  "approved" needs apply and rollback output). For this repository:
  - Dependencies: restore the previous `uv.lock`, run `uv sync --frozen`, and
    show the old lock reproduces the old environment. For a live runtime, also
    name the retained previous environment (the FunASR 1.4.19 cutover kept one).
  - Model ID or revision: name the previous identifier and confirm its cache is
    still present, or state the re-download size.
  - Alias, field or text format: state which PureSubs rows already hold the old
    value; recovery for those rows is One-way (see below).
  - Worker IPC: show that both sides ship together, and that a restart of the
    service restores a matched pair.
  - ADR: the owner's approval of the ADR text. A changed decision gets a new ADR;
    the old one changes only its status (`Superseded by ADR-<number>`).

Add a path here when the project gains another kind of persistent structure, such
as a job store or a result cache.

## Radius in this repository

Radius answers only how far a failure spreads. `tach.toml` enforces layer
direction. It splits out `alignment_port` and `diarization_port`. The engines
share the `src.core` module.

FunASR and MLX share one resident subprocess and its serial queue.
`WorkerSession.enqueue` sends the job and returns an
`asyncio.Future`. `TranscriptionService` awaits it after releasing
`_spawn_lock`, with no general resident-job deadline. A stuck or
memory-exhausting job can affect other aliases that share the worker, including
the PureSubs default `paraformer`. This leaves containment unproven for shared
worker engines. MOSS has a 900 s alarm for one-pass English. The alarm uses
the audio length for Mandarin and split English, between 900 s and 5,700 s.
If it fires, the worker
exits. The timed-out request returns 504 and queued requests return 503. The parent imports
`src/adapters/media_probe.py` to check the MOSS upload duration before startup
or enqueue.

PureSubs does not store `moss-transcribe-diarize` today. Its planned routing
sends this alias for channels with two or more speakers: English, and Mandarin
after the live acceptance in [SPEC-019](../SPEC-019-MOSS-Mandarin-Multi-Speaker.md).
The restored alias uses the same model ID and speaker field. The gateway limits
each request to 18,000 s. Mandarin above 3,100 s and English above 1,800 s
stay one job while the gateway splits the audio and joins the result.
The optional JSON field `unlinked_speakers` is a Structure change. It lets
PureSubs identify speaker labels that could not be linked across parts.
After deployment, PureSubs can send the original upload in both languages
and use its existing fallbacks. It keeps its English split until then. See
[SPEC-020](../SPEC-020-MOSS-Long-Recordings.md).

The Apple Speech HTTP entry is retired. The standalone Swift CLI and
experiment records remain. See the [historical Apple Speech containment draft](controlled-branch-apple-speech.md).

The gateway rejects `sensevoice-small`, `iic/SenseVoiceSmall`,
`deepgram-nova-3-diarize`, and `nova-3` before submission and at startup.
PureSubs can still send the stored
`sensevoice-small` alias from a job or channel setting. Select `qwen3-asr` or
`paraformer` for those requests. The gateway does not rewrite stored aliases.

| Radius | In this repository |
| --- | --- |
| **Trunk** | **Request execution and admission:** `src/services/transcription.py`, `src/services/execution.py`, `src/services/worker_session.py`. Transcription requests that pass route validation enter `TranscriptionService.submit` for admission and dispatch. Jobs run through `WorkerSession`. The health and model discovery handlers run separately (`src/main.py`, `src/api/routes.py`). **Worker process and IPC:** `src/workers/model_worker.py`, `src/workers/transport.py`. A hang or leak can block resident requests and shutdown (history: the 2026-04-03 shutdown hang). **HTTP layer and startup:** `src/api/routes.py` serves the transcription and model endpoints. `src/main.py` serves health and starts and stops the service. **Shared contracts:** `src/core/base_engine.py` (`ASREngine`, `EngineCapabilities`, `TranscriptionInputError`), imported by `api`, `services`, every engine and the registries. `src/core/model_registry.py`, imported by `api`, `services`, `main`, `mlx_engine` and `factory`. `src/core/factory.py` constructs FunASR and MLX engines for the resident worker. **Configuration:** `src/config.py`, which loads `.env` and is imported by `api`, `main`, `adapters` (`audio_chunking`) and `core` (`factory`) (`MODEL_IDLE_TIMEOUT_SEC`, `MAX_QUEUE_SIZE`). **The FunASR engine** `src/core/funasr_engine.py`: the production default. |
| **Trunk** | **The MLX engine path:** `src/core/mlx_engine.py` and `src/adapters/audio_chunking.py` support `qwen3-asr` and `moss-transcribe-diarize`. Qwen3-ASR and MOSS jobs both run on the shared resident worker. Qwen3-ASR has no per-job deadline, so a hang, a repetition loop or a memory spike in one Qwen3-ASR job blocks queued jobs for every alias, including the default `paraformer`. The MOSS alarm does not bound a MOSS memory spike. When it fires, the worker exits and only jobs already queued on the MOSS worker fail with 503. The shared MLX engine imports `src/adapters/moss_output.py` and `src/adapters/moss_join.py`. The MOSS alarm bounds only MOSS inference by terminating the worker. Reclassify these paths as a controlled Branch only after prerequisite 4 (engine containment) holds and its evidence shows that queued jobs continue after an MLX job fails. The owner chose Trunk over Unknown for the shared MLX path on 2026-12-02 |
| **Trunk** | Python runs the empty `src/workers/__init__.py` when importing the shared worker package, so an import-time error there can break startup |
| **Branch** | None mapped. FunASR and MLX share the worker queue and lack the containment evidence a controlled Branch needs. `src/adapters/text.py` joins transcript text on that worker and is a Structure path |
| **Leaf** | Test additions under `tests/` that leave existing assertions, fixtures, helpers, configuration and baselines unchanged (see the offline test-only lane in `AGENTS.md`). `.env.example`, which no code reads. `docs/_archive/` and the `docs/plans/` files that no other document cites as a contract, design, scope, roadmap, decision or acceptance record (check with `rg <file name>` before relying on this). Documentation that states no rule: typo or link fixes in `README.md`, and `MODELS.md` prose that names no alias (`tests/unit/test_architecture_fitness.py` reads `MODELS.md`) |

Other paths still marked **Unknown**:

- The retired decoupled-diarization modules: `src/core/diarization_registry.py`,
  `src/core/alignment_registry.py`, `src/core/pipeline_registry.py`,
  `src/core/mlx_sortformer_diarizer.py`, `src/core/mlx_qwen_forced_aligner.py`,
  the ports `src/core/diarization_port.py` and `src/core/alignment_port.py`,
  and `src/adapters/segment_alignment.py`, `src/adapters/pipeline_chunking.py`.
  [SPEC-016 Phase 1](../_archive/SPEC-016-runtime-module-deepening.md#phase-1-retire-production-pipeline-orchestration)
  retains the empty registry, independent adapters, worker job support and
  algorithm tests. The factory imports the MLX engine on the MLX path. The engine
  reaches both ports through `audio_chunking.py` and `pipeline_chunking.py`.
  Production submission enqueues only `transcribe` jobs
  (`src/services/transcription.py`). The worker still handles
  `diarize` and `align` jobs (`src/workers/model_worker.py`). Whether an
  external caller enqueues those jobs remains unknown.
- `examples/`. The retired `demo_clean_tags.py` exits without a request.
  The HTTP clients use `gateway.py` to reject port 50700 and bypass environment
  proxies. They send explicit models, which can switch a worker. An empty
  queue does not establish exclusive use. `demo_diarization.py` loads
  Paraformer and CAM++ directly and can download models or compete with a
  running service. CI imports the example clients. `test_meeting_examples.py`
  checks tables in `BENCHMARKS.md` against `examples/report.py` and the
  inputs under `docs/benchmarks/`. Missing evidence for each run remains
  whether it targets an isolated instance with enough memory.
- `.github/dependabot.yml` and any path this table does not name.

## One-way effects in this repository

- **Paid provider calls.** A paid request spends money and may send audio to a
  third party. Stop for owner approval before adding a cloud backend, making
  a paid call, or handling any provider secret.
- **Contract, text-format or alias changes after data exists.** PureSubs stores
  alias strings and formatted transcripts. A removed alias, renamed field or
  changed speaker label cannot be undone for rows already written. A code
  rollback leaves those stored values in place.
- **Model downloads and cache deletion.** A changed model ID or revision
  downloads gigabytes into the user caches. Deleting a cache forces a
  re-download and can lose a revision that upstream has since replaced.
- **Standalone Apple Speech asset reservations.** `AssetInventory.reserve` changes OS-level
  asset state. Whether reservations are system-wide or limited in number is
  Unknown; treat a change in reserved locales or modules as One-way until known.
- **Live service actions.** Restarting or switching the running service on port
  50700, or changing its virtual environment. PureSubs depends on it, and the
  recorded recovery is a retained environment kept outside the repository (local
  `pr-reviews/`), not a code revert.

## Always stop, whatever the class

- **Verifier changes.**
  - `.github/workflows/ci.yml` and its test selection: `tests/unit`,
    `tests/reliability/test_worker_session_process.py`, `tests/integration` and
    `tests/reliability/test_concurrency.py`.
  - `tach.toml` boundary rules and `tests/unit/test_architecture_fitness.py`
    (SPEC-015).
  - The Markdown link check `scripts/check_doc_links.py` (run by CI), its
    test `tests/unit/test_check_doc_links.py`, and the version of its parser
    `markdown-it-py` (a dev dependency) in `uv.lock`.
  - Test configuration in `pyproject.toml`: `[tool.ruff*]`,
    `[tool.pytest.ini_options]`, `[tool.mypy]`. Version changes of `ruff`,
    `tach`, `pytest` or `mypy` in `uv.lock`.
  - Shared test helpers `tests/helpers/` and any `conftest.py`; existing test
    assertions, fixtures and thresholds; the test-count baseline in `AGENTS.md`.
  - The Swift contract tests:
    `apple-speech-worker/Sources/AppleSpeechWorkerContractTests/` and their target
    in `apple-speech-worker/Package.swift`.
  - `benchmarks/`: CI unit tests import `benchmarks/phase3_evaluation.py`
    (`test_diarization_metrics.py`, `test_diarization_poc.py`,
    `test_phase3_evaluation.py`) and `benchmarks/moss_longform_bench.py`
    (`test_moss_engine.py`).

  Adding coverage for an approved behavior change is not a verifier change;
  weakening or removing a check is.
- **Policy and acceptance text.** `AGENTS.md` (and its `CLAUDE.md` symlink),
  this file and anything under `docs/agents/`, ADRs (`docs/ADR-*.md`), accepted
  specs (`docs/SPEC-*.md`), and the plans that `AGENTS.md` or `MODELS.md` treat
  as contracts or acceptance criteria.
- **Acceptance and roadmap records.** `docs/2026-*-upgrade.md` (cited by
  `CHANGELOG.md` as upgrade evidence; `docs/2026-11-01-funasr-1419-upgrade.md`
  records the owner's acceptance basis),
  the historical September 2026 MOSS plans under `docs/plans/`, and
  `.scratch/runtime-upgrades-moss/` (admission evidence cited by `CHANGELOG.md`).
- **Retirement guard.** `scripts/probe_qwen3_sortformer_longform.py`, which CI
  runs through `tests/unit/test_pipeline_registry.py` to prove the retired
  `qwen3-sortformer` pipeline stays retired (SPEC-016).
- **Plans cited as design, scope or decision records.**
  `docs/plans/2026-10-29-cloud-diarized-transcription.md` (retired; scope record of the cloud extension),
  `docs/_archive/2026-03-08-subprocess-model-isolation-design.md` and
  `docs/_archive/2026-03-08-subprocess-model-isolation.md` (cited by SPEC-009),
  `docs/plans/2026-10-23-nemotron-diarization-poc.md` and
  `docs/plans/2026-10-26-nemotron-diarization-results.md` (cited by
  `benchmarks/DIARIZATION_POC.md` as approved scope and measured decision).
- **Paid-call gate and secrets.** Stop for owner approval before introducing or
  changing any cloud backend, paid call, opt-in gate, or provider secret handling.
- **FunASR monkey patches.** A new replacement of SEACO's upstream CIF
  timestamp function or `distribute_spk` can change transcript timing or
  speaker attribution while model-free checks pass.
- **Private upstream symbols.** Any patch that depends on a private upstream
  symbol.

The real-model A/B harness and the approved audio clips live outside the
repository (local, Git-ignored `pr-reviews/`). A path rule cannot protect them;
see Prerequisites.

## Upstream dependencies

Use the [upstream check and isolated real-audio A/B](upstream-ab.md) to collect candidate evidence.

- Inference runtime upgrades (`funasr`, `mlx`, `mlx-audio`, `mlx-metal`, `torch`,
  `torchaudio`) touch Structure and are wrong-but-green. Follow the test
  requirement above and
  [SPEC-010 §5a](../SPEC-010-Dependency-Management-And-Dependabot.md#5a-when-a-runtime-upgrade-is-worth-doing).
  Dependabot holds major, minor and patch version updates for `funasr` and the
  three MLX packages (`.github/dependabot.yml`), so each upgrade starts as a
  deliberate change.
- Pinning a previously unpinned model revision touches Structure because the
  revision selects the model snapshot. The MLX loader uses the registry's
  commit pins for Qwen3-ASR and MOSS. The production FunASR models still
  resolve through ModelScope `master`.
- A patch that depends on a private upstream symbol is an Always stop item.
- Locked runtime versions on 2026-11-29 ([`uv.lock`](../../uv.lock)): `funasr`
  1.4.19, `mlx` and `mlx-metal` 0.32.5, `mlx-audio` 0.6.8, `torch` 2.13.0 and
  `torchaudio` 2.11.0.

The `ImportError` guard in `src/core/mlx_engine.py:15–20` silently sets both
`load_model` and `generate_transcription` to `None` if either import fails.
The module still imports, and tests that replace those functions can pass.
The resident worker fails during MLX model load when it tries to call the
missing loader (`src/core/mlx_engine.py:170–178`,
`src/workers/model_worker.py:174–179`).

The canary `tests/unit/test_upstream_surface.py` checks the FunASR and
mlx-audio call signatures without loading models. The
[CIF regression test](../../tests/unit/test_funasr_cif_timestamps.py) checks
the six-frame replay and SEACO's upstream binding after engine import.
The MLX check has two forms. The source form
parses the installed `mlx_audio` files with `ast`, follows re-exports, and binds
the service's arguments, so it runs on Linux CI where the native MLX library
cannot load. Renaming `output_path`, renaming `mlx_audio.stt.utils.load`, and
renaming the Sortformer `merge_gap` keyword each failed it. The runtime form
imports the real modules in a subprocess and runs only on Darwin arm64; run it
on the owner's Mac for mlx-audio or mlx upgrades. Neither form proves the
transcript is unchanged; that still needs the real-model A/B.

## Review depth

| Classification | Delivery and review | Owner involvement |
| --- | --- | --- |
| Leaf, Two-way, Structure untouched | One implementation; Standards, Spec and cross-vendor Risk review; then merge | None |
| Controlled Branch, Two-way, Structure untouched | The author records consumers and failure propagation; the reviews verify that evidence | Only when author and reviewer disagree |
| Structure touched, within the approved design | Independent reviews, plus the PureSubs impact statement or the upgrade test named above | Design approval before work; at merge, only when the review finds a difference from the design |
| Wrong-but-green domains (policy L2): engine output, inference runtime dependencies, worker lifetime and crash recovery, paid calls | L2 reviews (cross-vendor Standards and Spec, plus Risk), and real-run evidence: a real-model engine run on the approved clips, or for a runtime upgrade the test from the [upgrade table](benchmark-playbook.md#upgrades-of-runtime-packages-and-weights); an HTTP request against an isolated service instance when the request path changes | Decision before merge |
| Trunk, One-way, Unknown, Structure outside the design, or an "Always stop" item | Owner design approval before implementation; independent reviews; for runtime upgrades, the evidence that the upgrade table asks for | Design approval before work, decision before merge |

See Review tiers in the owner's `PERSONAL-REPO-AUTOMATION.md` for L1 and L2.
Unit and integration tests use fakes for inference (`AGENTS.md`). Real-model
output needs the real-run evidence in the table.

### Local override: tested Trunk changes

The owner approved this override on 2026-11-29. It narrows the last row of the
table for this repository only. The service runs on the owner's machine, makes
no paid calls, and a Two-way code change is fixed by a revert. When
tests can prove the change, a wide Radius alone does not need the owner.

A Trunk change may merge without the owner's decision when all of these hold:

1. **Two-way.** A single revert restores the previous behavior. Nothing in
   "One-way effects" applies: no download, cache deletion, OS asset change,
   live service action or stored data change.
2. **Structure untouched and not excluded.** No Structure path changes, no
   "Always stop" item applies, and the change is not one of these:
   the PureSubs contract (stored aliases, transcript text formats, response and
   health keys); model IDs, revisions and weights; any cloud backend, paid
   call, opt-in gate, or provider secret handling; verifiers, CI and policy
   text; inference runtime upgrades.
3. **Proven by model-free tests.** Tests in the CI lanes of the
   [test inventory](test-inventory.md) cover the changed behavior. The PR
   records a fault injection: with the change's key guard or logic removed,
   at least one named test fails, and it passes again after restoration.
   A behavior that only real-model output can show (engine output, chunk merge,
   timestamps) does not qualify.
4. **Green and reviewed.** Every required check passes on the head commit, and
   independent review of that snapshot has converged with no open Escalate
   item, within the three-round review cap.

If any condition is false or uncertain, use the normal row. The override does
not change who may merge: GitHub branch rules and CODEOWNERS still apply, so a
change to a code-owned path still needs the owner's approval on GitHub.

## Slicing example: report a truncated transcript

Callers want to know when a transcript may be incomplete, for example when a
model stops at its output-token limit. Today most runtime slices stop, because
no engine is a controlled Branch yet. The work splits like this:

1. **Design gate (owner approves).** Which engines can detect truncation, the
   exact new response field (for example an optional `finish_reason` on
   `TranscriptionResponse`), its values, and how PureSubs should react.
2. **Structure and Trunk ticket, within the design.** Add the optional field to
   `TranscriptionResponse` in `src/api/routes.py`, to `TranscriptionResultDict`
   in `src/services/execution.py`, and to the allowlist in
   `_coerce_transcription_result` (`src/services/transcription.py`), which
   otherwise drops unknown keys. Unit tests that mock the service stay green
   even when the allowlist drops the field, so this is wrong-but-green: attach an
   HTTP request against an isolated service instance. Owner decision before
   merge, with the PureSubs impact statement.
3. **Structure, Trunk and wrong-but-green ticket.** Fill the field in
   `src/core/mlx_engine.py` (a Structure path) for one MLX model, with a
   real-model run on a long clip. Owner decision before merge.
4. **Leaf ticket.** Add unit tests for the new field mapping within the offline
   test-only lane in `AGENTS.md`. Merge after review.
5. **Stops.** Filling the field in the FunASR engine touches the Trunk production
   engine. Renaming `segments` would break how PureSubs reads stored and new
   responses. It is One-way for rows already written.

## Prerequisites before automatic merge

Rechecked on 2026-11-22 against the live repository settings (`gh api`) and
the five most recent agent PRs (#82, #85, #86, #87, #89). Items 1 to 3 were
recorded as holding with caveats. Items 4 to 6 did not hold. The path audit in
item 3 is from 2026-11-29. The current required check name, App and owner
identities, base and head freshness, required CODEOWNER review and bypass
remain unverified. The owner approved an automatic-merge pilot for Leaf changes
on 2026-11-29. Code-owned paths still need the owner's GitHub approval. Since
2026-12-16 CODEOWNERS lists only Structure and Always-stop paths: within
`tests/` it covers `tests/helpers/`, `tests/fixtures/`, `conftest.py` and the
named guard tests, not whole test directories.

| # | Prerequisite | Status on 2026-11-22 | Evidence and caveat |
| --- | --- | --- | --- |
| 1 | `main` requires the CI check | Holds | Ruleset "protest my main branch" (active) requires a pull request and the `Lint, Boundary, and Unit Tests` status check, and blocks deletion and force-push. Repository auto-merge is allowed (`allow_auto_merge: true`); no workflow turns it on. Caveats: `strict_required_status_checks_policy` is false, so a branch need not be up to date. `required_approving_review_count` is 0. The ruleset lets the repository Admin role bypass always |
| 2 | Agents and the owner have different GitHub identities | Holds for the agent flow | #85, #86, #87 and #89 were authored and merged by `app/austery-code-agent`, with approvals from `austery`. Caveats: #82 was merged by `austery`, and a session that uses the local `gh` login still acts as the owner (PR #91 was created that way). `ci.yml` still runs from the PR itself, so a PR can change the check that judges it; item 3 is the defense |
| 3 | Structure and verifier paths are checked by a rule the PR cannot change | Holds in configuration | The 2026-11-22 settings showed `require_code_owner_review: true` and stale-review dismissal on push. `.github/` and `docs/agents/` are covered. CODEOWNERS also covers `scripts/check_doc_links.py` and `.gitignore`. On 2026-12-16 it was narrowed to Structure and Always-stop paths: whole `tests/unit/`, `tests/integration/` and `docs/_archive/` entries became named guard tests and cited archive records, and `src/workers/__init__.py` (Trunk, not Structure) is no longer code-owned. Editing an existing assertion in a test that is not code-owned is caught by review, not by GitHub |
| 4 | Engine containment exists | Does not hold | The service awaits the resident job Future with no general deadline. See the Radius section for the code paths |
| 5 | The acceptance harness is reproducible from the repository | Does not hold | `pr-reviews/` is Git-ignored (`.gitignore`). The A/B scripts and approved clip hashes needed to reproduce the run are outside the tracked repository |
| 6 | The Unknown paths above are resolved | Does not hold | The MLX paths are classified Trunk until item 4 holds. The retired paths still lack runtime evidence about external job producers. The other Unknown paths remain listed in the Radius section |

What this means for the classes in "Review depth":

- A Leaf change depends on items 1 to 3. It needs no engine containment, so
  items 4 to 6 do not block it.
- A controlled Branch inside the shared worker (every FunASR and MLX engine)
  depends on item 4, and the Unknown paths on item 6. None of those engines can
  be a controlled Branch until they hold.
- An execution path outside the shared worker needs its own containment evidence
  under the owner's controlled-Branch policy and the owner's review.
- Trunk, Structure and the wrong-but-green domains stay with the owner whatever
  the state of items 1 to 6.
