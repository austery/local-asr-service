# Local ASR Service

This repository is a thin, OpenAI Whisper-compatible speech gateway for Apple
Silicon. Keep the HTTP contract, queue, runtime isolation, and response
normalization here. Reuse upstream inference runtimes. See [README.md](README.md)
for setup and operation and [ADR-002](docs/ADR-002-Lightweight-Local-Speech-Gateway-Boundary.md)
for the product boundary.

## Before changing the repository

- Use the [impact radius map](docs/agents/impact-radius.md) to classify changes
  and determine design approval, verification, and review requirements. Check
  PureSubs compatibility for changes to its stored aliases or transcript contracts.
- Use the [test inventory](docs/agents/test-inventory.md) to select test lanes and find guard evidence.
- Use the [model dependency list](docs/agents/model-dependencies.md) for scheduled upstream
  checks. When a model, its weights or a package version changes, follow its table of
  [what to edit](docs/agents/model-dependencies.md#what-to-edit-when-something-changes).
  Keep current versions, revisions and model limits out of all other living documents.
- A Trunk change that is Two-way, leaves Structure untouched, is proven by
  model-free tests with recorded fault injection, passes CI and has converged
  review may merge without an owner decision. See the
  [local override](docs/agents/impact-radius.md#local-override-tested-trunk-changes)
  for the exclusions. The owner approved it on 2026-11-29.
- Follow the [privacy rules](docs/ADR-007-Audio-And-Transcript-Privacy.md). Read only the
  doubtful passage of a private transcript, and never send private audio to a cloud service.
- Use `uv` for Python dependencies. The project supports Python 3.12 only.
  Keep [.python-version](.python-version), [package metadata, Ruff and Mypy](pyproject.toml)
  aligned. CI reads the pin. Use typed interfaces. Do not introduce `Any`.
  Use `asyncio` for I/O and the serial queue for resident inference.
- Always run one Uvicorn worker (`workers=1`) and at most one resident model
  subprocess. Keep admission bounded. Defaults are in [src/config.py](src/config.py).
  Idle exit lets the OS reclaim model memory. A timeout of zero keeps the worker resident.

## Request execution and worker lifetime

- [src/core/model_registry.py](src/core/model_registry.py) owns public aliases and
  model capabilities. Consult [MODELS.md](MODELS.md) for limits and usage.
  The Deepgram alias and model ID are retired and must stay rejected.
  Any cloud or paid provider needs an owner-approved ADR and must be explicit
  and default-off.
  Production submits transcription jobs only. Keep
  `qwen3-sortformer` retired and preserve standalone `qwen3-asr`, experimental
  adapters, and historical pipeline evidence. Do not restore pipeline
  borrowing or resident-model restoration.
- Require an explicit MOSS model on each request. Apply its language and
  duration limits in [execution.py](src/services/execution.py) before worker
  startup or enqueue. See [MODELS.md](MODELS.md#bounded-moss-opt-in).
- The Apple Speech HTTP entry is retired. Reject its alias and model ID before
  service submission. Keep the standalone Swift CLI, its fixture, and the
  experiment records.
- Validate requests against the selected model's capabilities before startup or
  enqueue through `src/services/execution.py`. Capability failures raise
  `TranscriptionInputError`. Build an immutable `ExecutionPlan` and validate
  explicit requests immediately. Resolve passthrough (`None`, `""`, `"whisper-1"`)
  under `_spawn_lock` without switching a running worker. If MOSS or Cohere
  is current but its worker has exited, passthrough starts the startup model. Return
  `ExecutionResult(payload, model)` and render HTTP metadata from that model identity.
- [TranscriptionService](src/services/transcription.py) owns selection, admission,
  and on-disk upload cleanup in `finally`. Hold `_spawn_lock` across resident model
  selection, switching, and enqueue. Release it before awaiting inference.
  Shutdown must serialize across the entire transaction, including the close/start
  gap, even if cancelled.
- [WorkerSession](src/services/worker_session.py) owns resident startup, IPC,
  completion waiters, and disposal. The service must not access multiprocessing
  handles or queues. Complete disposal before starting a replacement, including
  on cancellation. Failed disposal retains ownership and blocks replacement.
- [The transport](src/workers/transport.py) reads process queue frames in its
  own thread. Close the parent's duplicate result writer after spawn for EOF.
  Reap the child and join the reader before closing queue endpoints. Deliver only
  complete messages to the event loop, in order before any terminal channel error.
  See [SPEC-016](docs/_archive/SPEC-016-runtime-module-deepening.md) for the contract
  and regression evidence.

## FunASR maintenance

- Third-party monkey patches are allowed only at module scope in
  [funasr_engine.py](src/core/funasr_engine.py), with a comment explaining each one.
  Speaker attribution uses upstream `distribute_spk`.
- Upstream fixes the SEACO Paraformer CIF timestamps
  ([FunASR#3935](https://github.com/modelscope/FunASR/pull/3935)). Do not restore the
  retired local patch. The [timestamp regression test](tests/unit/test_funasr_cif_timestamps.py)
  guards it on every upgrade. See [FunASR behavior by version](docs/model-history.md#funasr-behavior-by-version).

## Verification

- Select checks by changed behavior. The full `uv run python -m pytest` includes
  real-model E2E. Model execution changes require applicable real-model acceptance.
  Keep unit tests model-free and retain the 125-test minimum (2026-03-08 baseline).
- In HTTP integration tests, patch `src.main.TranscriptionService` and make
  `submit` return an `ExecutionResult` for the model executed by the fake.
  See [test_api.py](tests/integration/test_api.py). When a patched target moves
  or the constructor changes, check all `patch(` sites in `tests/`. Worker
  lifetime tests inject a transport through `WorkerSession`.

### Offline test-only acceptance

The author and an independent reviewer must verify eligibility against the exact
base and head.

- Limit changes to test modules and fixtures used exclusively by those modules.
  Keep production code, dependencies, model artifacts, shared fixtures and
  `conftest.py`, test configuration, CI controls, and acceptance policy unchanged.
- Exercise existing approved behavior with local temporary inputs or mocks. Do
  not load or download models, call providers, restart services, or change
  persistent user data.
- Preserve or strengthen assertions and coverage. Removed assertions, relaxed
  expectations, new skips or xfails, reduced coverage thresholds, and changes to
  approved behavior require separate acceptance assessment.

Run affected modules and every lint, boundary, and test command in
[CI](.github/workflows/ci.yml), including the Markdown link check, all unit tests,
and worker-process lifetime tests. Require passing remote checks and independent
review of the current snapshot. Record eligibility evidence and state that
real-model E2E was not run and is not required for this lane. If eligibility is
false or uncertain, use the normal acceptance process. This lane keeps merge
authority unchanged. The owner approved this policy in PR #61. Future policy
changes require owner approval.

## Document lifecycle

Before publishing a PR that closes a task, follow the task closeout in
`~/Documents/global-skills/agents/DOC-LIFECYCLE.md`. Archive: [docs/_archive/](docs/_archive/)
([index](docs/_archive/README.md)). Run `uv run python scripts/check_doc_links.py`.
ADRs live in `docs/ADR-*.md`, a Structure path.
