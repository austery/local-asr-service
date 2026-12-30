# Contributing

Start with a recording you can describe without sharing it. A five-second
synthetic reproducer and the exact model alias often help more than a long
log. For a suspected vulnerability, follow [Security](SECURITY.md) first.

## Set up a development copy

Fork the repository and clone your fork into a new directory. Work on a branch.
Do not sync dependencies in a checkout that is serving requests.

```sh
uv sync --locked --dev
uv run --locked python -V
uv run --locked pytest tests/integration/test_api.py
```

Use [Python 3.12](docs/operations.md#upgrading-to-python-312) and FFmpeg with ffprobe.
CI reads the project's [Python pin](.python-version). The [workflow](.github/workflows/ci.yml)
runs on Linux. Real inference targets Apple Silicon. The HTTP tests supply a
fake transcription service. Process lifetime tests spawn real children with
fake workers. Neither needs an ASR download, provider account or listening port.

## Run the checks

From the repository root, run the same checks and test selection as CI.
These local commands add `--locked` so an outdated lock fails the check.
CI runs `uv sync --dev` followed by `uv run` without that flag.

```sh
uv run --locked ruff check .
uv run --locked tach check
uv run --locked mypy src
uv run --locked python scripts/check_doc_links.py
uv run --locked pytest tests/unit tests/reliability/test_worker_session_process.py tests/integration tests/reliability/test_concurrency.py
```

The link check reads Git's file list. Stage new documents and images before
running it. An unfiltered `pytest` or `pytest tests/e2e` includes **real inference**.
See the [fixtures](tests/fixtures/README.md) and [test inventory](docs/agents/test-inventory.md)
before selecting those tests. Use a separate checkout on an idle host. Keep
other users' gateways, model caches and paid services out of the test.

## Make a focused change

- Reproduce the problem and exercise its public behavior, including a failure
  case. For a guard, show the new test fails when the guard is absent.
- Keep the [gateway boundary](docs/ADR-002-Lightweight-Local-Speech-Gateway-Boundary.md)
  small. Reuse upstream inference. Model selection, queue admission, one
  resident subprocess and cleanup must still work together.
- Discuss changes to aliases, output formats, dependencies, worker lifetime
  or acceptance criteria with the maintainer first. Existing clients can store
  aliases and rendered text. See the [impact map](docs/agents/impact-radius.md).
- For model changes, include the revision, hardware, input provenance, before
  and after results, and regressions. See [reproduction](docs/reproduce.md).
  A passing mock test cannot establish transcription quality.
- Describe what changed, which checks ran, and any skipped checks in the PR.
  Keep recordings, raw transcripts, logs, private paths and credentials out of Git.
  See [audio and transcript privacy](docs/ADR-007-Audio-And-Transcript-Privacy.md).

See the [roadmap](ROADMAP.md) for useful small contributions.
