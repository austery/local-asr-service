# Model dependencies and update checks

This page lists the model weights and runtime packages the service depends on.
Use it for a scheduled update check, from a cloud session or on the Mac.
[Model reference](../../MODELS.md) covers what each model is for.

## Models in use

Versions are left out here so that they cannot go stale. The "Version record"
column says where each one is kept.

The table covers the built-in models. With `ALLOW_CUSTOM_MODELS=true` or a custom
startup model, the service can load others, which the check does not cover.

| Model ID | Source | Used for | Runtime | Version record |
| --- | --- | --- | --- | --- |
| `iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` | ModelScope | `paraformer`: speech recognition | `funasr` | [Manifest](model-manifest.json) |
| `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` | ModelScope | `paraformer`: voice activity detection | `funasr` | [Manifest](model-manifest.json) |
| `iic/punc_ct-transformer_cn-en-common-vocab471067-large` | ModelScope | `paraformer`: punctuation | `funasr` | [Manifest](model-manifest.json) |
| `iic/speech_campplus_sv_zh-cn_16k-common` | ModelScope | `paraformer`: speaker labels (CAM++) | `funasr` | [Manifest](model-manifest.json) |
| `mlx-community/Qwen3-ASR-1.7B-8bit` | Hugging Face | `qwen3-asr` | `mlx-audio` | [Registry](../../src/core/model_registry.py) |
| `OpenMOSS-Team/MOSS-Transcribe-Diarize` | Hugging Face | `moss-transcribe-diarize` | `mlx-audio` | [Registry](../../src/core/model_registry.py) |
| `CohereLabs/cohere-transcribe-2.0` | Hugging Face | `cohere-transcribe-2b` | `mlx-audio` | [Registry](../../src/core/model_registry.py) |

The registry pins Hugging Face models to a commit. FunASR loads its models
from the ModelScope `master` branch. ModelScope accepts branches and tags but no
commits, and no tag matched the files in use on 2026-11-29. The
manifest records the known-good files. The check compares them with the file
sizes, hashes and commits that ModelScope returns.

[A unit test](../../tests/unit/test_model_dependencies_doc.py) compares this
table with the registry and with the models the check covers. Update the table
in the same change that adds, replaces or retires a model.

## What to edit when something changes

Each fact has one home. Other living documents link to it. Dated reports, upgrade
records, ADRs and the changelog keep the values of their day, so leave them alone.

| Change | Edit |
| --- | --- |
| Runtime package version | `uv.lock`, and `pyproject.toml` if the minimum changes. Add an upgrade record `docs/YYYY-MM-DD-<name>-upgrade.md` and a [changelog](../../CHANGELOG.md) line |
| Hugging Face weights, same model | The revision constant in the [registry](../../src/core/model_registry.py), the changelog, and the license row in [third-party notices](../../THIRD_PARTY_NOTICES.md#models) after checking the new revision |
| Another model behind the same alias | The ID in the registry, its Hugging Face revision or the ModelScope [manifest](model-manifest.json), matching defaults in [config.py](../../src/config.py) and [funasr_engine.py](../../src/core/funasr_engine.py), the model reference, the table above, third-party notices and the changelog |
| ModelScope weights | The [manifest](model-manifest.json) and the changelog |
| A limit or language of a model | The registry, the model's section in the [model reference](../../MODELS.md) and the changelog |
| Which model to recommend | [Which model to use](../../MODELS.md#which-model-to-use) and the short table in the [README](../../README.md#choose-a-model) |
| Alias added or retired | All of the recommendation row, plus the registry, the other tables in the model reference, the table above, the [sample registry](benchmark-suites.json), third-party notices and the changelog. Move a retired model's results to the [model history](../model-history.md). Check [PureSubs](impact-radius.md#structure-paths), which stores aliases |

CI fails if an alias is missing from the model reference or if the table above
differs from the registry, and it checks the format of the sample registry. The rest
depends on this table. The
[playbook](benchmark-playbook.md#how-much-to-run) sets how much audio to test.

## Run the check

```sh
python3.12 scripts/upstream_ab.py check
```

The check needs Python 3.12 and no installed packages. It reads metadata
only, so it downloads no weights and leaves the service running. It writes
`check.md` and `check.json` to a new temporary directory and prints their
paths. Read both:

- A `candidate` row has an upstream change to assess.
- An `error` row was not checked, and the command then exits with a nonzero
  status. Report the row as unknown.
- `unavailable_sha256` in `check.json` lists files for which ModelScope returned
  no usable SHA-256. New content of the same size could go unnoticed there, even
  in an `unchanged` row. Report those files as unverified.

The environment must allow `huggingface.co`, `modelscope.cn` and `pypi.org`.
On 2026-12-27 a cloud session with the default network list reached only
`pypi.org`, and all seven model rows returned `error`.

## What the check leaves out

- **Other packages that can affect model output:** `transformers`,
  `huggingface-hub`, `modelscope`, `torch` and `torchaudio`. Compare the
  versions in [`uv.lock`](../../uv.lock) with PyPI. Dependabot proposes
  updates for some of them, and the A/B tool does not accept them as candidates.
- **New models:** the check compares each listed repository with itself. It
  cannot see a successor published under another name. Look for newer releases
  from the publishers of the models above, including Qwen, whose model the
  `mlx-community` repository converts. Confirm that the listed runtime
  supports a new model before proposing it.

## Decide whether an update matters

| Finding | Report as |
| --- | --- |
| Only docs, images or examples changed | No action |
| A Hugging Face commit differs from the pin | Compare the changed files first. The check does not separate a README edit from new weights |
| Weights, config or tokenizer changed for `paraformer` or `qwen3-asr` | Candidate for an A/B |
| The same for `moss-transcribe-diarize` or `cohere-transcribe-2b` | Needs a separate evaluation. The A/B tool does not support these two, so the `ab` command printed in the report fails |
| New `funasr`, `mlx-audio`, `mlx` or `mlx-metal` release | Candidate for an upgrade. Say whether it brings something we need, which code in use it touches, and which row of the [upgrade table](benchmark-playbook.md#upgrades-of-runtime-packages-and-weights) fits |
| A security fix in a dependency | Say whether this service uses the affected code |
| A new model that could replace one in use | Major update. Propose an evaluation in the owner's `local-model-eval` repository. Measure it here with the [model A/B process](model-ab-evaluation.md) |

Report the finding, the evidence link and a recommendation. A scheduled check
stops there. It does not change a pin, download weights or run an A/B. The
[upstream A/B guide](upstream-ab.md) has the approval rule and the next steps.

## Not dependencies

- `dots-studio/dots.scribe-mini` is a tracked candidate for Mandarin with several
  speakers, where the gateway uses MOSS. The gateway does not load it. See the
  [latest study](../2026-12-28-moss-dots-mandarin-round4.md) and the
  [deferred design](../SPEC-018-Dots-Scribe-Mandarin-Multi-Speaker.md#3-pins), which holds
  the pins and the conditions to resume. The check command does not cover them. Look at these by hand:
  - Is dots.scribe merged into
    [speech.cpp main](https://github.com/nyosegawa/speech.cpp), or supported by
    `mlx-audio`? Either one ends the need for the fork.
  - New commits on the fork branch
    [`dots-scribe-mini-tm2s`](https://github.com/nemoramo/speech.cpp/tree/dots-scribe-mini-tm2s)
    after `12b82bf7`.
  - New commits in the [dots SDK](https://github.com/studio-dots-ai/dots.scribe) after
    `3caf5215`, and new revisions of the model, the WeSpeaker model and Community-1.
- [Retired models](../../MODELS.md#retired-profiles) need no update check. The
  manifest still holds a SenseVoice Small snapshot, which the check skips.
