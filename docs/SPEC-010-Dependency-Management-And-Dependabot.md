---
specId: SPEC-010
title: Dependency Management and Dependabot Configuration Strategy
status: 🟢 已实施，Phase 3 监控未完成 (Implemented; Phase 3 monitoring open)
priority: P1 - Core Infrastructure
creationDate: 2026-03-16
lastUpdateDate: 2026-12-26
owner: Copilot (AI-Assisted)
relatedSpecs:
  - SPEC-001
  - SPEC-002
  - SPEC-009
tags:
  - dependency-management
  - version-control
  - python-ecosystem
  - apple-silicon
  - mlx
  - pytorch
  - funasr
---

# SPEC-010: Dependency Management and Dependabot Configuration Strategy

## 1. Goal

Establish a centralized, version-constraint strategy for Python dependencies to prevent breaking changes in dual-engine inference (PyTorch/FunASR + MLX Audio) while maintaining security patch flow and architectural consistency with puresubs (TypeScript/Angular) management patterns.

## 2. Background

### Current State (historical, 2026-03-16; superseded by the files named in §10)

- **No Dependabot configuration**: `.github/dependabot.yml` missing
- **No version constraints**: `pyproject.toml` uses loose version ranges (e.g., `torch>=2.9.1`, no upper bound)
- **Active architecture evolution**: Project continuously refactors (subprocess isolation, idle model offload, dynamic model switching)
- **Dual-engine design**: PyTorch (FunASR) and MLX Audio coexist — version incompatibilities could silently break either engine
- **Reference project**: puresubs (TypeScript/Angular) has mature Dependabot strategy with version constraints and grouping

### Pain Points (historical, 2026-03-16)

1. **Silent breaking changes**: No protection against major version bumps (e.g., mlx-audio 0.4.0, PyTorch 3.0, FunASR 2.0)
2. **Prerelease risk**: mlx-audio 0.3.1 is prerelease; Dependabot could auto-upgrade to unstable 0.4.0
3. **Monolithic PR flood**: Without grouping, each dependency update creates separate PR
4. **Manual dependency audits**: No systematic check for PyTorch ↔ MLX ↔ FunASR compatibility
5. **Inconsistent strategy**: puresubs has mature patterns; local-asr-service has none

### Constraints

- **Python 3.12 only**. Set `requires-python = ">=3.12,<3.13"`. CI and uv share
  the [interpreter pin](../.python-version). Ruff and Mypy target the same version.
- **Apple Silicon native**: Must support MLX (MPS Metal backend)
- **macOS+Linux**: PyTorch also required for fallback/Linux deployments
- **Subprocess architecture (SPEC-009)**: Model worker isolation increases criticality of stable dependencies

## 3. Design Decision

### Chosen Approach

**Create `.github/dependabot.yml` with version constraints and grouping strategy**, mirroring puresubs patterns but adapted for Python ecosystem:

1. **Version update rules**
   - Configure Dependabot to ignore major updates for `torch` and `torchaudio`.
   - Configure Dependabot to ignore version updates for `funasr`, `mlx-audio`,
     `mlx` and `mlx-metal`. Assess runtime candidates under §5a.

2. **Dependency grouping** (reduce PR noise)
   - `security-patches`: All production patches (highest priority)
   - `production-updates`: Minor updates to production deps
   - `development-updates`: Minor/patch updates to dev deps

3. **Update schedule** (weekly, aligned with puresubs)
   - Monday 09:00 UTC (17:00 Beijing)
   - Limit to 5 concurrent PRs

4. **Commit convention** (Conventional Commits)
   - Prefix: `chore`
   - Include scope: `chore(deps): upgrade ...`

### Rationale

| Alternative | Pros | Cons | Decision |
|-------------|------|------|----------|
| No Dependabot + manual audits | Full control, no automation | High maintenance, easy to miss security patches | ❌ |
| Dependabot, no version constraints | Catch all updates automatically | Breaking changes silently in CI, high noise | ❌ |
| **Dependabot + version constraints + grouping** | Security patches flow, breaking changes blocked, organized PRs, aligns with puresubs | Runtime upgrades need a separate test | ✅ **Chosen** |
| All major versions blocked (very strict) | Zero breaking changes | Stale dependencies, harder to upgrade later | ❌ |

## 4. Implementation Phases

### Phase 1: Create `.github/dependabot.yml` — Target: 2026-03-16 (This Week)

- [x] Create `.github/` directory structure
- [x] Write `.github/dependabot.yml` with version constraints and grouping rules
- [ ] Document version constraint rationale in this spec (§5 and §5a)
- [x] Add to git and push to remote (auto-enable on GitHub)
- [x] Verify Dependabot is active in repo settings

**Acceptance**: Dependabot dashboard shows "Active" and pulls latest dependency list

### Phase 2: Update `pyproject.toml` with Version Boundaries — Target: 2026-03-16 (This Week)

- [x] Add `torch<3.0` constraint to pyproject.toml (line 8)
- [x] Add `torchaudio<3.0` constraint (line 9)
- [ ] Document rationale in comment: `# <3.0: Apple Silicon Metal compatibility, avoid PyTorch 3.0 breaking changes`
- [ ] Run `uv sync` and validate lock file
- [ ] Commit with message: `chore: add version upper bounds for torch/torchaudio for stability`

**Acceptance**: `uv sync` succeeds, `uv.lock` reflects new constraints

### Phase 3: Backlog — FunASR and MLX Runtime Monitoring (Ongoing)

- Use the automatic monthly read-only `check` report to find upstream changes.
- Assess runtime and model-weight candidates under §5a.
- [ ] Update the dependency monitoring record in this spec

**Acceptance**: The monthly `check` report shows monitoring status.

## 5. Version Compatibility Status (Baseline)

The compatibility table records the 2026-03-16 baseline. See `uv.lock` for current versions. The constraint table records current protections.

### ✅ Verified Compatible

| Pair | Current Versions | Status | Tested? |
|------|------------------|--------|---------|
| PyTorch ↔ torchaudio | 2.9.1 ↔ 2.9.1 | ✅ Paired | Yes |
| PyTorch ↔ MLX | 2.9.1 ↔ 0.30.4 | ✅ Independent | N/A |
| MLX Framework ↔ MLX Audio | 0.30.4 ↔ 0.3.1 | ✅ Dependency chain | Yes |
| FunASR ↔ PyTorch | 1.2.7 ↔ 2.9.1 | ✅ Indirect torch-complex | Yes |
| Transformers (shared) | 4.46.x | ✅ Coordinated by uv.lock | Yes |
| Python version | 3.11–3.12 | ✅ All supported | Yes |

### ⚠️ Constraints to Monitor

| Constraint | Rationale | Review Period |
|-----------|-----------|---|
| `torch <3.0` | PyTorch 3.0 has unverified Metal/MPS compatibility. | Apply §5a to a candidate release. |
| `torchaudio <3.0` | The version must track `torch`. | Assess with `torch`. |
| `funasr` (all versions) | Ignore Dependabot version updates. Runtime changes can affect token timestamps, text, and speaker attribution. FunASR 1.4.29 fixes the missing timestamps behind the 1.4.19 HTTP 500. | Apply §5a to each candidate release. See the [1.4.29 upgrade record](2026-12-06-funasr-1429-upgrade.md) for the owner decision and patch retirement, and the [1.5.0 upgrade record](2027-01-01-funasr-150-upgrade.md) for the current version. |
| `mlx-audio` (all versions) | Ignore Dependabot version updates. Transcription code changes can affect output on the same audio. | Apply §5a to each candidate release. |
| `mlx` (all versions) | Ignore Dependabot version updates. `mlx-audio` uses this framework for inference. | Apply §5a to each candidate release. |
| `mlx-metal` (all versions) | Ignore Dependabot version updates. `mlx` depends on this Metal package on macOS. | Apply §5a to each candidate release. |

## 5a. When a Runtime Upgrade Is Worth Doing

Check upstream every month, and upgrade when the new version brings something that
this service needs. The owner set the monthly check on 2026-11-29 and the size of the
test on 2027-01-01. This policy covers model weights and the inference runtimes in `uv.lock` (`funasr`, `torch`,
`torchaudio`, `mlx`, `mlx-audio`, `mlx-metal`).

1. Run the read-only `check` automatically each month to find upstream changes.
2. Choose the test in the
   [benchmark playbook](agents/benchmark-playbook.md#upgrades-of-runtime-packages-and-weights)
   before planning the upgrade. That table is the only place for this rule. If it asks
   for a comparison of both versions, use the [isolated real-audio A/B](agents/upstream-ab.md) on approved
   clips. Get the owner's explicit approval for each A/B run that stops
   the service. Restart the service after the run, even if the run fails.
3. Proceed when the chosen test passes. Hold an update only on FAIL or an unresolved REVIEW.
   Fix an invalid baseline and rerun the comparison to get a valid verdict.
   Record holds, and any owner decision that resolves a REVIEW, in the status
   history.

Use these inputs when reviewing the A/B evidence:

- Check which published PyPI release includes a fix. An upstream merge may
  land after the release under test.
- Trace the changed code to the class the production model config selects.
  Check the affected aliases. On 2026-11-13, the review found that the
  "Paraformer" CIF fix (#3854) did not reach SEACO Paraformer. That model
  uses `CifPredictorV3`.
- Check for changes inherited from intermediate releases. The FunASR 1.4.23
  voice activity detection (VAD) change split one speaker into two on the
  300-second clip. Later releases include that change. Listen to the affected
  ranges when the A/B flags a speaker-count change.
  [Impact radius map](agents/impact-radius.md#upstream-dependencies)
- For [issue #88](https://github.com/austery/local-asr-service/issues/88),
  the 1.4.29 comparison validated the upstream CIF fix separately from the VAD
  changes. The local patch is retired, so its hardening items no longer apply.
  See the [1.4.29 upgrade record](2026-12-06-funasr-1429-upgrade.md).

Security fixes follow the Dependabot path. Runtime updates on that path
need the test from the same table.

## 6. Acceptance Criteria

- [ ] `.github/dependabot.yml` exists and is syntactically valid
- [ ] GitHub Dependabot dashboard shows "Active" status
- [ ] `pyproject.toml` has `torch<3.0` and `torchaudio<3.0` constraints
- [ ] `uv sync` succeeds with new constraints
- [ ] First Dependabot PR is created (within 7 days of config creation)
- [ ] PR is correctly grouped (security, production, or dev group)
- [ ] PR commit message follows Conventional Commits format: `chore(deps): ...`
- [ ] This spec or README documents version constraints and monitoring strategy
- [ ] E2E test suite passes (validates PyTorch + MLX coexistence with new constraints)

## 7. Configuration Reference

### `.github/dependabot.yml`

The live file is `.github/dependabot.yml`. This spec no longer copies it, because
the copy drifted. What the file does, as of 2026-11-29:

- `pip` ecosystem, weekly on Monday 09:00 UTC, at most 5 open PRs, grouped into
  production patches, production minors and development updates.
- Ignore major version updates for `torch` and `torchaudio`.
- Ignore major, minor and patch version updates for `funasr`, `mlx-audio`,
  `mlx` and `mlx-metal`.
- `github-actions` ecosystem, monthly, one group.

### `pyproject.toml` (Version Constraint Updates)

Add to line 8 and 9 (existing torch/torchaudio entries):

```toml
dependencies = [
    "fastapi>=0.121.3",
    "funasr[llm]>=1.2.7",
    "huggingface-hub>=0.26.0",
    "mlx-audio>=0.3.0",
    "python-dotenv>=1.0.0",
    "python-multipart>=0.0.20",
    "torch>=2.9.1,<3.0",          # ← NEW: <3.0 constraint
    "torchaudio>=2.9.1,<3.0",     # ← NEW: <3.0 constraint (must track torch)
    "uvicorn>=0.38.0",
]
```

## 8. Related Architecture Decisions

- **SPEC-009 (Idle Model Offload)**: Subprocess isolation increases dependency stability criticality
- **SPEC-008 (Dynamic Model Switching)**: Model registry depends on stable transformers/pytorch versions
- **ADR-001**: (if exists) Engine abstraction decouples interface from implementation version changes
- **puresubs Dependabot Config** (reference): TypeScript/Angular strategy mirrors this pattern

## 9. Status History

| Date | Status | Note |
|------|--------|------|
| 2026-03-16 | 🟡 待实施 (Ready for Implementation) | Initial analysis complete, awaiting implementation |
| 2026-11-13 | Runtime upgrades deferred | Reviewed against §5a. FunASR stays at 1.4.19 (latest 1.4.26): no released fix reaches the production path with a measurable benefit, and 1.4.23+ carries the speaker-split change. Re-evaluate when upstream releases #3848 (empty-ASR result row) or #3862 (pure-silence VAD segments). mlx-audio stays at 0.6.1 (latest 0.6.5): Qwen3-ASR #1155 (per-chunk token budget) and the Whisper fixes #1164/#1165 merged after 0.6.5. Re-evaluate when a release contains #1155. |
| 2026-11-17 | Owner-authorized branch trial | mlx-audio 0.6.6 contains #1155. The owner waived the full A/B matrix for this task, requested tests using existing local audio, and authorized stopping the old service and serving real traffic from the branch. requests 2.33.0 is the required companion update. This is a task-specific exception, not a change to section 5a. FunASR stays at 1.4.19. See [trial scope](plans/2026-11-17-mlx-audio-066-upgrade-assessment.md). Merge remains unapproved. |
| 2026-11-22 | Status corrected; FunASR held | `.github/dependabot.yml` exists and Dependabot has opened PRs, so the 2026-03-16 "not implemented" status was stale. Section 7 now points at the live file. `funasr` minor and patch version updates are now ignored, in addition to major. FunASR#3935 (the upstream fix for our #3934) merged on 2026-11-22 but is unreleased; PyPI 1.4.28 does not contain it. Re-evaluate when a release contains it (issue #88). |
| 2026-11-29 | MLX A/B passed, startup latency pending owner decision; FunASR held | For this trial the owner requested an upgrade on A/B PASS. mlx-audio 0.6.8 with mlx and mlx-metal 0.32.5 passed on five Mandarin Qwen inputs and the existing 60 s English two-speaker fixture on both Qwen and MOSS. Qwen loaded in 29.1 s versus 0.58 s in the A/B. Fresh-process repeats took 2.18–13.32 s versus 0.24–0.28 s. At the time, the verdict had no load threshold. Merge and activation await the owner’s decision on this latency. The A/B cache inventories matched. FunASR 1.4.29 ships #3935, but Paraformer changed 6.70% of the normalized text and reported four speakers instead of three on both the 300 s clip and its 299.5 s trim. SenseVoice text also exceeded the 2% threshold. Keep 1.4.19 and its CIF patch pending listening acceptance or a release that passes these clips. The MOSS revision changed only its README. |
| 2026-11-29 | Owner adopted an upstream-first update policy | Follow upstream by default. Run a read-only check automatically each month. Require every runtime and model-weight update to pass the isolated real-audio A/B. Hold on FAIL or unresolved REVIEW. Get explicit approval for each A/B that stops the service. Restart the service when it ends. |
| 2026-12-06 | Owner accepted FunASR 1.4.29 and resolved the runtime A/B REVIEW | Median Paraformer inference time was 1.10× on the 60 s clip and 1.02× on the 300 s clip. Peak RSS rose about 1%. The owner accepted the text and speaker-count changes, including 3 → 4 speakers on the 300 s clip and 2 → 3 on the 52-minute chunk. The upgrade retired the CIF patch. See the [upgrade evidence](2026-12-06-funasr-1429-upgrade.md). |
| 2026-12-08 | mlx-audio 0.6.10 A/B passed; cold load explained | The owner approved the run. Only mlx-audio changed (0.6.8 to 0.6.10); mlx and mlx-metal stay at 0.32.5. Qwen text changed 0.00% on six inputs, RTF was 0.995–1.033× and RSS 1.009×. The tool reported REVIEW only for the first load in a fresh candidate environment (3.77 s to 25.35 s). Two new clean environments, alternated, loaded equally slowly the first time on 0.6.8 and 0.6.10 (about 28 s) and in about 4 s afterwards, so this is a one-time cost of a new environment, not a 0.6.10 regression. The tool no longer accepts the MOSS alias, so MOSS ran as a standalone comparison on the 180 s AMI excerpt: output was identical on both versions (27 segments, three speakers). 0.6.10 also adds Cohere Transcribe 2.0 support; no alias is added. |
| 2026-12-18 | MLX runtime update accepted by candidate smoke | The owner approved a candidate-only real-audio smoke for this update. MLX-Audio 0.6.12, MLX 0.33.0 and MLX-Metal 0.33.0 passed on Paraformer, Cohere, Qwen3-ASR and MOSS. On the 60-second mixed-language clip, Cohere produced 11 WebVTT cues with normalized text matching the transcript. PyTorch stays at 2.13.0 because 2.16.0 removes `torch.jit.script`, which FunASR 1.4.29 uses when importing Paraformer. |
| 2026-12-26 | Python 3.12.x only | The maintainer selected 3.12.x for installation, development, CI, Ruff and Mypy. The lock retains all package versions from the preceding runtime update. See the [interpreter comparison](../BENCHMARKS.md#python-311-and-312-compared) and [upgrade and rollback steps](operations.md#upgrading-to-python-312). |
| 2027-01-01 | FunASR 1.5.0 merged in PR 198 | The A/B on 12 recordings passed the fixed scoring rules. The tool reported REVIEW because of speaker counts and a 7.4% text change in one pause control. The references, known speaker counts and the owner's listening resolved it. 1.5.0 skips merged segments without speech and finds fewer extra speakers. See the [1.5.0 upgrade record](2027-01-01-funasr-150-upgrade.md). |
| 2027-01-01 | Test size follows the change | The owner replaced "every runtime or weight update needs the A/B" with the [table in the benchmark playbook](agents/benchmark-playbook.md#upgrades-of-runtime-packages-and-weights). The FunASR 1.5.0 test used 176 minutes of audio per side and a same-version control. Looking back, the owner and the agents judged that a smaller test would have been enough. An upgrade without a needed improvement is now skipped. |

## 10. Related

- **Code**: `pyproject.toml`, `.github/dependabot.yml`
- **Architecture**: SPEC-009 (Idle Model Offload), SPEC-008 (Dynamic Model Switching)
- **Reference**: puresubs `.github/dependabot.yml` (TypeScript/Angular pattern)
- **Repository instructions**: [AGENTS.md](../AGENTS.md)
