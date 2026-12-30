---
specId: ADR-005
title: Language Codes at the Gateway
status: Accepted (owner approved the decision on 2026-12-29)
creationDate: 2026-12-29
lastUpdateDate: 2026-12-29
deciders:
  - User (AI-Assisted)
relatedSpecs:
  - ADR-002
  - ADR-004
tags:
  - project-boundary
  - api-contract
---

# ADR-005: Language codes at the gateway

**Date**: 2026-12-29
**Status**: Accepted. Merging and deploying are separate decisions.

## Context

Each speech model wants the language in its own form. Qwen takes a name (`English`), Cohere takes
a code (`en`), and MOSS takes no language: the gateway uses it to choose a prompt and limits.
From May to December 2026 each new model brought its own list of accepted spellings, and no rule
said who owns them. As a result Qwen accepted `Japanese` but rejected `ja`, while Cohere accepted
`ja`.

## Decision

1. **Callers send a short code** such as `en`, `zh`, `ja` or `yue`, or `auto` where the model
   allows it. This is the form we document.
2. **One shared table** in `src/core/model_registry.py` turns other spellings, such as `en-US` or
   `chinese`, into a code. No model has its own list of spellings. A region tag that is not in the
   table is rejected, never cut off, so that `zh-yue` cannot become Mandarin.
3. **Each model has one table** of the codes it accepts and what it needs for each: a name for
   Qwen, the code itself for Cohere, the limits for MOSS. The MOSS prompts are in a second table
   beside the engine code.
4. **An unsupported language gets HTTP 400** before a model starts or a job is queued.

Qwen also keeps accepting its own language names, so that existing requests still work.

Exceptions:

- Deepgram accepts only the exact values `en` and `zh`, because an unclear request must never cause
  a paid upload.
- Paraformer ignores the language and does not check it.
- The word aligner in `src/core/alignment_port.py` is not part of the HTTP service.

## Options considered

Three models reviewed the question independently on 2026-12-29.

| Option | Result |
| --- | --- |
| One spelling table and one small table per model | Chosen. The smallest change, and easy to read |
| A language policy object on every `ModelSpec` | Not now. A larger change for four local models. Reconsider when two or three more models arrive that differ only in their list of codes |
| Leave the check to upstream | Rejected. mlx-audio passes unknown values through, and importing it loads MLX |
| A configuration file | Rejected. A new language needs a prompt or a test, so it is a code change |

## Consequences

- A new model adds one table and no spelling rules. A new spelling is added once, for every model.
- The tables are copies of what upstream supports. Compare them when mlx-audio or a model revision
  is upgraded.
- Qwen accepts more input than before. No request that worked before is rejected.
