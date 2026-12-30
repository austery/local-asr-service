---
specId: ADR-004
title: MOSS Serves Mandarin with Several Speakers
status: Accepted (owner approved the decision on 2026-12-28). Rejection of split recordings and the English limit superseded by ADR-006
creationDate: 2026-12-28
lastUpdateDate: 2026-12-28
deciders:
  - User (AI-Assisted)
relatedSpecs:
  - ADR-002
  - SPEC-019
tags:
  - project-boundary
  - diarization
---

# ADR-004: MOSS serves Mandarin with several speakers

**Date**: 2026-12-28
**Status**: Accepted. Merging and deploying are separate decisions.

## Context

[ADR-002](ADR-002-Lightweight-Local-Speech-Gateway-Boundary.md) admits MOSS for English
recordings of at most 30 minutes. [Round 4](2026-12-28-moss-dots-mandarin-round4.md) compared
MOSS with dots.scribe-mini and Paraformer on Mandarin. On seven meetings the pooled cpCER was
15.84% for MOSS and 49.32% for Paraformer. The owner's usual interviews last up to 51 minutes.

## Decision

The existing `moss-transcribe-diarize` alias also accepts `language=zh`.

- One recording of at most 3,100 seconds, in one pass.
- A 1 GiB MLX cache limit during the job.
- An inference alarm of one second per second of audio, at least 900 seconds.
- Output that is found to be incomplete fails the request. The gateway never switches to another
  model by itself. The caller resubmits to `paraformer`.
- English keeps its 30 minutes, 900 seconds, prompt and validation.

This supersedes only the language and duration limits in ADR-002's section "MOSS bounded
enablement". Every other rule there holds: no new engine, dependency, model code or speaker
matching. [SPEC-019](SPEC-019-MOSS-Mandarin-Multi-Speaker.md) has the design and the evidence for
each value.

## Options considered

| Option | Result |
| --- | --- |
| MOSS through the existing alias | Chosen. Best accuracy measured, and the adapter already exists |
| dots.scribe-mini | Close in accuracy, but it needs a second native runtime. [Deferred](SPEC-018-Dots-Scribe-Mandarin-Multi-Speaker.md) |
| Paraformer only | Fast and stable, but it had about three times the errors on these meetings |
| MOSS in chunks with speaker matching | Rejected. ADR-002 keeps that logic out of this repository |

## Consequences

- Paraformer stays the default and the fallback. Retiring it needs its own decision.
- MOSS needs more memory and time than Paraformer. Over HTTP the longest test peaked at
  11.84 GiB and took about 18 minutes. A 16 GB Mac is not claimed to be enough.
- A fallback switches the worker and fails other pending jobs. The caller must wait until it has
  none.
- MOSS sometimes fails on a long recording. In two acceptance rounds it ended a 51-minute interview
  at 40 minutes, and it repeated one character to the token cap in a 34-minute meeting. Both
  requests failed with 422. No prompt we tested prevents both. On 2026-12-29 the owner accepted
  such failures, provided that they are explicit and `paraformer` takes over.
- A caller must have that automatic resubmission before it sends Mandarin to MOSS.
- An early stop with up to 15 seconds of speech left is not detected.
