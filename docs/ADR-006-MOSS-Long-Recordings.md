---
specId: ADR-006
title: MOSS Splits Long Recordings and Matches Speakers in the Overlap
status: Accepted on 2026-12-30. English is built with Mandarin and enabled only if its second acceptance passes
creationDate: 2026-12-30
lastUpdateDate: 2026-12-30
deciders:
  - User (AI-Assisted)
relatedSpecs:
  - ADR-002
  - ADR-004
  - SPEC-019
  - SPEC-020
tags:
  - project-boundary
  - diarization
---

# ADR-006: MOSS splits long recordings

**Date**: 2026-12-30
**Status**: Accepted. Merging and deploying are separate decisions.

## Context

[ADR-004](ADR-004-MOSS-Mandarin-Multi-Speaker.md) limits a Mandarin recording on MOSS to 3,100
seconds and rejects splitting with speaker matching. Most of the owner's Mandarin conversations are
longer: 153 of 207 local jobs on such channels in the 90 days to 2026-12-29. They go to Paraformer,
which had about three times the errors of MOSS on seven meetings.

English is limited to 1,800 seconds, because one pass stopped at about 32 of 51 minutes (issue 165).
So a caller has to split English and not Mandarin. The owner rejected that difference on 2026-12-30:
both languages follow one rule, and callers never split.

Issue 119 asks who should own speaker identity across parts. The gateway holds the original upload
and every segment time. A caller would have to upload overlapping files
and rebuild the timeline.

An offline experiment on 2026-12-29 split six recordings, 26 parts in all, and joined them again.
[SPEC-020](SPEC-020-MOSS-Long-Recordings.md) has the numbers.

## Decision

The gateway accepts a Mandarin or English recording of up to 5 hours for `moss-transcribe-diarize`,
splits it when needed and returns one transcript with one set of labels. The caller sends the
original download, and the gateway does any conversion. Size is no second reason to split.

- **It says what it cannot do.** Speech that one part misses in time or in many of its words is brought back from the other.
  Up to 10 words of a segment, 2 s in one stretch, and words that no part has can still be lost.
- **Only time decides who is who.** Two parts transcribe the same 3 minutes. Labels are linked when
  they speak alone at the same times, with a minimum and a clear lead over any rival.
- **It never guesses.** Without that evidence a label becomes a new speaker. One person with two
  labels is a smaller error than two people with one label.
- **All or nothing.** A part that fails twice fails the request. No transcript mixes two models.
- **MOSS only, one rule for both languages.** English failed its first test, because MOSS
  gave two people one label inside a part. The owner decided on 2026-12-30 to build both together and to
  accept both together. English may occasionally have two people under one label. It keeps 1,800 s until it passes its
  second acceptance (SPEC-020 section 7). If it fails, only Mandarin goes live.

This supersedes the row "MOSS in chunks with speaker matching" and the English limit in ADR-004, and for this case only
the ADR-002 rule against more reconciliation logic. Everything else there holds. In particular, these
stay outside the gateway: voice embeddings, clustering, a second model as a speaker map, and any other
repair of speaker labels. Each needs its own decision.

## Options considered

| Option | Result |
| --- | --- |
| Overlap matching in the gateway | Chosen. No new model or dependency, and no wrong link found in 19 joins |
| Keep Paraformer above 3,100 s | Simplest. Keeps the higher error rate on most conversations |
| PureSubs splits and matches | It lacks the segment evidence |
| Voice embeddings | Adds a model. In the experiment the score ranges of same and different people overlapped, and embeddings could not have rescued the one lost label |
| dots.scribe-mini for long audio | Deferred in [SPEC-018](SPEC-018-Dots-Scribe-Mandarin-Multi-Speaker.md) |

## Consequences

- The repository owns a small matching and joining module. Its rules are fixed constants with
  recorded evidence, not settings.
- Splitting costs some accuracy: 1.79 points of cpCER on two hard meetings, 22.13% against 20.34%
  in one pass. Paraformer has about 87% on the same two.
- Near a join, part of a turn can appear twice, about 1.8 s per join on the saved recordings.
- A person who says almost nothing in an overlap can get a second label.
- MOSS can give two people one label inside a part. This stays undetected, as in one pass today. A second run of
  suspect parts was built and removed: it repaired one known case and caused many faults (SPEC-020 section 9).
- One long recording holds the only queue for up to about 95 minutes.
- When upstream MOSS handles such recordings reliably in one pass, this module should be deleted.
