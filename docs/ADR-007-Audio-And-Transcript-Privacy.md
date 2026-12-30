---
specId: ADR-007
title: Audio and Transcript Privacy
status: Accepted (owner approved the decision on 2026-12-30)
creationDate: 2026-12-30
lastUpdateDate: 2026-12-30
deciders:
  - User (AI-Assisted)
relatedSpecs:
  - ADR-002
  - ADR-003
tags:
  - project-boundary
  - privacy
---

# ADR-007: Audio and transcript privacy

**Date**: 2026-12-30
**Status**: Accepted. Merging is a separate decision.

## Context

The gateway transcribes the owner's private recordings, and other people speak in them. This
repository is public. Work on it also leaves the Mac in two other ways: bug reports to upstream
projects, and Claude and Codex, which run on their providers' servers. Until now the privacy rules
were spread over several documents, and none covered what these agents may read.

**Private** below means any recording that is not publicly available, and everything derived from
it: clips, transcripts, speaker text and titles.

## Decision

1. **Transcription stays on the Mac.** The gateway sends no audio or transcript to a cloud service.
   Adding a cloud model needs a new ADR that the owner approves and that supersedes this rule.
2. **Only aggregate numbers about private recordings are public.** Code, commits, pull requests and
   issues contain no private recording, transcript text, show name or path to a private file.
   Use a neutral label such as `private-call-24m`. A file hash may be published, because it does
   not reveal the content and the A/B tool needs it to check its clips.
3. **Bug reports to other projects use public or synthetic material only**, such as a YouTube link.
   If a problem appears only in a private recording, reproduce it with public material first. If
   that fails, describe it in words and numbers.
4. **Raw test outputs, transcripts and logs stay outside the repository**, by default in
   `~/asr-bench-runs`. Summaries follow rule 2. Delete clips cut from private recordings when the
   check that needed them ends. The
   [benchmark playbook](agents/benchmark-playbook.md#run-hygiene) lists the outputs to keep for
   later comparisons.
5. **Human-checked reference transcripts may be in Git only for public material.**
6. **Cloud agents see as little private text as possible.** Text that Claude or Codex reads has left
   the Mac. They may read only the doubtful passage of a private transcript, and use scripts and
   numbers wherever those can answer the question. They never send private audio to any cloud
   service or model. The same limits apply to a cloud model used as a judge.

## Options considered

| Option | Result |
| --- | --- |
| Agents may read the doubtful passage | Chosen. Some errors, such as a wrong word or a wrong speaker, cannot be found from numbers alone |
| Agents may read no private text | Rejected. The owner would have to inspect every such error alone |
| Agents may read whole private transcripts | Rejected. It sends out far more than a check needs |
| Keep cloud models as an explicit option | Rejected. [ADR-003](ADR-003-Cloud-Diarization-Experimental-Baseline.md) was withdrawn on 2026-12-30, because a cloud API need not pass through this gateway. That does not permit sending private audio or making paid calls |

## Consequences

- An error that occurs only in private audio takes longer to report, or is reported without a sample.
- Most of these rules depend on people and agents following them. No automatic check finds private
  text in a diff, so authors and reviewers must look for it.
- The rules cover this gateway and the work on it. A client that receives a transcript, such as
  PureSubs, decides for itself what to do with it.
- They apply from now on. Existing Git history is not rewritten.
