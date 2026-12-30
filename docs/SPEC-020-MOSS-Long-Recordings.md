---
specId: SPEC-020
title: MOSS for long recordings
status: Mandarin approved 2026-12-30. Revised the same day for English and file size. Not implemented
priority: P1
creationDate: 2026-12-30
relatedSpecs:
  - ADR-002
  - ADR-006
  - SPEC-019
---

# SPEC-020: MOSS for long recordings

## 1. Goal

A caller sends one Mandarin or English recording of up to 5 hours to `moss-transcribe-diarize` and gets
one transcript with one timeline and one set of labels. **The caller never splits, in either language.**

Unchanged: recordings that fit one pass (3,100 s for `zh`, 1,800 s for `en`) and their output, every other
model, the alias, the weights and the dependencies. The one-pass limits differ because each was
measured. They are internal: a caller sees only the 5 hours.

## 2. Evidence

Offline experiment, 2026-12-29, commit `57bfc72`, one cold process per part. The rules were frozen
before the first model run. The link values were chosen earlier on saved outputs, without a model.

| Recording | Length | Parts | Result | Min per audio hour | Peak |
| --- | ---: | ---: | --- | ---: | ---: |
| R8007_M8011, 4 people | 31 min | 3 | cpCER 15.0%, same as one pass | 11.6 | |
| R8007_M8010, 4 people | 31 min | 3 | cpCER 27.6%, one pass 24.4%. One person got a second label | 17.6 | |
| V5, 3 people, 15 min parts | 51 min | 5 | differs 5.15% from one pass, no wrong link | 10.5 | 7.59 GiB, highest of step A |
| V5, 3 people, 30 min parts | 51 min | 2 | differs 5.02%, no wrong link | 10.7 | |
| Podcast A | 104 min | 4 | **rejected**, last part, about 113 s of closing music | 9.5 | 7.98 GiB |
| Talk show B, 2 people | 98 min | 4 | **rejected**, last part, 22 s ending, almost all digital silence | 15.5 | 7.66 GiB |
| Interview C | 132 min | 5 | finished | 12.2 | 7.97 GiB |

- **Step A passed. Step B failed its frozen rules** through the 15 s tail rule, not through splitting. The
  joins of A and B were checked afterwards with that rule relaxed.
- **19 joins, none with lost or repeated text** by the automatic check.
- **No wrong link.** On the first three recordings this rests on human references or the one-pass
  output. On A, B and C it rests on a voice comparison only. Nobody listened.
- **English was not in this experiment.** Known: one pass stopped at about 32 of 51 minutes (issue 165).
  In the [English benchmark](plans/2026-12-02-longform-english-benchmark-results.md) a 57-minute interview
  in two parts of under 30 minutes finished with 9.7% WER, but its speakers were linked by voice, not by overlap.
- **Not covered:** a recording over 52 minutes with three or more people, one over 132 minutes, and a
  part rescued by the retry. No retry has succeeded yet.

## 3. Design

One request stays one job in the existing worker. The queue, the service and the worker messages do
not learn about parts.

1. **Admission.** The limit is 18,000 s for `zh` and `en`. Above it the request fails with 422
   before the worker starts, as today.
2. **Decode once.** Above the one-pass limit of its language the engine decodes the upload with the existing ffmpeg helper to
   16 kHz mono PCM in the request's temporary directory. Five hours need about 580 MB on disk.
3. **Plan.** Equal parts of at most 1,800 s with 180 s of overlap. Equal parts avoid a very short last one.
4. **Transcribe** each part in order with its language's present prompt, options and validator, and
   the 1 GiB cache limit. The corrected tail rule, first shipped for `zh`, then applies to `en` too, because
   English podcasts also end in music. English keeps its 30 s before the rule asks. This SPEC depends on that fix.
5. **Retry** a rejected part once with its start 17 s earlier. The first part moves its end instead.
   17 s is not a multiple of the 30 s windows in which MOSS reads audio. A second rejection fails the request.
6. **Link** two labels when they share at least 3 s in which nobody else speaks, at least twice as
   much as any rival on either side, and at least half of the smaller label's own time. Otherwise the
   label gets the next free number.
7. **Join** in the pause (0.3 s in both parts) nearest the middle of the overlap, at least 30 s from its ends.
   Without a pause, cut where the least speech is split. A segment belongs to the side that holds its midpoint.
8. **Render** with the present code. Text, SRT and WebVTT keep their format.

**Files:** a new `src/adapters/moss_join.py` (pure functions, no model, no audio), `mlx_engine.py`,
`model_registry.py`, `model_worker.py`, and for the field in section 4 `execution.py`,
`transcription.py` and `routes.py`. Also the allowed list in `test_architecture_fitness.py`, `MODELS.md`,
`docs/api.md` and the impact map. Trunk, Structure touched.

`reconcile_chunk_speaker_labels()` is unused in production and links on any shared time. It is removed
with its tests, so that the repository has one matcher.

## 4. Contract

- **Labels** stay `S01`, `S02`, and so on. The first part keeps its own.
- **New optional JSON field `unlinked_speakers`**, for example `["S05"]`: labels that first appear after
  the first part and could not be linked to an earlier one. The person may be new or may already have
  another label. The field is absent for one-pass results and other models. Text and subtitles do not carry it.
- **File size.** `MAX_UPLOAD_SIZE_MB` does not change. PureSubs sends MP3 at 64 kbit/s, so 5 hours are about
  137 MiB. The default of 200 MiB holds that, and the owner's `.env` sets 300. If PureSubs moves to lossless
  FLAC (at most about 549 MiB for 5 hours), the `.env` value has to rise to 600 first. That needs no code.
  A larger file gets 413. The caller compresses it and sends it whole; it never splits for size.
- **Errors** keep today's codes: 413 for size, 422 for the limit and for a rejected part, 504 for the deadline.
  The 422 text names the part's time range, never its content.

## 5. Time

- **Deadline.** For `zh`, and for `en` above 1,800 s, the alarm is one second per second of audio, at least 900 s,
  capped at 5,700 s (95 min). It covers the worker's processing, not upload, queue or model loading. PureSubs stops
  an attempt after 105 minutes, but that includes the download, up to 30 minutes of waiting for an idle gateway,
  upload and model loading. So it can stop first. PureSubs handles that on its side.
- **Why 5 hours.** It covers the owner's longest recording, 17,327 s. Parts took 9.5 to 17.6 minutes per audio
  hour on an idle Mac, so that recording needs 46 to 85 minutes. A busy Splash slowed MOSS by up to 1.85 times.
  Then a dense recording over about 3 hours can miss the deadline: the request fails with 504 after 95 minutes and the caller
  falls back. The owner accepted that cost on 2026-12-30.
- **Other jobs wait** until the recording is done. Running them between parts would need a model
  switch, and a switch fails pending jobs. Version 1 does not do this.
- **A caller that gives up** does not stop the worker. The job runs to its end or its deadline, as today, but
  now for longer.

## 6. PureSubs

Brief for its own project, after deployment:

- Send the whole file up to 18,000 s in both languages. Remove the 29-minute split for English once English is live.
- Mandarin above the limit, or after a 422 or 504: resubmit the whole file to `paraformer` when no other local job is pending.
- English in the same cases: `qwen3-asr`, which gives text without speakers. Paraformer had about 28% WER on English.
- After a 413: compress as in section 4 and send again. Paraformer has the same size limit.
- Treat labels in `unlinked_speakers` with care when it assigns names.

## 7. Verification

**Model-free, each guard shown to fail when removed**

- Permuted labels over several joins, a person silent in the overlap, crosstalk, two people merged in one part, a
  link just under and at each limit.
- A cut with and without a pause: every turn exactly once.
- Limits at 1,800 s (`en`), 3,100 s (`zh`), 18,000 s, one retry only, failure of a middle part, cleanup after success, failure and deadline.
- One-pass `zh` and `en` requests make the same upstream calls as before.

**English experiment, before English is enabled, about 25 minutes of Mac time**

With the existing harness and unchanged link rules, on public recordings that have a saved result:

- AMI ES2004b, 39 min, 4 people, human reference: cpWER at most 2.0 points above its saved one-pass result,
  and no two people under one label.
- Hoover interview, 57 min, host and three guests, human captions: every part finishes, WER at most 2.0 points above
  the saved 9.7%, and the voice comparison finds no two people under one label.

If either fails, English keeps 1,800 s, Mandarin goes on, and the owner decides about English.

**Real recordings over HTTP on an isolated instance, about 2.5 hours, best at night**

1. V5 in one pass equals its saved output.
2. B and C finish with the saved experiment's text and labels, or each difference is explained.
3. One recording over 52 minutes with three or more confirmed people: no two people under one label, checked by
   voice comparison and by the owner's judgement if in doubt.
4. One recording over 4 hours finishes inside the deadline on an idle Mac, with the memory limits below.
5. The Hoover interview over HTTP equals the experiment. It is also sent once as 64 kbit/s MP3, the format
   PureSubs uses, and finishes with no two people under one label.
6. Peak at most 14 GiB, available memory above 6 GiB, every job inside its deadline.
7. A worker kill during a middle part fails the request, and the next request works.

**Rollback:** PureSubs lowers its limits to 3,100 s and 1,800 s first, then the gateway returns to the previous commit.
Stored transcripts keep their labels.

## 8. Owner decisions

Approved on 2026-12-30: the boundary change in ADR-006, the 5-hour limit, the field `unlinked_speakers`, and removing
the unused matcher. The same day the owner asked for one rule in both languages, with file size as the only other limit.

Open: merging and deployment, each on its own.
