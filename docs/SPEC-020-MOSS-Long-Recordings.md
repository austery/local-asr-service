---
specId: SPEC-020
title: MOSS for long recordings
status: Implemented for both languages, not merged, real acceptance pending. English stays at 1,800 s until its acceptance passes
priority: P1
creationDate: 2026-12-30
relatedSpecs:
  - ADR-002
  - ADR-006
  - SPEC-019
---

# SPEC-020: MOSS for long recordings

## 1. Goal

A caller sends one recording to `moss-transcribe-diarize` and gets one timeline and one set of speaker
labels. The Mandarin limit is five hours. The code splits both languages by the same rules, but English
keeps its 30-minute limit until it passes its own acceptance (section 7).

Unchanged: recordings that fit one pass (3,100 s for `zh`, 1,800 s for `en`) and their output, every other
model, the alias, the weights and the dependencies. The one-pass limits differ because each was
measured. The one-pass limit determines when the gateway splits the recording.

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
- **Not covered:** a Mandarin recording over 52 minutes with three or more people, and one over 132 minutes.
  No retry of a rejected part has succeeded yet.

### English test and shared labels, 2026-12-30

A **shared label** holds two people: the second has at least 30 s and 10% of its clean speech.

| Recording | Parts | Error rate, against the saved result | Shared label |
| --- | ---: | --- | --- |
| AMI ES2004b, 39 min, 4 people | 2 | cpWER 9.75%, 9.03% in one pass | none |
| Hoover interview, 57 min, 4 people | 3 | WER 9.96%, 9.71% in two parts | **one, in part 3** |

- **The English test failed its frozen rules.** MOSS itself gave two guests one label inside part 3. The join was
  not the cause: it refused to link that label, because it matched two earlier ones almost equally.
- **How common.** That is the only case in all saved MOSS results. Against human references, MOSS had none in 13
  Mandarin runs and parts and none in 5 English ones. Paraformer had three in 8 Mandarin runs, with 13.4% of the
  clean speech under the wrong person. A voice check agrees for the other Mandarin parts. It could not
  separate the voices in the Hoover interview, so that case rests on a second method chosen afterwards.
- **A moved start repaired it.** Part 3 again, starting 17 s earlier: four labels for four people, all links right. One case
  only, tried after the fault was known.
- **The mark in section 3, step 6** was fixed before it was counted. In 22 saved joins it marked that part and nothing else.
  In simulation it gave no false alarm in 1,305 windows and found 493 of 928 planted faults (53%).

## 3. Design

One request stays one job in the existing worker. The queue, the service and the worker messages do
not learn about parts.

1. **Admission.** Each language has a one-pass limit and a total limit. The totals are 18,000 s
   for `zh` and 1,800 s for `en`. Above the total, the request fails with 422 before startup or enqueue.
   English can be enabled by changing only its total.
2. **Decode once.** Above the one-pass limit, bounded ffmpeg with `-xerror` decodes the upload to
   16 kHz mono signed 16-bit PCM in the request directory. A decode failure or a shortfall over 2 s
   returns 422, and so does decoded audio more than 2 s over the total limit. The decode stops about 3 s past that
   limit, by time and by file size, so a header that claims too little or slow timestamps cannot fill the disk. If the worker is ended during the decode, for example
   by a model switch, it stops ffmpeg first. Planning and JSON duration use the decoded sample count. The deadline still uses the
   duration from admission. Five hours of decoded audio need about 580 MB on disk.
3. **Plan.** Equal parts of at most 1,800 s with 180 s of overlap. Equal parts avoid a very short last one.
   Use at least two parts on the split path. A short decode can cross the English one-pass limit.
   The next part must still cover the end if the first part is shortened on retry.
4. **Transcribe** each part in order with its language's prompt, options and full validator, and
   the 1 GiB MLX cache limit. Cut one part at a time by sample and delete it after the attempt.
   Apply the corrected tail check to every part. The threshold stays 15 s for Mandarin and 30 s for
   English. Check tails against the PCM, including when a cut splits a sentence. Split runs keep
   upstream verbose output off because it prints transcript text.
5. **Retry** a rejected part once with its start 17 s earlier. The first part moves its end instead.
   17 s changes the 30 s windows in which MOSS reads audio. An inner retry can add 17 s to the part.
   A second rejection fails the request. A runtime error fails it immediately.
6. **Link** two labels when they share at least 3 s in which nobody else speaks, at least twice as
   much as any rival on either side, and at least half of the smaller label's own time. Otherwise the
   label gets the next free number.
   **Mark a suspect part.** When the two largest shares for a label are each at least 3 s and the
   larger is less than twice the smaller, mark the part with the single label. Check both directions.
   Consider marked parts in order after accepting all parts. Skip parts already retried. Skip a
   repeat when the time left is below three times the first attempt's wall time plus 60 s. Measure
   elapsed time from engine entry. The margin covers the earlier start of the worker alarm and
   leaves time to join. Cap output at 1.5 times the first token count, rounded down and bounded
   by the normal cap. Hitting that cap fails the repeat. The audio level can clear a long tail.
   A repeat never runs tail confirmation. Link all parts with the replacement and keep it only
   if its mark clears, no part is newly marked, and the result passes the speech rule in step 7
   against the first transcripts. Any exception leaves the accepted version in place.
   The time check uses the observed first attempt. If the repeat runs
   longer than that, a signal stops it between two tokens 60 s before the deadline, and the finished result is
   returned. A native call that hangs, or one step longer than those 60 s, can still hit the job alarm.
   Very long or dense recordings will often have no time left for a repeat. The log then says so with times only.
   The mark finds about half of such faults (section 2).
7. **Join** in the pause (0.3 s in both parts) nearest the middle of the overlap, at least 30 s from its ends.
   Without a pause, cut where the least speech is split. The ends of that window count too, so that one turn that
   fills the overlap is not cut at its middle, where both versions could be dropped. A segment belongs to the side
   that holds its midpoint. When every cut splits speech, the two parts can divide it at different points. One part can
   also miss a sentence, or one of two voices, that the other has. The midpoint rule alone would then lose words.
   **Never lose speech silently.** One rule covers the join and the repeat. Compare the result by time with the first
   accepted transcripts of all parts. A stretch lasts until kept speech returns, and pauses inside it do not end it. No
   stretch may lose more than 2 s of speech. A segment that is mostly without kept speech (over half of it and over
   0.5 s) also counts, and all of these together may not pass 2 s. The join brings dropped segments back until this
   holds, those that repeat the least first, so part of a turn can appear twice. A repeat that breaks the rule is not
   used. If the join itself ever breaks it, the request fails with 422 instead of returning a shortened text.
   The 22 saved joins set the limits: good runs of the same audio differ by at most 1.23 s in one stretch, and no
   segment there is mostly without kept speech, so nothing comes back. Speech never turns into an empty result. Losses up to these limits remain possible. The
   rule sees only times: it cannot find words that both parts missed, or a voice under another that speaks at the same time.
   Times are matched in milliseconds. All 54,530 timestamps of 72 saved MOSS outputs have two decimals.
8. **Render** with the present code. Text, SRT and WebVTT keep their format.

**Files:** a new `src/adapters/moss_join.py` (pure functions, no model, no audio), `mlx_engine.py`,
`model_registry.py`, `model_worker.py`, and for the field in section 4 `execution.py`,
`transcription.py` and `routes.py`. Also the allowed list in `test_architecture_fitness.py`, `MODELS.md`,
`docs/api.md` and the impact map. Trunk, Structure touched.

`reconcile_chunk_speaker_labels()` is unused in production and links on any shared time. It is removed
with its tests, so that the repository has one matcher.

## 4. Contract

- **Labels** use `S` plus at least two digits. The first part keeps its numbers.
  Pad short labels and allocate a fresh number for a duplicate spelling of a number.
  New labels after the first part always get a fresh number.
- **New optional JSON field `unlinked_speakers`**, for example `["S05"]`: labels that first appear after
  the first part and could not be linked to an earlier one. The person may be new or may already have
  another label. Every split result has the field, even if empty. It lists only labels in the
  returned segments, in order of appearance. The field is absent for one-pass results and other
  models. Text and subtitles do not carry it.
- **Format.** The caller sends the downloaded file as it is: WebM/Opus, M4A or MP3, any sample rate, mono or stereo.
  It does not compress it again. The gateway does any conversion. MOSS and Qwen decode to 16 kHz mono themselves.
  Paraformer reads WebM and M4A through ffmpeg as 16 kHz mono, but loads an MP3 at its own rate and channels: about
  6 GiB for 5 hours of 44.1 kHz stereo. A separate small change gives Paraformer a 16 kHz mono WAV from the existing
  ffmpeg helper, before callers send long original files to it.
- **Unknown length.** A WebM without a duration in its header gets 400 on MOSS, as today. Copying it into a new
  WebM with `ffmpeg -c copy` adds the duration without a loss.
- **File size.** 5 hours are about 275 MiB at 128 kbit/s and 687 MiB at 320 kbit/s. The code default of 200 MiB stays.
  The owner's `.env` sets 300 and should be 700 when long recordings go live, by the owner's decision. A larger
  file gets 413, and the caller reports an error.
- **Errors** keep today's codes: 400 for an unreadable length, 413 for size, 422 for the limit and for a rejected part, 504 for the deadline.
  The 422 text names the part's time range, never its content.

## 5. Time

- **Deadline.** For `zh`, and for `en` above 1,800 s, the alarm is one second per second of audio, at least 900 s,
  capped at 5,700 s (95 min). English within one pass keeps a fixed 900 s.
  The alarm starts after model loading and queue wait, just before engine entry. PureSubs stops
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

- Send the whole Mandarin file up to 18,000 s. Keep the 29-minute English split until long English recordings are live.
- Mandarin above the limit, or after a 422 or 504: resubmit the whole file to `paraformer` when no other local job is pending.
- English in the same cases: `qwen3-asr`, which gives text without speakers. Paraformer had about 28% WER on English.
- Send the original download without converting it. A 413 is an error, for every model.
- Treat labels in `unlinked_speakers` with care when it assigns names.

## 7. Verification

**Model-free, each guard shown to fail when removed**

- Permuted labels over several joins, a person silent in the overlap, crosstalk, two people merged in one part, a
  link just under and at each limit.
- Every label matches `S` plus digits, unlinked ones included. An unlinked label never reuses a number.
- The mark: in both directions, at and just past each limit. Its repeat is kept, dropped, skipped for lack of time, and
  failed. None of these fails a request that would otherwise pass.
- A cut with and without a pause: every turn exactly once.
- Limits at 1,800 s (`en`), 3,100 s (`zh`), 18,000 s, one retry only, failure of a middle part, cleanup after success, failure and deadline.
- One-pass `zh` and `en` requests make the same upstream calls as before.

The model-free tests detected 58 targeted faults injected in the test processes. These covered
admission and the alarm, decoding and cleanup, the overlap thresholds and cuts, retry and
repeat safeguards, and the optional JSON field. A second set of 86 faults, written by the reviewer, was caught too. It
puts back the four faults of review rounds 4 and 5, and the random test alone finds each. That test marks tenths of a second
independently of the join code, over 240 random recordings with missed stretches, one missed voice, divided turns and up to two repeats.
The new join also gives the same segments, cuts and labels as the experiment on all 22 saved joins (private check). On 250 synthetic recordings, the plan,
timestamps, links, cuts, joined segments and marks matched the frozen experiment code.

**English experiment, before English is enabled, about 25 minutes of Mac time**

With the existing harness and unchanged link rules, on public recordings that have a saved result:

- AMI ES2004b, 39 min, 4 people, human reference: cpWER at most 2.0 points above its saved one-pass result,
  and no two people under one label.
- Hoover interview, 57 min, host and three guests, human captions: every part finishes, WER at most 2.0 points above
  the saved 9.7%, and the voice comparison finds no two people under one label.

**Result: failed**, see section 2. The owner decided on 2026-12-30: build both languages together, and enable English
only if it passes a second acceptance with the mark and the repeat active, on a public English recording over 52 minutes
with three or more people that was not used before. If it passes, the English total rises to 18,000 s and goes live with
Mandarin. If it fails, only Mandarin goes live, English keeps 1,800 s and callers keep their English split.

Rules for that acceptance, fixed before any run. Recording: AMI EN2009d, about 85 minutes, four people, or EN2005a if it is unusable.

- Every part is accepted with at most one retry.
- No shared label by the definition in section 2 and no wrong link, both against the human reference.
- cpWER and WER are reported without a limit, because no comparable result exists.
- Lost labels, marks, repeats, time and peak memory are reported. The Hoover interview also runs over HTTP.

**Real recordings over HTTP on an isolated instance, about 2.5 hours, best at night**

Acceptance is pending.

1. V5 in one pass equals its saved output.
2. B and C finish with the saved experiment's text and labels, or each difference is explained.
3. One recording over 52 minutes with three or more confirmed people: no two people under one label, checked by
   voice comparison and by the owner's judgement if in doubt.
4. One recording over 4 hours finishes inside the deadline on an idle Mac, with the memory limits below.
5. The Hoover interview over HTTP equals the experiment. One short real file each of WebM/Opus, M4A
   and MP3 also passes on MOSS, Paraformer and Qwen, and one long original download passes on MOSS.
6. Peak at most 14 GiB, available memory above 6 GiB, every job inside its deadline.
7. A worker kill during a middle part fails the request, and the next request works.

**Rollback:** PureSubs lowers its limits to 3,100 s and 1,800 s first, then the gateway returns to the previous commit.
Stored transcripts keep their labels.

## 8. Owner decisions

Approved on 2026-12-30: the boundary change in ADR-006, the 5-hour limit, the field `unlinked_speakers`, and removing
the unused matcher. The same day the owner asked for one rule in both languages, with file size as the only other limit.

Also approved that day: English is built now and enabled only after the acceptance in section 7.

Open: merging, deployment, and the `.env` upload limit, each on its own.
