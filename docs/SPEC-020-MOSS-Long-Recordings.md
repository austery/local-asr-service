---
specId: SPEC-020
title: MOSS for long recordings
status: Implemented for both languages (PR 186), in service since 2026-12-30, accepted on real recordings in both languages (section 7). Simplified on 2026-12-30 after seven review rounds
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
labels. The limit is five hours in Mandarin and English. Both languages are split by the same rules.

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
- **A mark for a suspect part** (removed again, section 9) was fixed before it was counted. In 22 saved joins it marked that part and nothing else.
  In simulation it gave no false alarm in 1,305 windows and found 493 of 928 planted faults (53%).

## 3. Design

One request stays one job in the existing worker. The queue, the service and the worker messages do
not learn about parts.

1. **Admission.** Each language has a one-pass limit and a total limit. The totals are 18,000 s
   for both languages. Above the total, the request fails with 422 before startup or enqueue.
2. **Decode once.** Above the one-pass limit, bounded ffmpeg with `-xerror` decodes the upload to
   16 kHz mono signed 16-bit PCM in the request directory. A decode failure or a shortfall over 2 s
   returns 422, and so does decoded audio more than 2 s over the total limit. The decode stops about 3 s past that
   limit, counted in samples, so a header that claims too little cannot fill the disk. ffmpeg writes to a pipe and
   the worker writes the file. When the worker ends for any reason, also by a forced stop or the job alarm, the pipe closes and
   ffmpeg stops at its next write. Planning and JSON duration use the decoded sample count. The deadline still uses the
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
   **A long silence after something that sounds like an ending can stop MOSS.** The rest of the part then has no text. The
   tail check rejects the part, the retry stops at the same place, the request fails with 422 and the caller falls back.
   Seen once, in a file joined from two programmes with 21.7 s of digital silence between them (section 7).
6. **Link** two labels when they share at least 3 s in which nobody else speaks, at least twice as
   much as any rival on either side, and at least half of the smaller label's own time. Otherwise the
   label gets the next free number.
   MOSS can still give two people one label inside a part. The join does not detect or repair that, as in one pass.
7. **Join** in the pause (0.3 s in both parts) nearest the middle of the overlap, at least 30 s from its ends.
   Without a pause, cut where the least speech is split. The ends of that window count too, so that one turn that
   fills the overlap is not cut at its middle, where both versions could be dropped. A segment belongs to the side
   that holds its midpoint. The midpoint rule alone can lose words: a part can miss a sentence
   or one of two voices, and the parts can divide speech at different points.
   **Bring back what is missing.** A dropped segment returns, whole, when one of these holds:
   - more than half of its time has no kept speech;
   - it reaches into a stretch where more than 2 s of speech is lost. Pauses do not end a stretch, kept speech does;
   - more than half of its words, or more than 10, are not in the text that the other part keeps at that time, give or take
     1.5 s. A Chinese character counts as a word. A kept segment that is only the other version of a neighbour does not count.

   The segment with the most uncovered seconds comes first, then the one that repeats the least. Measured on the 22 saved
   joins, 72 segments and 39.5 s come back, about 1.8 s per join, the longest 1.7 s. Everything else stays the same there.
   **What this promises.** Speech in the overlap that the kept side lacks in time, in most of its words, or in more than
   10 words is brought back. What can still happen near a join:
   - Up to 10 words of a segment are lost while someone else speaks, or up to 2 s of speech in one stretch.
   - A changed word is not noticed ("do not sign" against "do sign"), nor a second voice that uses mostly the words of the
     first at the same time. The kept side wins.
   - Words are repeated: part of a turn that comes back, or a whole turn that the parts date to different sides of the cut.
     Speech inside a segment of a minute or more is uneven, so its words are looked for in the wrong place, and sentences that are
     there come back. Two transcripts of a long segment can also differ in more than 10 scattered words. Two of 39 real joins
     repeated 29 s and 40 s in these ways (section 7).
   - Words that no transcript has stay missing.

   The log gives the restored segments and seconds of every join.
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
- **Format.** Send the original WebM/Opus, M4A or MP3 at any sample rate, mono or stereo.
  MOSS and Qwen decode to 16 kHz mono. FunASR does the same for M4A and WebM, but loads an MP3, FLAC or WAV
  whole at its own rate and channels: 17.6 GiB for 5 hours of 44.1 kHz stereo. The gateway therefore gives
  Paraformer a temporary 16 kHz mono WAV of these three. A file of 16 kHz mono or less, a rare WAV encoding or more
  than two channels stays with FunASR. The copy only saves memory: if it cannot be made, for example on a full disk, FunASR
  loads the original.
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

- Send the whole file up to 18,000 s, in Mandarin and English. Remove the 29-minute English split.
- Mandarin above the limit, or after a 422 or 504: resubmit the whole file to `paraformer` when no other local job is pending.
- English in the same cases: `qwen3-asr`, which gives text without speakers. Paraformer had about 28% WER on English.
- Send the original download without converting it. A 413 is an error, for every model.
- Treat labels in `unlinked_speakers` with care when it assigns names.

## 7. Verification

**Model-free, each guard shown to fail when removed**

- Permuted labels over several joins, a person silent in the overlap, crosstalk, two people merged in one part, a
  link just under and at each limit.
- Every label matches `S` plus digits, unlinked ones included. An unlinked label never reuses a number.
- Each condition that brings a segment back, at and just past its limit, and the known cases that must not lose words.
- ffmpeg ends with the worker after SIGTERM, SIGKILL and SIGALRM, and at the time and length limits. A real child process stands in for it.
- A cut with and without a pause: every turn exactly once.
- Limits at 1,800 s (`en`), 3,100 s (`zh`), 18,000 s, one retry only, failure of a middle part, cleanup after success, failure and deadline.
- One-pass `zh` and `en` requests make the same upstream calls as before.

A set of 93 faults, put into the code one at a time, was caught. A random test makes 240 recordings with missed stretches, one
missed voice, a third voice under the others and divided turns. It counts characters and tenths of a second on its own, not with
the join code. The cuts, links, labels and all other segments equal the experiment on the 22 saved joins (private check).
Those joins were also used to choose the rule, so they do not prove it. EN2009d and the Mandarin acceptance recording were not.

**First English experiment**

With the existing harness and unchanged link rules, on public recordings that have a saved result:

- AMI ES2004b, 39 min, 4 people, human reference: cpWER at most 2.0 points above its saved one-pass result,
  and no two people under one label.
- Hoover interview, 57 min, host and three guests, human captions: every part finishes, WER at most 2.0 points above
  the saved 9.7%, and the voice comparison finds no two people under one label.

**Result: failed**, see section 2, because two people had one label. The owner decided on 2026-12-30 to build both languages
together. After the second run was removed (section 9), the owner chose the same day to accept both languages together with
a relaxed English standard: occasionally two people may share one label.

**Second English acceptance, rules fixed before any run.** Recordings: AMI ES2004b, the Hoover interview and AMI EN2009d, which was
not used before (about 85 minutes, four people; EN2005a if it is unusable).

- Every part is accepted with at most one retry.
- At most one shared label over the three recordings, and none in EN2009d. The Hoover interview is expected to use it.
- No wrong link.
- Hoover WER at most 2.0 points above the saved 9.7%. For EN2009d, cpWER and WER are reported without a limit.
- Reported per join, for both languages: restored segments, repeated seconds, lost stretches. Also lost labels, time and peak memory.

**Result, 2026-12-30, over HTTP: passed.** Nine parts, no retry. All runs in this section used a copy of commit `0434964` with
one added line that saved the parts, and for English one changed value: `total_seconds=18000.0` instead of `1800.0` in
`MOSS_ENGLISH`. This PR now has that value.

| Recording | Length | Time | Error rate | Shared label | Wrong link | Back at joins | Longest loss |
| --- | ---: | ---: | --- | --- | --- | ---: | ---: |
| AMI ES2004b | 39 min | 7 min | cpWER 9.75% | none | none | 1.0 s | 0.60 s |
| Hoover interview | 57 min | 9 min | WER 9.96% | one, the known one | none found | 0.9 s | 0.27 s |
| AMI EN2009d, new | 89 min | 16 min | cpWER 16.74%, WER 18.58% | none | none | 5.3 s | 1.34 s |

- ES2004b and EN2009d are judged against the human reference, without fillers. The Hoover interview has no speaker reference.
  Its parts equal the offline experiment, so the shared label is the known one. The frozen voice check cannot separate its
  voices. The absence of wrong links rests on a second method.
- EN2009d has eight labels for four people. One person spoke 14 s in part 1 and got a new label in part 2. Three labels
  are other people after the end of the meeting, which the reference does not cover and counts as errors.
- Peak 7.34 GiB.

**Mandarin acceptance, rules fixed before any run.** One private group discussion, 129 minutes, chosen by the owner and not opened
before. Every part accepted with at most one retry, no shared label and no wrong link by a voice check that counts only if it
separates the voices of the recording.

**Result, 2026-12-30, over HTTP: passed.** Five parts, no retry, 15 minutes, peak 7.68 GiB. The voice check
counts and finds ten people with over a minute of speech, no shared label and no wrong link. The result has 12 labels.
The longest loss at a join is 0.76 s.

Every join of the acceptance recordings. "Linked" and "new" count labels of the later part. "Already there" means that the whole
neighbouring segments of the kept side have the words, so the sentence is only repeated:

| Join | Cut | Linked, new | Segments back | Seconds back | Of these already there | Longest loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ES2004b 1 | pause | 4, 0 | 2 | 1.0 | 0 s | 0.60 s |
| Hoover 1 | no pause | 2, 2 | 1 | 0.6 | 0 s | 0.06 s |
| Hoover 2 | no pause | 2, 2 | 1 | 0.3 | 0 s | 0.27 s |
| EN2009d 1 | pause | 3, 1 | 2 | 2.4 | 0 s | 1.30 s |
| EN2009d 2 | pause | 4, 0 | 2 | 1.8 | 0 s | 0.60 s |
| EN2009d 3 | pause | 3, 3 | 2 | 1.1 | 0 s | 1.34 s |
| Mandarin 1 | pause | 2, 1 | 2 | 29.0 | 29.0 s | 0.55 s |
| Mandarin 2 | pause | 1, 2 | 0 | 0 | 0 s | 0.76 s |
| Mandarin 3 | pause | 2, 2 | 0 | 0 | 0 s | 0.48 s |
| Mandarin 4 | pause | 1, 2 | 0 | 0 | 0 s | 0.58 s |

**It also showed a needless repeat of 29 s.** One part had a turn of 115 s in a single segment. The rule guessed the place of its words
from even speech, guessed wrong, and brought two sentences back that were already there. Of the other 28 joins of saved and
accepted recordings, 22 have none and six have at most 3.8 s. The recording over 4 hours has ten joins at other places. One of them
repeated a segment of 40 s with 216 words, because 13 words spread over it were written differently in the other part. Two ways to avoid it were tried on 29 joins and not used, because they can hide
real losses. The search in the whole segment missed 10 of 114 sentences cut out on purpose, against 1 today. A search a tenth
further missed no more, but then a reply that repeats and contradicts an earlier sentence was taken for that sentence. A visible repeat is
better than an invisible loss.

**Remaining recordings over HTTP on an isolated instance**

Results of 2026-12-30:

| Check | Result |
| --- | --- |
| V5, 51 min in one pass, equals its saved output | Passed: all 771 segments, 16 min, peak 10.5 GiB. A first run sent the MP3 instead of the saved WAV and differed (764 segments), because upstream decodes MP3 slightly differently |
| Two saved recordings, 98 and 132 min, equal the experiment's parts joined by this code | Passed: 1,603 and 1,718 segments, 20 and 26 min, peak 7.67 and 8.18 GiB, no retry. Both went up as the original MP3. The code adds 14 segments (6.4 s) and 4 segments (1.6 s) to the experiment's own join and changes nothing else |
| Over 4 hours inside the deadline, on an idle Mac | Passed on the second file: 4 h 39 min in 53 min, limit 95 min. 11 parts, no retry, peak 7.93 GiB |
| 80 s of WebM/Opus, M4A and MP3 on MOSS, Paraformer and Qwen | Passed, nine times 200 |
| Peak at most 14 GiB, more than 6 GiB available, every job inside its deadline | Passed, highest peak 10.69 GiB, lowest available 25 GiB |
| Worker killed during part 2, and during a short job | Passed: 500, no files left, the next request works |

No local recording is over 4 hours, so that file was joined from three saved ones. It tests time and memory, not a real long meeting.
**The first attempt failed with 422** after 27 minutes. One programme ended with 21.7 s of digital silence before the next began, and MOSS
stopped there twice. The checks worked as designed: no shortened text was returned. The second file leaves out the last 30 s of
the first two recordings and has no silence of 5 s or more. It was fixed before its run, but after the first result was known.

**Rollback:** PureSubs lowers its limits to 3,100 s and 1,800 s first, then the gateway returns to the previous commit.
Stored transcripts keep their labels.

## 8. Owner decisions

Approved on 2026-12-30: the boundary change in ADR-006, the 5-hour limit, the field `unlinked_speakers`, and removing
the unused matcher. The same day the owner asked for one rule in both languages, with file size as the only other limit.

Also approved that day: English is built now and enabled only after the acceptance in section 7, which it passed.

**Rather repeat than lose**, decided the same day. Any later change of the rule that brings speech back must first show that it loses
no more than before. Repeats are left to the caller, whose language model step can remove them. It must not remove similar
sentences at another time or by another person, because the second can contradict the first.

Open: merging, deployment, and the `.env` upload limit, each on its own.

## 9. Why it was simplified

Seven review rounds on 2026-12-30 found speech loss or process faults each time. The rules tested only time, and two parts of the
design caused most faults: a second run of a suspect part, and signal handlers that stopped ffmpeg and that run. GPT, Gemini and
Claude then answered the same neutral question separately and agreed on the overlap, the speaker links and the removals.

| Removed or rejected | Why |
| --- | --- |
| Second run of a part with a suspect label, and its mark | It repaired one known case. It finds about half of planted faults, often has no time, and caused about 6 of the faults |
| Signal handlers for ffmpeg and a slow second run | Each fix left another moment uncovered. A pipe needs no handler |
| Rules with time only | A second voice under another was lost and counted as 0 s |
| Return every difference between two transcripts | 800 of 1,062 dropped segments differ in some character. The result would be hard to read |
| Voice embeddings, clustering, a second model | Outside ADR-006. No published method was found that is better for this case |

Two restore rules were compared on the 22 joins and on planted losses. This one recovered 120 of 132 removed segments and 20 of 22
second voices, the other 97 and 21, the code before 105 and 0. Its review then added words instead
of letters, the 1.5 s window, the limit of 10 words and the rule for neighbours: 124 and 22.
