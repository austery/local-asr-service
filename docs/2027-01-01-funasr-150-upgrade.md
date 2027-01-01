# FunASR 1.5.0 upgrade evidence

## Scope

Raise `funasr[llm]` from `>=1.4.29` to `>=1.5.0` and lock 1.5.0. No other locked
package changes. No gateway code changes.

Two changes in FunASR 1.5.0 affect Paraformer output:

- It no longer sends a merged segment without any speech to recognition. Silence at the
  start of a recording is no longer merged into the first segment, so later cuts can move too.
  A pause between two short speech segments can still be inside one merged segment of up to
  about 15 s.
- Leftover speaker chunks of long recordings join the closest speaker. They no longer
  become an extra speaker.

It also assigns sentences differently when part of the token timestamps is missing.

## Identities

| Item | Value |
| --- | --- |
| Comparison source | `a6c2fa5` on both sides |
| Host | Apple M4 Pro, 14 cores, 64 GB RAM, macOS 27.3.1 |
| Runtime | Python 3.12.15, PyTorch 2.13.0, Torchaudio 2.11.0, ModelScope 1.32.0, MPS |
| Baseline 1.4.29 wheel SHA-256 | `3a9c233218c12fce95fb15717cc881c30a223877f5c6809e33256b1aa57c56e7` |
| Candidate 1.5.0 wheel SHA-256 | `a86f089734f84a011fad2cbb8be08f51f63fd829857faee66e8542ecd9a86b06` |

Every installed FunASR file matched its wheel on each of the four sides. Of the 114 packages
that both sides of the main comparison share, only `funasr` differed. The 1.4.29 environment
also had 20 packages that the isolated one did not have, all development tools. The main
model cache did not change.

## Method

The [isolated A/B tool](agents/upstream-ab.md) ran on 2027-01-01.

1. **Main comparison:** 1.4.29 against 1.5.0 on 12 Mandarin recordings, 176 minutes per side.
2. **Same-version control:** 1.4.29 against 1.4.29 on the six recordings with a human
   reference, 112 minutes per side.
3. **HTTP check:** a temporary server with 1.5.0 transcribed a 60 s clip with
   `model=paraformer`. JSON and SRT returned HTTP 200 with 17 segments and 17 cues.

The pass rules were fixed before the run. **D** is the 1.5.0 error rate minus the 1.4.29
error rate of the same comparison. **V** is the spread of all three 1.4.29 runs. Both are in
percentage points. For CER and cpCER, D − V above 1.0 fails and D + V up to 1.0 passes.
DER can only ask for a check by hand. All rules passed.

## Meetings with a human reference

The meetings are public AliMeeting recordings, encoded as 64 kbit/s MP3 and decoded again.
CER counts wrong characters, cpCER also counts characters given to the wrong speaker, and
DER (0.25 s collar) measures speaker and time errors.

| Recording | Metric | 1.4.29 | 1.5.0 | D | V |
| --- | --- | ---: | ---: | ---: | ---: |
| R8003_M8001 | CER | 24.02% | 23.40% | −0.62 | 0.00 |
| | cpCER | 30.92% | 30.31% | −0.61 | 0.10 |
| | DER | 24.38% | 24.11% | −0.26 | 0.04 |
| R8009_M8019 | CER | 19.04% | 18.24% | −0.80 | 0.00 |
| | cpCER | 23.96% | 23.07% | −0.90 | 0.13 |
| | DER | 20.21% | 19.58% | −0.63 | 0.03 |
| R8007_M8010 | CER | 50.55% | 50.58% | +0.03 | 0.00 |
| | cpCER, not judged | 104.48% | 104.28% | −0.20 | 0.00 |
| | DER | 64.38% | 64.34% | −0.04 | 0.00 |
| R8009_M8018 excerpt, not judged | CER | 10.78% | 10.64% | −0.14 | 0.00 |
| | cpCER | 17.35% | 16.93% | −0.41 | 0.00 |
| | DER | 12.16% | 11.77% | −0.40 | 0.00 |

Repeated runs of 1.4.29 varied by 0.00 points in CER and by at most 0.13 points in cpCER.

| Recording | Speakers found, 1.4.29 → 1.5.0 | True count |
| --- | --- | ---: |
| R8003_M8001 | 5 → 4 | 4 |
| R8009_M8019 | 3 → 2 | 2 |
| R8007_M8010 | 1 → 1 | 4 |
| R8009_M8018 excerpt | 2 → 2 | 2 |

Missed speech over the three meetings stayed at 308.16 s in all runs, with no new omission.

## Pauses

| Control | 1.4.29 | 1.5.0 |
| --- | --- | --- |
| 40 s of digital silence inserted into the R8009_M8018 excerpt | One sentence inside the silence, 3 speakers, CER 11.82% | No text inside, 2 speakers, CER 10.64% |
| Real pause of 10.6 s with room noise, 182 s cut from R8001_M8004 | Five sentences start or end in the pause, 5 speakers, CER 48.02% | None, 4 speakers, CER 42.78% |

The true counts are 2 and 4 speakers. The scorer ignores the first and last second of each
pause. The real-pause result is for information and has no pass rule.

## Recordings without a human reference

These recordings are private. Text change compares the two machine transcripts.

| Recording | Text change | Speakers, 1.4.29 → 1.5.0 | Assessment |
| --- | ---: | --- | --- |
| Interview, 51 minutes | 0.2% | 4 → 3 | The fourth speaker had two fragments, 0.5 s in total. The owner said that the episode has three people, after listening to samples of it. |
| Several speakers, 300 s, and a 299.5 s trim | 0.8% | 4 → 3 | The fourth speaker was false, by the owner's listening. One passage of 4.9 s moved to another speaker. |
| One speaker, 3 s of silence first | 0.4% | 2 → 1 | One speaker is correct. |
| One speaker, 60 s and a 59.5 s trim | 0.0% | 1 → 1 | No change. |

## Where the extra speakers went

Each row is a recording whose speaker count fell. Times come from the stored segments.

| Recording | Time of the dropped label | Given to another speaker | No text there in 1.5.0 | True count, source |
| --- | ---: | ---: | ---: | --- |
| R8003_M8001 | 2.0 s | 0.0 s | 2.0 s | 4, reference |
| R8009_M8019 | 11.1 s | 4.0 s | 7.1 s | 2, reference |
| 40 s digital silence | 34.7 s | 0.0 s | 34.7 s | 2, reference |
| Real pause | 10.5 s | 0.0 s | 10.5 s | 4, reference |
| Interview, 51 minutes | 0.5 s | 0.0 s | 0.5 s | 3, owner |
| One speaker, 3 s of silence first | 0.2 s | 0.0 s | 0.2 s | 1, single-speaker recording |
| Several speakers, 300 s and its trim | 4.9 s | 4.9 s | 0.0 s | No fourth speaker, owner |

In the recordings with a reference, 1.5.0 did not merge two real speakers that 1.4.29 had
kept apart. Each remaining label still overlaps most with the same real speaker as before. The time that
matches the right speaker stayed the same: 1,680 to 1,681 s in R8003_M8001 and 1,562 to
1,563 s in R8009_M8019. About 11 s and 7 s moved between real speakers there, in both
directions. In the interview the three speakers changed by +3.2, −0.8 and −1.1 s.

## Speed and memory

In one run per recording, the inference time was 0.79 to 1.03 times that of 1.4.29. Another
evaluation that uses a cloud API ran on the same Mac during the main comparison. The result
is inside the tool's limit of 1.25 but does not prove that either version is faster. Peak RSS rose from 3.41 to 3.48 GiB (1.02×). Model load took about 11 s on
both sides.

## Verdict

- **Automatic verdict of `upstream_ab.py`: REVIEW** for the main comparison, PASS for the
  same-version control.
- **Final verdict: PASS after listening, 2027-01-01.**

The tool asked for a review because the speaker count changed in eight recordings, and the
text of the real-pause control changed by 7.4%, above its 2% limit.

Six of the eight are settled by the reference or by the known speaker count, and 1.5.0 has the
right count in each. The other two are the 300 s clip and its trim. In both, 1.4.29 gives the
passage at 189.17–194.02 s to a fourth speaker, and 1.5.0 gives it to the person who speaks
before it.

The owner listened to this passage on 2027-01-01. It is mostly blank with a little voice while
two people hand over, and the owner reported no new person. The fourth speaker of 1.4.29 was
therefore false. Which of the two people the short sound belongs to was not determined, so
this does not confirm the speaker that 1.5.0 chose.

## Limits

- R8007_M8010, with heavy overlap, still gets one speaker instead of four.
- Omissions count only in reference turns of 5 s or longer.
- The run paused for about three minutes after the main comparison because other jobs had
  started on the Mac.
- The HTTP check covered one short clip. The real-model end-to-end pytest suite was not run.
- One Mac, MPS only. CPU was not tested.

## Rollback

Stop the service before any change to its environment, because a new worker process loads
packages from disk. Models and stored data do not change.

- **Update:** let running jobs finish, stop the service, and move `.venv` to
  a folder outside the checkout. Update the checkout, run `uv sync --frozen`, and start the service.
- **Roll back:** stop the service, revert the upgrade commit, and move the old
  environment back to `.venv`. Without that copy, run `uv sync --frozen`. Confirm that
  `importlib.metadata.version("funasr")` prints `1.4.29`, then start the service.

On 2027-01-01, `uv sync --frozen` with the old lock built a new environment offline. Its
package list was identical to that of the serving environment, with FunASR 1.4.29. The full
rollback was not rehearsed on the service.
