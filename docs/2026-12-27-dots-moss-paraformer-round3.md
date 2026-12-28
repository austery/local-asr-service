# dots.scribe-mini against Paraformer and MOSS, round 3

**No model was switched.** On three held-out Mandarin meetings Paraformer was
clearly worse than dots, and dots met all five frozen criteria. dots also lost
one whole regression meeting, so Paraformer stays in place. dots missed two of
the eight English criteria, so English stays on MOSS. This was an offline
study. There is no gateway alias, deployment or HTTP acceptance for dots.

[Benchmark index](../BENCHMARKS.md) · [Previous Python 3.12 study](2026-12-27-dots-scribe-python312.md)

## Question

Can dots.scribe-mini Q8 replace (A) Paraformer for Mandarin meetings with
several speakers and (B) MOSS for English ones? Each part has its own verdict.
MOSS on Mandarin was measured alongside for information only.

## Engines and versions

All runs were local on one 64 GiB M4 Pro with macOS 27.3.1, on
December 27, 2026, with no paid calls.

- **dots.** [speech.cpp](https://github.com/nemoramo/speech.cpp/tree/a25de98e03b7a4e26e3b46c58c22d773dc350401)
  `a25de98e` (ggml `2e032120`) on Metal, Q8_0, behind the unmodified
  [dots SDK](https://github.com/studio-dots-ai/dots.scribe/tree/3caf5215cbf91f8b043c8113f6cac84de777b13b)
  `3caf5215`. 300 s chunks, no overlap, a 150 s tail threshold, a 15 s pause
  search and automatic speaker counts. The Metal support is one commit on a
  fork. We found no upstream pull request for it.
- **Paraformer.** The gateway engine at `77cc062`, FunASR 1.4.29 on MPS.
- **MOSS.** `OpenMOSS-Team/MOSS-Transcribe-Diarize` at `704aa4a9`, BF16, through
  MLX Audio 0.6.12 and MLX 0.33.0, with the gateway's English prompt, options
  and output validator. For Mandarin the prompt was our own translation. We
  wrote then that upstream ships none, which was wrong. See the
  [prompt comparison](2026-12-28-moss-dots-mandarin-round4.md#official-prompt).

The [Mini checkpoint](https://huggingface.co/dots-studio/dots.scribe-mini/tree/4bff64777bedc9154346bfe188262676272f6906),
WeSpeaker ResNet34-LM and Community-1 PLDA revisions match the previous study.

## Inputs

Every recording was encoded once as the PureSubs client does (mono, 16 kHz,
64 kbit/s MP3) and decoded once to PCM16. All engines read that same PCM.
[Fingerprints](#input-fingerprints) are at the end.

- **Mandarin, criteria.** AliMeeting R8007_M8011, R8009_M8019 and R8009_M8020.
- **Mandarin, regression.** The five AliMeeting recordings of the previous study.
- **English.** AMI IS1009a, ES2004a and ES2004b, and the 57-minute public
  interview `bY3ZMOn9mHQ`. The interview reference is a clean-verbatim caption
  track without usable speaker times.
- **No reference.** One 32-minute English podcast and interviews V3 to V5. They
  give time, memory and speaker counts only.

The gateway refuses MOSS above 30 minutes. Here MOSS read ES2004b, the podcast
and the Mandarin meetings whole, at 31 to 39 minutes. That is MOSS's best case
and not what the service delivers. The interview went to MOSS in two parts,
joined afterwards by speaker embeddings. dots and Paraformer got whole files.

## Frozen criteria

The plan and the scorer were hashed before the first planned run. Each unit had
one attempt. A failed unit counts against its engine.

An earlier draft asked for a 30% pooled cpCER reduction and for near-identical
repeats. Before any planned unit ran, the owner asked to judge dots against the
model it would replace and not against perfection. Those two limits became
report-only. Omissions and incomplete timelines became "no more than the
baseline". No result had been scored at that point.

CER, cpCER and DER are defined in the
[previous study](2026-12-27-dots-scribe-python312.md#matched-results). English
scores remove fillers from both sides. An **omission** is a 5 to 10 s stretch of
reference speech of which the output recovers under half the words. The search
covers any speaker within 5 s and a stretch at most 1.3 times the piece's length.
Adjacent stretches of one speaker count once. An **incomplete timeline** is a
failed run, or 30 s without output that contains at least 5 s of speech.

| A: dots against Paraformer, three meetings | dots | Paraformer | Result |
| --- | ---: | ---: | --- |
| A1 cpCER lower on every file | see table | see table | pass |
| A2 Omissions no higher | 3 | 9 | pass |
| A3 Incomplete timelines no higher | 0 | 0 | pass |
| A4 At most 15 min per audio hour, every run | 12.45 | | pass |
| A5 Peak footprint no higher, GiB | 3.26 | 10.25 | pass |

| B: dots against MOSS, English | dots | MOSS | Result |
| --- | ---: | ---: | --- |
| B1 Pooled AMI cpWER at most 1.0 point higher | 9.72% | 12.08% | pass |
| B2 No AMI file more than 3.0 points higher | +0.75 worst | | pass |
| B3 Pooled AMI DER no higher | 7.26% | 12.75% | pass |
| B4 Interview WER at most 1.5 points higher | 18.98% | 11.09% | **fail** |
| B5 Omissions no higher | 3 | 2 | **fail** |
| B6 Incomplete timelines no higher | 0 | 1 | pass |
| B7 At most 15 min per audio hour, every run | 10.26 | | pass |
| B8 Peak footprint no higher, GiB | 3.42 | 13.98 | pass |

MOSS failed on IS1009a. B1 to B3 therefore cover ES2004a and ES2004b, and B5
covers those two and the interview. Both failures of part B come from the
interview.

## Results per file

People are shown as returned / reference. Time is the wall time of a cold
process in minutes per hour of audio. Memory is the sampled peak process-tree
physical footprint in GiB.

### Mandarin, criteria files

| Meeting | Engine | CER | cpCER | DER | People | Omissions | Time | Memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R8007_M8011 | dots | 19.47% | 18.22% | 8.13% | 4/4 | 3 | 12.2 | 3.24 |
| R8007_M8011 | Paraformer | 27.16% | 65.22% | 42.68% | 2/4 | 8 | 3.9 | 6.00 |
| R8009_M8019 | dots | 16.75% | 10.05% | 6.02% | 2/2 | 0 | 6.0 | 3.21 |
| R8009_M8019 | Paraformer | 19.04% | 23.96% | 20.21% | 3/2 | 1 | 3.7 | 10.24 |
| R8009_M8020 | dots | 7.93% | 5.02% | 3.63% | 2/2 | 0 | 9.1 | 3.26 |
| R8009_M8020 | Paraformer | 10.55% | 15.20% | 13.89% | 3/2 | 0 | 3.8 | 10.25 |

Pooled over 28,174 reference characters, cpCER was 11.80% for dots and 37.82%
for Paraformer.

### Mandarin, regression files

| Meeting | Engine | CER | cpCER | DER | People | Omissions | Time | Memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R8009_M8018 | dots | 11.52% | 7.25% | 6.23% | 2/2 | 0 | 8.3 | 3.19 |
| R8009_M8018 | Paraformer | 12.05% | 17.13% | 14.39% | 3/2 | 0 | 4.7 | 10.00 |
| R8008_M8013 | dots | **failed** | | | | | 1.0 | 3.22 |
| R8008_M8013 | Paraformer | 26.48% | 80.26% | 48.94% | 2/3 | 1 | 4.3 | 12.14 |
| R8007_M8010 | dots | 35.81% | 27.48% | 13.70% | 4/4 | 14 | 18.2 | 3.23 |
| R8007_M8010 | Paraformer | 50.55% | 104.48% | 64.38% | 1/4 | 40 | 4.7 | 6.46 |
| R8001_M8004 | dots | 30.23% | 26.67% | 9.91% | 4/4 | 6 | 12.1 | 3.26 |
| R8001_M8004 | Paraformer | 39.78% | 46.45% | 33.19% | 5/4 | 32 | 4.1 | 9.93 |
| R8003_M8001 | dots | 17.08% | 13.38% | 7.79% | 4/4 | 1 | 10.4 | 3.22 |
| R8003_M8001 | Paraformer | 24.02% | 31.02% | 24.41% | 5/4 | 6 | 3.7 | 9.90 |

On the four meetings that both engines finished, pooled cpCER was 20.17% for
dots and 56.69% for Paraformer. The previous study measured Paraformer at 60.30%
on the same four, so this baseline is not unusually weak. R8007_M8010 took dots
18.2 minutes per audio hour. That is above the 15-minute limit, which applies
only to the criteria files.

### English

| Recording | Engine | WER | cpWER | DER | People | Omissions | Time | Memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IS1009a | dots | 25.71% | 17.74% | 11.96% | 4/4 | 1 | 9.3 | 3.14 |
| IS1009a | MOSS | **failed** | | | | | 6.6 | 6.58 |
| ES2004a | dots | 18.24% | 9.36% | 10.06% | 5/4 | 0 | 10.3 | 3.29 |
| ES2004a | MOSS | 12.93% | 19.78% | 21.39% | 5/4 | 0 | 7.6 | 7.83 |
| ES2004b | dots | 16.52% | 9.85% | 6.16% | 5/4 | 0 | 8.5 | 3.23 |
| ES2004b | MOSS | 12.81% | 9.10% | 9.35% | 4/4 | 0 | 15.3 | 13.98 |
| Interview | dots | 18.98% | | | 5/4 | 3 | 6.4 | 3.38 |
| Interview | MOSS | 11.09% | | | 5/4 | 2 | 11.9 | 10.92 |

Both normalizations, with collar-free DER. The frozen criteria use no-fillers.
The filler-free columns repeat the table above.

| Recording | Engine | Verbatim WER | No-fillers WER | Verbatim cpWER | No-fillers cpWER | DER, 0 s collar |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| IS1009a | dots | 27.57% | 25.71% | 18.72% | 17.74% | 15.93% |
| ES2004a | dots | 21.10% | 18.24% | 10.51% | 9.36% | 13.46% |
| ES2004a | MOSS | 14.86% | 12.93% | 21.45% | 19.78% | 25.83% |
| ES2004b | dots | 18.19% | 16.52% | 10.14% | 9.85% | 9.14% |
| ES2004b | MOSS | 13.98% | 12.81% | 10.03% | 9.10% | 13.47% |
| Interview | dots | 21.09% | 18.98% |  |  |  |
| Interview | MOSS | 11.10% | 11.09% |  |  |  |

### MOSS on Mandarin, incomplete

| Meeting | CER | cpCER | DER | People | Omissions | Time | Memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R8007_M8011 | 18.05% | 15.02% | 7.27% | 4/4 | 3 | 17.3 | 12.68 |
| R8009_M8020 | 7.14% | 4.56% | 2.10% | 2/2 | 0 | 14.6 | 11.38 |
| R8009_M8019 | **rejected** | | | | | 12.6 | 11.76 |

Two files were scored and the validator rejected the third. A further test is
pending. **These rows support no decision to adopt MOSS for Mandarin.**

## Failed units

Of 42 planned units 39 finished and three failed. None was retried.

- **dots, R8008_M8013.** The first of the meeting's chunks came back without
  times, and the whole meeting was lost.
- **MOSS, IS1009a.** The output left 33.05 s uncovered at the end. The gateway
  validator allows 30 s.
- **MOSS, R8009_M8019.** One segment started 0.04 s before the previous one. The
  validator requires ordered starts.

No resource guard fired, and nothing else used the models during a unit.

## Cost and stability

On the ten Mandarin recordings that both engines finished (5 h 48 min), one
hour of audio took 9.71 minutes with dots and 3.95 with Paraformer. On the four
English recordings that dots and MOSS finished (2 h 26 min) it took 7.14 and
12.52 minutes. Peak footprint was 3.42 GiB for dots, 12.14 for Paraformer and
13.98 for MOSS over all runs. Background activity was not controlled.

Three dots runs each on R8007_M8011, ES2004b and the interview gave identical
normalized text and speaker counts. The tables above show the first run.

| dots, three runs | Median min per audio hour | Range | Peak memory range, GiB |
| --- | ---: | ---: | ---: |
| R8007_M8011 | 12.22 | 11.86 to 12.45 | 3.23 to 3.24 |
| ES2004b | 8.49 | 8.14 to 8.56 | 3.23 to 3.23 |
| Interview | 6.40 | 6.27 to 6.61 | 3.38 to 3.42 |

## Post-hoc diagnostics

These checks ran after scoring. They change no verdict above.

- **The lost dots meeting.** The last segment ended at 293.86 s in a 293.85 s
  chunk, 0.01 s too late. The
  [speech.cpp parser](https://github.com/nemoramo/speech.cpp/blob/a25de98e03b7a4e26e3b46c58c22d773dc350401/src/families/qwen3-asr/tm2s.cpp#L359)
  allows no overrun and drops every time in the chunk. The study's adapter then
  rejects the meeting. In six reruns the MP3-derived chunk failed three of three
  times and the original PCM passed three of three, with identical model output
  within each group. MP3 triggers the failure, but the missing tolerance is the
  cause. The official SDK's
  [own Mini runtime](https://github.com/studio-dots-ai/dots.scribe/blob/3caf5215cbf91f8b043c8113f6cac84de777b13b/src/dots_scribe/mini.py)
  accepts up to 1 s and clamps the end. The same rule in the parser would be
  the smallest fix. It is not applied or tested. One of 101 chunks was affected.
- **MOSS on ES2004a.** cpWER was 19.78% here and
  [9.28% in earlier runs](../BENCHMARKS.md#recognition-through-the-endpoint), and
  DER 21.39% against 16.28%. The MP3 round trip is the cause. This was the
  likely explanation when round 3 ended. A
  [control on the original WAV](2026-12-28-moss-dots-mandarin-round4.md#lossless-input)
  under the same conditions confirmed it on December 28.
  Text changed by 4.1%, but one participant was split into two labels. With the
  older MOSS outputs for both files B1 (9.72% against 9.10%) and B3 (7.26%
  against 11.46%) still pass. PureSubs sends MP3, so the WAV scores flatter MOSS.
- **Extra dots words on the interview.** dots inserted 1,148 words, 13.3% of the
  8,611 caption words. MOSS inserted 5.3%. By text pattern 35% are immediate
  repeats or word fragments, 7% reordered, 4% discourse markers, 2% shared by two
  speakers and 52% none of these. No run of three or more words repeats across a
  chunk join. In the first 30 minutes MOSS, Whisper or Qwen also has 54% to 59%
  of the 536 extra words.
  Only MOSS covers the full recording, and it supports 33% to 37%. A third of
  the extra words fall in overlapping speech, which the other models often drop.
  **It remains unresolved whether the rest was spoken.**
- **Rejected MOSS outputs.** Lifting only the rule that failed gives 16.98% cpWER
  and 17.74% DER on IS1009a, and 9.39% cpCER and 2.50% DER on R8009_M8019. The
  gateway would still refuse both. Pooled over the three meetings MOSS would then
  score 10.18% cpCER against 11.80% for dots.

## Limits

- The sample is small. AliMeeting contributed to upstream speaker tuning of dots,
  and the three AMI meetings appeared in earlier MOSS studies.
- Blind listening has not been done.
- Accuracy is unknown for the podcast and V3 to V5. The interview has no speaker
  scores. F16, a live HTTP request and retries of failed units were not run.
- The three Mandarin criteria files exceed the gateway's 30-minute MOSS limit.
- Captions omit some speech, so WER on the interview overstates insertions for
  every engine.

## Next steps

1. Handle small timestamp overruns, then rerun all eight Mandarin meetings from
   MP3 input. Any lost meeting still blocks a switch.
2. Finish the blind listening, starting with the interview clips.
3. Decide on MOSS for Mandarin only after the pending test on longer recordings.

## Input fingerprints

SHA-256 of the source audio, then of the decoded PCM16 WAV that the engines
read. For the interview MOSS read two parts, cut at sample frame 27,465,717.
AliMeeting sources are channel zero of the far-field recordings. AMI sources
are the Mix-Headset files. V3 to V5 sources are the original WebM files.

```text
ID          Source SHA-256
R8007_M8011 cf4ed1327f2cd5220ab8aee43a69c19318adbbb8fbafb6201b237f6d8c2c120e
R8009_M8019 8fc9bc2f43c1e26db99bd0cf707271b0d82b9fc6d7020c44ddfcdb59fcc8d4bc
R8009_M8020 4fd9fa229c7fa2fe69fd9c7f8b6413097949cb5a66adec48357f27448d6087d8
R8009_M8018 257d92806998e591328dc8a87278908249bb8ffa0a1acabdc27f160a2565aa4e
R8008_M8013 303e73615378469b9a35c7ca7fd32d9f6c42f5afec6dc163e79789b4d315b4a1
R8007_M8010 60c0decb4c942bf68e7ae6c058984f4f7c72beac878d9230be66eb19d0cad25a
R8001_M8004 7312be8c5c34e2cfc5b53812010449023a8c5648565e1908080d481216710c9e
R8003_M8001 95224cdef7bca327c9c113c4f2d3c38cbfd65f1c61e3aba3235ab399c1466341
IS1009a     6eb5a0ede0d9e72794f976ce7bea5b78133eae969f99b4c5418b43c2468d25b1
ES2004a     3e2560b19bee6952c7c7ce041b0f1ea8a7ea9468044c4eea79d2a2c67e24ab0f
ES2004b     ad0cf07c42b1694ccf7bea8f1a37348d9cfab194787abc7d050b29ba56e365c8
Interview   8dcca1ee87a18591cbaf34857bf47629f69c05cda2c5d4ce79aaaa7c233fbe43
Podcast     228c3edb4d1322a46c66573e30d93155e5c198ae494a1a98404b6a37698a7945
V3          f046ba0e8384f1bfc5100ca524b88ef083760363c83398320778e46ca86c168a
V4          d510ce7c3a6503fdce226949df813e909002367c8d635fd6e0cbda9c8171bc78
V5          c026e23deaff66e4e911241d0be32cc166032b30b8e88c943772792f97662482

ID          Decoded PCM16 WAV SHA-256
R8007_M8011 52ce6c9bfc54c297a1f7295241d6f81e7e7351bf3dffd1d6c3122d1cf8a88ca9
R8009_M8019 fb819427572c38bb738adb1046e86b402bd0a7ae068d6074d0cca950b712da88
R8009_M8020 b4fab32362c28a42602e8382685cbfb651cf5d2b7125230ce7f2d9cc6cfe5785
R8009_M8018 65845b7f5e7df591941b163815978442bc26d7f0bcfe061eb265a6c925bf6b8e
R8008_M8013 79d731812db670211c9cf745b4282535ec50435fb8a5bf117eaa02c8fee7ec24
R8007_M8010 fb8f646e8f14a98f539c00e09dd9fe323bd9725aa3d1af84a88093d7b057715d
R8001_M8004 6694db24ae637875398d90c42b4a6f97c61db224d4ebdc2426722741668511df
R8003_M8001 4327979882e8cc1c809a196ca79989f7444246aed82197e819212fb530cd9230
IS1009a     2bba6504c6966d6944cdce60802017d6771d40d7c4ba00da39868eccd38fe7e3
ES2004a     94ab5b98b6526e2ead8770b2f3b4ae1b78b3ab118bbc4209fee6eaacef7ba063
ES2004b     040f40fa53b7cf7f86a6c9e29baec512186864e0c29badc6267b707784658327
Interview   6d3de06a36fa195a6ee7651f0af98f7c3289e50465222bddebd5ee806cbb0492
  part 1    6faacb4cc2125ee313500976314c0d9c615359c17f5275dc333b7cbd3af29c70
  part 2    ea8beb29a0e2fc11cd66200de4d0a615684892e0535459becd72d488d761b95d
Podcast     311584cde208ac5022681d1fb713c133266db935283d3d2308fb08cf32ede5c7
V3          f5185ce267a309444e766e485b1145864caaf6d34d7d915ba33ba914f71689bc
V4          2886d0a75d77be34b32c546ee88d648534603a9c6651476bcb81ced9caf8e205
V5          cfc353315090d7f96d983f28fdce9eef399ec32706a00b8821a86076b82996d7

ID          Reference SHA-256
R8007_M8011 24fdb286f2d870f161e830ed5edaa0be614f605b72c11a01fca63978f7721abf
R8009_M8019 a56247e617a330bfdab730d7c8c3f745e50c4905a681149366fed3137f7d18ed
R8009_M8020 a5c255f14fee26eeb1d41cdbbbdcb396035396faba69a69d54a4c3eb3247597c
IS1009a RTTM  ba38d35ca567f3f1e061d90fdc33579ce60d2060fc8664eaeb77d2e0fcd88b01
ES2004a RTTM  9869c6146c2fd9595403edb36c2caeda65c12ffa2c0af4ce48d6814b673fd5a9
ES2004b RTTM  97a04fa14a37249b09581969939e5024324bbe3fc9c7a77e19976af41147ad7d
Interview   6fada3db8a3932a8454cc7767b69ef8b88b4ae33ab0af44c945dbe92ca7844b2

Study files and SHA-256
plan.md 13ad68f5ef1c5320066d94b96f9ccb8c796080f555c820d276f259ab76c7bcba
harness/score.py c872736890f76abc4211078187d0e68ae0c3a412950d02fc7f88e8cb7a0f07e5
harness/graded.py afae693d5f20ac3a77f41ed0fa9bf8192b98612e946f0441991728453b421887
harness/normalization.py 35e513d46c00557f3c5ca12c41e45999583524e1519940795479d995582c0410
harness/run.py 52e50b3e734f01e69a9b87332d6fa34cc94e7eb7f92dcee2523c21f260b2af78
dots.scribe-mini Q8_0 f327cbb2ff1e989a363ea0e88820e700c1381103a87be5d011460d7431ce973c
speech binary 37c16af1283ca06fece3a86e33d2204f7068385cdc2e1adb7bd4e72921542d74
```

The five regression references have the hashes listed in the
[previous study](2026-12-27-dots-scribe-python312.md#input-fingerprints-and-scoring).
This report does not distribute recordings, transcripts or the private harness.
