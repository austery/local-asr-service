# Mandarin multi-speaker transcription on Apple Silicon

26 December 2026 · Offline evaluation of dots.scribe-mini and Paraformer

**Keep the current Mandarin default.** On the same full meetings, five-minute Q8 windows with voice matching reduced speaker-attributed character error from 61.81% to 19.26%. On a 51-minute interview the same configuration recovered three previously missing passages, but lost a closing invitation and assigned 13 labels. The last predicted turn ended only 0.52 s before the file ended. A check of the final timestamp alone would have missed the loss.

## What was compared

Three AliMeeting recordings (95:50 total) supply 32,002 normalized reference characters and 2,578 human-labeled turns. They contain the opening excerpts used in an earlier trial. Three complete interviews (35:59, 46:13, 51:09) came from a five-program Mandarin sample. They were the only programs over 20 minutes. The interviews have no verified whole-file transcript or speaker roster. They were used for directed checks of known weaknesses and new disagreements. Their label counts describe model output only.

The `paraformer` engine in the [gateway baseline](https://github.com/austery/local-asr-service/tree/da0b4683a6ff6928b1163c3642213c04912096c5) received one file per call. [FunASR](../src/core/funasr_engine.py) 1.4.29 used FSMN voice detection, SEACO Paraformer, punctuation and CAM++ on the PyTorch 2.13.0 MPS path. It grouped speech internally, clustered voices across the request and assigned one speaker per sentence. UMAP stayed at 0.5.9.post2.

The [Mini checkpoint](https://huggingface.co/dots-studio/dots.scribe-mini/tree/4bff64777bedc9154346bfe188262676272f6906) ran through the [speech.cpp integration branch](https://github.com/nemoramo/speech.cpp/tree/a25de98e03b7a4e26e3b46c58c22d773dc350401) on Metal with GGUF Q8_0, timed speaker turns, default JSON repetition control and no speaker-count hint. The tested Mac path accepts up to 1,200 s per call. Q8_0 stores most weights at eight-bit precision. F16 uses half-precision floating point. Both conversions used the same source checkpoint. Each clip can restart its speaker numbers. This experiment did not use the longer NVIDIA vLLM recipe.

- **Balanced** split each recording into roughly equal parts under that cap, seeking low energy near each cut. The F16 comparison reused those exact parts on the longest interview.
- **10 min and 5 min** used the [upstream planner](https://github.com/studio-dots-ai/dots.scribe/blob/eece12870cecc3bc68911c2dde66edd39a48ae8c/src/dots_scribe/long_audio.py#L331-L397), a pause search up to 15 s either side of each target and a 60 s minimum tail. **5 min + overlap** added 15 s on each side of each cut while keeping the same intervals for assigning turns to a part.
- **Voice matching** used upstream solo-speech selection, [WeSpeaker](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM/tree/837717ddb9ff5507820346191109dc79c958d614) and [turn selection](https://github.com/studio-dots-ai/dots.scribe/blob/eece12870cecc3bc68911c2dde66edd39a48ae8c/src/dots_scribe/stitching.py#L76-L160). An experimental matcher merged the most similar cluster centroids at cosine similarity ≥0.50, prohibiting two IDs from the same part in a cluster. IDs without usable voice evidence stayed separate. The official PLDA-VBx speaker model requires gated parameters and was outside this evaluation. No other recognizer supplied words or speaker hints.

## Whole meetings with human references

Character error rate (CER) compares text in time order. Concatenated minimum-permutation CER (cpCER) groups text by speaker and finds the best one-to-one pairing for the whole meeting. It penalizes splitting and merging voices. Diarization error rate (DER) counts missed, extra and misassigned speaker time, including simultaneous speech. DER 0.25 excludes 125 ms on either side of reference boundaries. Lower is better for these errors. Overlap recall measures the share of simultaneous speech time marked as simultaneous, regardless of who was speaking.

| Path | Scored files | CER | cpCER | DER 0.25 | Overlap recall | Exact count |
|---|---:|---:|---:|---:|---:|---:|
| Paraformer | A2 A3 A4 | 35.98% | 61.81% | 39.03% | 0.00% | 1/3 |
| Q8 balanced | A2 A3 A4 | 24.04% | 18.20% | 9.69% | 78.17% | 2/3 |
| Q8 10 min | A2 A4 | 25.77% | 18.86% | 9.78% | 84.46% | 1/2 |
| Q8 5 min | A2 A3 A4 | 23.56% | 19.26% | 9.88% | 78.16% | 2/3 |
| Q8 5 min + overlap | A2 A4 | 25.70% | 18.99% | 9.49% | 84.45% | 2/2 |

Rates pool edits or speaker time across the files listed. Only compare rows directly if the scored recordings match. Each file uses its own speaker permutation. We applied Unicode NFKC, removed annotation markers, lowercased text and kept Han characters, Latin letters and decimal digits. All recordings use 16 kHz mono audio. The meeting input is channel zero. A second scorer reproduced character edits and both [DER](../benchmarks/diarization_metrics.py) variants.

Balanced Q8 had the lowest pooled cpCER among configurations with all three meeting scores (18.20%). It failed to return a complete timeline on the longest interview. Five-minute Q8 is useful for the comparison below because it recovered the three known omissions there. It was one of several planned window sizes.

Paired values show Paraformer first and five-minute Q8 second. Overlap is the share of the recording with at least two reference speakers active.

| Meeting | Length | Overlap | Ref IDs | Output IDs | CER | cpCER | DER 0.25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A2 (R8009_M8018) | 27:35 | 7.03% | 2 | 3 / 2 | 12.63% / 10.98% | 17.54% / 6.98% | 14.00% / 3.54% |
| A3 (R8008_M8013) | 37:19 | 13.84% | 3 | 3 / 3 | 27.93% / 16.91% | 34.08% / 15.78% | 26.76% / 8.33% |
| A4 (R8007_M8010) | 30:56 | 56.39% | 4 | 1 / 5 | 54.15% / 34.78% | 103.87% / 28.37% | 65.02% / 15.08% |

With no collar the same DER comparisons were A2 20.44% / 8.63%, A3 32.85% / 14.01%, A4 66.15% / 19.88%.

The four-person recording contributed 14,697 characters. Paraformer returned one speaker for all 876 sentences. The unmatched reference speakers incur deletions. Their words can incur additional edits on the single output track. This produced 15,266 edits, a cpCER above 100%. Simultaneous speakers also complicate time ordering, so cpCER can be lower than chronological CER.

Five-minute Q8 reduced all three error measures in each of the three meetings. Excluding the four-person meeting, pooled cpCER went from 26.09% to 11.53% (-14.56 percentage points). These three meetings are too few to estimate performance across Mandarin conversations.

**How much did voice matching matter?** With the same five-minute turns and times on all three meetings, treating each part as a new group of speakers gave 157.27% cpCER. Reusing local numbers across parts gave 57.73%. Matching by voice gave 19.26%. All three had exactly the same 23.56% chronological CER.

On the two-person meeting, assuming the same number always meant the same person across clips produced 35.76% DER at the 0.25 s collar. Matching voices reduced it to 3.54% on identical words and times. On the four-person meeting, one returning voice had only 0.78 s of estimated solo audio in the last five-minute request. That voice acquired a new ID. Added context preserved its ID but did not repair all simultaneous speech.

## What the interviews revealed

Numbers are output speaker counts. A file counts as timed only if every required call returned ordered, attributed turns whose combined text matched the normalized response body. This check allows 50 ms of end drift in returned turns. The native parser can reject turns before this check runs. A failed call prevented whole-file voice matching and the file was excluded from quality scoring. A dash means the configuration was outside the plan.

| Length | Base IDs | Balanced | 10 min | 5 min | 5 min + overlap | F16 balanced |
|---|---:|---:|---:|---:|---:|---:|
| 35:59 | 3 | 3 | 3 | 3 | Failed | — |
| 46:13 | 3 | 2 | 2 | 2 | Failed | — |
| 51:09 | 4 | Failed | 7 | 13 | Failed | Failed |

- In the 51-minute recording the three known omissions were each more than 200 seconds inside a balanced request. In one 37.2 s interval only four brief reactions remained. The native output had already lost those words before stitching. F16 restored two of the three passages but missed that explanation and dropped the main answers in two other intervals lasting 74 s and 49 s. Both Q8 and F16 finished the last balanced call with text but no timed turns for the final 16 min 41 s.
- Ten-minute requests restored the long explanation but still lost speech and changed IDs within an uninterrupted thought. With five-minute requests, three IDs recurred in all 11 parts. Ten more appeared in one part each and carried 505 normalized characters, including full sentences.
- On the 46-minute recording, voice matching fixed a known label change across a cut. Paraformer missed an exchange of thanks that the five-minute path retained.
- On the 36-minute recording, five-minute Q8 kept three labels across all eight clips. It separated a currency correction that Paraformer attributed to the preceding voice. In another passage it misheard a key technical term that Paraformer captured.

## Why some recordings have no speaker score

On the three-person meeting, one request in the ten-minute configuration lasted 595.55 s with no added overlap. The planner chose a quiet point within a labeled turn. The process exited successfully with 2,257 raw characters. The parser reported a timestamp past the end, leaving no timed turns for this call. Fixed overlap also lost a timeline on A3, this time in its first call. Both rows therefore exclude A3. In all, six calls with fixed overlap returned out-of-bounds timestamps, one on A3 and five across the three interviews.

The validators differ. In a synthetic 3 s example ending at 3.01 s, the [native parser](https://github.com/nemoramo/speech.cpp/blob/a25de98e03b7a4e26e3b46c58c22d773dc350401/src/families/qwen3-asr/tm2s.cpp#L327-L371) rejected the timeline. The [Python checker](https://github.com/studio-dots-ai/dots.scribe/blob/eece12870cecc3bc68911c2dde66edd39a48ae8c/src/dots_scribe/mini.py#L69-L82) clipped the end. The actual offending times were unavailable. The synthetic case cannot show which real outputs were recoverable.

## Cost and limits

Apple M4 Pro, 64 GiB, macOS 27.3.1, Python 3.11.14. Every scheduled long recording and configuration pair ran once. Calls ran serially in fresh processes without retries. Total wall time sums loads, inference, failed calls, process overhead and eligible voice matching. It excludes preparation, scoring and short controls. The real-time factor (RTF) divides this time by original audio duration. Lower is faster. Peak is sampled process-tree physical footprint. The first five rows cover the same six files. F16 covers one interview. The voice column counts the separate matching step. Paraformer includes speaker processing in its main call.

| Path | Timed files | Total min:sec | RTF | Voice step (s) | Peak (GiB) |
|---|---:|---:|---:|---:|---:|
| Paraformer | 6/6 | 14:48 | 0.065 | 0.0 | 12.16 |
| Q8 balanced | 5/6 | 54:15 | 0.237 | 25.4 | 3.59 |
| Q8 10 min | 5/6 | 42:50 | 0.187 | 43.3 | 3.12 |
| Q8 5 min | 6/6 | 35:53 | 0.157 | 73.4 | 2.90 |
| Q8 5 min + overlap | 2/6 | 38:45 | 0.169 | 17.4 | 2.91 |
| F16 balanced | 0/1 | 16:07 | 0.315 | 0.0 | 5.59 |

For the 6 complete pairs, five-minute Q8 minus Paraformer had a median wall-time change of +178.4 [+55.6, +422.0] seconds and +133.0 [+31.0, +347.6]% (ranges in brackets). Peak footprint changed by -4.0 [-9.3, -3.0] GiB and -58.1 [-76.5, -51.3]%. An unrelated process exceeded one CPU core in 6 pairs. The recognizer and runtime both changed, so these timings cannot identify the cost of the runtime alone.

The ledger covers 159 transcription calls including 12 short controls. 9 calls failed the output checks. Of 25 planned speaker jobs, 18 ran and 7 were ineligible. No paid calls were made. Available memory stayed above the 20 GiB reserve.

The Q8 file, executable and speaker weights totaled 2.55 GB on disk, excluding Python dependencies and temporary files. The four baseline model bundles totaled 2.22 GB. These are artifact sizes. They exclude application dependencies and do not predict disk savings from retiring a shared cache. Two 75 s controls ran three times per precision. All 12 passed the format checks. Neither those checks nor a complete timeline establish user acceptance.

**Decision.** Keep Paraformer as the Mandarin default. Balanced, ten-minute and fixed-overlap Q8 runs each lost at least one timeline. Five-minute Q8 still needs checks for omissions and voice identity through the entire conversation. We flagged text changes of at least 2%, any change in speaker count and increases of at least 25% in time or memory for review. A verified omission or an identity error also blocked adoption. This offline study covered Mandarin only. Live API behavior and human correction time remain unmeasured.
