# Reproduce the measurements

Run commands from the checkout root. The first path works offline with the
Python 3.12 standard library. For the others, use the locked environment in the
[quick start](../README.md#quick-start). Run real requests **only** against a
dedicated, idle instance. First use can download model files.

## Recalculate the published tables

```sh
python3.12 -m examples.report
```

If uv manages Python in a fresh development copy, use `uv run --locked python -m examples.report`.
The command rebuilds six tables in [the report](../BENCHMARKS.md) without
audio, transcripts or model inference. It recalculates the three-request
median, range, real-time factor and GiB from [HTTP observations](benchmarks/http.json).
It checks which model served each sample, the input digests, worker reuse
and the reported medians. The current text comparison also checks the
reference lengths and requires a whole number of edits for each score.
This checks arithmetic and consistency. Raw
recognition and memory measurements need an actual run.

The four historical meeting tables use [Mandarin](benchmarks/mandarin.csv) and
[English](benchmarks/english.csv) counts. Divide `edits` or `speaker_edits`
by reference characters or words.
For DER, divide the sum of missed, extra and confused speaker seconds by
reference speaker seconds. Mandarin means give each meeting equal weight.

## Measure a running instance

Start the server as in the quick start. Use a second terminal for the measurement.

```sh
uv run --locked python -m examples.demo --port 50701 --measure
```

This uses the [same short scripts](../examples/demo.py) on every run. Compare
the input SHA-256 values before comparing machines. Installed voices can differ.
The first request for each alias may include a download, load or switch.
The next three requests use the same input and alias. Each timing includes
HTTP, queueing, inference, transfer and response validation. Text and subtitle
exports run separately. RTF is elapsed seconds divided by audio seconds.
An RTF of 0.20 means five times real time.

The demo writes timing JSON alongside the outputs. Check that the worker stayed
resident before calling the three repeats warm. Separate time to first response
from cached-weight reloads and already-resident requests. Do not compare
end-to-end HTTP time directly with isolated inference time.

For your own files, the [existing runner](../benchmarks/run.py) accepts a
[local sample](../benchmarks/samples/README.md). Use a dedicated port explicitly.
This runner honors environment proxies. The command below bypasses them
for the loopback address.

```sh
no_proxy=127.0.0.1 NO_PROXY=127.0.0.1 \
uv run --locked python benchmarks/run.py --base-url http://127.0.0.1:50701 \
  --file speech.wav --models paraformer qwen3-asr --save
```

Comparison mode uses only the first file. Its first pass includes transcription
and any switch. The second pass supplies `elapsed_s`. Both are client timings,
even where the CLI prints “inference only”. Inspect error rows. The saved
files in `~/asr-bench-runs/results/` can contain transcript previews.

### Verify worker reuse and memory

For a measured run use [the latency client](../examples/latency.py) on macOS.
Use cached weights. Start one dedicated server. The recorded timing run used
a 15-second idle timeout to shorten the wait between samples. The default
is 60 seconds. Leave the default for the demo and the meeting scoring runs.

```sh
export PYTHONHASHSEED=0 PYTORCH_ENABLE_MPS_FALLBACK=1
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HOST=127.0.0.1 PORT=50701 MODEL_IDLE_TIMEOUT_SEC=15 uv run --locked python -m src.main
```

In a second terminal, copy the **server** PID from Uvicorn's
`Started server process [12345]` line. Wait for the previous model worker
to exit before **each** invocation, even for two samples with the same model.
Do not send other requests during the run.

```sh
SERVER_PID=12345  # replace with your dedicated Uvicorn PID
uv run --locked python -m examples.latency --port 50701 --server-pid "$SERVER_PID" \
  --sample zh --model paraformer
```

| Sample | Input | Model options |
| --- | --- | --- |
| `zh` | Mandarin demo | `paraformer`, `qwen3-asr`, `cohere-transcribe-2b` |
| `en` | English demo | `qwen3-asr`, `moss-transcribe-diarize`, `cohere-transcribe-2b` |
| `R8009_M8018` | Add `--root "$ALI"` after [AliMeeting setup](#mandarin--alimeeting) | `paraformer`, `qwen3-asr`, `cohere-transcribe-2b` |
| `ES2004a` | Add `--root "$AMI"` after [AMI setup](#english--ami) | `qwen3-asr`, `moss-transcribe-diarize`, `cohere-transcribe-2b` |

For the complete timing table, work down the rows with the first two models
from left to right. Then repeat all four samples with the experimental
Cohere alias. After setting `ALI` and `AMI` as below, a meeting run looks like this.

```sh
uv run --locked python -m examples.latency --port 50701 --server-pid "$SERVER_PID" \
  --sample R8009_M8018 --model paraformer --root "$ALI"
```

The client checks the checkout, command line and loopback listener. It refuses
a resident worker at the start and checks that the same worker handles all four
requests. It prints aggregate JSON without transcripts. `first_s` includes
worker startup. `repeat_s` contains the next three HTTP timings in order.
`segment_timing` checks for forward progress within each segment, ordered starts
and ends within 50 ms of the input boundary. Missing timestamps cannot establish
speech coverage. A failed run exits nonzero. Record the failure separately.

`worker_peak_rss_bytes` is the highest observed resident set size of the model
subprocess, sampled about every 250 ms and after each request with `psutil`.
It excludes the HTTP parent and client. Short peaks can be missed. On Apple
Silicon, RSS does not measure all GPU allocations or system memory pressure.

## Score public meeting audio

Use a copy you are entitled to process. Check [sources and attribution](../THIRD_PARTY_NOTICES.md#evaluation-data).
Keep media, annotations and saved responses outside Git. The
[input manifest](../examples/corpus.json) pins the audio and annotation digests.
Without `--port` or `--saved` the commands below verify local files only.
The meeting runner never downloads a corpus.

### Mandarin · AliMeeting

Get **Eval_Ali.tar.gz** from [OpenSLR 119](https://www.openslr.org/119).
The retained archive SHA-256 is
`dc47343b2474b5ebcf458927e878155f6ddeb59c85e685b3645c32a1f9578d92`.
Extract it outside the checkout. Set `ALI` to the directory containing
`audio_dir` and `textgrid_dir`.

```sh
ALI="$HOME/asr-data/Eval_Ali/Eval_Ali_far"
uv run --locked python -m examples.meetings alimeeting "$ALI"
```

The tool reads the first channel of the eight-channel 16 kHz PCM16 WAVs.
Each excerpt starts at zero and ends at the midpoint of the annotation gap
of at least 150 ms nearest five minutes. The manifest fixes the exact frame
counts. The three grid files use human speaker tiers. All annotated overlap
counts. To run one short meeting or the full three-excerpt set, choose one of the following commands.

```sh
uv run --locked python -m examples.meetings alimeeting "$ALI" --meeting R8009_M8018 --port 50701
uv run --locked python -m examples.meetings alimeeting "$ALI" --port 50701
```

This exercises `paraformer` with `language=zh`. The first excerpt study used
fresh processes with no speaker hints. The HTTP scoring run used one worker
in manifest order. To check variation on the four-speaker excerpt, start
with the model unloaded, then run this command three times before idle exit.

```sh
uv run --locked python -m examples.meetings alimeeting "$ALI" --meeting R8007_M8010 --port 50701
```

Compare `cpcer` and `der_0.25` as well as `cer`. The speaker assignments
can change even when the text and segment boundaries stay the same.
The [recorded model files and versions](benchmarks/versions.json) include
ModelScope hashes because its `master` can move. The dots conversions were a
separate [speech.cpp experiment](https://github.com/nemoramo/speech.cpp/tree/a25de98e03b7a4e26e3b46c58c22d773dc350401)
using `asr WEIGHTS --speakers --timestamps --format json FILE`. The gateway
does not expose those models. This recipe does not rebuild those binaries.

### English · AMI

Use [AMI manual annotations v1.6.2 and Mix-Headset audio](https://groups.inf.ed.ac.uk/ami/download/)
and the [pinned only_words RTTM files](https://github.com/pyannote/AMI-diarization-setup/tree/67c2d539286e89f68952d5dcf83912bd9f01dfae/only_words/rttms/test).
Place them under one directory as below. For a single meeting, only its
files and the shared `meetings.xml` are required.

```text
ami/
  annotations/corpusResources/meetings.xml
  annotations/words/ES2004a.A.words.xml   (also B, C and D)
  media/ES2004a.wav                      (ES2004a.Mix-Headset.wav, renamed)
  references/ES2004a.rttm
```

Repeat for ES2004b to verify both meetings. The manual annotation archive
SHA-256 is `b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d`.

```sh
AMI="$HOME/asr-data/ami"
uv run --locked python -m examples.meetings ami "$AMI" --meeting ES2004a
uv run --locked python -m examples.meetings ami "$AMI" --meeting ES2004a --port 50701
```

The second command explicitly requests English MOSS. ES2004b is longer than one
pass, so the gateway splits it, and the result differs from the historical one-pass
result. Use offline scoring to reproduce that. The historical
Sherpa combinations also ran outside HTTP. For original experiment JSON
(including word-level attributions), use [score_words.py](../benchmarks/score_words.py)
on a fresh copy in `CANDIDATE/MEETING.json` with `--annotations-root` and
`--references-root` pointing at the two reference directories above. This
adds a `.words.json` sidecar. See the [original evaluation](plans/2026-12-02-longform-english-benchmark-results.md).

### Compare models without speaker labels

Once the inputs above pass validation, give `--model` with `--port` to
measure a different local model. The examples below score the text of
Qwen and Cohere on the same four inputs as the speaker-aware systems.
Run one command at a time. Each request can switch models.

```sh
uv run --locked python -m examples.meetings alimeeting "$ALI" --model qwen3-asr --port 50701
uv run --locked python -m examples.meetings ami "$AMI" --meeting ES2004a --model qwen3-asr --port 50701
uv run --locked python -m examples.meetings alimeeting "$ALI" --model cohere-transcribe-2b --port 50701
uv run --locked python -m examples.meetings ami "$AMI" --meeting ES2004a --model cohere-transcribe-2b --port 50701
```

These models receive the same normalized character or word comparison.
The scorer omits speaker counts, speaker attribution, DER and speaker
tail measurements for both. It never treats all speakers as one.
Only the explicitly selected local alias is used. A failed batch records
the failed meeting in `summary.json` and exits. Keep that record and list
any later meetings that did not run.

### Compare Mandarin subtitles

Use the same `ALI` directory and a dedicated, idle test instance. The
[comparison](../examples/subtitle_check.py) sends the verified excerpt
four times to `cohere-transcribe-2b`. It requests `verbose_json`, SRT,
WebVTT and a second `verbose_json` in that order. It prints counts and
comparisons without saving transcripts. To repeat the
[observed cases](../BENCHMARKS.md#cohere-subtitle-coverage), start with
no resident model and run the following commands in one session.

```sh
uv run --locked python -m examples.subtitle_check "$ALI" --port 50701 --meeting R8008_M8013
uv run --locked python -m examples.subtitle_check "$ALI" --port 50701 --meeting R8009_M8018
uv run --locked python -m examples.subtitle_check "$ALI" --port 50701 --meeting R8007_M8010
```

Inspect `review_required` even if the command succeeds. It flags a mismatch
in normalized Mandarin text, a text segment with no word entries, or a
change in the repeated JSON comparison. `matches_text` compares cue content
with the first transcript. `matches_words` compares it with the joined word
entries. The checks exclude numbering, timestamps and markup. They do not
measure alignment error against human timestamps. A failed request stops
the comparison and exits nonzero.

The [alignment counts](benchmarks/cohere-alignment.csv) include a separate
offline diagnostic. To check this in an isolated inference process, use
the Cohere revision in [the run data](benchmarks/http.json) and the same
mono WAV bytes from `examples.corpus.alimeeting`. Follow the
[engine call](../src/core/mlx_engine.py) with `language="zh"`,
`transcript_mode="verbatim"` and `word_timestamps=True`. Count the word
entries in all segments, `len(result.unaligned_words)` and whether
`result.alignment_error` is present **before** passing the result to
[the adapter](../src/adapters/cohere_output.py). The HTTP response alone
cannot reproduce those two upstream fields. Keep text and audio private.

## Interpreter comparison

The [compatibility check](../BENCHMARKS.md#python-311-and-312-compared)
compared Python 3.11.14 at `0a8ea54` with Python 3.12.15 at `945d491`.
Only 3.12.x is supported today. To investigate the same change, keep the
two checkouts, frozen environments and caches separate. Use the
[recorded model files](benchmarks/http.json). Leave serving instances alone.

The local comparison harness is unpublished. The steps below describe
its method. `examples.report` does not replay this measurement.
The harness used the [engine factory](../src/core/factory.py) with
[seed and synchronization settings](../scripts/upstream_ab.py) from the
upstream checks. It called `transcribe_file` with explicit language and
`output_format="json"`. Each process warmed up on its first input. Only
one ran at a time. The starting interpreter alternated between repeats.
We checked four models on one M4 Pro with 64 GiB. No release threshold
was applied.

- **Mandarin.** Run Qwen, Paraformer and Cohere on the
  [five registered WAVs](agents/upstream-ab-clips.json) in file order.
  The clips cover two source recordings. The audio is private, so others
  can reproduce the procedure with substitutes but cannot verify identical
  output on those exact files.
- **English.** Run MOSS, Qwen and Cohere on the first 180 seconds of
  [ES2004a](#english--ami), then the whole meeting. Both inputs use the
  same 16 kHz mono PCM. Use the first 2,880,000 frames for the excerpt.
- **Repeats.** Run the first input in each group twice more with fresh
  processes and matching warm-ups. This gives 18 pairs on six short
  controls and 15 additional pairs. Compare parsed JSON, keeping missing
  results separate. The test initially capped MLX at 8 GiB per process. The
  separate Qwen memory check used one pass per interpreter at 16 GiB.
  The 9 GiB process RSS limit stayed the same. RSS and MLX allocations
  overlap. Never add them together.

A preliminary monitor error left no usable pairs. The recorded series used
fresh exports. After the first Qwen English stop, the remaining processes
ran under the original limits. The 3.11 monitor recorded 8.58 GiB
on the full meeting when it stopped. For 3.12, the monitor retained the
exit code but no exact peak or per-input result for that process. Cache
state differed after resuming, so these runs do not measure a startup
speed change.

## Rescore without submitting audio

Use the directory printed by a previous run. Match the corpus and meeting
selection. A different audio digest fails the check. Omit `--model` during
replay. The saved response identifies the model that served the request.

```sh
SAVED="$HOME/asr-bench-runs/meetings-REPLACE_WITH_RUN_ID"
uv run --locked python -m examples.meetings alimeeting "$ALI" --meeting R8009_M8018 --saved "$SAVED"
```

The runner stores the input digest and full response in `MEETING.json`.
Keep this file private. Only `summary.json` contains aggregate measurements.
Rates in JSON are fractions. A positive `reference_tail_gap_s` means the last
hypothesis ended before the final reference speech. The repetition screen
flags exact repeated spans for listening. Neither screen establishes complete
coverage. Inspect failures even when the HTTP request succeeded.

For comparisons record commit, lock hash, model files, chip, RAM, macOS,
Python, input hashes, run order, cache state, concurrent activity and every
failure. Keep logs and speaker text private. See the [benchmark playbook](agents/benchmark-playbook.md).
