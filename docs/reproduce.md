# Reproduce the measurements

Run commands from the checkout root. The first path works offline with the
Python 3.12 standard library. For the others, use the locked environment in the
[quick start](../README.md#quick-start). Run real requests **only** against a
dedicated, idle instance. First use can download model files.

## Recalculate the published tables

```sh
python3 -m examples.report
```

This reconstructs the four meeting tables in [the report](../BENCHMARKS.md)
from [Mandarin](benchmarks/mandarin.csv) and [English](benchmarks/english.csv)
error counts. It checks the arithmetic without audio, transcripts or model
inference. Divide `edits` or `speaker_edits` by reference characters or words.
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

```sh
uv run --locked python benchmarks/run.py --base-url http://127.0.0.1:50701 \
  --file speech.wav --models paraformer qwen3-asr --save
```

Comparison mode uses only the first file. Its first pass includes transcription
and any switch. The second pass supplies `elapsed_s`. Both are client timings,
even where the CLI prints “inference only”. Inspect error rows. The saved
files in `~/asr-bench-runs/results/` can contain transcript previews.

### Verify worker reuse and memory

For a measured run use [the latency client](../examples/latency.py) on macOS.
Start `python -m src.main` through uv as in the quick start. Copy the **server**
PID from Uvicorn's `Started server process [12345]` line. Use cached weights.
Wait for the previous model to exit before **each** invocation. The default
idle timeout is 60 seconds. Do not send other requests during the run.

```sh
SERVER_PID=12345  # replace with your dedicated Uvicorn PID
uv run --locked python -m examples.latency --port 50701 --server-pid "$SERVER_PID" \
  --sample zh --model paraformer
```

| Sample | Input | Model options |
| --- | --- | --- |
| `zh` | Mandarin demo | `paraformer`, `qwen3-asr` |
| `en` | English demo | `qwen3-asr`, `moss-transcribe-diarize` |
| `R8009_M8018` | Add `--root "$ALI"` after [AliMeeting setup](#mandarin--alimeeting) | `paraformer`, `qwen3-asr` |
| `ES2004a` | Add `--root "$AMI"` after [AMI setup](#english--ami) | `qwen3-asr`, `moss-transcribe-diarize` |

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

This exercises `paraformer` with `language=zh`. The December 26 measurements
used fresh processes with no speaker hints. The HTTP path can reuse workers.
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

The second command explicitly requests English MOSS. ES2004b exceeds its
30-minute HTTP limit. Use offline scoring for that recording. The historical
Sherpa combinations also ran outside HTTP. For original experiment JSON
(including word-level attributions), use [score_words.py](../benchmarks/score_words.py)
on a fresh copy in `CANDIDATE/MEETING.json` with `--annotations-root` and
`--references-root` pointing at the two reference directories above. This
adds a `.words.json` sidecar. See the [original evaluation](plans/2026-12-02-longform-english-benchmark-results.md).

## Rescore without submitting audio

Use the directory printed by a previous run. Match the corpus and meeting
selection. A different audio digest fails the check.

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
