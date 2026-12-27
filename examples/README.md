# Local speech demo

The [demo](demo.py) uses original lines about a photo exhibition. Two
Mandarin voices take turns, followed by a single English voice. The audio
is synthesized locally with macOS `say`, joined as mono 16 kHz PCM16 and
discarded after the run. No personal recording or API key is needed.

## Try it

Use the [quick start](../README.md#quick-start) to run your own test instance.
Check the installed voices and run the demo in a second terminal from the
checkout root.

```sh
say -v '?' | grep -E 'Tingting|Reed.*zh_CN|Samantha'
uv run --locked python -m examples.demo --port 50701
```

The Mandarin sample uses Tingting and Reed (Chinese mainland). English
uses Samantha. If only one language is available, use `--language zh` or
`--language en`. If the required voices are missing, use your own recording
with [curl](../docs/api.md#send-a-file) instead.

The client only contacts loopback. It rejects the default service port 50700,
an unhealthy instance or a nonempty queue. An empty queue cannot prove the
machine is free. Check your own server window before starting. The default
demo makes three Paraformer requests and two Qwen requests, in that order.
The second model replaces the first and remains selected after the demo.

To see all three output formats for English as well, add `--english-srt`.
This sends one more request. If Qwen returns text without usable timestamps,
the server can reject subtitle export with HTTP 422. The demo exits with an
error and leaves the completed JSON and text files in place.

```sh
uv run --locked python -m examples.demo --port 50701 --english-srt
```

## Inspect the output

[View one recorded run](output.md) with a screenshot, the original responses
and a comparison with the spoken lines.

The command prints a fresh private directory below `~/asr-bench-runs/`.
Set `ASR_BENCH_ROOT` to choose another parent outside Git.

| Output | What to inspect |
| --- | --- |
| `zh.json` | Check the text and each segment's speaker, start and end. The script contains four turns. A predicted label is not an identity. |
| `zh.txt` | Speaker-labeled text extracted from the JSON response. |
| `zh.srt` | Subtitles returned by the server. Compare the cue order with the JSON. |
| `en.json` and `en.txt` | English transcription. Qwen may return text without usable cue timings. |
| `en.srt` | Optional English cues from the server. A single cue can span the entire recording. |
| `zh.timing.json` and `en.timing.json` | Optional [HTTP measurements](../docs/reproduce.md#measure-a-running-instance) with `--measure`. |

These are separate requests. A later error leaves completed files in the
printed directory. If a request fails, see [troubleshooting](../docs/operations.md#troubleshooting).
Different voices or model versions can change words, punctuation and labels.
Synthetic speech checks the installation. Use [annotated meetings](../BENCHMARKS.md)
to assess recognition accuracy.

## Other examples

- [Recalculate the meeting tables](../docs/reproduce.md#recalculate-the-published-tables)
  without a server, weights or audio.
- [Check a public corpus](../docs/reproduce.md#score-public-meeting-audio)
  before running a model.
- [Direct diarization](demo_diarization.py) loads another model process
  outside HTTP. Use it only on an idle machine with no active inference.
- The former `clean_tags` demonstration has retired with that request field.
