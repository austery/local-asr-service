# File transcription API

The [quick start](../README.md#quick-start) uses port 50701. Substitute the port
of your own instance. The default is 50700. For the local OpenAPI document,
open `/openapi.json` or use `/docs` in a browser.

## Check the service

```sh
base=http://127.0.0.1:50701
curl --noproxy 127.0.0.1 -fsS "$base/health"
curl --noproxy 127.0.0.1 -fsS "$base/v1/models"
curl --noproxy 127.0.0.1 -fsS "$base/v1/models/current"
```

- `/health` returns `status`, startup `engine_type` and startup `model`.
  It can report `healthy` before the first load or after the worker exits.
- `/v1/models` returns `models` and `current`. Each entry includes its `alias`
  and lists `execution_location` as `local`, `requestable` and `configured` as
  `true`, and `provider` and `unavailable_reason` as `null`.
- `/v1/models/current` reports `model_alias`, `model_id`, `engine_type`,
  `capabilities`, `queue_size` and `max_queue_size`. A selected model may
  need to reload. A queue length of zero does not rule out active inference.

## Send a file

`POST /v1/audio/transcriptions` takes multipart form data.
The optional `X-Client-Request-ID` header accepts 1 to 64 characters from
`A–Z`, `a–z`, `0–9`, `.`, `_` and `-` for correlation in local run records.
The gateway ignores invalid values and does not echo the header. Keep private
data out of client IDs. See [Transcription run records](operations.md#transcription-run-records).

| Field | Meaning |
| --- | --- |
| `file` | Required nonempty media. Use WAV, MP3, M4A/MP4, FLAC, Ogg or WebM with an audio MIME type. For `application/octet-stream` the extension is checked. |
| `model` | Use an alias from [the registry](../MODELS.md) or its registered ID. Unregistered paths are disabled by default except the configured startup model. |
| `language` | A code such as `en`, `zh` or `ja`. Default `auto`. An empty value counts as omitted. Qwen3-ASR accepts 31 codes and Cohere 14, both also `auto`. MOSS requires `en` or `zh`. Paraformer ignores this field. The other models return 400 for an unsupported language. See [Language values](../MODELS.md#language-values). |
| `response_format` | Default `json`. Accepts `json`, `verbose_json`, `text`, `txt`, `srt` and `vtt`, in lower case. Any other value returns 400 for every model. An empty value counts as omitted. Overrides the older `output_format` field, which accepts the same values. |
| `with_timestamp` | Default `false`. Request time prefixes in formatted text where supported. |

When allowed, unregistered paths with the `iic/speech_seaco_paraformer`,
`iic/speech_paraformer`, `mlx-community/Qwen3-ASR` or `mlx-community/whisper`
prefix accept SRT, VTT and `with_timestamp`. Other unregistered paths return 400
for these requests. The Qwen3-ASR and Whisper paths accept `with_timestamp` but
return text without time prefixes.

Omission, a blank model and `whisper-1` select the current local path.
While MOSS or Cohere is resident, select it explicitly on every request.
Passthrough then returns 400. After that worker exits, passthrough starts the
configured startup model. Retired aliases are listed in [the model reference](../MODELS.md#retired-profiles).

### JSON with speaker turns

```sh
curl --noproxy 127.0.0.1 --fail-with-body -sS http://127.0.0.1:50701/v1/audio/transcriptions \
  -F 'file=@meeting.wav;type=audio/wav' -F model=paraformer \
  -F language=zh -F response_format=verbose_json
```

Both `json` and `verbose_json` return a JSON object. Use `model` for the executed
alias, `text` for the transcript and `segments` for timed output. Segment `start`
and `end` are seconds. `duration` can be null. Speaker labels apply within one
file only. Cohere segments carry `words` instead of `speaker`.

MOSS accepts up to 18,000 s in Mandarin and English. Send one original
upload. The gateway splits Mandarin above 3,100 s and English above 1,800 s. A split JSON
result includes `unlinked_speakers`, a list of returned labels in order of
appearance. These labels first appeared after the first part and could
not be linked to an earlier one. The list can be empty. The field is
omitted for one-pass results, other models, text and subtitles.

### Extract plain text

`text` and `txt` still return JSON. Read the `text` field. This example uses
`jq` and the local Qwen alias.

```sh
curl --noproxy 127.0.0.1 -fsS http://127.0.0.1:50701/v1/audio/transcriptions \
  -F 'file=@speech.wav;type=audio/wav' -F model=qwen3-asr \
  -F language=en -F response_format=text | jq -r .text
```

### Subtitles

`srt` returns a plain SRT document and `vtt` returns WebVTT, for every model with
timestamps. A nonempty SRT document ends with one newline. The command prints
subtitles to stdout.
MOSS can fail on a long recording with HTTP 422, or with HTTP 504 at its
deadline. It returns no partial transcript. For Mandarin, an uncovered tail
over 15 s can pass if at most 15 s is audible or if one run on a shorter clip
confirms the end within 2 s. The check keeps the first transcript. Otherwise,
or when the tail cannot be decoded, the request returns HTTP 422. A model error during
that run returns HTTP 500, as in the first run. For split jobs, the gateway
checks each part against its PCM audio. An invalid part gets one retry, then
HTTP 422 with its time range and reason if it still fails. A decode more
than 2 s short of the probed duration also returns 422. Then send a Mandarin file
to `paraformer`, or an English one to `qwen3-asr`, which gives no speakers, once no
other local job is in flight. See
[the MOSS limits](../MODELS.md#bounded-moss-opt-in).
If Qwen returns speech text without any valid cue times for a chunk, the
server rejects subtitle export with HTTP 422. Paraformer does the same when
speech has no usable sentence times. Use `verbose_json` or `text` to inspect the
transcript.

With experimental Cohere, missing word times can leave large gaps even
when subtitle export succeeds. Compare cue text with `verbose_json`.
See the [Mandarin failure case](../BENCHMARKS.md#cohere-subtitle-coverage).

```sh
curl --noproxy 127.0.0.1 --fail-with-body -sS http://127.0.0.1:50701/v1/audio/transcriptions \
  -F 'file=@meeting.wav;type=audio/wav' -F model=paraformer \
  -F language=zh -F response_format=srt
```

See [captured examples](../examples/output.md) and
[troubleshooting](operations.md#troubleshooting) for errors.
