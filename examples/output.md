# A recorded demo run

[Generate the samples](README.md) · [Request formats](../docs/api.md) · [Performance measurements](../BENCHMARKS.md)

The local gateway returned these results on an Apple M4 Pro with 64 GiB,
macOS 27.3.1 and Python 3.12.15. The [source script](demo.py) uses two Mandarin
voices and one English voice. It discards the synthesized audio. The response
text below is unedited. Each format came from a separate request.

![Mandarin speaker turns and English text from the local demo](demo.png)

The colored bars show the intervals in `zh.json`. Each row joins adjacent
segments with the same label and rounds the first start time for display.
The numbers identify speakers within this recording. They do not identify
the system voices across recordings.

## Mandarin · Paraformer

The gateway returned ten segments covering four turns. All ten subtitle
cues matched the corresponding segment times and speaker text. Word errors
remain. For example, the second voice said “我带上相机” and the transcript
says “我在耍相机”. Compare the [input lines](demo.py) before reusing text.

### Text

```text
[Speaker 0]: 明天上午九点，
[Speaker 0]: 我们在图书馆门口见面，
[Speaker 0]: 一起去看照片展。
[Speaker 1]: 好啊，
[Speaker 1]: 我在耍相机，
[Speaker 1]: 听说这次上出了很多老街的照片，
[Speaker 0]: 看完展览我们还可以沿着河边走一走，
[Speaker 1]: 没问题，
[Speaker 1]: 记得加一把雨伞。
[Speaker 1]: 下午可能会下雨。
```

### Subtitles

```srt
1
00:00:00,070 --> 00:00:01,410
[Speaker 0]: 明天上午九点，

2
00:00:01,730 --> 00:00:03,850
[Speaker 0]: 我们在图书馆门口见面，
```

<details>
<summary>All ten SRT cues</summary>

```srt
1
00:00:00,070 --> 00:00:01,410
[Speaker 0]: 明天上午九点，

2
00:00:01,730 --> 00:00:03,850
[Speaker 0]: 我们在图书馆门口见面，

3
00:00:04,210 --> 00:00:05,950
[Speaker 0]: 一起去看照片展。

4
00:00:06,590 --> 00:00:07,070
[Speaker 1]: 好啊，

5
00:00:07,230 --> 00:00:08,210
[Speaker 1]: 我在耍相机，

6
00:00:08,690 --> 00:00:11,575
[Speaker 1]: 听说这次上出了很多老街的照片，

7
00:00:12,300 --> 00:00:16,020
[Speaker 0]: 看完展览我们还可以沿着河边走一走，

8
00:00:16,700 --> 00:00:17,320
[Speaker 1]: 没问题，

9
00:00:17,580 --> 00:00:18,800
[Speaker 1]: 记得加一把雨伞。

10
00:00:19,120 --> 00:00:20,655
[Speaker 1]: 下午可能会下雨。
```

</details>

### JSON

<details>
<summary>Full Mandarin response with all timestamps</summary>

```json
{
  "text": "明天上午九点，我们在图书馆门口见面，一起去看照片展。好啊，我在耍相机，听说这次上出了很多老街的照片，看完展览我们还可以沿着河边走一走，没问题，记得加一把雨伞。下午可能会下雨。",
  "duration": null,
  "language": "zh",
  "model": "paraformer",
  "segments": [
    {
      "id": 0,
      "speaker": "Speaker 0",
      "start": 0.07,
      "end": 1.41,
      "text": "明天上午九点，"
    },
    {
      "id": 1,
      "speaker": "Speaker 0",
      "start": 1.73,
      "end": 3.85,
      "text": "我们在图书馆门口见面，"
    },
    {
      "id": 2,
      "speaker": "Speaker 0",
      "start": 4.21,
      "end": 5.95,
      "text": "一起去看照片展。"
    },
    {
      "id": 3,
      "speaker": "Speaker 1",
      "start": 6.59,
      "end": 7.07,
      "text": "好啊，"
    },
    {
      "id": 4,
      "speaker": "Speaker 1",
      "start": 7.23,
      "end": 8.21,
      "text": "我在耍相机，"
    },
    {
      "id": 5,
      "speaker": "Speaker 1",
      "start": 8.69,
      "end": 11.575,
      "text": "听说这次上出了很多老街的照片，"
    },
    {
      "id": 6,
      "speaker": "Speaker 0",
      "start": 12.3,
      "end": 16.02,
      "text": "看完展览我们还可以沿着河边走一走，"
    },
    {
      "id": 7,
      "speaker": "Speaker 1",
      "start": 16.7,
      "end": 17.32,
      "text": "没问题，"
    },
    {
      "id": 8,
      "speaker": "Speaker 1",
      "start": 17.58,
      "end": 18.8,
      "text": "记得加一把雨伞。"
    },
    {
      "id": 9,
      "speaker": "Speaker 1",
      "start": 19.12,
      "end": 20.655,
      "text": "下午可能会下雨。"
    }
  ]
}
```

</details>

## English · Qwen3-ASR

The model returned one segment without a speaker label. Its punctuation
moves the sentence break after “exhibition”. The original script puts it
after “morning”.

### Text

```text
Meet me at the library tomorrow morning after the photo exhibition. We can walk along the river. Remember to bring an umbrella.
```

### JSON

```json
{
  "text": "Meet me at the library tomorrow morning after the photo exhibition. We can walk along the river. Remember to bring an umbrella.",
  "duration": null,
  "language": "en",
  "model": "qwen3-asr",
  "segments": [
    {
      "id": 0,
      "speaker": null,
      "start": 0.0,
      "end": 7.38825,
      "text": "Meet me at the library tomorrow morning after the photo exhibition. We can walk along the river. Remember to bring an umbrella."
    }
  ]
}
```

### Subtitles

An additional request for the same generated English input returned one
cue for the entire clip. It gives no timing for individual words. Use
`--english-srt` to request this format.

```srt
1
00:00:00,000 --> 00:00:07,388
Meet me at the library tomorrow morning after the photo exhibition. We can walk along the river. Remember to bring an umbrella.
```

## What the run establishes

The service switched from Paraformer to Qwen on the next explicit request.
The Qwen worker exited after about a minute of inactivity. Another English
request started a new worker and returned the same text. The input was
synthesized and the model weights were already available locally. See
[annotated meetings](../BENCHMARKS.md) for recognition and speaker accuracy.
