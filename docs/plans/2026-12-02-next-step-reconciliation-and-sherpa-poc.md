# Next step: reconcile the candidate list and propose a sherpa-onnx PoC

Status: executed on 2026-12-02. The owner approved all three questions
below and asked to test every candidate on long English conversations. See the
[results](2026-12-02-longform-english-benchmark-results.md).

## Decision summary

The owner's candidate note lists four local multi-speaker routes. The
repository has already decided on three of them. Only sherpa-onnx is new.

| Candidate | Existing decision | Proposed action |
| --- | --- | --- |
| MOSS-Transcribe-Diarize | Retired from the gateway in PR #107. [Issue #42](https://github.com/austery/local-asr-service/issues/42) records English translated into Spanish. | Do not retest unless the owner reopens it. |
| Qwen3-ASR plus pyannote | Route 3 (`mlx-qwen3-asr`) in the [2026-10-29 research](2026-10-29-local-diarization-existing-options-research.md). | Keep as the Qwen-preserving fallback. Speaker attribution needs word timing from a forced aligner. |
| Whisper plus a diarizer | WhisperX is a secondary baseline in the same research. | Defer. It changes both ASR and diarizer. |
| sherpa-onnx diarization | Not evaluated. | Run one diarization-only PoC, scored like [Nemotron](2026-10-26-nemotron-diarization-results.md). |

Corrections to the candidate note:

- Its numbered citations have no sources.
- Its whisper.cpp example passes `--translate`, which translates to English
  instead of transcribing.
- It claims Metal acceleration for sherpa-onnx. The pages checked below show
  only `provider="cpu"`. Treat the PoC as CPU-only until measured otherwise.

## Audit backlog after PR #109

- Done in PR #109: WebVTT from model segments, null unknown duration, the
  PureSubs caller check, and the whole-file upstream Qwen run. See the
  [Qwen long-audio evaluation](../2026-12-01-qwen-long-audio-evaluation.md).
- Open: the default 50-minute-ceiling HTTP trial. The memory reserve monitor
  interrupted it. It needs the 50700 service stopped.
- Open, record only: upload copying can block the event loop under a slow reader.
- Deferred: later Qwen slices can start subtitles about 50 ms early.
- Open, production quality: [issue #99](https://github.com/austery/local-asr-service/issues/99),
  a Qwen repetition loop that dropped two thirds of a 34-minute recording.

## sherpa-onnx PoC

### Verified starting points

Checked on 2026-12-02 against the
[official diarization example](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-speaker-diarization.py),
the [model page](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/models.html)
and the release asset lists.

- Latest release: sherpa-onnx 2.0.3 (2026-11-22). Pin it.
- API: `OfflineSpeakerDiarizationConfig` with a pyannote segmentation model,
  a `SpeakerEmbeddingExtractorConfig`, and `FastClusteringConfig(num_clusters, threshold)`.
  `process(audio)` returns segments with `start`, `end` and `speaker`.
  Input is mono 16 kHz float audio.
- Segmentation: `sherpa-onnx-pyannote-segmentation-3-0.tar.bz2`, 6.64 MB,
  converted from `pyannote/segmentation-3.0`.
- Embedding, English: `3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx`, 25.3 MB.
- Embedding, Chinese (used by the official example):
  `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`, 37.8 MB.
- Not established: the weight licences (read the bundled LICENSE files before
  any use beyond evaluation) and any CoreML or Metal provider in the macOS wheel.

### Reused harness

The Nemotron evidence root `.runtime-validation/nemotron-diarization-poc/`
still holds all 18 WAVs and eight AMI references, and their SHA-256 values
match the manifest. Rescoring the saved turns with
[`benchmarks/diarization_metrics.py`](../../benchmarks/diarization_metrics.py)
reproduces all 24 stored DER values. The existing runner depends on MLX, so
the PoC adds one entry point instead of changing it.

### Steps

1. Create an isolated uv environment with sherpa-onnx 2.0.3. Keep the
   project lock unchanged.
2. Download the three model files above after owner approval. Record their
   SHA-256 values.
3. Add `benchmarks/sherpa_diarization_poc.py`. It runs whole-file diarization
   on the retained WAVs, converts segments to `Turn` values, and scores them
   with the existing scorer, recording IDs, offsets, UEMs and collars.
4. Freeze clustering settings before scoring held-out recordings. Use the
   official example's settings (its default clustering threshold,
   `min_duration_on` 0.3 s, `min_duration_off` 0.5 s) unless a tuning clip
   justifies a change.
5. Record DER at 0.25 s and 0 s collar, speaker counts, warm RTF and peak RSS
   beside the Nemotron and Sortformer rows.

### Gates

Reuse the [Nemotron PoC gates](2026-10-23-nemotron-diarization-poc.md#stage-3-metrics-and-proposed-review-gates):
three- to four-speaker meetings need DER of 20% or less and at least
Sortformer-level performance on the core set; silence allows 0.5 s of
predicted speech per minute; long-form runs need no unrecovered speaker-ID
replacement; warm RTF 1 or less and owned memory 8 GiB or less.

### Out of scope

No gateway alias, endpoint, worker or production dependency. No combination
with Qwen text until diarization alone passes. Clean English two-speaker,
Chinese and bilingual controls have no human labels, so they get no DER.

## Open questions for the owner

1. Reopen MOSS? Proposed: no.
2. Approve downloading the three model files listed above (about 70 MB)?
3. Order: fix issue #99 first, or run the sherpa-onnx PoC first?
