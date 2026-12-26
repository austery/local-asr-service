# Third-party components and data

The [MIT license](LICENSE) covers this project's code and documentation.
The gateway loads separate runtimes and weights. This page identifies their
sources. It is not a bundle of distribution licenses for third-party binaries.
Check the license files shipped with the exact artifacts you use.

## Runtimes

- [FunASR](https://github.com/modelscope/FunASR) (MIT), [ModelScope](https://github.com/modelscope/modelscope)
  (Apache-2.0), [PyTorch](https://github.com/pytorch/pytorch) and
  [TorchAudio](https://github.com/pytorch/audio) provide the Paraformer stack.
  PyTorch wheels include several third-party license notices.
- [MLX](https://github.com/ml-explore/mlx) and [MLX Audio](https://github.com/Blaizzy/mlx-audio)
  (MIT) run local Apple Silicon models. [Hugging Face Hub](https://github.com/huggingface/huggingface_hub)
  (Apache-2.0) resolves model snapshots.
- [FastAPI](https://github.com/fastapi/fastapi) (MIT), [Uvicorn](https://github.com/Kludex/uvicorn)
  and [HTTPX](https://github.com/encode/httpx) (BSD-3-Clause) handle HTTP.
  See [project dependencies](pyproject.toml) and the [full lock](uv.lock).
- Install [FFmpeg and ffprobe](https://ffmpeg.org/legal.html) separately.
  Build options affect the applicable terms. The example uses installed macOS
  system voices locally. This repository does not distribute their audio.

## Models

These are the license labels on the model cards checked on 2026-12-26.
The [registry](src/core/model_registry.py) controls gateway availability.

| Path | Model sources | Card label |
| --- | --- | --- |
| Paraformer | [SEACO](https://www.modelscope.cn/models/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch), [FSMN VAD](https://www.modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch), [CT-Punc](https://www.modelscope.cn/models/iic/punc_ct-transformer_cn-en-common-vocab471067-large), [CAM++](https://www.modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common) | Apache-2.0, cached ModelScope cards. Check for drift on `master`. |
| MLX | [Qwen3-ASR 8-bit](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit/tree/a8379a2e2f9e313c9292cdf1af4055ab56d50d55), [MOSS](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/704aa4a9c304e8520be88901e0d1960158ef5b15), [Cohere Transcribe](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/48365bd792a8542f8a833ee468c261106a9dc80d) | Apache-2.0 at the linked revisions |
| Separate experiment | [dots.scribe-mini](https://huggingface.co/dots-studio/dots.scribe-mini/tree/4bff64777bedc9154346bfe188262676272f6906) | Apache-2.0 at the source revision |

[Deepgram](MODELS.md#deepgram-batch-diarized-transcription-disabled-pending-acceptance)
is an external service with separate terms and billing. It is disabled by default.

## Evaluation data

- [AliMeeting, OpenSLR 119](https://www.openslr.org/119), M2MeT challenge,
  Eval_Ali far-field recordings and annotations. The catalog specifies
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  We use excerpts of channel zero and normalized reference text for scoring.
- [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/download/), AMI
  Consortium, University of Edinburgh mirror. Mix-Headset audio and manual
  transcriptions v1.6.2 are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The [pyannote AMI setup](https://github.com/pyannote/AMI-diarization-setup/tree/67c2d539286e89f68952d5dcf83912bd9f01dfae)
  provides derived speaker references. Keep source attribution with derivatives.

Obtain media and annotations from their providers. The [reproduction guide](docs/reproduce.md)
uses local copies and reports metrics without redistributing the source content.
