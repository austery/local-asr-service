# Roadmap

These are areas for contribution. They carry no release dates or commitments
to enable a model. The [model reference](MODELS.md) lists what clients can
request today, and the [changelog](CHANGELOG.md) lists delivered work.

| Area | Next useful evidence | How to help |
| --- | --- | --- |
| Long conversations | Recordings that MOSS rejects. One bad part fails the whole request ([#197](https://github.com/austery/local-asr-service/issues/197)), and a long silence can stop the model early ([#189](https://github.com/austery/local-asr-service/issues/189)) | Report the language, length, number of speakers and the error. Keep failures visible even when the server returned success. |
| Runtime and model upgrades | Comparable transcriptions and timing on fixed inputs | Share redacted metrics with exact versions, model revisions and the [reproduction recipe](docs/reproduce.md). |
| Requests without a model | How clients use them. Today they use the last selected model in most cases ([#160](https://github.com/austery/local-asr-service/issues/160)) | Describe a client that cannot send `model`. |
| First installation | A fresh checkout on a second Apple Silicon configuration | Report chip, RAM, macOS, Python, model, cache state and whether the [demo](examples/README.md) worked. |
| Client compatibility | Reproducible JSON, text and subtitle behavior | Contribute a small request example and an integration test for a client you use. |

## Outside the scope

- **Cloud transcription.** All models run on the Mac. A cloud provider needs a
  new decision record. See [ADR-003](docs/ADR-003-Cloud-Diarization-Experimental-Baseline.md).
- **Many models.** The gateway keeps a small set. A candidate should replace a
  model or cover a case that none handles well. Candidates are compared in a
  separate evaluation repository, and the [model history](docs/model-history.md)
  lists what was dropped here.
- **Live audio, user accounts and public hosting.** The gateway remains a local,
  single-operator file transcription service. See
  [ADR-002](docs/ADR-002-Lightweight-Local-Speech-Gateway-Boundary.md).

Experiments in [benchmark results](BENCHMARKS.md) do not register models.
