# Roadmap

These are areas for contribution. They carry no release dates or commitments
to enable a model. The [model reference](MODELS.md) lists what clients can
request today.

| Area | Next useful evidence | How to help |
| --- | --- | --- |
| First installation | A fresh checkout on a second Apple Silicon configuration | Report chip, RAM, macOS, Python, model, cache state and whether the [demo](examples/README.md) worked. |
| Long conversations | Missing speech and speaker changes at chunk boundaries | Compare full recordings with annotated excerpts. Keep failures visible even when the server returned success. |
| Model upgrades | Comparable transcriptions and timing on fixed inputs | Share redacted metrics with exact model revisions and the [reproduction recipe](docs/reproduce.md). |
| Client compatibility | Reproducible JSON, text and subtitle behavior | Contribute a small request example and an integration test for a client you use. |

The gateway remains a local, single-operator file transcription service.
Experiments in [benchmark results](BENCHMARKS.md) do not register models.
See the [changelog](CHANGELOG.md) for delivered work.
