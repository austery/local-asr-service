# Security and audio privacy

## Reporting a vulnerability

Use **Security → Report a vulnerability** on
[GitHub](https://github.com/austery/local-asr-service/security) if that button
is available. Otherwise ask [@austery](https://github.com/austery) for a
private contact channel. If an issue is your only way to reach the maintainer,
post only “Please provide a private reporting channel” and wait for a reply.
Keep details, recordings and reproduction steps private.

In private, include the affected revision, macOS and Python versions, whether
the gateway was exposed beyond loopback, the impact and a minimal synthetic
reproducer. Redact keys, user names, paths, request bodies and transcripts.
If a key has leaked, revoke it with its provider.

## Running locally

- The API has **no authentication**. Keep `HOST=127.0.0.1`. Other local
  processes can still submit files or switch models. Origin checks apply to
  browser requests with an Origin header. A client can omit that header.
- Check client proxy settings before uploading recordings. Even a request
  addressed to `127.0.0.1` can send the entire file to an HTTP proxy.
  Use `curl --noproxy 127.0.0.1` for that address. The Python clients in
  [examples](examples/README.md) ignore environment proxies. For other
  clients, including browsers, verify that loopback traffic goes directly
  to the gateway.
- Leave `ALLOW_CUSTOM_MODELS=false`. Registered model requests can still
  trigger large downloads. Check the selected weights and upstream terms
  before first use. Only use models and media you trust.
- Local aliases process audio on the Mac. First use can contact model
  registries. The optional Deepgram alias uploads audio to a paid external
  service when explicitly selected and enabled. Leave it disabled for local
  use. See the [provider limits](MODELS.md#deepgram-batch-diarized-transcription-disabled-pending-acceptance).
- The gateway uses temporary files for uploads and removes them during
  request cleanup. An abrupt system or process failure can interrupt cleanup.
  Request logs may contain filenames. Some benchmark tools save transcript
  previews. Store logs and results outside the checkout in a private directory.
- Before sharing a bug report, check your staged diff. Keep `.env`, model
  caches, original media, generated speech and transcript exports local.
