# FunASR 1.4.29 upgrade evidence

## Scope

Raise `funasr[llm]` from `>=1.4.19` to `>=1.4.29` and lock 1.4.29. FunASR
is the only production package version that changed. Remove the local SEACO
Paraformer CIF timestamp patch and use the fix shipped in 1.4.29. The owner
accepted the real-audio differences that triggered REVIEW on 2026-12-06.

## Identities

| Item | Value |
| --- | --- |
| Comparison source | `2d0e4be` on both sides. Its `src/` matched serving revision `e9ef566` during the comparison. |
| Host | Apple M4 Pro, 14 cores, 64 GB RAM, macOS 26.7.3 |
| Runtime | Python 3.11.14, PyTorch 2.13.0, Torchaudio 2.11.0, ModelScope 1.32.0, MPS |
| Baseline `uv.lock` SHA-256 | `5ccf263a4920e4f04797f389e4ee23c9511e1d50f3ff4429d0da6bb1df4c970b` |
| Upgrade worktree `uv.lock` SHA-256 | `57160e67dfb19beb9f465d569549e82b268356ad2b193d8edc8698cca5f25636` |
| Baseline 1.4.19 wheel SHA-256 from the lock | `31760d1d9bee645f0257e80c00f6872f50d8e398cb41d7a827356121a6bd40f9` |
| Candidate 1.4.29 wheel SHA-256 | `3a9c233218c12fce95fb15717cc881c30a223877f5c6809e33256b1aa57c56e7` |
| Cached models | 57 files across SEACO Paraformer, SenseVoice, FSMN-VAD, CT punctuation, and CAM++. All matched the [model manifest](agents/model-manifest.json). |

The isolated candidate used a frozen requirements export with the FunASR
version changed. The baseline export SHA-256 was
`3385238c5b3c0da23492af69439247e1d1f3a079b787ce1b82e3ab13e3b83976`.
The candidate export SHA-256 was
`484e8ad34812cba2cba3abbf2ba8e8bd27d1587a63e6d5a7d0a361e6b17721f3`.
The model cache inventory matched before and after the run.

## Isolated real-model comparison

The isolated A/B ran five Mandarin inputs through each alias. Text change
is the normalized character edit rate between the two machine outputs. RTF
is inference seconds divided by audio seconds. The RTF and peak resident set
size (RSS) ratios divide the candidate value by the baseline value. The
REVIEW thresholds were 2% text change, 1.25× for RTF or RSS, and any change in
speaker count.

| Alias | Clip | Text change | RTF ratio | Peak RSS ratio | Speakers, old → new | Segments, old → new | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `paraformer` | 60 s | 0.40% | 1.114 | 1.017 | 1 → 1 | 18 → 17 | PASS |
| `paraformer` | 300 s | 6.70% | 1.032 | 1.017 | 3 → 4 | 151 → 145 | REVIEW |
| `paraformer` | 59.5 s trim | 0.00% | 1.163 | 1.017 | 1 → 1 | 18 → 18 | PASS |
| `paraformer` | 299.5 s trim | 6.70% | 1.044 | 1.017 | 3 → 4 | 151 → 145 | REVIEW |
| `paraformer` | 3 s lead-in variant | 0.40% | 1.191 | 1.017 | 2 → 2 | 20 → 19 | PASS |
| `sensevoice-small` | 60 s | 1.20% | 1.107 | 1.017 | — | — | PASS |
| `sensevoice-small` | 300 s | 5.54% | 0.922 | 1.017 | — | — | REVIEW |
| `sensevoice-small` | 59.5 s trim | 1.20% | 1.142 | 1.017 | — | — | PASS |
| `sensevoice-small` | 299.5 s trim | 5.72% | 0.963 | 1.017 | — | — | REVIEW |
| `sensevoice-small` | 3 s lead-in variant | 1.20% | 1.063 | 1.017 | — | — | PASS |

Model load took 12.12 → 11.95 s for Paraformer and 10.86 → 10.27 s for
SenseVoice in this comparison.

### Engine timing

The production Paraformer engine ran each main clip three times per version
in fresh MPS processes. The runs alternated versions and kept the local patch
installed on both sides. Inference time excludes model load, which took
10.5–10.9 s across the repeats. The spread is maximum minus minimum. Peak RSS
is the highest process RSS measured across the three runs for each version.

| Clip | Median inference (s), old → new | Spread (s), old → new | RTF ratio | Peak RSS (GB), old → new |
| --- | ---: | ---: | ---: | ---: |
| 60 s | 3.0934 → 3.4109 | 0.2314 → 0.2442 | 1.103 | 3.77 → 3.82 |
| 300 s | 12.9202 → 13.1285 | 0.1116 → 0.3495 | 1.016 | 3.78 → 3.83 |

The candidate took about 10% and 2% longer, respectively. Peak process RSS
rose about 1% on both clips.

### 52-minute Paraformer comparison

Each row is one fresh MPS process on the same rebuilt 3,112.272 s chunk.
Wall time includes imports and model load.

| Run | FunASR | Local patch | Fills | Outcome | Wall (s) | Inference (s) | RTF | Peak RSS (GB) | Segments | Speakers |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a | 1.4.19 | Enabled | 1 | Success | 148.2 | 133.7 | 0.043 | 3.77 | 1,319 | 2 |
| b | 1.4.29 | Enabled | 0 | Success | 162.1 | 140.6 | 0.045 | 3.95 | 1,326 | 3 |
| c | 1.4.29 | Disabled | 0 | Success | 159.1 | 137.7 | 0.044 | 3.81 | 1,326 | 3 |

## CIF timestamp fix

The timestamp function in the 1.4.29 wheel matches the fix in upstream
commit `4da23bc`. It spreads missing token timestamps across the remaining
segment when one frame carries enough weight for multiple tokens.
[FunASR#3934](https://github.com/modelscope/FunASR/issues/3934),
[FunASR#3935](https://github.com/modelscope/FunASR/pull/3935).

| Six-frame replay | Upstream timestamp (ms) | Old project patch | Upstream sentence postprocessing |
| --- | --- | --- | --- |
| 1.4.19 | None | Filled `[100, 120]` | Raised `ValueError` for a missing token timestamp |
| 1.4.29 | `[70, 120]` | No fill | Succeeded |

Run a served as the control. The patch filled one missing token timestamp at
the end of a 120 ms segment. Runs b and c produced identical text, segments,
timestamps, and speaker labels. Run c also asserted that SEACO used the
upstream timestamp function. Runs b and c isolate patch removal from changes
that come with the newer runtime.

With 1.4.29, the old patch suite recorded 18 assertion failures and 14 passes.
Ten failures came from fixtures that no longer produced a shortfall or gap.
The other eight expected 1.4.19 timing. The replacement model-free regression
replays the six-frame input and checks the production SEACO binding after
engine import. It passed on 1.4.29 and failed on 1.4.19 because the old
upstream function returned zero timestamps.
[CIF regression test](../tests/unit/test_funasr_cif_timestamps.py).

## Owner decision

The owner accepted the normalized text changes and the changes in voice
activity detection (VAD) and speaker attribution. Paraformer reported four
speakers instead of three on the 300 s clip and its trim. The 52-minute run
reported three instead of two. For runs a and c, 914 of 1,429 aligned segment
pairs shifted by more than 50 ms at the start or end. Speaker attribution
changed across 137.5 s of speech, or 4.4%. The identical b and c outputs
show that these changes occurred with the runtime upgrade.

This decision resolves the runtime A/B REVIEW. The hardening items for the
retired patch no longer apply. [SPEC-010 status history](SPEC-010-Dependency-Management-And-Dependabot.md#9-status-history),
[local issue #88](https://github.com/austery/local-asr-service/issues/88).

## Verification limits

- The 52-minute chunk is an approximate rebuild. The original 2026-11-21 file
  was not replayed.
- The recorded HTTP smoke used the serving checkout and returned HTTP 200 for
  `qwen3-asr` in 6.4 s. The Paraformer HTTP path was not exercised with real
  models.
- The real-model end-to-end pytest suite was not run.
- The comparison had no human transcript or speaker timing reference.
  It does not establish character error rate (CER) or diarization error rate
  (DER) against a human reference.
