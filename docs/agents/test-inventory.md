# Test inventory

Use the [impact radius map](impact-radius.md) to select acceptance checks for a
change. This inventory records which tests run, which behavior they protect,
and where guard removal has been tested.

## Test lanes

GitHub Actions runs the `validate` job on `ubuntu-latest` with [Python 3.12](../../.python-version) and
ffmpeg on pushes to `main` and pull requests targeting any branch
(`.github/workflows/ci.yml:3-23,32-36`). The pytest step selects by path
(`.github/workflows/ci.yml:50-51`). Before it, the job runs Ruff, Tach, `uv run mypy src`
(`.github/workflows/ci.yml:44-45`) and the Markdown link check. The pytest step runs:

```sh
uv run pytest tests/unit tests/reliability/test_worker_session_process.py tests/integration tests/reliability/test_concurrency.py
```

| Lane | Selection and evidence | Who runs it and when |
| --- | --- | --- |
| **CI unit** | `tests/unit` in the [workflow command](../../CONTRIBUTING.md#run-the-checks). The local command is `uv run python -m pytest tests/unit`. Keep unit tests model-free and retain the documented minimum (`AGENTS.md`, Verification). | GitHub Actions on those events. The author runs it locally before requesting review. |
| **CI worker lifetime** | `tests/reliability/test_worker_session_process.py` in the workflow command. The local command is `uv run python -m pytest tests/reliability/test_worker_session_process.py`. Each case launches a fake worker or fake engine in a real process under a 15-second outer watchdog. | GitHub Actions on those events. The author runs it for worker, shutdown, and process transport changes and when the offline test-only policy applies. |
| **CI integration** | `tests/integration` and `tests/reliability/test_concurrency.py` in the workflow command. The local command is `uv run python -m pytest tests/integration tests/reliability/test_concurrency.py`. The HTTP tests use in-process clients and mock services or worker transports. The concurrency tests use the fake worker harness (`tests/integration/test_api.py:52-73`, `tests/integration/test_request_execution.py:33-101`, `tests/reliability/test_concurrency.py:9-51`). | GitHub Actions on those events. The author runs affected modules locally for HTTP, request admission, or concurrency changes. |
| **Manual real-model** | `uv run python -m pytest tests/e2e` or `uv run python -m pytest -m e2e`. Check the [fixtures](../../tests/fixtures/README.md) and [test configuration](../../pyproject.toml). The workflow has no selector for these tests (`.github/workflows/ci.yml:50-51`). | The author runs applicable checks on an isolated model-capable host for model execution changes, using the acceptance scope in `AGENTS.md` and the impact radius map. The owner reviews the required real-run evidence. |
| **Manual Swift** | `swift run --package-path apple-speech-worker apple-speech-worker-contract-tests` (`apple-speech-worker/Package.swift:7-16,24-27`, `docs/_archive/SPEC-014-Apple-SpeechAnalyzer-Integration.md:572`). The executable checks CLI contracts with a fake runtime and queries live framework capabilities (`apple-speech-worker/Sources/AppleSpeechWorkerContractTests/main.swift:15-30,64-74`). CI has no Swift step (`.github/workflows/ci.yml:16-51`). | The author runs it on macOS 26 or later for standalone Apple Speech CLI contract or runtime changes. A CI lane would require a compatible macOS runner with the Speech framework and approval for the workflow change. |

Plain `uv run python -m pytest` discovers all Python lanes, including real-model
E2E. The `e2e` marker identifies both real-model modules. No `conftest.py` selects a
lane. The only explicit skip is the Mac-only MLX runtime check in
`tests/unit/test_upstream_surface.py`, described below.
For eligible offline test-only changes, run affected modules and all CI
commands. The author and an independent reviewer check eligibility on the exact
base and head. See [AGENTS.md](../../AGENTS.md#offline-test-only-acceptance).

## Pytest modules

The suite has 63 modules, including 53 unit-test modules. The initial
inventory added the upstream surface canary, two guards, and the graph report
test. Four integration modules and the concurrency module were manual until
the same change moved them into CI. The audit confirmed that each uses fakes
or in-process clients, loads no model and needs no network. See
[Evidence records](#evidence-records).

| Module | Lane or reason for manual execution |
| --- | --- |
| `tests/e2e/test_full_flow.py` | Manual real-model. Starts the unmocked app and runs real inference on a generated WAV. A first load can fetch weights. Move to CI only with an approved isolated runner that has the required weights and a suitable runtime budget. See `tests/e2e/test_full_flow.py:10-36` and `docs/_archive/SPEC-004-Testing-Strategy.md:33-37`. |
| `tests/e2e/test_qwen_auto_language.py` | Manual real-model. Requires Apple Silicon, cached Qwen3-ASR weights, and macOS `say` with the Samantha voice. The test generates English speech locally and prepends 20 minutes of silence. Move to CI only with an approved isolated Apple Silicon runner, the weights and voice, and a runtime budget for long-audio inference. See `tests/e2e/test_qwen_auto_language.py:15-68,82-96` and `tests/fixtures/README.md:7-13`. |
| `tests/integration/test_api.py` | CI integration (C) |
| `tests/integration/test_logging.py` | CI integration (C). Fresh module startup and a real spawn child use a fake engine and no listening socket. |
| `tests/integration/test_model_api.py` | CI integration (C) |
| `tests/integration/test_request_execution.py` | CI integration (C) |
| `tests/integration/test_security_integration.py` | CI integration (C) |
| `tests/reliability/test_concurrency.py` | CI integration (C) |
| `tests/reliability/test_worker_session_process.py` | CI worker lifetime |
| `tests/unit/test_adapters.py` | CI unit |
| `tests/unit/test_apple_speech_worker_source_contracts.py` | CI unit. Reads Swift source for the standalone CLI. |
| `tests/unit/test_architecture_fitness.py` | CI unit |
| `tests/unit/test_audio_chunking.py` | CI unit |
| `tests/unit/test_benchmark_plans.py` | CI unit. Validates the benchmark plan templates and suite registry. Exercises deliberately broken plans and sample entries without models. |
| `tests/unit/test_benchmark_samples.py` | CI unit. Exercises local sample selection and the empty sample directory. |
| `tests/unit/test_check_doc_links.py` | CI unit |
| `tests/unit/test_cohere_engine.py` | CI unit with fake MLX inference |
| `tests/unit/test_cohere_output.py` | CI unit, model-free output and timestamp fault injection |
| `tests/unit/test_cohere_requests.py` | CI unit with fake worker transport and in-process HTTP |
| `tests/unit/test_config_factory.py` | CI unit |
| `tests/unit/test_deepgram.py` | CI unit |
| `tests/unit/test_diarization_metrics.py` | CI unit |
| `tests/unit/test_diarization_poc.py` | CI unit |
| `tests/unit/test_diarization_port.py` | CI unit |
| `tests/unit/test_diarization_registry.py` | CI unit |
| `tests/unit/test_dynamic_switching.py` | CI unit |
| `tests/unit/test_engine.py` | CI unit |
| `tests/unit/test_funasr_speaker_attribution.py` | CI unit |
| `tests/unit/test_funasr_cif_timestamps.py` | CI unit |
| `tests/unit/test_idle_offload.py` | CI unit |
| `tests/unit/test_latency_example.py` | CI unit. Checks audio preparation off the event loop, the dedicated server, worker identity, RSS sampling, timing bounds and the first request versus three repeats. |
| `tests/unit/test_local_examples.py` | CI unit. Uses fake speech and HTTP responses to check loopback, private output, model selection and subtitle export. |
| `tests/unit/test_longform_offline_tools.py` | CI unit |
| `tests/unit/test_longform_word_scoring.py` | CI unit |
| `tests/unit/test_meeting_examples.py` | CI unit. Checks reference digests, scoring, response replay, the MOSS duration limit and all six [benchmark tables](../../BENCHMARKS.md). |
| `tests/unit/test_mlx_engine.py` | CI unit |
| `tests/unit/test_mlx_output_cleanup.py` | CI unit |
| `tests/unit/test_mlx_qwen_forced_aligner.py` | CI unit |
| `tests/unit/test_mlx_sortformer_diarizer.py` | CI unit |
| `tests/unit/test_model_dependencies_doc.py` | CI unit. Compares the model dependency table with the registry and the models the upstream check covers. |
| `tests/unit/test_model_registry.py` | CI unit |
| `tests/unit/test_moss_engine.py` | CI unit. Stubs MLX generation and loading. Checks the pinned revision, English prompt, output validation, and worker alarm. |
| `tests/unit/test_moss_mandarin.py` | CI unit. Stubs MLX and generation. Uses WAV fixtures for silence, audibility and accurate cuts. Checks the tail confirmation, preserved output, cleanup, cache limit, ordering, deadline and the English path. |
| `tests/unit/test_openapi_descriptions.py` | CI unit |
| `tests/unit/test_phase3_evaluation.py` | CI unit. Exercises the historical benchmark harness with fake responses. |
| `tests/unit/test_pipeline_chunking.py` | CI unit |
| `tests/unit/test_pipeline_registry.py` | CI unit |
| `tests/unit/test_private_longform.py` | CI unit |
| `tests/unit/test_security.py` | CI unit |
| `tests/unit/test_segment_alignment.py` | CI unit |
| `tests/unit/test_service.py` | CI unit |
| `tests/unit/test_startup_model.py` | CI unit. Checks startup model selection and deprecation warnings in fresh processes with a fake service. |
| `tests/unit/test_text_meetings.py` | CI unit. Checks Qwen and Cohere text-only scoring, incompatible models and silent omissions in Cohere subtitles. |
| `tests/unit/test_tracked_audio.py` | CI unit. Checks the Git index for tracked audio files. |
| `tests/unit/test_upstream_ab.py` | CI unit. Uses fake upstream responses, temporary cache and clip fixtures, and a loopback listener on an injected ephemeral port. |
| `tests/unit/test_upstream_monthly.py` | CI unit. Uses fake commands and a temporary local Git origin to check export isolation, reports and issue handling. |
| `tests/unit/test_worker.py` | CI unit |
| `tests/unit/test_worker_session.py` | CI unit |
| `tests/unit/test_youtube_word_scoring.py` | CI unit |
| `tests/unit/test_upstream_surface.py` | CI unit by path, with one Mac-only case. It checks installed FunASR and MLX call signatures without inference. `test_mlx_call_signatures_from_source` reads the installed `mlx_audio` source with `ast` and binds the service's arguments, so Linux CI catches renamed symbols, moved re-exports and changed parameters without loading the native MLX library. `test_mlx_call_signatures` imports the real modules in a subprocess and skips unless the host is Darwin arm64. Run it on the owner's Mac for mlx-audio or mlx upgrades (SPEC-010 §5a). |
| `tests/integration/test_guard_cors.py` | CI integration. Uses in-process ASGI to check preflight on the production app. |
| `tests/unit/test_guard_model_alias.py` | CI unit. Requires a retirement error for the stored PureSubs alias `sensevoice-small`. |
| `tests/unit/test_graph_baseline.py` | CI unit. Uses a temporary source tree to check the static report's runtime dependencies, type-only edges, consumers and reachability. |

## Guard inventory

Each row names the enforcement site and pytest selectors that exercise it.
A selector without a parameter suffix selects every case of that test. **Yes**
means the cited run observed failure with the product edit and success after
restoration. **No** means the records have no demonstrated removal result for
the named behavior. Historical failures and faulted inputs are recorded
separately from guard removal.

### Guards and fitness rules

| Guard and location | Protecting pytest nodes | Fault injection |
| --- | --- | --- |
| Import directions and cycle rejection (`tach.toml:13-38`, `.github/workflows/ci.yml:41-42`) | `tests/unit/test_architecture_fitness.py::test_tach_architecture_boundaries` | No |
| Complexity, nesting, and suppression limits ([Ruff configuration](../../pyproject.toml) under `tool.ruff.lint`, including `mccabe`, `pylint` and `per-file-ignores`, and [architecture tests](../../tests/unit/test_architecture_fitness.py)) | `tests/unit/test_architecture_fitness.py::test_src_functions_max_nesting_depth`, `tests/unit/test_architecture_fitness.py::test_ruff_complexity_suppression_allowlist`, `tests/unit/test_architecture_fitness.py::test_max_block_depth_elif_vs_else_if` | No |
| Documented aliases, registered defaults, gated experiments, and transcription-only gateway jobs (`tests/unit/test_architecture_fitness.py:137-295,416`, `src/services/transcription.py`) | `tests/unit/test_architecture_fitness.py::test_models_md_documents_all_aliases`, `tests/unit/test_architecture_fitness.py::test_config_defaults_do_not_point_to_pipeline_profiles`, `tests/unit/test_architecture_fitness.py::test_pipeline_profiles_declare_requestable_explicitly`, `tests/unit/test_architecture_fitness.py::test_engine_adapters_and_diarization_are_gated`, `tests/unit/test_architecture_fitness.py::test_gateway_only_submits_transcription_jobs` | Yes for default model membership (Paraformer and Qwen ID changes, [round 2 G4](#round-2)). No for the other rules. |
| Retired Qwen–Sortformer profile and probe (`src/core/pipeline_registry.py:17-29`, `scripts/probe_qwen3_sortformer_longform.py:8-18`) | `tests/unit/test_pipeline_registry.py::test_should_reject_retired_qwen3_sortformer_profile`, `tests/unit/test_pipeline_registry.py::test_retired_probe_exits_before_reading_media_or_writing_output` | No |
| Retired Apple Speech HTTP entry and startup ID (`src/core/model_registry.py`, `src/api/routes.py`, `src/main.py`) | `tests/integration/test_request_execution.py::test_retired_models_cannot_interrupt_in_flight_paraformer`, `tests/integration/test_model_api.py::test_retired_model_id_fails_startup_before_constructing_service` | No for Apple Speech in isolation. |
| Retired SenseVoice alias and model ID (`src/core/model_registry.py`, `src/api/routes.py`, `src/main.py`) | `tests/unit/test_guard_model_alias.py::test_stored_sensevoice_alias_is_rejected_as_retired`, `tests/unit/test_model_registry.py::TestRuntimeContracts::test_retired_sensevoice_id_cannot_resolve_as_custom_funasr_model`, `tests/integration/test_request_execution.py::test_retired_models_cannot_interrupt_in_flight_paraformer`, `tests/integration/test_model_api.py::test_retired_model_id_fails_startup_before_constructing_service` | Yes. Removing both SenseVoice keys from `_RETIRED_MODELS` in the test process caused seven failures. The full ID reached a worker switch and returned HTTP 200. |
| Unregistered model paths rejected by default before admission (`src/api/routes.py`, `src/config.py`, `src/core/model_registry.py`) | `tests/integration/test_request_execution.py::test_custom_model_path_is_rejected_by_default_without_starting_a_worker`, `tests/integration/test_request_execution.py::test_registered_model_id_and_custom_startup_model_stay_requestable_by_default` | Yes. With the gate disabled, all four rejection cases failed (2026-12-10). |
| Explicit MOSS selection and pre-enqueue language, format, and duration limit (`src/main.py`, `src/services/execution.py`, `src/services/transcription.py`) | `tests/integration/test_model_api.py::test_moss_cannot_be_configured_as_startup_model`, `tests/integration/test_model_api.py::test_moss_api_preserves_speakers_and_rejects_passthrough_while_loaded`, `tests/integration/test_model_api.py::test_moss_capability_rejection_precedes_worker_start`, `tests/integration/test_request_execution.py::test_rejected_moss_requests_cannot_interrupt_in_flight_paraformer`, `tests/integration/test_request_execution.py::test_service_rejects_an_unknown_moss_format_before_starting_a_worker` | Yes. Removing each check caused its startup, HTTP or service tests to fail. |
| Passthrough recovery after a MOSS worker exits (`src/services/transcription.py`) | `tests/integration/test_request_execution.py::test_passthrough_starts_configured_model_after_moss_exit` | Yes. Before the fix, all four cases returned HTTP 400. |
| Explicit Cohere selection, pre-admission language validation, and passthrough recovery (`src/main.py`, `src/services/execution.py`, `src/services/transcription.py`) | `tests/unit/test_cohere_requests.py` | Yes. Removing the startup, explicit-selection, language, and exit-recovery guards caused 2, 3, 4, and 1 failures respectively. |
| Cohere word timestamp validation, subtitle completeness, and per-chunk repetition rejection (`src/adapters/cohere_output.py`, `src/core/mlx_engine.py`) | `tests/unit/test_cohere_output.py`, `tests/unit/test_cohere_engine.py` | Yes. Removing the timestamp, subtitle, and repetition guards caused 6, 2, and 1 failures respectively. |
| MOSS duration probe rejection before worker startup or switching (`src/services/execution.py`, `src/adapters/media_probe.py`) | `tests/integration/test_model_api.py::test_moss_probe_failure_returns_400_before_worker_start`, `tests/integration/test_request_execution.py::test_rejected_moss_requests_cannot_interrupt_in_flight_paraformer` | Yes. Before the fix, unreadable audio, `N/A` duration, and probe timeout returned HTTP 500. |
| Cancelled MOSS requests keep the upload until the probe finishes (`src/services/transcription.py`) | `tests/integration/test_request_execution.py::test_cancelled_moss_probe_finishes_before_upload_cleanup` | Yes. Replacing `finish_cleanup` with a bare await deleted the upload while the probe was blocked. Restoring the wrapper passed. |
| MOSS prompt, coverage, output completeness, and worker inference alarm (`src/core/mlx_engine.py`, `src/adapters/moss_output.py`, `src/workers/model_worker.py`) | `tests/unit/test_moss_engine.py::test_sends_the_benchmark_english_prompt`, `tests/unit/test_moss_engine.py::test_rejects_only_a_long_uncovered_tail`, `tests/unit/test_moss_engine.py::test_accepts_interior_silence`, `tests/unit/test_moss_engine.py::test_rejects_malformed_output_and_recovers_on_next_call`, `tests/unit/test_moss_engine.py::test_moss_deadline_terminates_only_its_subprocess`, `tests/unit/test_moss_engine.py::test_completed_moss_call_cancels_the_alarm` | Yes for prompt forwarding, raw text completeness, coverage, and alarm activation. |
| Mandarin MOSS duration, deadline, cache limit, ordering, tail decode and confirmation, and run log (`src/core/model_registry.py`, `src/core/mlx_engine.py`, `src/adapters/audio_chunking.py`, `src/adapters/moss_output.py`, `src/services/transcription.py`, `src/workers/model_worker.py`) | `tests/unit/test_moss_mandarin.py`, `tests/integration/test_model_api.py::test_mandarin_moss_duration_sets_the_worker_alarm` | Yes. The original limits caught 31 faults. The tail change was checked with 26 more, covering the audio level, the accurate cut, the length, start and end limits of the confirmation, its validation, a failed decode, damaged audio, the original result, and English. |
| English MOSS response bodies for every language alias and format (`src/core/mlx_engine.py`, `src/api/routes.py`) | `tests/integration/test_model_api.py::test_english_moss_bodies_for_every_alias_and_format` | No fault injection. The same tests pass on the code before Mandarin was added. |
| Maintained Markdown link validation (`scripts/check_doc_links.py:123-159,179-205`) | `tests/unit/test_check_doc_links.py::test_missing_target_is_reported_with_line`, `tests/unit/test_check_doc_links.py::test_absolute_and_file_links_fail_even_when_target_exists`, `tests/unit/test_check_doc_links.py::test_link_leaving_repository_fails`, `tests/unit/test_check_doc_links.py::test_repository_scan_uses_tracked_files_and_skips_archived_payloads` | No |
| File type and size preflight before submission (`src/api/upload_guard.py`, `src/api/routes.py:299-334`) | `tests/unit/test_security.py::TestFileSizeLimit::test_file_size_exceeds_limit`, `tests/unit/test_security.py::TestMIMETypeValidation::test_invalid_mime_type_returns_415`, `tests/integration/test_security_integration.py::TestEndToEndSecurityFlow::test_blocked_by_file_size_limit`, `tests/integration/test_api.py::test_upload_content_length_rejects_without_reading`, `tests/integration/test_api.py::test_upload_stream_limit_stops_reading_and_closes_spool`, `tests/integration/test_api.py::test_upload_rejects_disallowed_origin_before_reading` | Yes for Content-Length and streamed bytes (`src/api/upload_guard.py`); the handler check remains a backstop. |
| Browser origin filtering (`src/config.py:65-66`, `src/main.py:123-135`) | `tests/integration/test_security_integration.py::TestCORSConfiguration::test_cors_blocks_external_origin_by_default` uses a test app. `tests/integration/test_guard_cors.py::test_production_app_allows_configured_cors_preflight` covers production middleware registration. | Yes for production registration ([round 2 G3](#round-2)). The original suite passed with the middleware removed. The new CORS guard failed with HTTP 405. |
| Owner review and offline acceptance (`.github/CODEOWNERS`, `AGENTS.md`, Offline test-only acceptance, `docs/agents/impact-radius.md:244-275`) | None recorded. Ownership and review are repository policy. The test minimum is prose. | No |
| Live-service TCP guard before A/B cache access (`scripts/upstream_ab.py`, `run_ab`) | `tests/unit/test_upstream_ab.py::test_ab_refuses_listening_service_before_accessing_cache` | Yes. Removing the preflight reached the cache access sentinel ([upstream A/B](#upstream-ab)). |
| Installed upstream API call shapes (`FunASREngine.load` and `FunASREngine.transcribe_file` in `src/core/funasr_engine.py`, `src/core/mlx_engine.py:172-173,238-245,292-301`, `src/core/mlx_qwen_forced_aligner.py:23-25,61-65`, `src/core/mlx_sortformer_diarizer.py:24-26,55-61`) | `tests/unit/test_upstream_surface.py::test_funasr_automodel_call_signatures`, `tests/unit/test_upstream_surface.py::test_seaco_timestamp_call_signature`, `tests/unit/test_upstream_surface.py::test_mlx_call_signatures_from_source`, `tests/unit/test_upstream_surface.py::test_mlx_call_signatures` (Mac only) | Yes for the source check on Linux: renaming `output_path`, renaming `mlx_audio.stt.utils.load`, and renaming the Sortformer `merge_gap` keyword each failed it ([round 2 B](#round-2)). |
| Qwen3-ASR language codes and names match the installed mlx-audio table, and unsupported values fail before worker startup (`src/core/model_registry.py`, `src/services/execution.py`) | `tests/unit/test_upstream_surface.py::test_qwen_language_codes_match_installed_mlx_audio` (AST only), `tests/unit/test_model_registry.py::test_qwen_rejects_unsupported_language`, `tests/integration/test_request_execution.py::test_qwen_language_is_rejected_before_startup_or_enqueue` | Yes. Removing `tl` from the registry failed the drift check. Bypassing admission validation let `uk` reach the fake worker and return HTTP 200, failing the HTTP test. |

### Paid call counts

| Guard and location | Protecting pytest nodes | Fault injection |
| --- | --- | --- |
| Default-off Deepgram opt-in and server-side key before paid upload (`src/config.py:130-133`, `src/services/remote_session.py:21-31,47-50`) | `tests/unit/test_deepgram.py::test_disabled_and_key_only_discovery_fail_without_network`, `tests/unit/test_deepgram.py::test_missing_key_is_actionable_without_network` | Yes for the shared upload gate ([round 1 F1](#round-1)). Both faults reached the mock upload handler. No for the separate discovery path. |
| Explicit Deepgram selection at request time (`src/main.py:61-83`, `src/services/transcription.py:61-63,133-148`) | `tests/unit/test_deepgram.py::test_main_lifespan_rejects_cloud_startup_without_starting_service`, `tests/unit/test_deepgram.py::test_cloud_completion_does_not_change_passthrough` | No |
| Deepgram language, format, size, and nonempty supported audio preflight (`src/services/remote_session.py:47-58`) | `tests/unit/test_deepgram.py::test_unsupported_language_never_sends`, `tests/unit/test_deepgram.py::test_preflight_limits` | No |
| Single POST, redirects disabled, and no automatic retry (`src/adapters/deepgram_http.py:41-59,84-91`) | `tests/unit/test_deepgram.py::test_http_contract_and_local_selection_are_preserved`, `tests/unit/test_deepgram.py::test_provider_failures_are_sanitized_and_never_retried`, `tests/unit/test_deepgram.py::test_transport_errors_report_unknown_without_resending` | No |
| One active upload, shared capacity, and absolute deadline (`src/services/remote_session.py:35-40,60-86`, `src/services/transcription.py:138-158`) | `tests/unit/test_deepgram.py::test_shared_capacity_includes_native_startup_and_cloud_waiters`, `tests/unit/test_deepgram.py::test_queue_deadline_sends_nothing_and_active_timeout_is_unknown`, `tests/unit/test_deepgram.py::test_serial_cloud_capacity_and_queued_cancel_never_uploads`, `tests/unit/test_deepgram.py::test_expired_admission_deadline_never_calls_provider` | No |

### Do not return success on failure

| Guard and location | Protecting pytest nodes | Fault injection |
| --- | --- | --- |
| Transcription error kinds, HTTP mapping, and fallback for unknown worker kinds (`src/api/routes.py`, `src/services/worker_session.py`, `src/workers/model_worker.py`) | `tests/integration/test_model_api.py::test_error_responses_cover_every_kind`, `tests/integration/test_model_api.py::test_transcription_errors_have_bounded_http_responses`, `tests/integration/test_request_execution.py::test_queue_full_returns_retry_after`, `tests/integration/test_request_execution.py::test_unclassified_worker_error_is_sanitized`, `tests/unit/test_worker.py::TestRunWorker::test_puts_error_on_transcription_failure` | Yes (issue #162). Removing queue-full `Retry-After`, sending class names, and classifying unknown kinds as input errors caused 1, 4, and 1 failures respectively. |
| Capability checks before worker use, including passthrough selection (`src/services/execution.py`, `src/services/transcription.py`) | `tests/integration/test_api.py::test_srt_without_timestamp_returns_400`, `tests/integration/test_api.py::test_with_timestamp_without_capability_returns_400`, `tests/integration/test_request_execution.py::test_new_model_without_timestamps_rejects_before_inference`, `tests/integration/test_request_execution.py::test_explicit_invalid_request_never_waits_for_worker` | Yes for SRT and explicit timestamps ([round 2 G1](#round-2)). Eight cases failed. |
| Timed output admission for custom paths (`src/core/model_registry.py`, `src/services/execution.py`) | `tests/integration/test_request_execution.py::test_custom_model_family_accepts_timed_output`, `tests/integration/test_request_execution.py::test_custom_model_without_timestamps_rejects_srt_before_startup` | Before family resolution, all six accepted cases returned HTTP 400. |
| Candidate speaker labels required for diarizing aliases (`scripts/upstream_ab.py`, `inspect_structure`) | `tests/unit/test_upstream_ab.py::test_missing_candidate_speaker_fails` | Yes. Removing the missing-speaker check returned REVIEW instead of FAIL ([upstream A/B](#upstream-ab)). |
| Deepgram body bounds and response validation (`src/adapters/deepgram_http.py:60-75`, `src/adapters/deepgram_output.py:22-55,91-108`) | `tests/unit/test_deepgram.py::test_bad_http_output_is_bounded_and_sanitized`, `tests/unit/test_deepgram.py::test_malformed_utterances_fail_closed`, `tests/unit/test_deepgram.py::test_missing_word_fields_fail_closed`, `tests/unit/test_deepgram.py::test_mixed_utterances_still_require_valid_headers_and_bounds` | No |

### Source and API faithfulness

| Guard and location | Protecting pytest nodes | Fault injection |
| --- | --- | --- |
| Active alias to model ID mapping (`src/core/model_registry.py`) | `tests/unit/test_architecture_fitness.py::test_config_defaults_do_not_point_to_pipeline_profiles`, `tests/unit/test_model_registry.py::TestLookup::test_should_resolve_registered_model_id_to_same_spec_as_alias`, `tests/unit/test_model_registry.py::TestAliasFor::test_should_return_alias_for_registered_model_id` | Yes for Paraformer and Qwen ID changes ([round 2 G4](#round-2)). |
| Registered capabilities, family precedence, and all-false fallback (`capabilities_for` in `src/core/model_registry.py`) | `tests/unit/test_model_registry.py::TestCapabilities` | Yes. Trying the family first failed two cases, the shortest prefix one, and a default with timestamps 17. |
| PureSubs request and discovery contract, including MIME, format, and health response (`src/api/routes.py:299-358,456-507`, `src/main.py:161-167`) | `tests/integration/test_api.py::test_health_check`, `tests/integration/test_api.py::test_response_format_verbose_json`, `tests/integration/test_api.py::test_get_current_model`, `tests/integration/test_model_api.py::test_should_return_model_list_on_get_models` | No |
| Executed model identity and normalized payload (`src/services/execution.py:20-42`, `src/services/transcription.py:208-227,300-324`, `src/api/routes.py:355-440`) | `tests/integration/test_request_execution.py::test_response_reports_the_model_selected_after_switch`, `tests/integration/test_request_execution.py::test_completion_identity_survives_a_later_runtime_change`, `tests/integration/test_model_api.py::test_should_preserve_empty_segments_for_json_response`, `tests/integration/test_model_api.py::test_should_preserve_detected_language_when_request_uses_auto` | Yes for stale model selection when admission loses the shared lock ([round 2 G2](#round-2)). No for payload normalization in isolation. |
| FunASR speaker attribution and text rendering (`src/core/funasr_engine.py`) | `tests/unit/test_funasr_speaker_attribution.py::test_engine_import_keeps_upstream_distribute_spk_bindings`, `tests/unit/test_funasr_speaker_attribution.py::test_sentence_goes_to_speaker_with_largest_total_overlap`, `tests/unit/test_engine.py::TestFunASREngine::test_transcribe_success_txt` | No |
| SRT document and time format (`src/core/base_engine.py`) | `tests/unit/test_render_srt.py::test_document`, `tests/unit/test_render_srt.py::test_time_text`, `tests/unit/test_render_srt.py::test_unrepresentable_time_is_rejected` | Yes (2026-12-29). Removing the negative clamp, the rounding, the time check, the single final newline or the blank-line filter each failed at least one of them. |
| Script-aware transcript joins (`src/adapters/text.py`) | `tests/unit/test_adapters.py::test_join_transcript_texts` | Yes for the joins. Never adding a space failed 27 tests, requiring Han or kana on only one side failed 15, and removing the punctuation rule failed 6. |
| SEACO CIF token timestamps and upstream binding after engine import | `tests/unit/test_funasr_cif_timestamps.py::test_single_frame_double_fire_keeps_token_with_segment_timestamp` | Yes. FunASR 1.4.19 returned zero timestamps for the six-frame trace. The same test passed on 1.4.29. See the [upgrade evidence](../2026-12-06-funasr-1429-upgrade.md#cif-timestamp-fix). |
| MLX language detection and long-audio merge (`src/core/mlx_engine.py`) | `tests/unit/test_mlx_engine.py::TestMlxLanguageNormalization::test_should_map_auto_to_none_for_qwen3_asr`, `tests/unit/test_mlx_engine.py::TestMlxAudioEngine::test_transcribe_should_keep_speech_after_empty_first_chunk`, `tests/unit/test_mlx_engine.py::TestMlxAudioEngine::test_merge_json_results_should_advance_offset_when_last_segment_has_no_end`, `tests/unit/test_mlx_engine.py::TestMlxAudioEngine::test_transcribe_joins_qwen_chunks_by_boundary_script`, `tests/unit/test_mlx_engine.py::TestMlxAudioEngine::test_transcribe_preserves_single_chunk_json_text`, `tests/e2e/test_qwen_auto_language.py::test_qwen_auto_should_transcribe_speech_after_silent_first_chunk` | Yes for the chunk join. Restoring the space join failed one test for txt and one for JSON. No for language detection and timestamps. |
| Speaker runs and output rendering for Deepgram (`src/adapters/deepgram_output.py:42-87`, `src/services/remote_session.py:104-118`) | `tests/unit/test_deepgram.py::test_mixed_utterance_preserves_every_word_and_contiguous_run`, `tests/unit/test_deepgram.py::test_mixed_runs_render_through_gateway_with_sequential_ids` | No |
| Retained experimental timing, alignment quality, and overlap validation (`src/core/alignment_port.py:12-20`, `src/core/diarization_port.py:11-15`, `src/adapters/segment_alignment.py:6-30`, `src/adapters/pipeline_chunking.py:15-47,199-218`) | `tests/unit/test_segment_alignment.py::test_should_reject_invalid_segment_interval`, `tests/unit/test_pipeline_chunking.py::test_offset_words_should_apply_chunk_start_and_drop_overlap_duplicates`, `tests/unit/test_pipeline_chunking.py::test_validate_aligned_word_quality_should_reject_tail_timestamp_collapse`, `tests/unit/test_diarization_port.py::test_speaker_turn_rejects_invalid_interval`, `tests/unit/test_mlx_qwen_forced_aligner.py::test_aligned_word_should_reject_negative_start`, `tests/unit/test_mlx_sortformer_diarizer.py::test_diarize_file_should_raise_when_runtime_segment_shape_is_invalid` | No |

### Redaction

| Guard and location | Protecting pytest nodes | Fault injection |
| --- | --- | --- |
| Sanitized Deepgram failures and UUID-only correlation (`src/adapters/deepgram_http.py:22-26,41-51,62-91`) | `tests/unit/test_deepgram.py::test_provider_failures_are_sanitized_and_never_retried`, `tests/unit/test_deepgram.py::test_bad_http_output_is_bounded_and_sanitized`, `tests/unit/test_deepgram.py::test_only_uuid_request_evidence_is_logged` | No |
| HTTP error sanitization and request correlation (`src/api/routes.py:442-453`, `src/main.py:138-153`) | `tests/unit/test_security.py::TestErrorMessageSanitization::test_runtime_error_does_not_leak_details`, `tests/unit/test_security.py::TestErrorMessageSanitization::test_generic_exception_does_not_leak_stack_trace`, `tests/unit/test_security.py::TestErrorMessageSanitization::test_queue_full_error_preserves_specific_message`, `tests/integration/test_security_integration.py::TestRequestTracking::test_request_id_in_response_header` (test middleware) | No. Server logs can include filenames and exception details. |
| Opt-in rotating logs with owner-only files and separate parent and worker destinations (`src/config.py`, `src/main.py`, `src/workers/model_worker.py`) | `tests/integration/test_logging.py` and `tests/unit/test_audio_chunking.py::TestNormalization::test_normalization_classifies_ffmpeg_failure` for the logging of ffmpeg diagnostics. | Yes. Removing the Uvicorn file handler or the forced worker configuration failed the respective capture tests. Setting file mode to `0644` failed the rotation test. Both processes are tested with unopenable targets, and the pre-change ffmpeg tests captured no warning. |

### Local data, model files, and caches

| Guard and location | Protecting pytest nodes | Fault injection |
| --- | --- | --- |
| Request-owned upload directory and cleanup on every exit (`src/services/transcription.py`) | `tests/unit/test_service.py::test_submit_delivers_result_and_cleans_upload`, `tests/unit/test_service.py::test_worker_error_handling_and_upload_cleanup`, `tests/unit/test_service.py::test_cancelled_submission_cleans_upload_and_allows_next_request` | Yes for resident directory removal ([round 1 F2](#round-1)). Six cases left the upload directory behind. |
| Remote upload teardown before deleting its input (`src/services/remote_session.py:63-71,88-101`, `src/services/transcription.py:167-189`) | `tests/unit/test_deepgram.py::test_cancellation_and_shutdown_await_provider_close_before_upload_cleanup`, `tests/unit/test_deepgram.py::test_actual_client_disposal_survives_simultaneous_cancel_and_shutdown` | No |
| MLX export isolation and cleanup of request-owned scratch files (`src/core/mlx_engine.py`, `src/adapters/audio_chunking.py:394-408`) | `tests/unit/test_mlx_output_cleanup.py::test_request_owned_exports_are_cleaned_without_touching_cwd`, `tests/e2e/test_qwen_auto_language.py::test_qwen_auto_should_transcribe_speech_after_silent_first_chunk` | Yes for the generic MLX destination ([round 1 F4](#round-1)). All eight cases failed on the export path. No for chunk deletion in isolation. |
| Forward the Qwen3-ASR revision to the MLX loader (`src/core/model_registry.py`, `src/core/mlx_engine.py`) | `tests/unit/test_mlx_engine.py::TestMlxAudioEngine::test_loads_the_cached_qwen3_asr_checkpoint` | Yes. Removing revision forwarding failed the Qwen3-ASR check. The test uses the registry constant as its expectation. |
| FunASR load options and idempotency (`FunASREngine.load` in `src/core/funasr_engine.py`) | `tests/unit/test_engine.py::TestFunASRSpeakerModel::test_custom_model_loads_without_speaker_model`, `tests/unit/test_engine.py::TestFunASRSpeakerModel::test_paraformer_load_with_spk_model`, `tests/unit/test_engine.py::TestFunASREngine::test_load_model`, `tests/unit/test_engine.py::TestFunASREngine::test_load_model_idempotency` | Yes for the speaker model. Forcing it on failed one test and forcing it off failed three. No for the other options. Loading missing weights can still fetch them. |
| Cache retention and standalone Apple Speech asset reservations (`apple-speech-worker/Sources/AppleSpeechWorkerCore/LiveAppleSpeechRuntime.swift:35-74`) | No pytest nodes for cache retention or live reservations. The Swift executable uses a fake runtime for preparation and queries live capabilities. | No |
| Experiment evidence preservation and offline child configuration (`benchmarks/diarization_poc.py:158-179,398-409`, `benchmarks/prepare_diarization_poc.py:25-43,72-85`) | `tests/unit/test_diarization_poc.py::test_existing_evidence_is_never_overwritten`, `tests/unit/test_diarization_poc.py::test_non_json_output_cannot_overwrite_an_existing_file`, `tests/unit/test_diarization_poc.py::test_worker_preserves_completed_inference_when_scoring_fails`. Direct coverage of the preparation script's overwrite checks and child offline flags is unconfirmed. | No |

### Admission, worker lifecycle, and IPC

| Guard and location | Protecting pytest nodes | Fault injection |
| --- | --- | --- |
| Shared queue bounds (`src/services/transcription.py`) | `tests/reliability/test_concurrency.py::test_queue_backpressure`, `tests/reliability/test_concurrency.py::test_worker_recovery_after_multiple_job_errors` | No |
| Shared admission lock and stopping rechecks across model switch and shutdown (`src/services/transcription.py`, `src/services/worker_session.py:179-190`) | `tests/unit/test_service.py::test_stop_owns_entire_model_switch_including_close_start_gap`, `tests/unit/test_service.py::test_same_turn_switch_and_stop_never_admit_a_replacement_after_stop`, `tests/integration/test_request_execution.py::test_response_reports_the_model_selected_after_switch` | Yes for replacing the shared admission lock ([round 2 G2](#round-2)). Eight cases failed. SPEC-016 records the earlier close/start failure (`docs/_archive/SPEC-016-runtime-module-deepening.md:306-314`). No for the shield and stopping rechecks in isolation. |
| Dispose before replacement and retain ownership on failed close (`src/services/worker_session.py:54-68,86-106`) | `tests/unit/test_worker_session.py::test_failed_disposal_blocks_replacement_until_retry_succeeds`, `tests/unit/test_worker_session.py::test_cancelled_shutdown_waits_for_disposal_before_replacement`, `tests/unit/test_dynamic_switching.py::test_switch_reaps_old_worker_and_fails_old_jobs_before_new_admission` | Yes for retaining the transport on failed close ([round 1 F3](#round-1)). No for cancelling disposal in isolation. |
| Startup handshake, result validation, and unique in-flight IDs (`src/services/worker_session.py:70-84,108-176`) | `tests/unit/test_worker_session.py::test_startup_message_failure_disposes_and_allows_retry`, `tests/unit/test_worker_session.py::test_incomplete_startup_reclaims_transport`, `tests/unit/test_worker_session.py::test_completion_types_and_capacity_release`, `tests/unit/test_worker_session.py::test_cancel_releases_slot_and_duplicate_does_not_replace_original` | No |
| Owned receiver thread, EOF, ordered delivery, and process and thread cleanup (`src/workers/transport.py:85-157`, `src/services/worker_session.py:124-144`) | `tests/unit/test_worker_session.py::test_process_transport_checks_liveness_after_each_timed_join`, `tests/reliability/test_worker_session_process.py::test_real_process_and_feeder_reclamation` | No removal result. The probe injects partial IPC frames. SPEC-016 records the earlier blocking failure (`docs/_archive/SPEC-016-runtime-module-deepening.md:314-337`). |
| SIGALRM exit classification and FIFO deadline attribution (`src/workers/transport.py`, `src/services/worker_session.py`) | `tests/unit/test_worker_session.py::test_alarm_follows_sent_jobs_after_completion_or_cancellation`, `tests/unit/test_worker_session.py::test_channel_eof_waits_for_exit_status_after_delivering_frames`, `tests/reliability/test_worker_session_process.py::test_real_process_deadline_and_replacement`, `tests/integration/test_request_execution.py::test_moss_deadline_returns_504_and_queued_jobs_return_503` | Yes. Four mutations in #163 failed six cases in total: waiter order, treating every failure as SIGALRM, skipping the exit-code wait, and giving every pending job 504. |
| Idle exit and fresh worker recovery (`src/workers/model_worker.py`, `src/services/worker_session.py:124-144`) | `tests/unit/test_worker.py::TestRunWorker::test_idle_exit_when_timeout_reached`, `tests/unit/test_idle_offload.py::test_exit_fails_pending_and_next_request_spawns_fresh_worker` | No |
| Standalone Apple Speech CLI results-task cancellation (`apple-speech-worker/Sources/AppleSpeechWorkerCore/LiveAppleSpeechRuntime.swift:83-99`) | `tests/unit/test_apple_speech_worker_source_contracts.py::test_live_runtime_cancels_results_task_on_early_exit` | No. The check reads Swift source. |
| Experiment process ownership and memory budget (`benchmarks/diarization_poc.py:78-121,131-140,166-228`) | `tests/unit/test_diarization_poc.py::test_production_inference_prevents_starting_a_model`, `tests/unit/test_diarization_poc.py::test_memory_reserve_drop_stops_only_owned_group_and_retains_diagnostics`, `tests/unit/test_diarization_poc.py::test_mlx_guard_terminates_owned_child_when_allocations_exceed_budget`, `tests/unit/test_diarization_poc.py::test_sigterm_reaps_detached_worker_even_during_spawn` | No |

## Evidence records

### Public examples · December 26, 2026

On `473a663`, 82 example tests passed on Python 3.12.15, then passed again
after 46 isolated fault injections. Each injection changed one guard or
calculation and caused the selected test to fail. All edits were confined to
a temporary copy. The local `final-faults.log` records each mutation and
test ID. These checks exercise the clients and reporting code with fakes.
See the [gateway measurements](../../BENCHMARKS.md) for actual inference.

| Example modules | Faults detected | Examples of tested failures |
| --- | ---: | --- |
| `gateway.py`, `demo.py` | 10 | Default service port accepted, queue check missing, wrong model accepted, requested English subtitles missing |
| `latency.py` | 5 | Other server allowed, worker changed, first load counted as warm |
| `corpus.py`, `meetings.py`, `meeting_metrics.py` | 12 | Input digest ignored, mid-turn cut allowed, MOSS duration cap relaxed, text-only output scored as diarized |
| `report.py` | 12 | Invalid duration, wrong input, inconsistent reference count, incorrect median or RTF |
| `subtitle_check.py` | 7 | Invalid cue counted, transcript compared only with timed words, changed repeat missed |

### Earlier inventory

The review bundle dated 2026-11-29 holds the raw evidence outside this
repository. Use the filenames and sections below to find commands, full node
IDs, and results.

### Round 1

- `local-asr-governance-2026-11-29/test-and-guard-inventory.md`,
  “Fault-injection results” and “Exact commands and failures.” F1–F5 had 18
  passing cases on the base, 18 expected failures with the faults, and 18
  passing cases after restoration.

### Round 2

- `local-asr-impl-2026-11-29/G-evidence.md`, “Fault injection.” G1–G5 cover
  timestamps, admission locking, production CORS wiring, three stored model
  IDs, and the SEACO patch installer retired with FunASR 1.4.29.
- `local-asr-impl-2026-11-29/B-evidence.md`, “Fault injection” and “Linux x86_64
  CI import risk.” Removing the SEACO assignment failed the binding check.
  The MLX failure recorded there came from a sandbox without Metal access;
  the same test passes on the owner's Mac. On Linux the native import fails
  (`libmlx.so` missing), so the PR that added the inventory also added the
  source-level check. Its three upstream mutations are recorded in the PR
  description.
- `local-asr-impl-2026-11-29/C-evidence.md`, “Five-module isolation audit” and
  “Post-edit validation.” Records the amended CI command and the local run.
  `I-evidence.md` in the same directory records the graph fixture and its
  report checks.

### Upstream A/B

- Use the [model and runtime A/B procedure](model-ab-evaluation.md) to plan,
  score, and record model comparisons.
- `local-asr-upstream-ab-2026-11-30/CODEX-NOTES.md`, “Fault injection,”
  lists each guard mutation, test failure and restored result.

## Flake ledger

The owner creates and pins one GitHub issue for the ledger ([TBD](#flake-ledger)).
Log every CI failure unrelated to the PR as one row. On the second occurrence
of the same test node ID, open a dedicated issue and link both ledger rows to
it. There is no pause threshold yet.

| Date (YYYY-MM-DD) | Pytest node ID | Run URL | Runner |
| --- | --- | --- | --- |
| YYYY-MM-DD | `tests/path/test_module.py::test_case[param]` | GitHub Actions run link | Runner label and OS |

## Review checklist

- Register every new test file in this inventory in the same PR. Give its
  lane or record why it stays manual and what would let it move to CI. This
  is a review checklist item with no script enforcement yet.
