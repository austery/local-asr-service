# Test inventory

Use the [impact radius map](impact-radius.md) to select acceptance checks for a
change. This inventory records which tests run, which behavior they protect,
and where guard removal has been tested.

## Test lanes

GitHub Actions runs the `validate` job on `ubuntu-latest` with Python 3.11 and
ffmpeg on pushes to `main` and pull requests targeting any branch
(`.github/workflows/ci.yml:3-23,32-36`). The pytest step selects by path
(`.github/workflows/ci.yml:47-48`). That step runs:

```sh
uv run pytest tests/unit tests/reliability/test_worker_session_process.py tests/integration tests/reliability/test_concurrency.py
```

| Lane | Selection and evidence | Who runs it and when |
| --- | --- | --- |
| **CI unit** | `tests/unit` in the workflow command. The local command is `uv run python -m pytest tests/unit` (`README.md:284-290`). Keep unit tests model-free and retain the documented minimum (`AGENTS.md`, Verification). | GitHub Actions on those events. The author runs it locally before requesting review. |
| **CI worker lifetime** | `tests/reliability/test_worker_session_process.py` in the workflow command. The local command is `uv run python -m pytest tests/reliability/test_worker_session_process.py`. Each case launches a probe with a fake worker and a 15-second outer watchdog (`tests/reliability/test_worker_session_process.py:9-22`, `tests/helpers/session_worker.py:1-13`). | GitHub Actions on those events. The author runs it for worker, shutdown, and process transport changes and when the offline test-only policy applies. |
| **CI integration** | `tests/integration` and `tests/reliability/test_concurrency.py` in the workflow command. The local command is `uv run python -m pytest tests/integration tests/reliability/test_concurrency.py`. The HTTP tests use in-process clients and mock services or worker transports. The concurrency tests use the fake worker harness (`tests/integration/test_api.py:52-73`, `tests/integration/test_request_execution.py:33-101`, `tests/reliability/test_concurrency.py:9-51`). | GitHub Actions on those events. The author runs affected modules locally for HTTP, request admission, or concurrency changes. |
| **Manual real-model** | `uv run python -m pytest tests/e2e` or `uv run python -m pytest -m e2e` (`README.md:284-290`, `pyproject.toml:126-130`). The workflow has no selector for these tests (`.github/workflows/ci.yml:47-48`). | The author runs applicable checks on an isolated model-capable host for model execution changes, using the acceptance scope in `AGENTS.md` and the impact radius map. The owner reviews the required real-run evidence. |
| **Manual Swift** | `swift run --package-path apple-speech-worker apple-speech-worker-contract-tests` (`apple-speech-worker/Package.swift:7-16,24-27`, `docs/_archive/SPEC-014-Apple-SpeechAnalyzer-Integration.md:572`). The executable checks CLI contracts with a fake runtime and queries live framework capabilities (`apple-speech-worker/Sources/AppleSpeechWorkerContractTests/main.swift:15-30,64-74`). CI has no Swift step (`.github/workflows/ci.yml:16-48`). | The author runs it on macOS 26 or later for Apple Speech sidecar contract or runtime changes. A CI lane would require a compatible macOS runner with the Speech framework and approval for the workflow change. |

Plain `uv run python -m pytest` discovers all Python lanes, including real-model
E2E. The `e2e` marker identifies both real-model modules. No `conftest.py` selects a
lane. The only explicit skip is the Mac-only MLX runtime check in
`tests/unit/test_upstream_surface.py`, described below.
For eligible offline test-only changes, run affected modules and all CI
commands. The author and an independent reviewer check eligibility on the exact
base and head. See [AGENTS.md](../../AGENTS.md#offline-test-only-acceptance).

## Pytest modules

The suite has 47 modules. Four were added with this inventory: the upstream
surface canary, two guards, and the graph report test. The four integration
modules and the concurrency module were manual until the same change moved
them into CI. They were audited first: each uses fakes or in-process clients,
loads no model and needs no network. See [Evidence records](#evidence-records).

| Module | Lane or reason for manual execution |
| --- | --- |
| `tests/e2e/test_full_flow.py` | Manual real-model. Starts the unmocked app and runs real inference on a generated WAV. A first load can fetch weights. Move to CI only with an approved isolated runner that has the required weights and a suitable runtime budget. See `tests/e2e/test_full_flow.py:10-36` and `docs/_archive/SPEC-004-Testing-Strategy.md:33-37`. |
| `tests/e2e/test_qwen_auto_language.py` | Manual real-model. Requires Apple Silicon, cached Qwen3-ASR weights, and the English audio fixture. Move to CI only with an approved isolated Apple Silicon runner, the weights and fixture, and a runtime budget for long-audio inference. See `tests/e2e/test_qwen_auto_language.py:1-5,15-41` and `tests/fixtures/README.md:23-31`. |
| `tests/integration/test_api.py` | CI integration (C) |
| `tests/integration/test_model_api.py` | CI integration (C) |
| `tests/integration/test_request_execution.py` | CI integration (C) |
| `tests/integration/test_security_integration.py` | CI integration (C) |
| `tests/reliability/test_concurrency.py` | CI integration (C) |
| `tests/reliability/test_worker_session_process.py` | CI worker lifetime |
| `tests/unit/test_adapters.py` | CI unit |
| `tests/unit/test_apple_speech_engine.py` | CI unit |
| `tests/unit/test_apple_speech_worker_client.py` | CI unit |
| `tests/unit/test_apple_speech_worker_source_contracts.py` | CI unit |
| `tests/unit/test_architecture_fitness.py` | CI unit |
| `tests/unit/test_audio_chunking.py` | CI unit |
| `tests/unit/test_check_doc_links.py` | CI unit |
| `tests/unit/test_config_factory.py` | CI unit |
| `tests/unit/test_deepgram.py` | CI unit |
| `tests/unit/test_diarization_metrics.py` | CI unit |
| `tests/unit/test_diarization_poc.py` | CI unit |
| `tests/unit/test_diarization_port.py` | CI unit |
| `tests/unit/test_diarization_registry.py` | CI unit |
| `tests/unit/test_dynamic_switching.py` | CI unit |
| `tests/unit/test_engine.py` | CI unit |
| `tests/unit/test_funasr_speaker_attribution.py` | CI unit |
| `tests/unit/test_funasr_timestamp_patch.py` | CI unit |
| `tests/unit/test_idle_offload.py` | CI unit |
| `tests/unit/test_mlx_engine.py` | CI unit |
| `tests/unit/test_mlx_output_cleanup.py` | CI unit |
| `tests/unit/test_mlx_qwen_forced_aligner.py` | CI unit |
| `tests/unit/test_mlx_sortformer_diarizer.py` | CI unit |
| `tests/unit/test_model_registry.py` | CI unit |
| `tests/unit/test_moss_engine.py` | CI unit |
| `tests/unit/test_openapi_descriptions.py` | CI unit |
| `tests/unit/test_phase3_evaluation.py` | CI unit |
| `tests/unit/test_pipeline_chunking.py` | CI unit |
| `tests/unit/test_pipeline_registry.py` | CI unit |
| `tests/unit/test_security.py` | CI unit |
| `tests/unit/test_segment_alignment.py` | CI unit |
| `tests/unit/test_service.py` | CI unit |
| `tests/unit/test_service_apple_speech.py` | CI unit |
| `tests/unit/test_upstream_ab.py` | CI unit. Uses fake upstream responses, temporary cache and clip fixtures, and a loopback listener on an injected ephemeral port. |
| `tests/unit/test_worker.py` | CI unit |
| `tests/unit/test_worker_session.py` | CI unit |
| `tests/unit/test_upstream_surface.py` | CI unit by path, with one Mac-only case. It checks installed FunASR and MLX call signatures without inference. `test_mlx_call_signatures_from_source` reads the installed `mlx_audio` source with `ast` and binds the service's arguments, so Linux CI catches renamed symbols, moved re-exports and changed parameters without loading the native MLX library. `test_mlx_call_signatures` imports the real modules in a subprocess and skips unless the host is Darwin arm64. Run it on the owner's Mac for mlx-audio or mlx upgrades (SPEC-010 §5a). |
| `tests/integration/test_guard_cors.py` | CI integration. Uses in-process ASGI to check preflight on the production app. |
| `tests/unit/test_guard_model_alias.py` | CI unit. Pins the model ID for the stored `sensevoice-small` alias. |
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
| Complexity, nesting, and suppression limits (`pyproject.toml:61-67,72-106`, `tests/unit/test_architecture_fitness.py:317-374`) | `tests/unit/test_architecture_fitness.py::test_src_functions_max_nesting_depth`, `tests/unit/test_architecture_fitness.py::test_ruff_complexity_suppression_allowlist`, `tests/unit/test_architecture_fitness.py::test_max_block_depth_elif_vs_else_if` | No |
| Documented aliases, registered defaults, gated experiments, and transcription-only gateway jobs (`tests/unit/test_architecture_fitness.py:137-295,416`, `src/services/transcription.py:290-297`) | `tests/unit/test_architecture_fitness.py::test_models_md_documents_all_aliases`, `tests/unit/test_architecture_fitness.py::test_config_defaults_do_not_point_to_pipeline_profiles`, `tests/unit/test_architecture_fitness.py::test_pipeline_profiles_declare_requestable_explicitly`, `tests/unit/test_architecture_fitness.py::test_engine_adapters_and_diarization_are_gated`, `tests/unit/test_architecture_fitness.py::test_gateway_only_submits_transcription_jobs` | Yes for default model membership (Paraformer and Qwen ID changes, [round 2 G4](#round-2)). No for the other rules. |
| Retired Qwen–Sortformer profile and probe (`src/core/pipeline_registry.py:17-29`, `scripts/probe_qwen3_sortformer_longform.py:8-18`) | `tests/unit/test_pipeline_registry.py::test_should_reject_retired_qwen3_sortformer_profile`, `tests/unit/test_pipeline_registry.py::test_retired_probe_exits_before_reading_media_or_writing_output` | No |
| Maintained Markdown link validation (`scripts/check_doc_links.py:123-159,179-205`) | `tests/unit/test_check_doc_links.py::test_missing_target_is_reported_with_line`, `tests/unit/test_check_doc_links.py::test_absolute_and_file_links_fail_even_when_target_exists`, `tests/unit/test_check_doc_links.py::test_link_leaving_repository_fails`, `tests/unit/test_check_doc_links.py::test_repository_scan_uses_tracked_files_and_skips_archived_payloads` | No |
| File type and size preflight before submission (`src/api/routes.py:244-278`) | `tests/unit/test_security.py::TestFileSizeLimit::test_file_size_exceeds_limit`, `tests/unit/test_security.py::TestMIMETypeValidation::test_invalid_mime_type_returns_415`, `tests/integration/test_security_integration.py::TestEndToEndSecurityFlow::test_blocked_by_file_size_limit` | No. Size is checked after multipart parsing. |
| Browser origin filtering (`src/config.py:59-62`, `src/main.py:93-104`) | `tests/integration/test_security_integration.py::TestCORSConfiguration::test_cors_blocks_external_origin_by_default` uses a test app. `tests/integration/test_guard_cors.py::test_production_app_allows_configured_cors_preflight` covers production middleware registration. | Yes for production registration ([round 2 G3](#round-2)). The original suite passed with the middleware removed. The new CORS guard failed with HTTP 405. |
| Owner review and offline acceptance (`.github/CODEOWNERS:4-33`, `AGENTS.md`, Offline test-only acceptance, `docs/agents/impact-radius.md:244-275`) | None recorded. Ownership and review are repository policy. The test minimum is prose. | No |
| Live-service TCP guard before A/B cache access (`scripts/upstream_ab.py`, `run_ab`) | `tests/unit/test_upstream_ab.py::test_ab_refuses_listening_service_before_accessing_cache` | Yes. Removing the preflight reached the cache access sentinel ([upstream A/B](#upstream-ab)). |
| Installed upstream API call shapes (`src/core/funasr_engine.py:254-266,310-317`, `src/core/mlx_engine.py:172-173,238-245,292-301`, `src/core/mlx_qwen_forced_aligner.py:23-25,61-65`, `src/core/mlx_sortformer_diarizer.py:24-26,55-61`) | `tests/unit/test_upstream_surface.py::test_funasr_automodel_call_signatures`, `tests/unit/test_upstream_surface.py::test_mlx_call_signatures_from_source`, `tests/unit/test_upstream_surface.py::test_mlx_call_signatures` (Mac only) | Yes for the source check on Linux: renaming `output_path`, renaming `mlx_audio.stt.utils.load`, and renaming the Sortformer `merge_gap` keyword each failed it ([round 2 B](#round-2)). The SEACO binding fault is listed under Source and API faithfulness. |

### Paid call counts

| Guard and location | Protecting pytest nodes | Fault injection |
| --- | --- | --- |
| Default-off Deepgram opt-in and server-side key before paid upload (`src/config.py:102-105`, `src/services/remote_session.py:21-31,47-50`) | `tests/unit/test_deepgram.py::test_disabled_and_key_only_discovery_fail_without_network`, `tests/unit/test_deepgram.py::test_missing_key_is_actionable_without_network` | Yes for the shared upload gate ([round 1 F1](#round-1)). Both faults reached the mock upload handler. No for the separate discovery path. |
| Explicit Deepgram selection at request time (`src/main.py:49-67`, `src/services/transcription.py:61-63,133-148`) | `tests/unit/test_deepgram.py::test_main_lifespan_rejects_cloud_startup_without_starting_service`, `tests/unit/test_deepgram.py::test_cloud_completion_does_not_change_passthrough` | No |
| Deepgram language, format, size, and nonempty supported audio preflight (`src/services/remote_session.py:47-58`) | `tests/unit/test_deepgram.py::test_unsupported_language_never_sends`, `tests/unit/test_deepgram.py::test_preflight_limits` | No |
| Single POST, redirects disabled, and no automatic retry (`src/adapters/deepgram_http.py:41-59,84-91`) | `tests/unit/test_deepgram.py::test_http_contract_and_local_selection_are_preserved`, `tests/unit/test_deepgram.py::test_provider_failures_are_sanitized_and_never_retried`, `tests/unit/test_deepgram.py::test_transport_errors_report_unknown_without_resending` | No |
| One active upload, shared capacity, and absolute deadline (`src/services/remote_session.py:35-40,60-86`, `src/services/transcription.py:138-158`) | `tests/unit/test_deepgram.py::test_shared_capacity_includes_native_startup_and_cloud_waiters`, `tests/unit/test_deepgram.py::test_queue_deadline_sends_nothing_and_active_timeout_is_unknown`, `tests/unit/test_deepgram.py::test_serial_cloud_capacity_and_queued_cancel_never_uploads`, `tests/unit/test_deepgram.py::test_expired_admission_deadline_never_calls_provider` | No |

### Do not return success on failure

| Guard and location | Protecting pytest nodes | Fault injection |
| --- | --- | --- |
| Capability checks before worker use, including Apple Speech language and passthrough selection (`src/services/execution.py:44-62`, `src/services/transcription.py:130-135,203-220`) | `tests/integration/test_api.py::test_srt_without_timestamp_returns_400`, `tests/integration/test_api.py::test_with_timestamp_without_capability_returns_400`, `tests/integration/test_request_execution.py::test_new_model_without_timestamps_rejects_before_inference`, `tests/integration/test_request_execution.py::test_explicit_invalid_request_never_waits_for_worker`, `tests/integration/test_request_execution.py::test_passthrough_apple_language_validation_precedes_sidecar_execution` | Yes for SRT and explicit timestamps ([round 2 G1](#round-2)). Eight cases failed. No for Apple language validation in isolation. |
| Candidate speaker labels required for diarizing aliases (`scripts/upstream_ab.py`, `inspect_structure`) | `tests/unit/test_upstream_ab.py::test_missing_candidate_speaker_fails` | Yes. Removing the missing-speaker check returned REVIEW instead of FAIL ([upstream A/B](#upstream-ab)). |
| MOSS duration, language, and output validation (`src/core/mlx_engine.py:275-305`, `src/adapters/moss_output.py:29-98`) | `tests/unit/test_moss_engine.py::test_rejects_invalid_duration_before_inference`, `tests/unit/test_moss_engine.py::test_rejects_language_outside_validated_scope`, `tests/unit/test_moss_engine.py::test_rejects_malformed_output_and_recovers_on_next_call`, `tests/unit/test_moss_engine.py::test_rejects_large_uncovered_spans`, `tests/integration/test_model_api.py::test_moss_worker_errors_have_bounded_http_responses` | No |
| Deepgram body bounds and response validation (`src/adapters/deepgram_http.py:60-75`, `src/adapters/deepgram_output.py:22-55,91-108`) | `tests/unit/test_deepgram.py::test_bad_http_output_is_bounded_and_sanitized`, `tests/unit/test_deepgram.py::test_malformed_utterances_fail_closed`, `tests/unit/test_deepgram.py::test_missing_word_fields_fail_closed`, `tests/unit/test_deepgram.py::test_mixed_utterances_still_require_valid_headers_and_bounds` | No |
| Apple Speech subprocess and response errors (`src/adapters/apple_speech_worker_client.py:99-159`, `src/api/routes.py:391-406`) | `tests/unit/test_apple_speech_worker_client.py::test_worker_nonzero_raises_with_stderr`, `tests/unit/test_apple_speech_worker_client.py::test_worker_invalid_json_raises`, `tests/unit/test_apple_speech_worker_client.py::test_worker_timeout_raises`, `tests/unit/test_apple_speech_engine.py::test_worker_errors_are_not_hidden` | No |

### Source and API faithfulness

| Guard and location | Protecting pytest nodes | Fault injection |
| --- | --- | --- |
| Stored alias to model ID mapping (`src/core/model_registry.py:44-71,104-138`) | `tests/unit/test_architecture_fitness.py::test_config_defaults_do_not_point_to_pipeline_profiles`, `tests/unit/test_model_registry.py::TestLookup::test_should_resolve_registered_model_id_to_same_spec_as_alias`, `tests/unit/test_model_registry.py::TestAliasFor::test_should_return_alias_for_registered_model_id`, `tests/unit/test_guard_model_alias.py::test_stored_sensevoice_alias_resolves_to_small_model` | Yes for Paraformer, Qwen and SenseVoice ID changes ([round 2 G4](#round-2)). The original suite passed for the SenseVoice ID change. The new alias guard caught it. |
| PureSubs request and discovery contract, including MIME, format, and health response (`src/api/routes.py:244-285,411-459`, `src/main.py:129-136`) | `tests/integration/test_api.py::test_health_check`, `tests/integration/test_api.py::test_response_format_verbose_json`, `tests/integration/test_api.py::test_get_current_model`, `tests/integration/test_model_api.py::test_should_return_model_list_on_get_models` | No |
| Executed model identity and normalized payload (`src/services/execution.py:20-42`, `src/services/transcription.py:208-227,300-324`, `src/api/routes.py:301-374`) | `tests/integration/test_request_execution.py::test_response_reports_the_model_selected_after_switch`, `tests/integration/test_request_execution.py::test_completion_identity_survives_a_later_runtime_change`, `tests/integration/test_model_api.py::test_should_preserve_empty_segments_for_json_response`, `tests/integration/test_model_api.py::test_should_preserve_detected_language_when_request_uses_auto` | Yes for stale model selection when admission loses the shared lock ([round 2 G2](#round-2)). No for payload normalization in isolation. |
| FunASR speaker attribution and text tag cleanup (`src/core/funasr_engine.py:320-444`, `src/adapters/text.py:15-35`) | `tests/unit/test_funasr_speaker_attribution.py::test_engine_import_keeps_upstream_distribute_spk_bindings`, `tests/unit/test_funasr_speaker_attribution.py::test_sentence_goes_to_speaker_with_largest_total_overlap`, `tests/unit/test_engine.py::TestFunASREngine::test_transcribe_success_txt`, `tests/unit/test_adapters.py::TestTextAdapter::test_basic_cleaning` | No |
| SEACO-only timestamp repair and upstream binding (`src/core/funasr_engine.py:72-148,159`) | `tests/unit/test_funasr_timestamp_patch.py::test_single_frame_double_fire_keeps_token_with_segment_timestamp`, `tests/unit/test_funasr_timestamp_patch.py::test_filled_timestamps_include_vad_offset`, `tests/unit/test_funasr_timestamp_patch.py::test_patch_is_skipped_when_seaco_binds_a_different_function`, `tests/unit/test_upstream_surface.py::test_seaco_timestamp_signature_and_patch_binding` | Yes. Skipping the installer failed 28 base cases ([round 2 G5](#round-2)). Removing only the SEACO assignment failed B's binding check ([round 2 B](#round-2)). |
| MLX language detection and long-audio merge (`src/core/mlx_engine.py:114-132,310-355`) | `tests/unit/test_mlx_engine.py::TestMlxLanguageNormalization::test_should_map_auto_to_none_for_qwen3_asr`, `tests/unit/test_mlx_engine.py::TestMlxAudioEngine::test_transcribe_should_keep_speech_after_empty_first_chunk`, `tests/unit/test_mlx_engine.py::TestMlxAudioEngine::test_merge_json_results_should_advance_offset_when_last_segment_has_no_end`, `tests/e2e/test_qwen_auto_language.py::test_qwen_auto_should_transcribe_speech_after_silent_first_chunk` | No |
| Speaker runs and output rendering for Deepgram, MOSS and Apple Speech (`src/adapters/deepgram_output.py:42-87`, `src/services/remote_session.py:104-118`, `src/adapters/moss_output.py:108-123`, `src/core/apple_speech_engine.py:98-102,122-153`) | `tests/unit/test_deepgram.py::test_mixed_utterance_preserves_every_word_and_contiguous_run`, `tests/unit/test_deepgram.py::test_mixed_runs_render_through_gateway_with_sequential_ids`, `tests/unit/test_moss_engine.py::test_formats_clean_speaker_text_and_subtitles`, `tests/unit/test_apple_speech_engine.py::test_transcribe_file_never_synthesizes_speaker_labels`, `tests/unit/test_apple_speech_engine.py::test_transcribe_file_formats_segments_as_srt` | No |
| Retained experimental timing, alignment quality, and overlap validation (`src/core/alignment_port.py:12-20`, `src/core/diarization_port.py:11-15`, `src/adapters/segment_alignment.py:6-30`, `src/adapters/pipeline_chunking.py:15-47,199-218`) | `tests/unit/test_segment_alignment.py::test_should_reject_invalid_segment_interval`, `tests/unit/test_pipeline_chunking.py::test_offset_words_should_apply_chunk_start_and_drop_overlap_duplicates`, `tests/unit/test_pipeline_chunking.py::test_validate_aligned_word_quality_should_reject_tail_timestamp_collapse`, `tests/unit/test_diarization_port.py::test_speaker_turn_rejects_invalid_interval`, `tests/unit/test_mlx_qwen_forced_aligner.py::test_aligned_word_should_reject_negative_start`, `tests/unit/test_mlx_sortformer_diarizer.py::test_diarize_file_should_raise_when_runtime_segment_shape_is_invalid` | No |

### Redaction

| Guard and location | Protecting pytest nodes | Fault injection |
| --- | --- | --- |
| Sanitized Deepgram failures and UUID-only correlation (`src/adapters/deepgram_http.py:22-26,41-51,62-91`) | `tests/unit/test_deepgram.py::test_provider_failures_are_sanitized_and_never_retried`, `tests/unit/test_deepgram.py::test_bad_http_output_is_bounded_and_sanitized`, `tests/unit/test_deepgram.py::test_only_uuid_request_evidence_is_logged` | No |
| HTTP error sanitization and request correlation (`src/api/routes.py:382-406`, `src/main.py:107-122`) | `tests/unit/test_security.py::TestErrorMessageSanitization::test_runtime_error_does_not_leak_details`, `tests/unit/test_security.py::TestErrorMessageSanitization::test_generic_exception_does_not_leak_stack_trace`, `tests/unit/test_security.py::TestErrorMessageSanitization::test_queue_full_error_preserves_specific_message`, `tests/integration/test_security_integration.py::TestRequestTracking::test_request_id_in_response_header` (test middleware) | No. Server logs can include filenames and exception details. |

### Local data, model files, and caches

| Guard and location | Protecting pytest nodes | Fault injection |
| --- | --- | --- |
| Request-owned upload directory and cleanup on every exit (`src/services/transcription.py:159-189`) | `tests/unit/test_service.py::test_submit_delivers_result_and_cleans_upload`, `tests/unit/test_service.py::test_worker_error_handling_and_upload_cleanup`, `tests/unit/test_service.py::test_cancelled_submission_cleans_upload_and_allows_next_request`, `tests/unit/test_service_apple_speech.py::test_submit_apple_speech_cleans_temp_dir_on_error` | Yes for resident directory removal ([round 1 F2](#round-1)). Six cases left the upload directory behind. |
| Remote upload teardown before deleting its input (`src/services/remote_session.py:63-71,88-101`, `src/services/transcription.py:167-189`) | `tests/unit/test_deepgram.py::test_cancellation_and_shutdown_await_provider_close_before_upload_cleanup`, `tests/unit/test_deepgram.py::test_actual_client_disposal_survives_simultaneous_cancel_and_shutdown` | No |
| MLX export isolation and cleanup of request-owned scratch files (`src/core/mlx_engine.py:232-252,288-305`, `src/adapters/audio_chunking.py:390-404`) | `tests/unit/test_mlx_output_cleanup.py::test_request_owned_exports_are_cleaned_without_touching_cwd`, `tests/unit/test_moss_engine.py::test_cleans_up_upstream_output_when_generation_fails`, `tests/e2e/test_qwen_auto_language.py::test_qwen_auto_should_transcribe_speech_after_silent_first_chunk` | Yes for the generic MLX destination ([round 1 F4](#round-1)). All eight cases failed on the export path. No for chunk deletion or MOSS cleanup in isolation. |
| Forward the Qwen3-ASR and MOSS revisions to the MLX loader (`src/core/model_registry.py`, `src/core/mlx_engine.py`) | `tests/unit/test_mlx_engine.py::TestMlxAudioEngine::test_loads_the_cached_qwen3_asr_checkpoint`, `tests/unit/test_moss_engine.py::test_loads_the_evaluated_moss_checkpoint` | Yes. Removing the shared forwarding site fails both tests. The MOSS-specific forwarding site also failed its test in [round 1 F5](#round-1). These tests use the registry constants as their expectations. |
| FunASR load options and idempotency (`src/core/funasr_engine.py:239-266`) | `tests/unit/test_engine.py::TestEngineCapabilities::test_sensevoice_load_no_spk_model`, `tests/unit/test_engine.py::TestEngineCapabilities::test_paraformer_load_with_spk_model`, `tests/unit/test_engine.py::TestFunASREngine::test_load_model`, `tests/unit/test_engine.py::TestFunASREngine::test_load_model_idempotency` | No. Loading missing weights can still fetch them. |
| Cache retention and Apple Speech asset reservations (`docs/agents/impact-radius.md:233-238`, `apple-speech-worker/Sources/AppleSpeechWorkerCore/LiveAppleSpeechRuntime.swift:35-74`) | No pytest nodes for cache retention or live reservations. The Swift executable uses a fake runtime for preparation and queries live capabilities. | No |
| Experiment evidence preservation and offline child configuration (`benchmarks/diarization_poc.py:158-179,398-409`, `benchmarks/prepare_diarization_poc.py:25-43,72-85`) | `tests/unit/test_diarization_poc.py::test_existing_evidence_is_never_overwritten`, `tests/unit/test_diarization_poc.py::test_non_json_output_cannot_overwrite_an_existing_file`, `tests/unit/test_diarization_poc.py::test_worker_preserves_completed_inference_when_scoring_fails`. Direct coverage of the preparation script's overwrite checks and child offline flags is unconfirmed. | No |

### Admission, worker lifecycle, and IPC

| Guard and location | Protecting pytest nodes | Fault injection |
| --- | --- | --- |
| Resident and Apple queue bounds and separate sidecar semaphore (`src/services/transcription.py:56-72,130-158,203-231,255-275`) | `tests/unit/test_service_apple_speech.py::test_submit_apple_speech_limits_sidecar_concurrency`, `tests/unit/test_service_apple_speech.py::test_submit_apple_speech_rejects_when_apple_queue_is_full`, `tests/unit/test_service_apple_speech.py::test_pending_apple_speech_requests_do_not_fill_the_local_model_queue`, `tests/reliability/test_concurrency.py::test_queue_backpressure`, `tests/reliability/test_concurrency.py::test_worker_recovery_after_multiple_job_errors` | No |
| Shared admission lock and stopping rechecks across model switch and shutdown (`src/services/transcription.py:111-121,208-220,327-346`, `src/services/worker_session.py:179-190`) | `tests/unit/test_service.py::test_stop_owns_entire_model_switch_including_close_start_gap`, `tests/unit/test_service.py::test_same_turn_switch_and_stop_never_admit_a_replacement_after_stop`, `tests/unit/test_service_apple_speech.py::test_submit_passthrough_resolves_after_model_switch_lock_release`, `tests/integration/test_request_execution.py::test_response_reports_the_model_selected_after_switch` | Yes for replacing the shared admission lock ([round 2 G2](#round-2)). Eight cases failed. SPEC-016 records the earlier close/start failure (`docs/_archive/SPEC-016-runtime-module-deepening.md:306-314`). No for the shield and stopping rechecks in isolation. |
| Dispose before replacement and retain ownership on failed close (`src/services/worker_session.py:54-68,86-106`) | `tests/unit/test_worker_session.py::test_failed_disposal_blocks_replacement_until_retry_succeeds`, `tests/unit/test_worker_session.py::test_cancelled_shutdown_waits_for_disposal_before_replacement`, `tests/unit/test_dynamic_switching.py::test_switch_reaps_old_worker_and_fails_old_jobs_before_new_admission` | Yes for retaining the transport on failed close ([round 1 F3](#round-1)). No for cancelling disposal in isolation. |
| Startup handshake, result validation, and unique in-flight IDs (`src/services/worker_session.py:70-84,108-176`) | `tests/unit/test_worker_session.py::test_startup_message_failure_disposes_and_allows_retry`, `tests/unit/test_worker_session.py::test_incomplete_startup_reclaims_transport`, `tests/unit/test_worker_session.py::test_completion_types_and_capacity_release`, `tests/unit/test_worker_session.py::test_cancel_releases_slot_and_duplicate_does_not_replace_original` | No |
| Owned receiver thread, EOF, ordered delivery, and process and thread cleanup (`src/workers/transport.py:85-157`, `src/services/worker_session.py:124-144`) | `tests/unit/test_worker_session.py::test_process_transport_checks_liveness_after_each_timed_join`, `tests/reliability/test_worker_session_process.py::test_real_process_and_feeder_reclamation` | No removal result. The probe injects partial IPC frames. SPEC-016 records the earlier blocking failure (`docs/_archive/SPEC-016-runtime-module-deepening.md:314-337`). |
| Idle exit, fresh worker recovery, and MOSS inference deadline (`src/workers/model_worker.py:36-49,183-206`, `src/services/worker_session.py:124-144`) | `tests/unit/test_worker.py::TestRunWorker::test_idle_exit_when_timeout_reached`, `tests/unit/test_idle_offload.py::test_exit_fails_pending_and_next_request_spawns_fresh_worker`, `tests/unit/test_moss_engine.py::test_moss_deadline_terminates_only_its_subprocess`, `tests/unit/test_moss_engine.py::test_completed_moss_call_cancels_the_alarm` | No |
| Apple Speech subprocess timeout, off-loop startup, and results-task cancellation (`src/adapters/apple_speech_worker_client.py:99-118`, `src/services/transcription.py:237-252`, `apple-speech-worker/Sources/AppleSpeechWorkerCore/LiveAppleSpeechRuntime.swift:83-99`) | `tests/unit/test_apple_speech_worker_client.py::test_worker_timeout_raises`, `tests/unit/test_service_apple_speech.py::test_first_apple_speech_load_does_not_block_the_event_loop`, `tests/unit/test_apple_speech_worker_source_contracts.py::test_live_runtime_cancels_results_task_on_early_exit` | No. The timeout uses a mock, and the cancellation check reads Swift source. |
| Experiment process ownership and memory budget (`benchmarks/diarization_poc.py:78-121,131-140,166-228`) | `tests/unit/test_diarization_poc.py::test_production_inference_prevents_starting_a_model`, `tests/unit/test_diarization_poc.py::test_memory_reserve_drop_stops_only_owned_group_and_retains_diagnostics`, `tests/unit/test_diarization_poc.py::test_mlx_guard_terminates_owned_child_when_allocations_exceed_budget`, `tests/unit/test_diarization_poc.py::test_sigterm_reaps_detached_worker_even_during_spawn` | No |

## Evidence records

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
  IDs, and the import-time SEACO patch installer.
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
