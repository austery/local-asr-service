"""
API routes for speech transcription service.
"""

import logging
import math
import os
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer

from src.config import ALLOW_CUSTOM_MODELS, MAX_UPLOAD_SIZE_MB, WORKER_RETRY_AFTER_SECONDS
from src.core.base_engine import (
    TranscriptionDurationError,
    TranscriptionInputError,
    TranscriptionOutputError,
    parse_output_format,
)
from src.core.model_registry import (
    COHERE_2B_MODEL_ALIAS,
    ModelSpec,
    is_passthrough,
    is_registered,
    list_all,
    lookup,
)
from src.core.remote_port import RemoteTranscriptionError
from src.services.remote_session import deepgram_configured, deepgram_unavailable_reason
from src.services.worker_session import WorkerRemoteError, WorkerUnavailableError

logger = logging.getLogger(__name__)

# 支持的音频 MIME 类型白名单
ALLOWED_AUDIO_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/x-m4a",
    "audio/flac",
    "audio/ogg",
    "audio/webm",
}

# 支持的文件扩展名（用于 fallback 判断）
ALLOWED_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".mp4",
    ".flac",
    ".ogg",
    ".webm",
}


# API Request/Response Models
class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float


class Segment(BaseModel):
    """Segment with timestamp and optional speaker info"""

    id: int
    speaker: str | None = None
    start: float = 0.0
    end: float = 0.0
    text: str
    words: list[WordTimestamp] | None = Field(default=None, exclude_if=lambda words: words is None)

    @model_serializer(mode="wrap")
    def serialize_segment(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        segment: dict[str, object] = handler(self)
        if self.words is not None:
            segment.pop("speaker", None)
        return segment


class TranscriptionResponse(BaseModel):
    """
    JSON response format with full structured data.
    Used when output_format='json'.
    """

    text: str
    duration: float | None = None
    language: str | None = None
    model: str | None = None
    segments: list[Segment] | None = Field(None, description="详细分段信息（带说话人识别）")


class ModelInfo(BaseModel):
    """Single model entry for GET /v1/models"""

    alias: str
    model_id: str
    engine_type: str
    description: str
    capabilities: dict[str, bool]
    requestable: bool = True
    execution_location: str = "local"
    provider: str | None = None
    configured: bool = True
    unavailable_reason: str | None = None


class ModelsResponse(BaseModel):
    """Response for GET /v1/models"""

    models: list[ModelInfo]
    current: str | None


# Router
router = APIRouter()


def _resolve_model(model: str | None, startup_model_id: str | None = None) -> ModelSpec | None:
    """
    Resolve the `model` form field to a ModelSpec, or None if no switch is needed.

    Returns None for passthrough values (None / "whisper-1") — signals "use current engine".
    Raises HTTPException 400 for unrecognisable model strings, and for unregistered
    model paths unless ALLOW_CUSTOM_MODELS is enabled or the path is the startup model.
    """
    if is_passthrough(model):
        return None
    try:
        spec = lookup(model)  # type: ignore[arg-type]
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    if not ALLOW_CUSTOM_MODELS and not is_registered(spec) and spec.model_id != startup_model_id:
        # A request must not make the server download and load an arbitrary model.
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown model: '{model}'. Use GET /v1/models to see built-in models. "
                "Custom model paths are disabled; the operator can set ALLOW_CUSTOM_MODELS=true."
            ),
        )
    return spec


@router.post("/v1/audio/transcriptions", response_model=None)
async def create_transcription(
    request: Request,
    file: UploadFile = File(
        ...,
        description=(
            "Audio file. For Deepgram, choose a nonempty wav/mp3/m4a/mp4/flac/ogg/webm file, "
            "at most 200 MiB or the lower configured MAX_UPLOAD_SIZE_MB limit. "
            "For this alias, Execute uploads the file to Deepgram externally and costs credits. "
            "There is no audio-minute cap; processing timeouts are not duration limits."
        ),
    ),
    model: str | None = Form(
        None,
        description=(
            "Model alias or registered model ID. Unregistered model paths return 400 "
            "unless the operator sets ALLOW_CUSTOM_MODELS=true. "
            "Leave this field empty to use the server's current local model, "
            "or explicitly select a listed alias. The fresh server default is `paraformer` "
            "when no startup model is configured. The operator selects one with `MODEL_ID`. "
            "Use GET /v1/models for the live alias list. "
            "Optional compatibility note: 'whisper-1' is accepted as a passthrough value, "
            "which means it uses the current local model, just like omitting this field. "
            "You do not need an OpenAI-compatible client or an installed Whisper model. "
            "You can ignore this compatibility value when using Swagger. "
            "It does not select Whisper, download Whisper, or call OpenAI. "
            "Select MOSS explicitly on each request, even when it is the current model. "
            "Passthrough returns 400 while the MOSS worker is loaded and uses the startup model after it exits. "
            "For cloud transcription, explicitly select deepgram-nova-3-diarize, set "
            "language=en or zh and response_format=verbose_json. This does not switch "
            "the resident local model. The operator must enable DEEPGRAM_ENABLED=true "
            "and set DEEPGRAM_API_KEY server-side after acceptance; never enter the key "
            "in Swagger. Disabled requests return 503 without a paid upload. "
            "Examples: " + ", ".join(f"'{spec.alias}'" for spec in list_all()) + "."
        ),
    ),
    language: str = Form(
        "auto",
        description=(
            "Language code. MOSS requires explicit 'en' or 'zh'. "
            "Deepgram requires explicit 'en' or 'zh'; the default 'auto' "
            "is invalid and returns 400. "
            "Use 'auto' with language-detecting engines or with cohere-transcribe-2b."
        ),
    ),
    response_format: Annotated[str | None, Form(
        description=(
            "OpenAI-compatible format: json, verbose_json, text, txt, vtt, srt. "
            "Any other value returns 400. "
            "For Deepgram in Swagger, select verbose_json to inspect speaker segments."
        ),
    )] = None,
    output_format: str = Form("json", description="Older name for response_format: json (default), verbose_json, txt, text, srt, vtt"),
    with_timestamp: bool = Form(
        False, description="Include timestamps in txt output (e.g., [02:15] [Speaker 0]: ...)"
    ),
) -> TranscriptionResponse | PlainTextResponse:
    """
    Transcribe audio file. Optionally specify a model to use for this request.

    Model selection:
    - Leave `model` empty to use the server's current local model, or explicitly select
      a listed alias.
    - Pass `model=paraformer` for multi-speaker content (enables diarization).
    - Pass `model=qwen3-asr` for single-speaker quality-first content.
    - Pass `model=moss-transcribe-diarize` with `language=en` for English multi-speaker
      recordings up to 30 minutes, or with `language=zh` for Mandarin ones up to
      3100 seconds. Select MOSS explicitly on each request.
      Passthrough returns 400 while the MOSS worker is loaded and uses the startup
      model after it exits. Longer recordings return 422.
    - Pass `model=cohere-transcribe-2b` for experimental verbatim transcription with
      word timestamps (`verbose_json` segments carry a `words` list; SRT/VTT cues are
      built from words, at most 7 s each). Set `language` to one of
      `ar de el en es fr it ja ko nl pl pt vi zh`, or `auto`; other values return 400.
      No speaker labels. Select it explicitly on each request; passthrough returns 400
      while it is loaded and uses the startup model after it exits.
    - Pass `model=deepgram-nova-3-diarize` for optional cloud diarized transcription,
      with explicit `language=en` or `language=zh` and `response_format=verbose_json`.
      This is a cloud request, not a resident model switch. Keep startup `MODEL_ID` local.
      Deepgram is disabled by default pending acceptance. Disabled requests return 503
      without a paid upload; invalid language (including the default `auto`) returns 400.
      No automatic retry, fallback, or local model change occurs.
    - By default, a fresh server starts with `paraformer`. Set `MODEL_ID` to the alias
      or full model ID of another local model, for example `MODEL_ID=qwen3-asr`.
      MOSS, `cohere-transcribe-2b` and Deepgram cannot be the startup model.
      `ENGINE_TYPE`, `FUNASR_MODEL_ID`, and `MLX_MODEL_ID` are deprecated fallbacks
      and will be removed in the next release.
    - Use `GET /v1/models` or `GET /v1/models/current` to inspect runtime aliases.

    Optional compatibility note:
    `model=whisper-1` is accepted as a passthrough value: it uses the current local
    model, just like omitting `model`. You do not need an OpenAI-compatible client
    or an installed Whisper model. You can ignore this compatibility value when using Swagger.
    It does not select Whisper, download Whisper, or call OpenAI.

    Deepgram operator setup and Swagger steps:

    1. Load the merged code and current docs. After acceptance, the server operator
       sets `DEEPGRAM_ENABLED=true` and `DEEPGRAM_API_KEY` on the server.
       Bind `HOST=127.0.0.1` or use an authenticated proxy. Never enter the key in
       a Swagger form. Keep startup `MODEL_ID` local.
    2. Plan a server restart to apply code or environment changes. A browser refresh
       does not apply server environment changes. This documentation does not restart
       or enable the service.
    3. Check the `deepgram-nova-3-diarize` entry in `GET /v1/models`:
       inspect `configured`, `requestable`, and `unavailable_reason` before submitting.
       Configured status alone does not prove live acceptance.
    4. In Swagger `/docs`, expand `POST /v1/audio/transcriptions` and click **Try it out**.
    5. Click **Choose file** and select a nonempty wav/mp3/m4a/mp4/flac/ogg/webm file.
    6. Set **model** to `deepgram-nova-3-diarize`.
    7. Set **language** to `en` or `zh`; replace the invalid default `auto`.
    8. Set **response_format** to `verbose_json` to inspect speaker segments.
    9. Click **Execute** only when ready to upload audio externally to Deepgram and
       spend credits. An ambiguous failure does not authorize an automatic resend.

    Deepgram accepts at most 200 MiB or the lower configured `MAX_UPLOAD_SIZE_MB` limit.
    There is no audio-minute cap. Processing timeouts are not recording-duration limits.
    The output validator accepts a single-channel provider response; the gateway does
    not downmix audio or preserve separate stereo channels. See `MODELS.md` for the
    full limits table and acceptance status.

    Output formats (`response_format`; the older `output_format` field accepts the same values):
    - **json** / **verbose_json** (default): JSON with text and timed segments
      (speaker labels where the model provides them).
    - **text** / **txt**: JSON whose `text` holds the transcript, with speaker labels
      where the model provides them; no segments.
    - **srt**: SRT subtitles as plain text.
    - **vtt**: WebVTT subtitles.
    Any other value returns 400 for every model. Values are case-sensitive.
    An empty value counts as omitted.
    SRT and VTT need a model with timestamps; models without them return 400.
    Speech without usable times returns 422 instead of subtitles.
    """
    request_id = getattr(request.state, "request_id", "unknown")

    # 1. 文件类型校验（先做，确保文件错误优先于模型错误）
    is_valid_type = file.content_type in ALLOWED_AUDIO_TYPES
    if not is_valid_type and file.content_type == "application/octet-stream":
        file_ext = os.path.splitext(file.filename or "")[1].lower()
        is_valid_type = file_ext in ALLOWED_AUDIO_EXTENSIONS
        if is_valid_type:
            logger.info(
                f"[{request_id}] Accepted file by extension fallback: "
                f"{file.filename} (ext={file_ext})"
            )

    if not is_valid_type:
        logger.warning(
            f"[{request_id}] Unsupported file: {file.filename} (type={file.content_type})"
        )
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type. Expected audio file, got: {file.content_type}",
        )

    # 2. 文件大小校验
    file.file.seek(0, 2)
    file_size_bytes = file.file.tell()
    if file_size_bytes == 0:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    file_size_mb = file_size_bytes / (1024 * 1024)

    if file_size_mb > MAX_UPLOAD_SIZE_MB:
        logger.warning(
            f"[{request_id}] File too large: {file_size_mb:.2f}MB (max: {MAX_UPLOAD_SIZE_MB}MB)"
        )
        raise HTTPException(
            status_code=413,
            detail=f"File size exceeds maximum allowed ({MAX_UPLOAD_SIZE_MB} MB)",
        )

    file.file.seek(0)

    # 3. Resolve the requested model. Retired aliases fail before submission.
    resolved_spec = _resolve_model(model, getattr(request.app.state, "model_id", None))

    # 4. Resolve effective output format
    requested_format = response_format if response_format is not None else output_format
    try:
        effective_format = parse_output_format(requested_format)
    except TranscriptionInputError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None

    service = request.app.state.service
    logger.info(
        "[%s] Processing file: %s (%.2fMB, format=%s, requested_model=%s)",
        request_id, file.filename, file_size_mb, effective_format,
        resolved_spec.alias if resolved_spec is not None else "current",
    )

    try:
        params: dict[str, object] = {
            "language": language,
            "output_format": effective_format,
            "with_timestamp": with_timestamp,
        }

        execution = await service.submit(
            file,
            params,
            request_id=request_id,
            model_spec=resolved_spec,
        )

        result = execution.payload
        response_model = execution.model
        logger.info("[%s] Completed transcription with model=%s", request_id, response_model)

        if requested_format == "vtt":
            if not isinstance(result, str) or not result.startswith("WEBVTT\n\n"):
                raise TranscriptionOutputError("Model returned no WebVTT document.")
            return PlainTextResponse(result, media_type="text/vtt")
        if effective_format == "srt":
            return PlainTextResponse(
                content=result if isinstance(result, str) else result.get("text", ""),
                media_type="text/plain; charset=utf-8",
            )

        response_language = language
        if isinstance(result, dict):
            text_obj = result.get("text", "")
            text = text_obj if isinstance(text_obj, str) else ""
            segments_obj = result.get("segments", [])
            duration_obj = result.get("duration")
            duration = (
                float(duration_obj)
                if isinstance(duration_obj, int | float) and not isinstance(duration_obj, bool)
                and math.isfinite(duration_obj) and duration_obj >= 0
                else None
            )
            result_language = result.get("language")
            if isinstance(result_language, str):
                response_language = result_language

            segments: list[Segment] | None = None
            if effective_format == "json" and isinstance(segments_obj, list):
                segments = []
                for i, seg in enumerate(segments_obj):
                    if not isinstance(seg, dict):
                        continue
                    speaker = seg.get("speaker")
                    start = seg.get("start", 0.0)
                    end = seg.get("end", 0.0)
                    segment_text = seg.get("text", "")
                    raw_words = seg.get("words")
                    words = (
                        [WordTimestamp.model_validate(word) for word in raw_words]
                        if response_model == COHERE_2B_MODEL_ALIAS and isinstance(raw_words, list)
                        else None
                    )
                    segments.append(
                        Segment(
                            id=i,
                            speaker=speaker if isinstance(speaker, str) else None,
                            start=(
                                float(start)
                                if isinstance(start, int | float) and not isinstance(start, bool)
                                else 0.0
                            ),
                            end=(
                                float(end)
                                if isinstance(end, int | float) and not isinstance(end, bool)
                                else 0.0
                            ),
                            text=segment_text if isinstance(segment_text, str) else "",
                            words=words,
                        )
                    )

            return TranscriptionResponse(
                text=text,
                duration=duration,
                language=response_language,
                model=response_model,
                segments=segments,
            )
        else:
            return TranscriptionResponse(
                text=str(result),
                language=response_language,
                model=response_model,
                segments=None,
            )

    except RemoteTranscriptionError as e:
        raise HTTPException(status_code=e.status_code, detail=str(e)) from None

    except (TranscriptionDurationError, TranscriptionOutputError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from None

    except TranscriptionInputError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None

    except WorkerRemoteError as e:
        status = {
            "TranscriptionInputError": 400,
            "TranscriptionOutputError": 422,
            "TranscriptionDurationError": 422,
        }.get(e.exc_type_name)
        if status is not None:
            raise HTTPException(status_code=status, detail=str(e)) from None
        logger.error(f"[{request_id}] Worker error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Internal server error occurred. (Request ID: {request_id})"
        ) from None

    except WorkerUnavailableError:
        raise HTTPException(
            status_code=503,
            detail="Worker temporarily unavailable. Please try again later.",
            headers={"Retry-After": str(WORKER_RETRY_AFTER_SECONDS)},
        ) from None

    except RuntimeError as e:
        if "Queue is full" in str(e):
            raise HTTPException(
                status_code=503, detail="Server is busy (Queue Full). Please try again later."
            ) from None
        logger.error(f"[{request_id}] Runtime error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error occurred. (Request ID: {request_id})",
        ) from None

    except Exception as e:
        logger.error(f"[{request_id}] Unexpected error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error occurred. (Request ID: {request_id})",
        ) from None


@router.get("/v1/models")
async def list_models(request: Request) -> ModelsResponse:
    """
    List all supported models and the currently loaded model.
    Use the returned `alias` values in the `model` field of POST /v1/audio/transcriptions.
    """
    service = request.app.state.service
    current_spec = service.current_model_spec
    current_alias = current_spec.alias if current_spec else None

    model_entries = [
        ModelInfo(
            alias=spec.alias,
            model_id=spec.model_id,
            engine_type=spec.engine_type,
            description=spec.description,
            capabilities={
                k: v for k, v in asdict(spec.capabilities).items()
            },
            requestable=spec.engine_type != "deepgram" or deepgram_unavailable_reason() is None,
            execution_location="cloud" if spec.engine_type == "deepgram" else "local",
            provider="deepgram" if spec.engine_type == "deepgram" else None,
            configured=spec.engine_type != "deepgram" or deepgram_configured(),
            unavailable_reason=deepgram_unavailable_reason() if spec.engine_type == "deepgram" else None,
        )
        for spec in list_all()
    ]
    return ModelsResponse(
        models=sorted(model_entries, key=lambda item: item.alias),
        current=current_alias,
    )


@router.get("/v1/models/current")
async def get_current_model(request: Request) -> dict[str, object]:
    """
    Return the currently loaded model and its capabilities.
    Useful for clients to discover what formats/features are available.
    """
    service = request.app.state.service
    current_spec = service.current_model_spec

    return {
        "engine_type": current_spec.engine_type if current_spec else request.app.state.engine_type,
        "model_id": current_spec.model_id if current_spec else request.app.state.model_id,
        "model_alias": current_spec.alias if current_spec else None,
        # Use current_spec.capabilities for consistency — avoids a transient mismatch
        # between current_spec and service.engine during a model switch.
        "capabilities": asdict(current_spec.capabilities) if current_spec else asdict(service.capabilities),
        "queue_size": service.queue_size,
        "max_queue_size": service.max_queue_size,
    }
