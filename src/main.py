import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from copy import deepcopy
from logging.handlers import RotatingFileHandler
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from starlette.middleware.base import RequestResponseEndpoint
from uvicorn.config import LOGGING_CONFIG

from src import config
from src.api.routes import router as api_router
from src.api.upload_guard import UploadGuardMiddleware, is_transcription_upload

# 引入配置和工厂
from src.config import (
    ALLOWED_ORIGINS,
    DEPRECATED_STARTUP_SETTINGS,
    ENGINE_TYPE,
    HOST,
    LOG_FILE,
    LOG_LEVEL,
    MAX_QUEUE_SIZE,
    MODEL_IDLE_TIMEOUT_SEC,
    PORT,
    get_model_id,
    open_log_file,
)
from src.core.model_registry import (
    COHERE_2B_MODEL_ALIAS,
    COHERE_2B_MODEL_ID,
    MOSS_MODEL_ID,
    RetiredModelError,
    lookup,
)
from src.services.run_records import RunRecord, RunRecorder
from src.services.transcription import TranscriptionService

# === 基础日志配置 ===
_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
_LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format=_LOG_FORMAT,
    datefmt=_LOG_DATE_FORMAT,
)
logger = logging.getLogger("local_asr.main")


def _open_parent_log(path: Path) -> RotatingFileHandler:
    try:
        return open_log_file(path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot open LOG_FILE {str(path)!r}: {exc}") from exc


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    生命周期管理器 (The System Lifecycle)
    FastAPI 启动前执行 yield 前的代码，关闭后执行 yield 后的代码。
    """
    logger.info("🌱 System starting up...")
    logger.info("🔒 CORS allowed origins: %s", cors_origins)
    logger.warning("⚠️  Running with workers=1 (REQUIRED for Mac Silicon to prevent OOM)")
    if getattr(app.state, "enable_run_records", False):
        try:
            app.state.run_records = RunRecorder(config.RUN_RECORDS_DIR, config.RUN_RECORDS_RETENTION_MONTHS)
        except Exception as exc:
            logger.warning("Run recording disabled (%s)", type(exc).__name__)

    # 1. 解析启动模型的 ModelSpec（用于 dynamic switching 的基准）
    startup_model_id = get_model_id()
    try:
        initial_spec = lookup(startup_model_id)
    except RetiredModelError as exc:
        raise ValueError(f"Invalid startup MODEL_ID: {exc}") from exc
    except ValueError:
        initial_spec = None
        logger.warning(f"⚠️  Startup model '{startup_model_id}' not in registry; model tracking disabled.")

    if initial_spec is not None and initial_spec.model_id == MOSS_MODEL_ID:
        raise ValueError("Invalid startup MODEL_ID: select MOSS explicitly per request.")
    if initial_spec is not None and initial_spec.model_id == COHERE_2B_MODEL_ID:
        raise ValueError(f"Invalid startup MODEL_ID: select {COHERE_2B_MODEL_ALIAS} explicitly per request.")

    engine_type = initial_spec.engine_type if initial_spec is not None else ENGINE_TYPE
    model_id = initial_spec.model_id if initial_spec is not None else startup_model_id
    logger.info("📋 Engine type: %s", engine_type)
    logger.info("📋 Model ID: %s", model_id)
    if DEPRECATED_STARTUP_SETTINGS:
        replacement = f" Use MODEL_ID={initial_spec.alias}." if initial_spec is not None else ""
        logger.warning(
            "Startup settings %s are deprecated and will be removed in the next release.%s",
            ", ".join(DEPRECATED_STARTUP_SETTINGS),
            replacement,
        )

    # 2. 初始化服务（Worker subprocess spawns lazily on first request）
    service = TranscriptionService(
        engine_type=engine_type,
        model_id=model_id,
        max_queue_size=MAX_QUEUE_SIZE,
        initial_model_spec=initial_spec,
        idle_timeout=MODEL_IDLE_TIMEOUT_SEC,
    )

    await service.start_worker()
    logger.info(f"💤 Idle timeout: {MODEL_IDLE_TIMEOUT_SEC}s (0 = disabled)")

    # 3. 依赖注入（engine_type/model_id 保留供 health check 和降级路径使用）
    app.state.service = service
    app.state.engine_type = engine_type
    app.state.model_id = model_id

    logger.info("✅ System ready! Worker subprocess spawns on first transcription request.")

    yield  # --- 服务运行中 ---

    logger.info("🛑 System shutting down...")
    if hasattr(app.state, "service"):
        await app.state.service.stop_worker()


# === 初始化 FastAPI ===
app = FastAPI(
    title="Local ASR Service",
    version="1.0.0",
    lifespan=lifespan,  # 挂载生命周期
)

# 解析 CORS origins
cors_origins = ALLOWED_ORIGINS.split(",") if ALLOWED_ORIGINS != "*" else ["*"]

# Keep the guard inside CORS and request logging so rejections pass through both.
app.add_middleware(UploadGuardMiddleware, allowed_origins=cors_origins)

# CORS 中间件（默认仅本地）
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 请求日志中间件（生成 request_id 并记录耗时）
@app.middleware("http")
async def log_requests(request: Request, call_next: RequestResponseEndpoint) -> Response:
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    start_time = time.time()
    logger.info(f"[{request_id}] {request.method} {request.url.path}")

    recorder: RunRecorder | None = getattr(request.app.state, "run_records", None)
    record = None
    if recorder is not None and is_transcription_upload(request.scope):
        record = request.state.run_record = RunRecord(request.headers.get("X-Client-Request-ID", ""), request_id)
    response = None
    try:
        response = await call_next(request)
    except asyncio.CancelledError:
        if record is not None:
            record.attributes["error.type"] = "cancelled"
            record.attributes.pop("input.sha256", None)
        raise
    finally:
        if record is not None and recorder is not None:
            with record.guard():
                record.finish(recorder, response.status_code if response is not None else None)

    duration = time.time() - start_time
    logger.info(f"[{request_id}] Completed in {duration:.2f}s - Status: {response.status_code}")

    response.headers["X-Request-ID"] = request_id
    return response


# 注册路由
app.include_router(api_router)


# 简单的健康检查
@app.get("/health")
async def health_check() -> dict[str, str]:
    return {
        "status": "healthy",
        "engine_type": app.state.engine_type if hasattr(app.state, "engine_type") else "unknown",
        "model": app.state.model_id if hasattr(app.state, "model_id") else "unknown",
    }


if __name__ == "__main__":
    app.state.enable_run_records = config.RUN_RECORDS
    log_config = deepcopy(LOGGING_CONFIG)
    if LOG_FILE is not None:
        log_config["formatters"]["service"] = {"format": _LOG_FORMAT, "datefmt": _LOG_DATE_FORMAT}
        log_config["handlers"]["stderr"] = {"class": "logging.StreamHandler", "formatter": "service"}
        log_config["handlers"]["file"] = {
            "()": _open_parent_log, "path": LOG_FILE, "formatter": "service",
        }
        log_config["root"] = {"handlers": ["stderr", "file"], "level": LOG_LEVEL}
        # The uvicorn logger does not propagate, so its errors need the file handler too.
        log_config["loggers"]["uvicorn"]["handlers"].append("file")

    # 开发模式启动
    uvicorn.run(app, host=HOST, port=PORT, log_config=log_config)
