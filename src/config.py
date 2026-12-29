"""
统一配置管理模块。
通过环境变量控制服务行为。
支持从 .env 文件加载配置。
"""

import os
import stat
from io import TextIOWrapper
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Literal

# 加载 .env 文件（如果存在）
from dotenv import load_dotenv

# 查找 .env 文件：优先使用项目根目录的 .env
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    # 尝试从当前工作目录加载
    load_dotenv()

# 引擎类型
EngineType = Literal["funasr", "mlx"]

# Deprecated startup fallbacks for one release. Use MODEL_ID to select the model.
ENGINE_TYPE: EngineType = os.getenv("ENGINE_TYPE", "funasr")  # type: ignore

# FunASR 默认模型
# NOTE: 使用 Paraformer 以支持说话人分离 (SPEC-007)
FUNASR_MODEL_ID = os.getenv(
    "FUNASR_MODEL_ID",
    "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
)

# MLX 默认模型
MLX_MODEL_ID = os.getenv("MLX_MODEL_ID", "mlx-community/Qwen3-ASR-1.7B-8bit")

# Startup model alias or full model ID.
MODEL_ID = os.getenv("MODEL_ID", None)
DEPRECATED_STARTUP_SETTINGS: tuple[str, ...] = tuple(
    name for name in ("ENGINE_TYPE", "FUNASR_MODEL_ID", "MLX_MODEL_ID") if os.getenv(name)
)


def get_model_id() -> str:
    """获取当前引擎应使用的模型 ID"""
    if MODEL_ID:
        return MODEL_ID
    if ENGINE_TYPE == "mlx":
        return MLX_MODEL_ID
    return FUNASR_MODEL_ID


# === 服务配置 ===
# Loopback by default: the API has no authentication. Set HOST=0.0.0.0 only on a trusted network.
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "50700"))
MAX_QUEUE_SIZE = int(os.getenv("MAX_QUEUE_SIZE", "50"))
WORKER_RETRY_AFTER_SECONDS = 5

# === 安全配置 ===
# 上传文件大小限制（MB）
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "200"))
# CORS 允许的源（默认仅本地，可设置为 * 放开）
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost,http://127.0.0.1")

# Unregistered model paths (mlx-community/..., iic/..., *funasr*) make the worker download
# and load whatever the request names. Off by default; only registry models and the
# startup model are requestable.
ALLOW_CUSTOM_MODELS = os.getenv("ALLOW_CUSTOM_MODELS", "false").lower() == "true"

# === 日志配置 ===
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
_log_file = os.getenv("LOG_FILE", "").strip()
LOG_FILE = Path(_log_file) if _log_file else None
LOG_FILE_MAX_BYTES = 10 * 1024 * 1024
LOG_FILE_BACKUP_COUNT = 5


def _open_private_log(filename: str, flags: int) -> int:
    fd = os.open(filename, flags | os.O_NONBLOCK, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"Log path is not a regular file: {filename}")
        os.fchmod(fd, 0o600)
    except OSError:
        os.close(fd)
        raise
    return fd


class _PrivateRotatingFileHandler(RotatingFileHandler):
    def _open(self) -> TextIOWrapper:
        # Rollover reopens through this method, so new files are private from creation.
        return open(
            self.baseFilename, "a", encoding=self.encoding, errors=self.errors,
            opener=_open_private_log,
        )


def open_log_file(path: Path) -> RotatingFileHandler:
    path.parent.mkdir(parents=True, exist_ok=True)
    return _PrivateRotatingFileHandler(
        path, maxBytes=LOG_FILE_MAX_BYTES, backupCount=LOG_FILE_BACKUP_COUNT, encoding="utf-8",
    )

# === 音频处理配置 ===
# 最大音频时长（分钟），超过则自动切片（仅 MLX 引擎）
MAX_AUDIO_DURATION_MINUTES = int(os.getenv("MAX_AUDIO_DURATION_MINUTES", "50"))

# 静音检测配置
SILENCE_THRESHOLD_SEC = float(os.getenv("SILENCE_THRESHOLD_SEC", "0.5"))
SILENCE_NOISE_DB = os.getenv("SILENCE_NOISE_DB", "-30dB")

# 音频归一化配置
AUDIO_SAMPLE_RATE = int(os.getenv("AUDIO_SAMPLE_RATE", "16000"))
AUDIO_BITRATE = os.getenv("AUDIO_BITRATE", "64k")


# === 模型空闲卸载配置 ===
# 模型空闲超时时间（秒）。超过此时间无请求，自动释放模型内存。
# 下次请求进来时会自动重新加载（首请求有 ~10-30s 加载延迟）。
# 设置为 0 表示禁用空闲卸载（模型永久驻留内存）。
MODEL_IDLE_TIMEOUT_SEC = int(os.getenv("MODEL_IDLE_TIMEOUT_SEC", "60"))

# Tokenizers 并行警告抑制
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Explicit cloud opt-in; key presence does not establish live acceptance.
DEEPGRAM_ENABLED = os.getenv("DEEPGRAM_ENABLED", "false").lower() == "true"
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
DEEPGRAM_TOTAL_TIMEOUT_SEC = max(1.0, min(1800.0, float(os.getenv("DEEPGRAM_TOTAL_TIMEOUT_SEC", "1800"))))
