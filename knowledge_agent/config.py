"""Load knowledge settings without initializing network clients."""

import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
VECTOR_NAME = "multilingual_e5_small"
VECTOR_SIZE = 384


class ConfigurationError(ValueError):
    """Report missing or unsafe operator configuration."""


class Settings(BaseModel):
    """Keep cloud credentials out of representations and diagnostics."""

    model_config = ConfigDict(frozen=True)
    qdrant_url: str = ""
    qdrant_api_key: str = Field(default="", repr=False)
    qdrant_collection: str = "techresearch_knowledge_v1"
    data_dir: Path = PACKAGE_ROOT / ".knowledge"
    embedding_model: Literal["intfloat/multilingual-e5-small"] = EMBEDDING_MODEL
    deepseek_api_key: str = Field(default="", repr=False)
    deepseek_model: str = "deepseek-flash"
    deepseek_base_url: str = "https://api.deepseek.com"
    knowledge_tracing: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        """Read the example's environment, preserving explicit process overrides."""
        load_dotenv(PACKAGE_ROOT / ".env")
        directory = Path(
            os.getenv("KNOWLEDGE_DATA_DIR", str(PACKAGE_ROOT / ".knowledge"))
        )
        if not directory.is_absolute():
            directory = PACKAGE_ROOT / directory
        tracing = os.getenv("KNOWLEDGE_TRACING", "false").strip().lower()
        if tracing not in {"true", "false"}:
            msg = "KNOWLEDGE_TRACING 必须是 true 或 false。"
            raise ConfigurationError(msg)
        return cls(
            qdrant_url=os.getenv("QDRANT_URL", "").strip().rstrip("/"),
            qdrant_api_key=os.getenv("QDRANT_API_KEY", "").strip(),
            qdrant_collection=os.getenv(
                "QDRANT_COLLECTION", "techresearch_knowledge_v1"
            ),
            data_dir=directory.resolve(),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
            deepseek_base_url=os.getenv(
                "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
            ),
            knowledge_tracing=tracing == "true",
        )

    def require_qdrant(self) -> None:
        """Reject absent credentials and non-HTTPS database endpoints."""
        missing = [
            name
            for name, value in (
                ("QDRANT_URL", self.qdrant_url),
                ("QDRANT_API_KEY", self.qdrant_api_key),
            )
            if not value
        ]
        if missing:
            msg = "缺少配置：" + ", ".join(missing)
            raise ConfigurationError(msg)
        endpoint = urlsplit(self.qdrant_url)
        if (
            endpoint.scheme != "https"
            or not endpoint.hostname
            or endpoint.username
            or endpoint.password
            or endpoint.query
            or endpoint.fragment
        ):
            msg = "QDRANT_URL 必须是无内嵌凭据、查询参数或片段的 HTTPS 地址。"
            raise ConfigurationError(msg)
        if not self.qdrant_collection or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for c in self.qdrant_collection
        ):
            msg = "QDRANT_COLLECTION 只能包含字母、数字、下划线和连字符。"
            raise ConfigurationError(msg)
