"""集中配置：从环境变量读取，启动时快速失败（fail fast）。

设计要点：
- 演示/离线场景默认使用 ``local`` 向量与 ``mock`` LLM，无需任何密钥；
- 切换到真实 provider 时，若缺少 API Key 会立即抛出 ``ConfigError``；
- 所有阈值均为强类型，pydantic-settings 在构造时即完成校验。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .errors import ConfigError


class Settings(BaseSettings):
    """全局配置，字段名对应大写环境变量。"""

    model_config = SettingsConfigDict(
        env_prefix="KBRAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # 运行模式：demo 强制本地/模拟后端；production 允许真实外部服务
    mode: Literal["demo", "production"] = "demo"

    # 切分参数
    chunk_max_chars: int = Field(default=700, gt=100, le=8000)
    chunk_min_chars: int = Field(default=120, gt=0, le=2000)
    chunk_overlap_chars: int = Field(default=80, ge=0, le=500)

    # 向量化
    embedding_provider: Literal["local", "openai"] = "local"
    embedding_dim: int = Field(default=256, gt=0, le=4096)
    embedding_model: str = "text-embedding-3-small"

    # 检索
    retrieval_top_k: int = Field(default=5, gt=0, le=50)
    rerank_candidate_n: int = Field(default=12, gt=0, le=100)

    # LLM
    llm_provider: Literal["mock", "openai"] = "mock"
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    @field_validator("chunk_min_chars")
    @classmethod
    def _min_not_exceed_max(cls, v: int, info) -> int:  # noqa: ANN001
        max_chars = info.data.get("chunk_max_chars")
        if max_chars is not None and v >= max_chars:
            raise ValueError("chunk_min_chars 必须小于 chunk_max_chars")
        return v

    @model_validator(mode="after")
    def _validate_external_backends(self) -> "Settings":
        """切换到真实外部服务时，缺少密钥立即失败。"""
        needs_key = self.embedding_provider == "openai" or self.llm_provider == "openai"
        if needs_key and not self.llm_api_key:
            raise ConfigError(
                "生产 provider 需要设置 KBRAG_LLM_API_KEY",
                detail="或使用默认 demo 模式（local + mock）离线运行",
            )
        if self.mode == "demo" and (
            self.embedding_provider == "openai" or self.llm_provider == "openai"
        ):
            raise ConfigError("demo 模式不允许 openai provider，请设置 KBRAG_MODE=production")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回全局唯一配置实例（进程级缓存）。"""
    try:
        return Settings()
    except ConfigError:
        raise
    except Exception as exc:  # pragma: no cover - pydantic 校验错误转类型化异常
        raise ConfigError("配置加载失败", detail=str(exc)) from exc
