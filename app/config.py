"""Configuration management using Pydantic Settings.

Demonstrates production-grade config: typed settings, env var loading,
and validation at startup instead of scattered os.getenv calls.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "FDE Portfolio Service"
    environment: str = Field(default="dev", description="dev | staging | prod")
    log_level: str = "INFO"

    host: str = "0.0.0.0"
    port: int = 8000

    # Placeholder for the LLM endpoint that will be added in week 2.
    llm_api_base: str = "http://localhost:11434/v1"  # 原来是 ""，给默认值
    llm_api_key: str = "ollama"  # 本地不校验
    llm_model: str = "qwen3:8b"  # 新增
    llm_timeout_seconds: float = Field(default=30.0, gt=0, description="单次 LLM 调用超时")
    max_tool_steps: int = Field(default=8, ge=1, le=20, description="工具循环最大轮次")

    @property
    def is_prod(self) -> bool:
        return self.environment.lower() == "prod"


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor (fast, validated once)."""
    return Settings()
