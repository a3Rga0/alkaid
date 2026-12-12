"""Application configuration.

The model backend is provider-agnostic behind the OpenAI-compatible
abstraction: any endpoint that speaks the OpenAI Chat Completions protocol
works by setting ALKAI_MODEL + ALKAI_BASE_URL + ALKAI_API_KEY. Secrets come
from environment variables or a local .env file (gitignored, never committed).
"""

from __future__ import annotations

import json
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-driven settings. Prefix: ALKAI_ (real env vars beat .env)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="ALKAI_",
        extra="ignore",
    )

    model: str = Field(default="glm-5.3-flash", description="Model id sent to the provider")
    api_key: str = Field(default="", description="API key for the OpenAI-compatible endpoint")
    base_url: str = Field(
        default="https://open.bigmodel.cn/api/paas/v4",
        description="OpenAI-compatible base URL",
    )
    workspace: str = Field(
        default=".",
        description="Root directory that all file and shell tools are restricted to",
    )
    extra_body_json: str = Field(
        default="",
        description='Provider-specific params as JSON, e.g. \'{"thinking": {"type": "disabled"}}\'',
    )
    db_path: str = Field(
        default="alkaid.db",
        description="Local SQLite database file used for all persistence (checkpointer, events, ledger, memory)",
    )

    @field_validator("extra_body_json")
    @classmethod
    def _json_shaped(cls, value: str) -> str:
        """Reject malformed JSON at settings-load time instead of at model construction."""
        if value.strip():
            try:
                json.loads(value)
            except json.JSONDecodeError as e:
                raise ValueError(f"not valid JSON ({e.msg} at column {e.colno})") from e
        return value


@lru_cache
def get_settings() -> Settings:
    """Process-wide cached settings (tests construct Settings() directly)."""
    return Settings()


def chat_model_kwargs(settings: Settings | None = None) -> dict:
    """Constructor kwargs for ChatOpenAI.

    use_responses_api=False forces the Chat Completions protocol:
    model-name-based routing can silently select the OpenAI Responses API,
    which most compatible servers (Zhipu/DeepSeek/vLLM) do not implement.
    """
    s = settings if settings is not None else get_settings()
    kwargs: dict = {
        "model": s.model,
        "api_key": s.api_key,
        "base_url": s.base_url,
        "use_responses_api": False,
    }
    if s.extra_body_json.strip():
        kwargs["extra_body"] = json.loads(s.extra_body_json)
    return kwargs
