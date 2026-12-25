"""Application configuration.

The model backend is provider-agnostic behind the OpenAI-compatible
abstraction: any endpoint that speaks the OpenAI Chat Completions protocol
works by setting ALKAI_MODEL + ALKAI_BASE_URL + ALKAI_API_KEY. Secrets come
from environment variables or a local .env file (gitignored, never committed).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from pydantic import AliasChoices, Field, SecretStr, field_validator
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
    api_key: SecretStr = Field(
        default=SecretStr(""),
        description="API key for the OpenAI-compatible endpoint (masked in repr/logs)",
    )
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
    context_window: int | None = Field(
        default=None,
        description="Model context window in tokens; unset keeps the fixed compaction defaults",
    )
    max_output_tokens: int | None = Field(
        default=None,
        description="Output token ceiling injected as max_tokens; unset leaves the provider default",
    )
    compaction_ratio: float | None = Field(
        default=None,
        description="Fraction of the usable window at which compaction triggers (0.1-0.95, default 0.75)",
    )
    max_tool_rounds: int = Field(
        default=24,
        description="Tool-round budget per user turn; the run's recursion limit is sized against it",
    )
    bocha_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices(
            "bocha_api_key", "BOCHA_API_KEY", "ALKAI_BOCHA_API_KEY"
        ),
        description=(
            "API key for the Bocha web-search backend (env BOCHA_API_KEY or "
            "ALKAI_BOCHA_API_KEY, or the same names in .env); empty leaves "
            "web_search degraded to a structured unavailability envelope"
        ),
    )
    server_token: SecretStr = Field(
        default=SecretStr(""),
        description=(
            "Optional bearer token for the local API (ALKAI_SERVER_TOKEN). "
            "Unset keeps the loopback-only default; when set, /api requests "
            "must carry it via Authorization, X-Alkaid-Token, or the cookie "
            "the served frontend receives"
        ),
    )
    allowed_hosts: str = Field(
        default="",
        description=(
            "Comma-separated extra Host header names the local API accepts "
            "(ALKAI_ALLOWED_HOSTS) for LAN deployments; loopback, IP "
            "literals, and dotless names are always accepted"
        ),
    )

    @field_validator("extra_body_json")
    @classmethod
    def _json_shaped(cls, value: str) -> str:
        """Reject malformed JSON at settings-load time instead of at model construction."""
        if value.strip():
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError as e:
                raise ValueError(f"not valid JSON ({e.msg} at column {e.colno})") from e
            if not isinstance(parsed, dict):
                raise ValueError("must be a JSON object at the top level")
        return value


@lru_cache
def get_settings() -> Settings:
    """Process-wide cached settings (tests construct Settings() directly)."""
    return Settings()


@dataclass(frozen=True)
class ModelLimits:
    """Context limits one run is built with.

    The values come from a model profile when one resolves (per-run pick,
    then the activated profile, then inline overrides) and otherwise from
    the environment settings. Every field being None means "no configured
    limit", which keeps the graph's fixed compaction defaults in force.
    """

    context_window: int | None = None
    max_output_tokens: int | None = None
    compaction_ratio: float | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> "ModelLimits":
        """The limits carried by one settings object, reserve capped."""
        return cls(
            context_window=settings.context_window,
            max_output_tokens=effective_max_output_tokens(
                settings.context_window, settings.max_output_tokens
            ),
            compaction_ratio=settings.compaction_ratio,
        )


MIN_HISTORY_TOKENS = 2048
"""Prompt budget a run must keep whatever output reserve is configured.

Compaction can only trim down to what it must keep (the task message, the
tool-call pairs, the system prompt), so a reserve that leaves less than
this turns the trigger into a per-turn no-op that still overflows the
window."""


def effective_max_output_tokens(
    window: int | None, configured: int | None
) -> int | None:
    """The output reserve one run actually uses, capped so history keeps room.

    The provider call and the compaction math must agree: a reserve that
    leaves the prompt almost nothing either compacts every turn without ever
    shrinking (and then overflows) or asks for more output than the window
    can hold beside the prompt. Capping it at
    ``window - min(window // 2, MIN_HISTORY_TOKENS)`` keeps every legal
    configuration workable and makes the derived budget monotonic in the
    configured value. Without a configured window nothing can be derived, so
    the configured value stands.
    """
    if configured is None or window is None:
        return configured
    reserve = max(window - min(window // 2, MIN_HISTORY_TOKENS), 1)
    return min(configured, reserve)


def chat_model_kwargs(settings: Settings | None = None) -> dict:
    """Constructor kwargs for ChatOpenAI.

    use_responses_api=False forces the Chat Completions protocol:
    model-name-based routing can silently select the OpenAI Responses API,
    which most compatible servers (Zhipu/DeepSeek/vLLM) do not implement.

    max_output_tokens, when configured, is injected as max_tokens. A
    max_tokens key already present in extra_body wins and the injection
    is skipped: the profile API rejects that combination up front, and
    this fallback only covers env-only configurations where the explicit
    provider param is taken as the deliberate choice.

    The injected value is capped by :func:`effective_max_output_tokens`
    when a context window is configured, so a reserve that would leave no
    room for the prompt asks the provider for what the window can hold
    beside it - the same cap the compaction budget uses.
    """
    s = settings if settings is not None else get_settings()
    kwargs: dict = {
        "model": s.model,
        "api_key": s.api_key.get_secret_value(),
        "base_url": s.base_url,
        "use_responses_api": False,
    }
    extra_body: dict | None = None
    if s.extra_body_json.strip():
        extra_body = json.loads(s.extra_body_json)
        kwargs["extra_body"] = extra_body
    if s.max_output_tokens and not (extra_body and "max_tokens" in extra_body):
        kwargs["max_tokens"] = effective_max_output_tokens(
            s.context_window, s.max_output_tokens
        )
    return kwargs
