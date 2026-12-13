"""Chat model construction from application settings."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from alkaid.config import Settings, chat_model_kwargs

REQUEST_TIMEOUT_S = 120.0
"""Per-request timeout for model calls, in seconds."""

MAX_RETRIES = 2
"""Transport-level retries performed by the OpenAI client before an error surfaces."""


def build_chat_model(settings: Settings | None = None) -> ChatOpenAI:
    """Build the configured OpenAI-compatible chat model."""
    kwargs = chat_model_kwargs(settings)
    return ChatOpenAI(timeout=REQUEST_TIMEOUT_S, max_retries=MAX_RETRIES, **kwargs)
