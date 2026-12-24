"""Chat model construction from application settings."""

from __future__ import annotations

from typing import Any

import openai
from langchain_core.messages import AIMessageChunk
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import OpenAIStreamServerError

from alkaid.config import Settings, chat_model_kwargs

REQUEST_TIMEOUT_S = 120.0
"""Per-request timeout for model calls, in seconds."""

MAX_RETRIES = 2
"""Transport-level retries performed by the OpenAI client before an error surfaces."""

TRANSIENT_MODEL_ERRORS: tuple[type[BaseException], ...] = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
    OpenAIStreamServerError,
)
"""Provider failures worth retrying at the graph level. Most wrapper
classes langchain-openai raises subclass the openai originals, so
isinstance catches both; the one exception is listed explicitly - the
in-band stream error wrapper, which only carries the bare APIError base
yet is documented retryable upstream. Client errors (auth, bad request,
not found) are absent on purpose: retrying them cannot succeed."""

def is_transient_model_error(exc: BaseException) -> bool:
    """Retry filter for the model node: transient provider trouble only."""
    return isinstance(exc, TRANSIENT_MODEL_ERRORS)


class ThinkingChatOpenAI(ChatOpenAI):
    """An OpenAI-compatible chat model that keeps provider reasoning deltas.

    OpenAI-compatible endpoints in the wider family (GLM, DeepSeek-style)
    stream their chain-of-thought as a ``reasoning_content`` field on each
    delta. The upstream chunk conversion reads a fixed field whitelist and
    drops everything else, so those deltas would arrive as empty-content
    chunks. This subclass re-attaches the fragment to
    ``additional_kwargs["reasoning_content"]`` on every assistant chunk:
    fragments concatenate automatically while chunks merge, so the
    aggregated message carries the full thinking text and each streamed
    chunk carries its own fragment.
    """

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> Any:
        """Convert one provider chunk, preserving ``reasoning_content``."""
        generation_chunk = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if generation_chunk is None:
            return None
        choices = chunk.get("choices") or chunk.get("chunk", {}).get("choices", [])
        if not choices:
            return generation_chunk
        delta = choices[0].get("delta") or {}
        reasoning = delta.get("reasoning_content")
        if (
            isinstance(reasoning, str)
            and reasoning
            and isinstance(generation_chunk.message, AIMessageChunk)
        ):
            generation_chunk.message.additional_kwargs["reasoning_content"] = reasoning
        return generation_chunk


def build_chat_model(settings: Settings | None = None) -> ThinkingChatOpenAI:
    """Build the configured OpenAI-compatible chat model."""
    kwargs = chat_model_kwargs(settings)
    return ThinkingChatOpenAI(
        timeout=REQUEST_TIMEOUT_S, max_retries=MAX_RETRIES, stream_usage=True, **kwargs
    )
