"""The reasoning-content capture that makes GLM thinking visible.

Chat Completions providers in the OpenAI-compatible family stream their
chain of thought as a ``reasoning_content`` delta field the upstream
conversion whitelist drops. The model subclass must re-attach every
fragment so the aggregated message carries the full thinking text.
"""

from __future__ import annotations

from langchain_core.messages import AIMessageChunk

from alkaid.agent.model import ThinkingChatOpenAI


def _model() -> ThinkingChatOpenAI:
    return ThinkingChatOpenAI(model="glm-test", api_key="test-key")


def _delta_chunk(reasoning: str | None, content: str = "") -> dict:
    delta: dict = {"content": content, "role": "assistant"}
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    return {"choices": [{"delta": delta, "index": 0}], "model": "glm-test"}


def test_reasoning_fragment_lands_in_additional_kwargs():
    model = _model()
    generation = model._convert_chunk_to_generation_chunk(
        _delta_chunk("Think "), AIMessageChunk, None
    )
    assert generation is not None
    assert generation.message.additional_kwargs["reasoning_content"] == "Think "


def test_fragments_concatenate_when_chunks_merge():
    model = _model()
    first = model._convert_chunk_to_generation_chunk(
        _delta_chunk("be"), AIMessageChunk, None
    )
    second = model._convert_chunk_to_generation_chunk(
        _delta_chunk("cause"), AIMessageChunk, None
    )
    merged = first.message + second.message
    assert merged.additional_kwargs["reasoning_content"] == "because"


def test_plain_delta_stays_untouched():
    model = _model()
    generation = model._convert_chunk_to_generation_chunk(
        _delta_chunk(None, "hello"), AIMessageChunk, None
    )
    assert generation is not None
    assert "reasoning_content" not in generation.message.additional_kwargs
    assert generation.message.content == "hello"


def test_usage_only_chunk_passes_through():
    model = _model()
    generation = model._convert_chunk_to_generation_chunk(
        {"choices": [], "usage": {"prompt_tokens": 1, "total_tokens": 3}},
        AIMessageChunk,
        None,
    )
    assert generation is not None
    assert "reasoning_content" not in generation.message.additional_kwargs
