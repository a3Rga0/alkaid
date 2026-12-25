"""Shared fake models for graph-level tests (pytest inserts this directory
on sys.path, so test modules import it as a plain module)."""

import json
from typing import Any

import httpx
import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


def provider_error(
    message: str = "rate limited", status: int = 429
) -> openai.RateLimitError:
    """A realistic openai.RateLimitError for fallback-chain tests."""
    request = httpx.Request("POST", "http://testserver/v1/chat/completions")
    response = httpx.Response(status, request=request, text=message)
    return openai.RateLimitError(message, response=response, body=None)


class RaisingFakeModel(BaseChatModel):
    """Raises one scripted provider error per call, then stops refusing.

    ``errors`` pops front-to-back: a call with an error left raises it
    before yielding anything (the stream-head failure the fallback
    wrapper switches on); once the list is empty the model yields one
    empty chunk, so pairing it ahead of a good fake in a chain exercises
    exactly one refused attempt.
    """

    errors: list[Any] = []
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "raising-fake"

    def bind_tools(self, tools, **kwargs):  # tools are ignored: the script drives responses
        return self

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        yield ChatGenerationChunk(message=AIMessageChunk(content=""))

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return ChatResult(generations=[ChatGeneration(message=AIMessageChunk(content=""))])


class FakeToolCallingModel(FakeMessagesListChatModel):
    """Accepts bind_tools as a no-op and returns itself, like a bound model."""

    def bind_tools(self, tools, **kwargs):  # tools are ignored: the script drives responses
        return self


def streamed_turn(
    thinking: str = "",
    text: str = "",
    tool_calls: list[dict] | None = None,
    message_id: str = "stream-1",
    thinking_via: str = "blocks",
) -> list[AIMessageChunk]:
    """The chunk sequence of one assistant turn, provider-style.

    Reasoning arrives as indexed ``thinking`` blocks, text as indexed
    ``text`` blocks, and each tool call as a first fragment carrying
    name+id followed by an argument tail - the shapes the merge
    algorithm and the delta events are exercised against. The last chunk
    carries the ``chunk_position='last'`` stop marker.
    """
    chunks: list[AIMessageChunk] = []
    next_index = 0
    if thinking:
        if thinking_via == "kwargs":
            # the production GLM shape: empty string content with the
            # fragment riding additional_kwargs (the subclass capture)
            chunks.append(
                AIMessageChunk(
                    content="",
                    additional_kwargs={"reasoning_content": thinking},
                    id=message_id,
                    tool_call_chunks=[],
                )
            )
        else:
            chunks.append(
                AIMessageChunk(
                    content=[{"type": "thinking", "thinking": thinking, "index": next_index}],
                    id=message_id,
                    tool_call_chunks=[],
                )
            )
            next_index += 1
    if text:
        chunks.append(
            AIMessageChunk(
                content=[{"type": "text", "text": text, "index": next_index}],
                id=message_id,
                tool_call_chunks=[],
            )
        )
        next_index += 1
    for position, call in enumerate(tool_calls or []):
        args_json = json.dumps(call.get("args", {}))
        split_at = max(1, len(args_json) // 2)
        chunks.append(
            AIMessageChunk(
                content="",
                id=message_id,
                tool_call_chunks=[
                    {
                        "name": call.get("name"),
                        "args": args_json[:split_at],
                        "id": call.get("id"),
                        "index": position,
                        "type": "tool_call_chunk",
                    }
                ],
            )
        )
        chunks.append(
            AIMessageChunk(
                content="",
                id=message_id,
                tool_call_chunks=[
                    {
                        "name": None,
                        "args": args_json[split_at:],
                        "id": None,
                        "index": position,
                        "type": "tool_call_chunk",
                    }
                ],
            )
        )
    if not chunks:
        chunks.append(AIMessageChunk(content="", id=message_id, tool_call_chunks=[]))
    return chunks[:-1] + [chunks[-1].model_copy(update={"chunk_position": "last"})]


class StreamingFakeModel(BaseChatModel):
    """Streams scripted assistant turns as real chunk sequences.

    ``turns`` holds one chunk list per model call; each call pops the
    next turn and streams its chunks one by one. Merging a turn's chunks
    yields the content and tool calls a whole-message fake would have
    returned, while per-chunk ``tool_calls`` stay partial parses - the
    contract the event layer is tested against.
    """

    turns: list[list[AIMessageChunk]] = []

    @property
    def _llm_type(self) -> str:
        return "streaming-fake"

    def bind_tools(self, tools, **kwargs):  # tools are ignored: the script drives responses
        return self

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ):
        turn = self.turns.pop(0) if self.turns else [AIMessageChunk(content="")]
        for chunk in turn:
            generation = ChatGenerationChunk(message=chunk)
            if run_manager is not None:
                run_manager.on_llm_new_token("", chunk=generation.message)
            yield generation

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        turn = self.turns.pop(0) if self.turns else [AIMessageChunk(content="")]
        merged: AIMessageChunk = turn[0]  # type: ignore[assignment]
        for chunk in turn[1:]:
            merged = merged + chunk
        return ChatResult(generations=[ChatGeneration(message=merged)])


def turn_from(
    thinking: str = "",
    text: str = "",
    tool_calls: list[dict] | None = None,
    message_id: str = "stream-1",
) -> list[AIMessageChunk]:
    """Alias of :func:`streamed_turn` for terse test tables."""
    return streamed_turn(thinking, text, tool_calls, message_id)


class MidStreamBreakModel(StreamingFakeModel):
    """Streams its scripted turn, then refuses mid-stream.

    The refusal lands AFTER chunks have left the stream (the produced
    path in the fallback wrapper): the wrapper advances the chain and
    re-raises, so the node-level retry resumes on the backup - the
    mid-stream break whose duplicate-prefix exposure is a documented
    inherited defect, exercised by the switch-event tests.
    """

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ):
        turn = self.turns.pop(0) if self.turns else [AIMessageChunk(content="")]
        for chunk in turn:
            yield ChatGenerationChunk(message=chunk)
        raise provider_error("stream broke mid-turn")
