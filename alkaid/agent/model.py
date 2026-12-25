"""Chat model construction from application settings."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping

import openai
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import OpenAIStreamServerError

from alkaid.config import (
    ModelLimits,
    Settings,
    chat_model_kwargs,
    effective_max_output_tokens,
)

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


ERROR_RATE_LIMITED = "rate_limited"
ERROR_QUOTA_EXHAUSTED = "quota_exhausted"
ERROR_AUTH = "auth"
ERROR_INVALID_REQUEST = "invalid_request"
ERROR_CONNECTION = "connection"
ERROR_SERVER_ERROR = "server_error"
ERROR_UNKNOWN = "unknown"
"""Stable vocabulary for :func:`classify_model_error`. The names travel
into run-failed payloads and fallback-switch records, so they are part of
the event protocol, not incidental strings."""

_QUOTA_MARKERS = ("insufficient quota", "exceeded your current quota", "quota")
"""Substrings that separate a spent billing account from plain throttling.
Heuristic on purpose: compatible endpoints word quota exhaustion
differently, and a misread only blurs the category name - both readings
are rate-limit shaped and equally eligible for fallback."""

SWITCHABLE_MODEL_ERRORS = frozenset(
    {ERROR_RATE_LIMITED, ERROR_QUOTA_EXHAUSTED, ERROR_CONNECTION, ERROR_SERVER_ERROR}
)
"""Error categories a fallback chain may downgrade past. Auth and
request-shape failures say the configuration is wrong, not the provider
is busy: retrying them on a cheaper model would burn the fallback for
nothing, so they fail the run as-is."""


def classify_model_error(exc: BaseException) -> str:
    """Bucket one model-layer exception into the stable error vocabulary.

    Quota detection precedes the generic rate-limit branch (a quota error
    IS a 429); the marker scan is case-insensitive over the message text
    because compatible providers word the shortage their own way. Order
    among the remaining branches follows specificity: auth, then request
    shape, then transport, then provider-side trouble, and anything
    unrecognized lands in ``unknown``.
    """
    if isinstance(exc, openai.RateLimitError):
        text = str(exc).lower()
        if any(marker in text for marker in _QUOTA_MARKERS):
            return ERROR_QUOTA_EXHAUSTED
        return ERROR_RATE_LIMITED
    if isinstance(exc, openai.AuthenticationError):
        return ERROR_AUTH
    if isinstance(exc, (openai.BadRequestError, openai.NotFoundError)):
        return ERROR_INVALID_REQUEST
    if isinstance(exc, openai.APIConnectionError):
        return ERROR_CONNECTION  # APITimeoutError subclasses this
    if isinstance(exc, (openai.InternalServerError, OpenAIStreamServerError)):
        return ERROR_SERVER_ERROR
    return ERROR_UNKNOWN


class ModelRuntimeLog:
    """One run's shared view of model-layer runtime facts.

    The fallback wrapper writes here and the runner drains it, so switch
    records survive the boundary between the graph's stream and the event
    protocol. Usage accumulates per chain position, not per profile
    label: two profiles may share a display label, and pricing a repeated
    label at its first occurrence would charge the wrong profile's
    rates, so the position is the only key cost can trust. A position
    without configured prices must void the whole run's cost rather than
    silently read as free. Single-threaded by construction (one driving
    task per run, one event loop).
    """

    def __init__(self) -> None:
        self._switches: list[dict] = []
        self._usage: dict[int, dict] = {}

    def record_switch(
        self, *, from_label: str, to_label: str, reason: str, attempt: int, model: str | None
    ) -> None:
        """Append one fallback advance; ``drain`` hands these to the runner."""
        self._switches.append(
            {
                "from": from_label,
                "to": to_label,
                "reason": reason,
                "attempt": attempt,
                "model": model,
            }
        )

    def drain_switches(self) -> list[dict]:
        """Return every pending switch record and clear the queue."""
        drained, self._switches = self._switches, []
        return drained

    def record_usage(self, position: int, meta: dict) -> None:
        """Fold one model turn's ``usage_metadata`` under its chain position."""
        bucket = self._usage.setdefault(position, {})
        for key, value in meta.items():
            if not isinstance(value, (int, float)):
                continue
            if isinstance(bucket.get(key), (int, float)):
                bucket[key] += value
            elif key not in bucket:
                bucket[key] = value

    def usage_by_position(self) -> dict[int, dict]:
        """A copy of the per-position usage accumulators."""
        return {position: dict(usage) for position, usage in self._usage.items()}


def _implements_streaming(delegate: BaseChatModel) -> bool:
    """Whether a delegate overrides any streaming primitive.

    Models that implement only ``_generate`` (test doubles among them)
    rely on the public ``astream``/``stream`` falling back to a whole
    invocation; the wrapper calls the private primitives directly, so it
    must apply the same degradation itself instead of surfacing the
    base-class ``NotImplementedError``.
    """
    return (
        type(delegate)._astream is not BaseChatModel._astream
        or type(delegate)._stream is not BaseChatModel._stream
    )


def _whole_message_chunk(message: AIMessage) -> AIMessageChunk:
    """One whole assistant message as a single chunk."""
    return AIMessageChunk(**{**message.model_dump(), "type": "AIMessageChunk"})


class _BoundRunnableModel(BaseChatModel):
    """Chat-model surface over a bound-tool runnable.

    The library's own ``bind_tools`` returns a plain runnable binding,
    not a chat model, for OpenAI-compatible delegates; the fallback chain
    needs every delegate to stay a chat model, so this adapter wraps the
    binding back into one. Streaming adapts the runnable's message
    chunks into generation chunks; the whole-message path wraps one
    invoke result.
    """

    runnable: Any

    @property
    def _llm_type(self) -> str:
        return "bound-runnable"

    @property
    def model_name(self) -> str | None:
        """The bound model's id, what run bookkeeping reports."""
        inner = getattr(self.runnable, "bound", None)
        return getattr(inner, "model_name", None)

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        async for message in self.runnable.astream(messages, stop=stop, **kwargs):
            chunk = (
                message
                if isinstance(message, AIMessageChunk)
                else _whole_message_chunk(message)
            )
            yield ChatGenerationChunk(message=chunk)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        for message in self.runnable.stream(messages, stop=stop, **kwargs):
            chunk = (
                message
                if isinstance(message, AIMessageChunk)
                else _whole_message_chunk(message)
            )
            yield ChatGenerationChunk(message=chunk)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:  # type: ignore[override]
        message = self.runnable.invoke(messages, stop=stop, **kwargs)
        return ChatResult(generations=[ChatGeneration(message=message)])


class FallbackChatModel(BaseChatModel):
    """A chat model that walks a profile chain when a provider refuses.

    Holds one delegate per profile in priority order. A switchable failure
    (rate limit, quota, connection, provider 5xx) before the first chunk
    of a call advances to the next delegate and retries the SAME call
    inside this stream, so the caller sees one seamless turn with zero
    duplicated output - the stream-head failure path where the historic
    duplicate-delta bug lived. A switchable failure after output has
    started still advances the active delegate (the node-level retry that
    catches the re-raise resumes on the backup) and then re-raises the
    original error: the mid-stream duplicate-delta exposure is inherited,
    unchanged on purpose. Fatal categories (auth, request shape) never
    switch - they re-raise immediately, whatever the position.

    Delegates without a streaming implementation degrade to one
    whole-message chunk per call, exactly what their own public
    ``astream`` would deliver.

    ``bind_tools`` binds every delegate and returns a wrapper sharing this
    instance's ``runtime_log`` (identity, not a copy): the runner drains
    the log through whichever handle the graph ended up calling, so a
    copy would hide the switches from the event stream.
    """

    delegates: list[BaseChatModel]
    labels: list[str]
    input_prices: list[float | None]
    output_prices: list[float | None]
    runtime_log: ModelRuntimeLog
    active_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "fallback"

    @property
    def _identifying_params(self) -> dict:
        return {"labels": list(self.labels)}

    @property
    def model_name(self) -> str | None:
        """The chain head's model id - what run bookkeeping reports."""
        return getattr(self.delegates[0], "model_name", None)

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        """Bind every delegate; the clone shares this wrapper's runtime log.

        A delegate whose ``bind_tools`` returns a chat model (test doubles
        that rebind to themselves) joins the chain as-is; one that returns
        a plain runnable binding (the library's own behavior for
        OpenAI-compatible models) is wrapped in a chat-model adapter, so
        the chain stays a list of chat models whichever binding style a
        delegate uses.
        """
        bound: list[BaseChatModel] = []
        for delegate in self.delegates:
            attempted = delegate.bind_tools(tools, **kwargs)
            bound.append(
                attempted
                if isinstance(attempted, BaseChatModel)
                else _BoundRunnableModel(runnable=attempted)
            )
        return FallbackChatModel(
            delegates=bound,
            labels=list(self.labels),
            input_prices=list(self.input_prices),
            output_prices=list(self.output_prices),
            runtime_log=self.runtime_log,
            active_index=self.active_index,
        )

    def runtime_cost_usd(self) -> float | None:
        """Cost of everything this wrapper streamed, or None if unpriceable.

        Any chain position that consumed tokens without both prices
        configured voids the total: a partial sum would understate spend,
        which is the one direction a cost guard must never err in. The
        same applies to usage the provider never split into input/output
        sides: compatible endpoints that report only a grand total leave
        the client library filling both sides with zeros, and pricing
        that as real zeros would report a paid turn as free - so a
        position with activity but an empty per-side split is unpriceable
        too, not costless.
        """
        total = 0.0
        priced = False
        for position, usage in self.runtime_log.usage_by_position().items():
            if not any(isinstance(v, (int, float)) and v for v in usage.values()):
                continue
            if not isinstance(position, int) or not 0 <= position < len(self.labels):
                return None
            input_price = self.input_prices[position]
            output_price = self.output_prices[position]
            if input_price is None or output_price is None:
                return None
            input_tokens = usage.get("input_tokens") or 0
            output_tokens = usage.get("output_tokens") or 0
            total_tokens = usage.get("total_tokens")
            if (
                isinstance(total_tokens, (int, float))
                and total_tokens > 0
                and input_tokens + output_tokens == 0
            ):
                # Activity with no per-side split: the prices have nothing
                # they can honestly price.
                return None
            total += input_tokens / 1_000_000 * input_price
            total += output_tokens / 1_000_000 * output_price
            priced = True
        return total if priced else 0.0

    def _advance(self, reason: str) -> bool:
        """Record a switch to the next delegate; False at the chain's end."""
        if self.active_index >= len(self.delegates) - 1:
            return False
        failed = self.active_index
        self.active_index = failed + 1
        self.runtime_log.record_switch(
            from_label=self.labels[failed],
            to_label=self.labels[self.active_index],
            reason=reason,
            attempt=failed + 1,
            model=getattr(self.delegates[self.active_index], "model_name", None),
        )
        return True

    def _note_usage(self, chunk: ChatGenerationChunk) -> None:
        meta = getattr(chunk.message, "usage_metadata", None)
        if isinstance(meta, dict):
            self.runtime_log.record_usage(self.active_index, meta)

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        """Stream from the active delegate, switching at stream heads.

        The delegates are called without a run manager on purpose: the
        platform's own ``astream`` fires the token callbacks for whatever
        ``_astream`` yields, so forwarding one would double-report every
        token.
        """
        while True:
            delegate = self.delegates[self.active_index]
            produced = False
            try:
                if not _implements_streaming(delegate):
                    # Generate-only delegate: one whole-message chunk, the
                    # same degradation its own public astream applies.
                    message = await delegate.ainvoke(messages, stop=stop, **kwargs)
                    chunk = ChatGenerationChunk(message=_whole_message_chunk(message))
                    produced = True
                    self._note_usage(chunk)
                    yield chunk
                    return
                async for chunk in delegate._astream(  # noqa: SLF001 - wrapper delegates by design
                    messages, stop=stop, **kwargs
                ):
                    produced = True
                    self._note_usage(chunk)
                    yield chunk
                return
            except Exception as exc:
                if classify_model_error(exc) not in SWITCHABLE_MODEL_ERRORS:
                    raise
                advanced = self._advance(classify_model_error(exc))
                if not advanced or produced:
                    # Chain exhausted, or output already left this stream:
                    # the re-raise keeps the node-level retry in charge.
                    raise

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        """Sync twin of ``_astream`` for callers that invoke the wrapper."""
        while True:
            delegate = self.delegates[self.active_index]
            produced = False
            try:
                if not _implements_streaming(delegate):
                    # Generate-only delegate: one whole-message chunk, the
                    # same degradation its own public stream applies.
                    message = delegate.invoke(messages, stop=stop, **kwargs)
                    chunk = ChatGenerationChunk(message=_whole_message_chunk(message))
                    produced = True
                    self._note_usage(chunk)
                    yield chunk
                    return
                for chunk in delegate._stream(  # noqa: SLF001 - wrapper delegates by design
                    messages, stop=stop, **kwargs
                ):
                    produced = True
                    self._note_usage(chunk)
                    yield chunk
                return
            except Exception as exc:
                if classify_model_error(exc) not in SWITCHABLE_MODEL_ERRORS:
                    raise
                advanced = self._advance(classify_model_error(exc))
                if not advanced or produced:
                    raise

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:  # type: ignore[override]
        """Non-streaming twin: switch before any partial result exists."""
        while True:
            delegate = self.delegates[self.active_index]
            try:
                result = delegate._generate(  # noqa: SLF001 - wrapper delegates by design
                    messages, stop=stop, **kwargs
                )
            except Exception as exc:
                if classify_model_error(exc) not in SWITCHABLE_MODEL_ERRORS:
                    raise
                if not self._advance(classify_model_error(exc)):
                    raise
                continue
            for generation in result.generations:
                meta = getattr(generation.message, "usage_metadata", None)
                if isinstance(meta, dict):
                    self.runtime_log.record_usage(self.active_index, meta)
            return result


MAX_CHAIN_DEPTH = 3
"""Profiles one run's fallback chain may hold. The first entry is the
chosen model; the rest are its fallback_profile links. Three keeps a
rate-limited primary plus two safety nets without unbounded retry
latency stacked on the client and node retries."""


@dataclass(frozen=True)
class ModelChainEntry:
    """One link of a resolved model chain.

    ``settings`` is the fully overlaid configuration for that entry
    (profile fields over the environment), ``label`` names it in switch
    events, and the prices (USD per million tokens) cost the run when
    that entry serves traffic. ``profile_id`` is None for the
    environment entry, which is always the chain's last resort and never
    has prices attached.
    """

    label: str
    profile_id: str | None
    settings: Settings
    input_price: float | None
    output_price: float | None


def _profile_entry(profile_id: str, credentials: dict, env: Settings) -> ModelChainEntry:
    """Overlay one profile's credentials onto the environment settings."""
    update: dict = {"model": credentials["model"], "base_url": credentials["base_url"]}
    if credentials.get("api_key"):
        update["api_key"] = credentials["api_key"]
    extra_body = credentials.get("extra_body")
    if isinstance(extra_body, dict):
        import json

        update["extra_body_json"] = json.dumps(extra_body, ensure_ascii=False)
    for key in ("context_window", "max_output_tokens", "compaction_ratio"):
        if credentials.get(key) is not None:
            update[key] = credentials[key]
    return ModelChainEntry(
        label=str(credentials.get("label") or profile_id),
        profile_id=profile_id,
        settings=env.model_copy(update=update),
        input_price=credentials.get("input_price_per_million"),
        output_price=credentials.get("output_price_per_million"),
    )


def resolve_model_chain(
    profiles: Mapping[str, dict],
    selected: str | None,
    env: Settings,
    inline: Mapping[str, Any] | None = None,
) -> list[ModelChainEntry]:
    """Resolve the priority chain of model configurations for one run.

    ``profiles`` maps profile id to its credentials row; ``selected`` is
    the explicit per-run pick (which the caller has already merged with
    the stored activation - explicit wins there). The selected profile
    heads the chain, its ``fallback_profile`` link follows, then that
    profile's link, up to :data:`MAX_CHAIN_DEPTH` entries. A missing or
    cyclic link truncates the chain instead of failing the run: a broken
    fallback is degraded resilience, not a broken run. When no profile
    resolves, the chain is the single environment entry (inline stored
    model overrides applied when given) - depth one, unpriced.

    Callers sizing a run's compaction from a chain should read the
    limits through :func:`chain_model_limits`, which narrows the context
    window to the smallest one configured anywhere in the chain instead
    of trusting the head entry alone.
    """
    entries: list[ModelChainEntry] = []
    seen: set[str] = set()
    current = selected if isinstance(selected, str) and selected in profiles else None
    while current is not None and current not in seen and len(entries) < MAX_CHAIN_DEPTH:
        seen.add(current)
        entries.append(_profile_entry(current, profiles[current], env))
        nxt = profiles[current].get("fallback_profile")
        current = nxt if isinstance(nxt, str) and nxt in profiles else None
    if not entries:
        overlay = (
            {key: inline[key] for key in ("model", "base_url", "api_key") if key in inline}
            if inline
            else {}
        )
        settings = env.model_copy(update=overlay) if overlay else env
        entries.append(
            ModelChainEntry(
                label=settings.model,
                profile_id=None,
                settings=settings,
                input_price=None,
                output_price=None,
            )
        )
    return entries


def chain_model_limits(entries: Iterable[ModelChainEntry]) -> ModelLimits:
    """Context limits for one resolved chain: the head entry's limits with
    the context window narrowed to the chain's smallest configured one.

    Compaction must gate history every profile in the chain may serve:
    after a fallback switch a backup with a smaller window receives the
    same prompt, and a threshold sized to the head's window alone turns
    into an invalid-request failure on the backup - fatal to the run, so
    the conservative minimum is the right gate. Entries without a
    configured window do not constrain the minimum (the historic fixed
    defaults cover them), and a single-entry chain keeps its own value
    untouched, window included. The output reserve is capped against the
    narrowed window too, so a backup is never asked for more output than
    it can hold beside the prompt.
    """
    materialized = list(entries)
    limits = ModelLimits.from_settings(materialized[0].settings)
    if len(materialized) < 2:
        return limits
    windows = [
        entry.settings.context_window
        for entry in materialized
        if entry.settings.context_window is not None
    ]
    if windows:
        narrowed = min(windows)
        return replace(
            limits,
            context_window=narrowed,
            max_output_tokens=effective_max_output_tokens(
                narrowed, limits.max_output_tokens
            ),
        )
    return limits


def build_chat_model_chain(
    entries: Iterable[ModelChainEntry],
    builder=None,
) -> FallbackChatModel:
    """Build the fallback wrapper over one resolved chain.

    ``builder`` constructs each delegate; it defaults to
    :func:`build_chat_model`, and callers resolve the name in their own
    module namespace so test seams keep working.
    """
    build = builder if builder is not None else build_chat_model
    materialized = list(entries)
    return FallbackChatModel(
        delegates=[build(entry.settings) for entry in materialized],
        labels=[entry.label for entry in materialized],
        input_prices=[entry.input_price for entry in materialized],
        output_prices=[entry.output_price for entry in materialized],
        runtime_log=ModelRuntimeLog(),
    )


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
