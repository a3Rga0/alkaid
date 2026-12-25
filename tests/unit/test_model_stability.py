"""Model-layer stability: error classification, the fallback wrapper,
and profile-chain resolution. Everything here runs against fakes and
plain Settings objects - no graph, no server."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import openai
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from alkaid.agent.model import (
    ERROR_AUTH,
    ERROR_CONNECTION,
    ERROR_INVALID_REQUEST,
    ERROR_QUOTA_EXHAUSTED,
    ERROR_RATE_LIMITED,
    ERROR_SERVER_ERROR,
    ERROR_UNKNOWN,
    FallbackChatModel,
    ModelChainEntry,
    ModelRuntimeLog,
    SWITCHABLE_MODEL_ERRORS,
    build_chat_model_chain,
    chain_model_limits,
    classify_model_error,
    resolve_model_chain,
)
from alkaid.config import Settings
from langchain_openai.chat_models.base import OpenAIStreamServerError


def _response(status: int, text: str = "") -> httpx.Response:
    request = httpx.Request("POST", "http://testserver/v1/chat/completions")
    return httpx.Response(status, request=request, text=text)


def _rate_limit(message: str = "rate limited") -> openai.RateLimitError:
    return openai.RateLimitError(message, response=_response(429, message), body=None)


def _auth_error() -> openai.AuthenticationError:
    return openai.AuthenticationError("bad key", response=_response(401), body=None)


class ScriptedFake(BaseChatModel):
    """Streams scripted chunks; an exception item raises mid-stream.

    ``script`` holds one list per call; a list's items are chunks, except
    that a bare exception as the whole step fails the call at its head
    and an exception as the LAST item fails it after the chunks streamed
    (the mid-stream break).
    """

    script: list[Any] = []
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def bind_tools(self, tools, **kwargs):  # no-op: the script drives responses
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        step = self.script.pop(0) if self.script else []
        if isinstance(step, BaseException):
            raise step
        for item in step:
            if isinstance(item, BaseException):
                raise item
            yield ChatGenerationChunk(message=item)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls += 1
        step = self.script.pop(0) if self.script else []
        if isinstance(step, BaseException):
            raise step
        merged = None
        for item in step:
            if isinstance(item, BaseException):
                raise item
            merged = item if merged is None else merged + item
        return ChatResult(
            generations=[ChatGeneration(message=merged or AIMessageChunk(content=""))]
        )


def _chunks(*texts: str, usage: dict | None = None) -> list[AIMessageChunk]:
    made = [AIMessageChunk(content=text) for text in texts]
    if usage is not None:
        made.append(
            AIMessageChunk(content="", usage_metadata=usage, chunk_position="last")
        )
    return made


def _chain(*delegates: BaseChatModel, prices: list[tuple[float, float] | None] | None = None):
    count = len(delegates)
    price_pairs = prices or [None] * count
    return FallbackChatModel(
        delegates=list(delegates),
        labels=[f"p{i}" for i in range(count)],
        input_prices=[pair[0] if pair else None for pair in price_pairs],
        output_prices=[pair[1] if pair else None for pair in price_pairs],
        runtime_log=ModelRuntimeLog(),
    )


async def _collect(model: BaseChatModel) -> list[str]:
    out: list[str] = []
    async for message in model.astream([{"role": "user", "content": "hi"}]):
        if message.content:
            out.append(message.content if isinstance(message.content, str) else "")
    return out


# -- classification ---------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_rate_limit("Rate limit reached"), ERROR_RATE_LIMITED),
        (_rate_limit("You exceeded your current quota"), ERROR_QUOTA_EXHAUSTED),
        (_rate_limit("insufficient quota"), ERROR_QUOTA_EXHAUSTED),
        (_auth_error(), ERROR_AUTH),
        (
            openai.BadRequestError("bad request", response=_response(400), body=None),
            ERROR_INVALID_REQUEST,
        ),
        (
            openai.NotFoundError("no model", response=_response(404), body=None),
            ERROR_INVALID_REQUEST,
        ),
        (
            openai.APIConnectionError(request=httpx.Request("POST", "http://t")),
            ERROR_CONNECTION,
        ),
        (
            openai.InternalServerError("boom", response=_response(500), body=None),
            ERROR_SERVER_ERROR,
        ),
        (
            OpenAIStreamServerError(
                "stream broke",
                request=httpx.Request("POST", "http://t"),
                body=None,
            ),
            ERROR_SERVER_ERROR,
        ),
        (RuntimeError("anything else"), ERROR_UNKNOWN),
    ],
)
def test_classify_model_error_table(exc: BaseException, expected: str):
    assert classify_model_error(exc) == expected


def test_switchable_categories_are_the_transient_provider_troubles():
    assert SWITCHABLE_MODEL_ERRORS == {
        ERROR_RATE_LIMITED,
        ERROR_QUOTA_EXHAUSTED,
        ERROR_CONNECTION,
        ERROR_SERVER_ERROR,
    }
    assert ERROR_AUTH not in SWITCHABLE_MODEL_ERRORS
    assert ERROR_INVALID_REQUEST not in SWITCHABLE_MODEL_ERRORS


# -- the fallback wrapper ----------------------------------------------------


def test_switch_before_first_chunk_is_seamless_and_recorded():
    primary = ScriptedFake(script=[_rate_limit()])
    backup = ScriptedFake(script=[_chunks("hello ", "world")])
    wrapper = _chain(primary, backup)

    out = asyncio.run(_collect(wrapper))

    assert out == ["hello ", "world"]  # zero duplicate output
    assert primary.calls == 1 and backup.calls == 1
    switches = wrapper.runtime_log.drain_switches()
    assert switches == [
        {
            "from": "p0",
            "to": "p1",
            "reason": ERROR_RATE_LIMITED,
            "attempt": 1,
            "model": None,
        }
    ]
    assert wrapper.runtime_log.drain_switches() == []  # drain is destructive


def test_second_call_stays_on_the_backup():
    primary = ScriptedFake(script=[_rate_limit()])
    backup = ScriptedFake(script=[_chunks("a"), _chunks("b")])
    wrapper = _chain(primary, backup)

    assert asyncio.run(_collect(wrapper)) == ["a"]
    assert asyncio.run(_collect(wrapper)) == ["b"]
    assert primary.calls == 1  # never touched again after the switch


def test_auth_error_never_switches():
    primary = ScriptedFake(script=[_auth_error()])
    backup = ScriptedFake(script=[_chunks("backup")])
    wrapper = _chain(primary, backup)

    with pytest.raises(openai.AuthenticationError):
        asyncio.run(_collect(wrapper))
    assert backup.calls == 0
    assert wrapper.runtime_log.drain_switches() == []


def test_midstream_failure_advances_then_reraises():
    primary = ScriptedFake(
        script=[[AIMessageChunk(content="par"), _rate_limit()]]
    )
    backup = ScriptedFake(script=[_chunks("backup")])
    wrapper = _chain(primary, backup)

    with pytest.raises(openai.RateLimitError):
        asyncio.run(_collect(wrapper))
    # the switch is recorded even though the error re-raised: the node
    # retry that catches it resumes on the backup
    assert wrapper.runtime_log.drain_switches()[0]["to"] == "p1"
    assert wrapper.active_index == 1


def test_chain_exhaustion_reraises_the_original_error():
    primary = ScriptedFake(script=[_rate_limit()])
    backup = ScriptedFake(script=[_rate_limit()])
    wrapper = _chain(primary, backup)

    with pytest.raises(openai.RateLimitError):
        asyncio.run(_collect(wrapper))
    switches = wrapper.runtime_log.drain_switches()
    assert len(switches) == 1  # only p0 -> p1; exhaustion re-raises


def test_cost_sums_per_label_prices_exactly_and_voids_when_unpriced():
    primary = ScriptedFake(
        script=[
            [AIMessageChunk(content="", usage_metadata={
                "input_tokens": 500_000, "output_tokens": 100_000, "total_tokens": 600_000
            })],
            _rate_limit(),
        ]
    )
    backup = ScriptedFake(
        script=[[
            AIMessageChunk(content=""),
            AIMessageChunk(content="", usage_metadata={
                "input_tokens": 250_000, "output_tokens": 50_000, "total_tokens": 300_000
            }),
        ]]
    )
    wrapper = _chain(primary, backup, prices=[(1.0, 8.0), (2.0, 4.0)])
    asyncio.run(_collect(wrapper))  # primary serves, spending 600k tokens
    asyncio.run(_collect(wrapper))  # primary refuses, backup serves 300k
    # 0.5M*1 + 0.1M*8 + 0.25M*2 + 0.05M*4 = 0.5 + 0.8 + 0.5 + 0.2 = 2.0
    assert wrapper.runtime_cost_usd() == pytest.approx(2.0)

    # exact-value check with binary-clean numbers: 0.5M input at $11/M
    exact = _chain(
        ScriptedFake(script=[_chunks("x", usage={
            "input_tokens": 500_000, "output_tokens": 0, "total_tokens": 500_000
        })]),
        prices=[(11.0, 0.0)],
    )
    asyncio.run(_collect(exact))
    assert exact.runtime_cost_usd() == 5.5

    unpriced = _chain(
        ScriptedFake(script=[_chunks("x", usage={
            "input_tokens": 10, "output_tokens": 0, "total_tokens": 10
        })]),
        prices=[None],
    )
    asyncio.run(_collect(unpriced))
    assert unpriced.runtime_cost_usd() is None


def test_no_usage_costs_zero():
    wrapper = _chain(ScriptedFake(script=[_chunks("plain")]), prices=[(1.0, 1.0)])
    asyncio.run(_collect(wrapper))
    assert wrapper.runtime_cost_usd() == 0.0


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        # a genuine per-side split prices normally, a zero side included
        ({"input_tokens": 500_000, "output_tokens": 0, "total_tokens": 500_000}, 5.5),
        ({"input_tokens": 0, "output_tokens": 250_000, "total_tokens": 250_000}, 1.0),
        # the client library's zero-filled conversion of a grand-total-only
        # report is unpriceable, not free
        ({"input_tokens": 0, "output_tokens": 0, "total_tokens": 500_000}, None),
    ],
)
def test_grand_total_only_usage_is_unpriceable_not_free(usage, expected):
    """Compat endpoints that report only a total leave the per-side split
    missing (the client library fills both sides with zeros); pricing
    that as real zeros would understate spend in the one direction a
    cost guard must never err in."""
    wrapper = _chain(
        ScriptedFake(script=[_chunks("x", usage=usage)]), prices=[(11.0, 4.0)]
    )
    asyncio.run(_collect(wrapper))
    if expected is None:
        assert wrapper.runtime_cost_usd() is None
    else:
        assert wrapper.runtime_cost_usd() == pytest.approx(expected)


def test_raw_total_only_usage_record_is_unpriceable():
    """A usage record without any per-side keys (fed straight into the
    runtime log) is unpriceable for the same reason: no split, no
    honest price."""
    log = ModelRuntimeLog()
    log.record_usage(0, {"total_tokens": 500_000})
    wrapper = FallbackChatModel(
        delegates=[ScriptedFake(script=[])],
        labels=["only"],
        input_prices=[11.0],
        output_prices=[4.0],
        runtime_log=log,
    )
    assert wrapper.runtime_cost_usd() is None


def test_duplicate_labels_price_by_chain_position():
    """Two profiles may share a display label; usage is accounted by
    chain position, so each occurrence prices at its own rates instead
    of the first label match's."""
    first = ScriptedFake(
        script=[
            _chunks(
                "a",
                usage={"input_tokens": 100_000, "output_tokens": 0, "total_tokens": 100_000},
            ),
            _rate_limit(),
        ]
    )
    second = ScriptedFake(
        script=[
            _chunks(
                "b",
                usage={"input_tokens": 100_000, "output_tokens": 0, "total_tokens": 100_000},
            ),
        ]
    )
    shared = "shared"
    wrapper = FallbackChatModel(
        delegates=[first, second],
        labels=[shared, shared],
        input_prices=[2.0, 4.0],
        output_prices=[0.0, 0.0],
        runtime_log=ModelRuntimeLog(),
    )
    asyncio.run(_collect(wrapper))  # the first occurrence serves at $2/M
    asyncio.run(_collect(wrapper))  # switch (same label), the second at $4/M
    # 0.1M*$2 + 0.1M*$4 = 0.6; a first-index label lookup priced both at $2
    assert wrapper.runtime_cost_usd() == pytest.approx(0.6)


def test_generate_only_delegate_streams_one_whole_chunk():
    """A delegate that implements only ``_generate`` still streams through
    the wrapper: one whole-message chunk per call, the degradation its
    own public astream applies - not a NotImplementedError."""

    class _GenerateOnly(BaseChatModel):
        """Implements only ``_generate``, like the fake-messages-list doubles."""

        script: list[Any] = []
        calls: int = 0

        @property
        def _llm_type(self) -> str:
            return "generate-only"

        def bind_tools(self, tools, **kwargs):  # no-op: the script drives replies
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
            self.calls += 1
            step = self.script.pop(0) if self.script else []
            merged = None
            for item in step:
                merged = item if merged is None else merged + item
            return ChatResult(
                generations=[ChatGeneration(message=merged or AIMessageChunk(content=""))]
            )

    wrapper = _chain(_GenerateOnly(script=[_chunks("whole")]), prices=[(1.0, 1.0)])
    out = asyncio.run(_collect(wrapper))
    assert out == ["whole"]


def test_bind_tools_shares_the_runtime_log_by_identity():
    class _Rebinding(ScriptedFake):
        def bind_tools(self, tools, **kwargs):  # a delegate that really rebinds
            return _Rebinding(script=[])

    original = _Rebinding(script=[_chunks("x")])
    wrapper = _chain(original)
    bound = wrapper.bind_tools([])
    assert bound is not wrapper
    assert bound.runtime_log is wrapper.runtime_log
    assert bound.delegates[0] is not original  # delegates were re-bound


def test_generate_path_switches_too():
    primary = ScriptedFake(script=[_rate_limit()])
    backup = ScriptedFake(script=[_chunks("via generate")])
    wrapper = _chain(primary, backup)

    result = wrapper.invoke("hi")
    assert result.content == "via generate"
    assert wrapper.active_index == 1


# -- chain resolution --------------------------------------------------------


def _entry(profile_id: str, **fields) -> dict:
    base = {
        "label": f"Label {profile_id}",
        "model": f"model-{profile_id}",
        "base_url": "https://provider.example/v1",
        "api_key": None,
        "extra_body": None,
        "context_window": None,
        "max_output_tokens": None,
        "compaction_ratio": None,
        "fallback_profile": None,
        "input_price_per_million": None,
        "output_price_per_million": None,
    }
    base.update(fields)
    return base


def test_resolve_chain_follows_fallback_links_and_cuts_cycles():
    profiles = {
        "a": _entry("a", fallback_profile="b"),
        "b": _entry("b", fallback_profile="a"),
    }
    chain = resolve_model_chain(profiles, "a", Settings())
    assert [entry.profile_id for entry in chain] == ["a", "b"]  # a->b->a truncated


def test_resolve_chain_truncates_on_missing_link_and_depth():
    profiles = {
        "a": _entry("a", fallback_profile="ghost"),
        "b": _entry("b", fallback_profile="c"),
        "c": _entry("c", fallback_profile="d"),
        "d": _entry("d"),
    }
    broken = resolve_model_chain(profiles, "a", Settings())
    assert [entry.profile_id for entry in broken] == ["a"]
    deep = resolve_model_chain(profiles, "b", Settings())
    assert [entry.profile_id for entry in deep] == ["b", "c", "d"][:3]


def test_resolve_chain_env_fallback_is_depth_one_and_unpriced():
    chain = resolve_model_chain({}, None, Settings(model="env-model"))
    assert len(chain) == 1
    assert chain[0].profile_id is None
    assert chain[0].label == "env-model"
    assert chain[0].input_price is None and chain[0].output_price is None
    # unknown selection falls back to env, explicit picks win over it
    assert resolve_model_chain({}, "missing", Settings())[0].profile_id is None


def test_resolve_chain_overlays_profile_fields_on_env():
    profiles = {
        "a": _entry(
            "a",
            api_key="sk-profile",
            extra_body={"thinking": "off"},
            context_window=131072,
            input_price_per_million=0.5,
            output_price_per_million=2.0,
        )
    }
    (entry,) = resolve_model_chain(profiles, "a", Settings())
    assert entry.settings.model == "model-a"
    assert entry.settings.api_key == "sk-profile"
    assert entry.settings.context_window == 131072
    assert entry.input_price == 0.5 and entry.output_price == 2.0


def test_build_chat_model_chain_wraps_delegates_with_shared_log():
    entries = [
        ModelChainEntry("first", "a", Settings(model="m1"), 1.0, 2.0),
        ModelChainEntry("second", "b", Settings(model="m2"), None, None),
    ]
    built: list[Settings] = []

    def fake_builder(settings: Settings) -> BaseChatModel:
        built.append(settings)
        return ScriptedFake(script=[_chunks("ok")])

    wrapper = build_chat_model_chain(entries, builder=fake_builder)
    assert isinstance(wrapper, FallbackChatModel)
    assert [settings.model for settings in built] == ["m1", "m2"]
    assert wrapper.labels == ["first", "second"]
    assert wrapper.input_prices == [1.0, None]


# -- chain limits ------------------------------------------------------------


def test_chain_model_limits_narrows_the_window_to_the_smallest_configured():
    """A backup with a smaller window serves the same prompt after a
    switch, so the compaction gate must use the chain's minimum window,
    not the primary's."""
    entries = [
        ModelChainEntry("big", "a", Settings(context_window=200_000), None, None),
        ModelChainEntry("small", "b", Settings(context_window=32_000), None, None),
    ]
    assert chain_model_limits(entries).context_window == 32_000


def test_chain_model_limits_keeps_single_entry_and_windowless_backups():
    """A chain of one keeps its own limits untouched; entries without a
    configured window never constrain the minimum; a windowless primary
    still adopts a configured backup's window (the conservative gate)."""
    solo = chain_model_limits(
        [ModelChainEntry("solo", "a", Settings(context_window=64_000, compaction_ratio=0.5), None, None)]
    )
    assert solo.context_window == 64_000
    assert solo.compaction_ratio == 0.5

    mixed = chain_model_limits(
        [
            ModelChainEntry("win", "a", Settings(context_window=64_000), None, None),
            ModelChainEntry("none", "b", Settings(), None, None),
        ]
    )
    assert mixed.context_window == 64_000

    adopted = chain_model_limits(
        [
            ModelChainEntry("none", "a", Settings(), None, None),
            ModelChainEntry("win", "b", Settings(context_window=8_192), None, None),
        ]
    )
    assert adopted.context_window == 8_192

    windowless = chain_model_limits(
        [
            ModelChainEntry("a", "a", Settings(max_output_tokens=1_024), None, None),
            ModelChainEntry("b", "b", Settings(), None, None),
        ]
    )
    assert windowless.context_window is None
    assert windowless.max_output_tokens == 1_024


def test_bind_tools_wraps_runnable_bindings_back_into_chat_models():
    """A delegate whose bind_tools returns a plain runnable binding (the
    library's behavior for real OpenAI-compatible models) joins the
    chain through the chat-model adapter, keeping the wrapper a chat
    model with the bound model's name."""
    from alkaid.agent.model import build_chat_model

    real = build_chat_model(Settings(model="real-delegate"))
    wrapper = _chain(real, prices=[None])
    bound = wrapper.bind_tools([])
    assert isinstance(bound, FallbackChatModel)
    assert bound.runtime_log is wrapper.runtime_log
    assert bound.model_name == "real-delegate"
    assert bound.delegates[0] is not real  # the delegate was re-bound
