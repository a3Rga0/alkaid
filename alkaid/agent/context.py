"""Context management: estimation, compaction, failure streaks, budget stop.

Everything here is a pure function over a message list, so the graph node
that uses them stays thin and every rule is unit-testable in isolation.

Compaction contract: the kept suffix must never orphan a tool result from
its proposing message. The library's trim offers no such guarantee (it
slices on token counts alone), so compact_history adds its own boundary
repair and asserts the invariant before returning; a violation is a bug
in this module and fails loudly rather than corrupting the conversation.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import cast

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately, trim_messages

from alkaid.config import ModelLimits, effective_max_output_tokens

REPEAT_ERROR_MINIMUM = 3
"""Consecutive same-tool same-error rounds before the model is nudged
onto a different approach."""

REPEAT_ERROR_ROUNDS_LOOKBACK = 50
"""How many trailing tool rounds the streak scan reads; older rounds
cannot be part of a current streak and need not be walked."""

STEER_MESSAGE_PREFIX = "steer-"
"""Prefix of the stable message id a drained steering row writes into the
messages channel. Compaction anchors these messages like the original
task: a steered instruction the run already acted on must never fall out
of the conversation, or the queue would consider it undelivered and
re-inject it every following turn (each injection re-arms the tool-round
budget, so the loop cannot end on its own)."""

DEFAULT_CONTEXT_THRESHOLD_TOKENS = 20_000
"""Compaction trigger when no context window is configured (the historic
fixed default)."""

DEFAULT_CONTEXT_TARGET_TOKENS = 16_000
"""Compaction trim target when no context window is configured."""

COMPACTION_RATIO_DEFAULT = 0.75
"""Fraction of the usable window at which compaction triggers when the
profile sets no ratio."""

COMPACTION_RATIO_MIN = 0.1
COMPACTION_RATIO_MAX = 0.95
"""Bounds for the configured ratio: high ratios leave no room for the
final model turn, and the ceiling matches the 0.8 target step."""

COMPACTION_TARGET_STEP = 0.8
"""The trim target as a fraction of the trigger threshold (16k of 20k in
the historic defaults)."""

CALIBRATION_RATIO_MIN = 0.25
CALIBRATION_RATIO_MAX = 8.0
"""Bounds for the usage-based estimate scaling: wide enough to correct a
4-chars-per-token heuristic on pure CJK text, narrow enough that one
wild report cannot paralyze or thrash compaction."""


def context_budget(limits: ModelLimits) -> tuple[int | None, int | None]:
    """Derive the compaction (threshold, target) from model limits.

    ceiling = window - (max_output_tokens or window // 8): the reserved
    output must survive alongside the context the model reads.
    threshold = floor(ceiling * ratio) with the ratio defaulted to 0.75
    and clamped to 0.1-0.95; target = floor(threshold * 0.8), the same
    step as the historic 16k/20k pair. A windowless configuration
    returns (None, None) and the caller keeps its fixed defaults.

    The reserve is capped by :func:`effective_max_output_tokens` first, so
    a configuration that would leave the prompt almost nothing compacts
    against a workable window instead of deriving a trigger that fires
    every turn and a target nothing can reach. The derived pair is
    therefore monotonic in the configured reserve and never degenerates
    to (0, 0). An archived row or an environment-derived limit never
    passes the edit-time gate, so this clamp is the only thing standing
    between such a pair and a run that refuses to start.
    """
    window = limits.context_window
    if window is None:
        return (None, None)
    output = limits.max_output_tokens if limits.max_output_tokens else window // 8
    output = effective_max_output_tokens(window, output) or 1
    if output >= window:
        output = max(window // 2, 1)
    ceiling = max(window - output, 1)
    ratio = limits.compaction_ratio
    ratio = COMPACTION_RATIO_DEFAULT if ratio is None else ratio
    ratio = min(max(ratio, COMPACTION_RATIO_MIN), COMPACTION_RATIO_MAX)
    threshold = int(ceiling * ratio)
    target = int(threshold * COMPACTION_TARGET_STEP)
    return (threshold, target)


def usage_calibration_ratio(
    estimated: int | None, actual: int | None
) -> float | None:
    """Provider-reported tokens divided by the heuristic estimate.

    None-safe on both sides: without a number to compare there is no
    calibration (the caller keeps the unscaled estimate). The ratio is
    clamped to 0.25-8.0 so a single anomalous report cannot swing the
    compaction trigger wildly.
    """
    if estimated is None or actual is None:
        return None
    if estimated <= 0 or actual <= 0:
        return None
    ratio = actual / estimated
    return min(max(ratio, CALIBRATION_RATIO_MIN), CALIBRATION_RATIO_MAX)


def scaled_history_tokens(estimated: int, ratio: float | None) -> int:
    """Fold a calibration ratio into a heuristic token estimate.

    A None ratio (no provider usage seen yet) keeps the estimate as-is,
    which is exactly the uncalibrated behavior.
    """
    if ratio is None:
        return estimated
    return int(estimated * ratio)


def estimate_history_tokens(messages: list[BaseMessage]) -> int:
    """Approximate token size of the history without implicit rescaling.

    The graph owns calibration through ``context_calibration``. Letting
    LangChain also scale from the latest AI message's usage metadata would
    apply provider calibration twice and could make the compaction trim
    budget several times larger than the configured context target.
    """
    return count_tokens_approximately(messages, use_usage_metadata_scaling=False)


def pairing_violations(messages: list[BaseMessage]) -> list[str]:
    """Every way this list breaks tool_call/tool_result pairing.

    A ToolMessage whose proposing AIMessage is absent is an orphan; an
    AIMessage whose tool_calls lost their results is unanswered. Either
    shape makes the conversation invalid for chat-completion APIs.
    """
    problems: list[str] = []
    seen_calls: set[str] = set()
    answered: set[str] = set()
    for msg in messages:
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls:
                seen_calls.add(cast(str, call["id"]))
        elif isinstance(msg, ToolMessage):
            answered.add(msg.tool_call_id)
            if msg.tool_call_id not in seen_calls:
                problems.append(
                    f"orphan ToolMessage {msg.id} (its proposing AIMessage is absent)"
                )
    for call_id in sorted(seen_calls - answered):
        problems.append(f"AIMessage tool_call {call_id} lost its ToolMessage")
    return problems


def _trailing_exchange(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The maximal contiguous tail block starting at the last AIMessage.

    That block carries the most recent proposal and all of its tool
    results - the exchange the model is about to be asked to continue
    from. Compaction must never drop it, or the next model turn would
    amnesia the very work just finished and likely re-propose it.
    """
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], AIMessage):
            return list(messages[index:])
    return list(messages[-1:]) if messages else []


def _repair_boundary(
    kept: list[BaseMessage], original: list[BaseMessage]
) -> list[BaseMessage]:
    """Fix the cut boundary of a kept suffix.

    Leading orphan ToolMessages (their proposing message fell below the
    cut) are dropped. The conversation's first HumanMessage - the user's
    original task - and every steered instruction (the ``steer-`` id
    prefix) are re-anchored at the head if the cut removed them: the
    model never loses sight of what it was asked to do, and the queue
    never loses sight of a steer it already delivered. Steering is
    ceiling-bounded, so the anchors are too - a handful of short user
    messages that cannot defeat the token target. Pairing is otherwise
    preserved by the suffix strategy: results follow their proposals in
    time, so a kept proposal keeps its results.
    """
    while kept and isinstance(kept[0], ToolMessage):
        kept = kept[1:]
    kept_ids = {m.id for m in kept}
    anchors: list[BaseMessage] = []
    first_human = next(
        (m for m in original if isinstance(m, HumanMessage)), None
    )
    if first_human is not None and first_human.id not in kept_ids:
        anchors.append(first_human)
        kept_ids.add(first_human.id)
    for msg in original:
        message_id = getattr(msg, "id", None)
        if (
            isinstance(msg, HumanMessage)
            and isinstance(message_id, str)
            and message_id.startswith(STEER_MESSAGE_PREFIX)
            and message_id not in kept_ids
        ):
            anchors.append(msg)
            kept_ids.add(message_id)
    if anchors:
        kept = [*anchors, *kept]
    # A single oversized trailing message can push the token cut past
    # everything (trim then returns nothing): the latest exchange is
    # re-appended even at the cost of overshooting the soft target, so a
    # huge tool result degrades compaction, not the model's memory.
    for msg in _trailing_exchange(original):
        if msg.id not in kept_ids:
            kept.append(msg)
            kept_ids.add(msg.id)
    return kept


def compact_history(
    messages: list[BaseMessage], max_tokens: int
) -> tuple[list[BaseMessage], list[RemoveMessage]]:
    """Trim history to a token budget, pairs intact, task anchored.

    Returns (kept, removals): ``kept`` is the surviving list, and
    ``removals`` holds one RemoveMessage per dropped id - the write-back
    shape the add_messages reducer needs to actually shrink state
    (returning the kept sublist alone would append, not replace). Removal
    ids are computed as exactly the current ids minus the kept ids, so
    every RemoveMessage names an existing message by construction.
    """
    kept = trim_messages(
        messages, max_tokens=max_tokens, token_counter="approximate", strategy="last"
    )
    kept = _repair_boundary(kept, messages)
    violations = pairing_violations(kept)
    if violations:
        raise RuntimeError(
            "compaction produced an invalid conversation: " + "; ".join(violations)
        )
    kept_ids = {m.id for m in kept}
    # Ids are assigned at construction and by the add_messages reducer, so
    # the declared ``str | None`` never reaches compaction.
    removals = [
        RemoveMessage(id=cast(str, m.id)) for m in messages if m.id not in kept_ids
    ]
    return kept, removals


def repeat_error_streak(
    messages: list[BaseMessage],
    minimum: int = REPEAT_ERROR_MINIMUM,
) -> tuple[str, str, int] | None:
    """Detect a trailing run of identical tool failures.

    Walks the tool rounds of the message list and reports (tool_name,
    error_code, count) when the last ``count`` rounds all failed with the
    same tool and the same error code, ``count >= minimum``; otherwise
    None. A failing shell command is NOT a tool failure (a non-zero exit
    is reported in a success-status envelope), so retried commands do not
    trip the streak; any interleaved success resets it.
    """
    rounds: list[tuple[str, str | None]] = []  # (tool_name, error_code or None)
    pending: dict[str, str] = {}
    for msg in messages[-REPEAT_ERROR_ROUNDS_LOOKBACK * 3 :]:
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls:
                pending[cast(str, call["id"])] = call["name"]
        elif isinstance(msg, ToolMessage):
            name = msg.name or pending.get(cast(str, msg.tool_call_id), "?")
            code: str | None = None
            if msg.status == "error":
                try:
                    code = json.loads(cast(str, msg.content))["error"]["code"]
                except (ValueError, KeyError, TypeError):
                    code = "UNKNOWN"
            rounds.append((name, code))
    while rounds and rounds[-1][1] is None:
        rounds.pop()
    if not rounds:
        return None
    tool, code = rounds[-1]
    count = 0
    for name, c in reversed(rounds):
        if name == tool and c == code:
            count += 1
        else:
            break
    if count >= minimum:
        return tool, code if code is not None else "", count
    return None


def repeat_error_message(tool: str, code: str, count: int) -> SystemMessage:
    """The nudge injected when a failure streak is detected."""
    return SystemMessage(
        content=(
            f"You called {tool} {count} times in a row and every call failed "
            f"with the same error code {code}. Repeating the identical call "
            "will keep failing. Change your approach - fix the arguments, "
            "gather more context first, or use a different tool - or stop "
            "and report the blocker honestly."
        )
    )


def budget_report_message(
    rounds: int, max_rounds: int, todos: Iterable[dict]
) -> AIMessage:
    """The synthesized report ending a run that spent its tool budget.

    Deterministic by design: the report states checked facts (round
    counts, todo statuses) rather than asking the model for prose, so the
    stop is honest even mid-task. ``run_termination`` in
    additional_kwargs marks the message as machine-written so consumers
    can tell it from a model reply.
    """
    todo_lines = [
        f"- [{item.get('status')}] {item.get('content')}" for item in todos
    ]
    parts = [
        f"Stopped after the tool-round budget: {rounds} rounds completed "
        f"(limit {max_rounds}).",
    ]
    if todo_lines:
        parts.append("Task list at the stop:")
        parts.extend(todo_lines[:20])
    parts.append(
        "Items still marked in_progress or pending were NOT finished - "
        "the stop ended the run mid-task. Continue by sending another "
        "message; the task list above says exactly where work stands."
    )
    return AIMessage(
        content="\n".join(parts),
        additional_kwargs={"run_termination": "budget"},
    )


def token_budget_message(
    run_usage: dict,
    thread_total_tokens: int | None,
    thread_total_cost_usd: float | None,
    max_total_tokens: int | None,
    max_cost_usd: float | None,
) -> AIMessage:
    """The synthesized report ending a run that crossed its spend budget.

    Same honest-report contract as :func:`budget_report_message`: checked
    numbers, no model prose, and ``run_termination`` marking the message
    as machine-written. The stop lands on a turn boundary - work already
    paid for stays in the conversation. The numbers state their own
    scope: input/output detail exists per run only, while the ceilings
    compare against the thread's cumulative totals, so the two never
    share a line and the user can raise the right budget.
    """
    parts = [
        "Stopped after the token/cost budget: the thread's cumulative "
        "usage crossed the configured ceiling."
    ]
    parts.append(
        f"This run spent: input {run_usage.get('input_tokens', 0)} tokens, "
        f"output {run_usage.get('output_tokens', 0)} tokens, "
        f"total {run_usage.get('total_tokens', 0)} tokens."
    )
    if thread_total_tokens is not None:
        parts.append(f"Thread cumulative: {thread_total_tokens} tokens.")
    if thread_total_cost_usd is not None:
        parts.append(f"Thread cumulative cost: ${thread_total_cost_usd:.4f}.")
    if max_total_tokens is not None:
        parts.append(f"Token ceiling: {max_total_tokens}.")
    if max_cost_usd is not None:
        parts.append(f"Cost ceiling: {max_cost_usd} USD.")
    parts.append(
        "Work completed so far is preserved in the conversation. Continue "
        "by raising the thread budget or sending another message."
    )
    return AIMessage(
        content="\n".join(parts),
        additional_kwargs={"run_termination": "budget"},
    )
