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

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately, trim_messages

REPEAT_ERROR_MINIMUM = 3
"""Consecutive same-tool same-error rounds before the model is nudged
onto a different approach."""

REPEAT_ERROR_ROUNDS_LOOKBACK = 50
"""How many trailing tool rounds the streak scan reads; older rounds
cannot be part of a current streak and need not be walked."""


def estimate_history_tokens(messages: list[BaseMessage]) -> int:
    """Approximate token size of the history, calibrated when possible.

    The base heuristic counts 4 chars per token, which underestimates CJK
    text; ``use_usage_metadata_scaling`` rescales the total against the
    most recent model-reported usage (clamped to 1.0-1.25), so real
    provider numbers correct the estimate whenever one exists.
    """
    return count_tokens_approximately(messages, use_usage_metadata_scaling=True)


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
                seen_calls.add(call["id"])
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
    original task - is re-anchored at the head if the cut removed it, so
    the model never loses sight of what it was asked to do. Pairing is
    otherwise preserved by the suffix strategy: results follow their
    proposals in time, so a kept proposal keeps its results.
    """
    while kept and isinstance(kept[0], ToolMessage):
        kept = kept[1:]
    kept_ids = {m.id for m in kept}
    first_human = next(
        (m for m in original if isinstance(m, HumanMessage)), None
    )
    if first_human is not None and first_human.id not in kept_ids:
        kept = [first_human, *kept]
        kept_ids.add(first_human.id)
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
    removals = [
        RemoveMessage(id=m.id) for m in messages if m.id not in kept_ids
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
                pending[call["id"]] = call["name"]
        elif isinstance(msg, ToolMessage):
            name = msg.name or pending.get(msg.tool_call_id, "?")
            code: str | None = None
            if msg.status == "error":
                try:
                    code = json.loads(msg.content)["error"]["code"]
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
        return tool, code, count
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
