"""Intent journal: the claim-then-execute record for side effects.

Every executed tool call is claimed (status "running") BEFORE its side
effect runs and completed (status "done", with the result payload) after.
That write-ahead ordering is what makes crash recovery honest: a "running"
record with no "done" means the outcome is unknown, and the correct answer
is a structured "execution uncertain" refusal - never a guessed success
and never a silent re-run. A "done" record whose result carries an error
envelope resolved without running (argument validation, permission
refusal) is also final.

This module is the in-process implementation of that protocol: plain
dict-backed records with the same interface a persistent implementation
provides, so the executor's code does not depend on where records live.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

LedgerStatus = Literal["running", "done"]
"""The two states a record moves through; anything else is unrepresentable."""


@dataclass
class LedgerRecord:
    """One tool call's journey through claim and completion."""

    tool_call_id: str
    tool_name: str
    args: dict
    status: LedgerStatus
    result: Any = None


class IntentLedger:
    """In-memory claim/done journal, written only by the executor."""

    def __init__(self) -> None:
        self._records: dict[str, LedgerRecord] = {}

    def claim(self, tool_call_id: str, tool_name: str, args: dict) -> None:
        """Record that execution is about to start for this call.

        Claiming an id that already has a record is a protocol breach -
        a second claim for one call is exactly the double execution the
        write-ahead ordering exists to expose - so it fails loudly
        instead of overwriting the earlier record.
        """
        if tool_call_id in self._records:
            raise ValueError(
                f"tool call {tool_call_id!r} was already claimed; a second claim "
                "would hide a double execution"
            )
        self._records[tool_call_id] = LedgerRecord(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            args=dict(args),
            status="running",
        )

    def done(self, tool_call_id: str, result: Any) -> None:
        """Record the outcome; only a claimed call can complete."""
        record = self._records.get(tool_call_id)
        if record is None:
            raise KeyError(f"tool call {tool_call_id!r} completed without being claimed")
        record.status = "done"
        record.result = result

    def lookup(self, tool_call_id: str) -> LedgerRecord | None:
        """The record for one call, or None when it was never claimed."""
        return self._records.get(tool_call_id)

    def records(self) -> list[LedgerRecord]:
        """Every record in claim order (for tests and audit reads)."""
        return list(self._records.values())
