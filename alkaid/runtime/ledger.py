"""Intent journal: the claim-then-execute record for side effects.

Every executed tool call is claimed (status "running") BEFORE its side
effect runs and completed (status "done", with the result content) after.
That write-ahead ordering is what makes crash recovery honest: a "running"
record with no "done" means the outcome is unknown, and the correct answer
is a structured "execution uncertain" refusal - never a guessed success
and never a silent re-run. A "done" record whose content carries an error
envelope resolved without running (argument validation, permission
refusal) is also final.

Records are keyed by ``(thread_id, tool_call_id)``: two conversations may
propose calls with the same model-generated id, and a resumed run replays
a call under its original id, so the thread is part of the identity.

``LedgerProtocol`` is the surface the executor depends on. The in-process
implementation below treats a second entry for one call as a loud breach:
within one live run nothing explains re-entering an id, and a second
entry is exactly the double execution this journal exists to expose. A
persistent implementation instead triages the re-entry, because after a
crash the replay of a call is expected: it distinguishes "running"
(uncertain outcome, refuse) from "done" (reusable recorded result) from
"no record" (safe to execute).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

LedgerStatus = Literal["running", "done"]
"""The two states a record moves through; anything else is unrepresentable."""


@dataclass
class ClaimOutcome:
    """What the executor may do with a call after entering it in the journal.

    ``execute``: no record existed, the claim row is committed, and the
    side effect may run. ``reuse``: a completed record exists; its
    ``result_content``/``result_status`` are the exact text and error
    flag the model saw (or would have seen) and must be returned instead
    of re-running. ``uncertain``: the claim row exists with no recorded
    outcome; the call must not run and must be reported as unknown.
    """

    action: Literal["execute", "reuse", "uncertain"]
    result_content: str | None = None
    result_status: str = "success"


@dataclass
class LedgerRecord:
    """One tool call's journey through claim and completion."""

    thread_id: str
    tool_call_id: str
    tool_name: str
    args: dict
    status: LedgerStatus
    content: str | None = None
    artifact: Any = None
    result_status: str = "success"


class LedgerProtocol(Protocol):
    """The journal surface the executor consumes.

    ``enter`` commits the claim before returning, so a crash any time
    after it leaves an honest trace; ``done`` records the model-facing
    content, the ToolMessage error flag that content carried, and the
    UI artifact of the same result.
    """

    def enter(
        self, thread_id: str, tool_call_id: str, tool_name: str, args: dict
    ) -> ClaimOutcome: ...

    def done(
        self,
        thread_id: str,
        tool_call_id: str,
        content: str,
        artifact: Any = None,
        result_status: str = "success",
    ) -> None: ...


class IntentLedger:
    """In-memory claim/done journal, written only by the executor.

    A second ``enter`` for one call raises instead of overwriting or
    triaging: this journal does not survive a crash, so within a live run
    a repeated entry can only be the double execution it exists to
    expose. The persistent implementation in ``runtime.storage`` carries
    the crash-recovery triage instead.
    """

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], LedgerRecord] = {}

    def enter(
        self, thread_id: str, tool_call_id: str, tool_name: str, args: dict
    ) -> ClaimOutcome:
        """Record that execution is about to start for this call.

        Entering an id that already has a record is a protocol breach -
        a second claim for one call is exactly the double execution the
        write-ahead ordering exists to expose - so it fails loudly
        instead of overwriting the earlier record.
        """
        key = (thread_id, tool_call_id)
        if key in self._records:
            raise ValueError(
                f"tool call {tool_call_id!r} was already claimed; a second claim "
                "would hide a double execution"
            )
        self._records[key] = LedgerRecord(
            thread_id=thread_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            args=dict(args),
            status="running",
        )
        return ClaimOutcome(action="execute")

    def done(
        self,
        thread_id: str,
        tool_call_id: str,
        content: str,
        artifact: Any = None,
        result_status: str = "success",
    ) -> None:
        """Record the outcome; only a claimed call can complete."""
        record = self._records.get((thread_id, tool_call_id))
        if record is None:
            raise KeyError(
                f"tool call {tool_call_id!r} completed without being claimed"
            )
        record.status = "done"
        record.content = content
        record.artifact = artifact
        record.result_status = result_status

    def lookup(self, thread_id: str, tool_call_id: str) -> LedgerRecord | None:
        """The record for one call, or None when it was never claimed."""
        return self._records.get((thread_id, tool_call_id))

    def records(self) -> list[LedgerRecord]:
        """Every record in claim order (for tests and audit reads)."""
        return list(self._records.values())
