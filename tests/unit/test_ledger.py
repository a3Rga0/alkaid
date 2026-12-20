"""Unit tests for the in-memory intent journal."""

import pytest

from alkaid.runtime.ledger import ClaimOutcome, IntentLedger


def test_enter_then_done_records_the_journey():
    ledger = IntentLedger()
    outcome = ledger.enter("t1", "call_1", "write_file", {"path": "a.txt"})
    assert outcome.action == "execute"
    running = ledger.lookup("t1", "call_1")
    assert running is not None and running.status == "running"
    ledger.done("t1", "call_1", "wrote a.txt", {"bytes": 10})
    done = ledger.lookup("t1", "call_1")
    assert done.status == "done"
    assert done.content == "wrote a.txt"
    assert done.artifact == {"bytes": 10}
    assert done.result_status == "success"
    assert done.args == {"path": "a.txt"}


def test_done_records_the_outcomes_error_flag():
    ledger = IntentLedger()
    ledger.enter("t1", "call_e", "run_command", {})
    ledger.done("t1", "call_e", '{"error": {}}', result_status="error")
    assert ledger.lookup("t1", "call_e").result_status == "error"


def test_enter_returns_execute_for_a_fresh_call():
    ledger = IntentLedger()
    assert ledger.enter("t1", "call_1", "read_file", {}).action == "execute"


def test_lookup_of_an_unclaimed_call_is_none():
    assert IntentLedger().lookup("t1", "nope") is None


def test_lookup_is_scoped_to_the_thread():
    """The same model-generated id in another thread is another call."""
    ledger = IntentLedger()
    ledger.enter("t1", "call_1", "write_file", {"path": "a.txt"})
    assert ledger.lookup("t2", "call_1") is None


def test_done_without_claim_is_an_error():
    with pytest.raises(KeyError, match="without being claimed"):
        IntentLedger().done("t1", "ghost", None)


def test_records_follow_claim_order():
    ledger = IntentLedger()
    ledger.enter("t1", "a", "read_file", {})
    ledger.enter("t1", "b", "run_command", {})
    ledger.done("t1", "a", "ok")
    assert [r.tool_call_id for r in ledger.records()] == ["a", "b"]
    assert [r.status for r in ledger.records()] == ["done", "running"]


def test_reentering_an_id_is_a_loud_protocol_breach():
    """A second entry for one call is exactly the double execution the
    ledger exists to expose: it must fail loudly, never overwrite. The
    in-memory journal cannot survive a crash, so within a live run a
    repeated entry has no honest explanation; the SQLite implementation
    carries the crash-recovery triage instead."""
    ledger = IntentLedger()
    ledger.enter("t1", "a", "write_file", {"path": "old.txt"})
    with pytest.raises(ValueError, match="already claimed"):
        ledger.enter("t1", "a", "run_command", {"command": "x"})
    record = ledger.lookup("t1", "a")
    assert record.tool_name == "write_file"  # the original record stands


def test_claim_outcome_holds_the_reusable_content():
    outcome = ClaimOutcome(action="reuse", result_content="cached")
    assert outcome.action == "reuse"
    assert outcome.result_content == "cached"
