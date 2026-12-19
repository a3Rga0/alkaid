"""Unit tests for the in-memory intent journal."""

import pytest

from alkaid.runtime.ledger import IntentLedger


def test_claim_then_done_records_the_journey():
    ledger = IntentLedger()
    ledger.claim("call_1", "write_file", {"path": "a.txt"})
    running = ledger.lookup("call_1")
    assert running is not None and running.status == "running"
    ledger.done("call_1", {"path": "a.txt", "action": "created"})
    done = ledger.lookup("call_1")
    assert done.status == "done"
    assert done.result == {"path": "a.txt", "action": "created"}
    assert done.args == {"path": "a.txt"}


def test_lookup_of_an_unclaimed_call_is_none():
    assert IntentLedger().lookup("nope") is None


def test_done_without_claim_is_an_error():
    with pytest.raises(KeyError, match="without being claimed"):
        IntentLedger().done("ghost", None)


def test_records_follow_claim_order():
    ledger = IntentLedger()
    ledger.claim("a", "read_file", {})
    ledger.claim("b", "run_command", {})
    ledger.done("a", None)
    assert [r.tool_call_id for r in ledger.records()] == ["a", "b"]
    assert [r.status for r in ledger.records()] == ["done", "running"]


def test_reclaiming_an_id_is_a_loud_protocol_breach():
    """A second claim for one call is exactly the double execution the
    ledger exists to expose: it must fail loudly, never overwrite."""
    ledger = IntentLedger()
    ledger.claim("a", "write_file", {"path": "old.txt"})
    with pytest.raises(ValueError, match="already claimed"):
        ledger.claim("a", "run_command", {"command": "x"})
    record = ledger.lookup("a")
    assert record.tool_name == "write_file"  # the original record stands
