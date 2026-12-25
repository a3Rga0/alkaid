"""Unit tests for the context-budget and calibration pure functions."""

from __future__ import annotations

from alkaid.agent.context import (
    context_budget,
    scaled_history_tokens,
    token_budget_message,
    usage_calibration_ratio,
)
from alkaid.config import ModelLimits


def test_context_budget_derives_threshold_and_target():
    """The acceptance pair: a 200k window with an 8k output reserve and a
    0.75 ratio leaves 191,808 usable, 75% of which triggers compaction
    and 80% of that is the trim target."""
    threshold, target = context_budget(ModelLimits(200_000, 8_192, 0.75))
    assert threshold == 143_856
    assert target == 115_084


def test_context_budget_clamps_and_defaults():
    """A ratio past the ceiling computes at 0.95; a missing output reserve
    reserves window//8; a missing window disables derivation entirely."""
    # 0.98 clamps to 0.95: (200000 - 8192) * 0.95 -> 182217, * 0.8 -> 145773
    assert context_budget(ModelLimits(200_000, 8_192, 0.98)) == (182_217, 145_773)
    # A ratio below the floor computes at 0.1.
    assert context_budget(ModelLimits(200_000, 8_192, 0.01)) == (19_180, 15_344)
    # No output reserve: window//8 is reserved, then the default 0.75 ratio.
    assert context_budget(ModelLimits(200_000)) == (131_250, 105_000)
    # No window configured: the caller keeps its fixed defaults.
    assert context_budget(ModelLimits()) == (None, None)
    assert context_budget(ModelLimits(None, 8_192, 0.75)) == (None, None)


def test_usage_calibration_ratio():
    """The ratio is actual/estimated, None-safe, clamped to 0.25-8.0."""
    assert usage_calibration_ratio(500, 1_000) == 2.0
    assert usage_calibration_ratio(1_000, 500) == 0.5
    assert usage_calibration_ratio(None, 1_000) is None
    assert usage_calibration_ratio(500, None) is None
    assert usage_calibration_ratio(0, 1_000) is None
    assert usage_calibration_ratio(500, 0) is None
    # A wild 20x report clamps to the ceiling instead of swinging the gate.
    assert usage_calibration_ratio(100, 2_000) == 8.0
    assert usage_calibration_ratio(10_000, 100) == 0.25


def test_scaled_history_tokens():
    """The estimate scales by the ratio; a None ratio passes it through."""
    assert scaled_history_tokens(1_200, 2.0) == 2_400
    assert scaled_history_tokens(1_200, 0.5) == 600
    assert scaled_history_tokens(1_200, None) == 1_200


def test_token_budget_message_states_each_scope_separately():
    """The report keeps the run's own spend and the thread's cumulative
    totals on their own lines: the ceilings compare against the
    cumulative figures, while input/output detail exists per run only."""
    message = token_budget_message(
        {"input_tokens": 300, "output_tokens": 100, "total_tokens": 400},
        thread_total_tokens=550,
        thread_total_cost_usd=1.25,
        max_total_tokens=500,
        max_cost_usd=None,
    )
    text = str(message.content)
    assert message.additional_kwargs["run_termination"] == "budget"
    assert "This run spent: input 300 tokens, output 100 tokens, total 400 tokens." in text
    assert "Thread cumulative: 550 tokens." in text
    assert "Thread cumulative cost: $1.2500." in text
    assert "Token ceiling: 500." in text
    assert "Cost ceiling" not in text  # an unconfigured axis prints nothing


def test_token_budget_message_omits_unknown_cumulative_cost():
    """An unpriced live run makes the thread cost unknown: the report
    skips the line instead of claiming a zero cost."""
    message = token_budget_message({}, 100, None, 100, 2.0)
    text = str(message.content)
    assert "Thread cumulative: 100 tokens." in text
    assert "cumulative cost" not in text
    assert "Cost ceiling: 2.0 USD." in text
