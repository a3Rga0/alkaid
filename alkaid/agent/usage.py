"""Usage accumulation: folding model-reported ``usage_metadata`` into totals.

One pure function shared by the runner (a run's live totals) and the
subagent task tool (a subagent run's own totals), so both accumulate the
same way without either importing the other.
"""

from __future__ import annotations


def merge_usage(total: dict | None, meta: dict) -> dict:
    """Fold one model turn's ``usage_metadata`` into a run-scoped total.

    Run-scoped by construction: the accumulator only ever sees chunks the
    current run's stream produced, so earlier runs in the same thread can
    never leak in. Nested detail dicts are copied before mutation, so the
    source message's metadata stays untouched.
    """
    if total is None:
        return {k: dict(v) if isinstance(v, dict) else v for k, v in meta.items()}
    for key, value in meta.items():
        if isinstance(value, (int, float)) and isinstance(total.get(key), (int, float)):
            total[key] += value
        elif isinstance(value, dict):
            bucket = total.get(key)
            if not isinstance(bucket, dict):
                bucket = {}
                total[key] = bucket
            for sub, amount in value.items():
                if isinstance(amount, (int, float)):
                    bucket[sub] = bucket.get(sub, 0) + amount
        elif key not in total:
            total[key] = value
    return total
