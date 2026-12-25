"""Real-model end-to-end: fix the fixture's planted bug, unattended.

The scenario is the milestone's acceptance loop: locate the reserved bug
in calculator/core.py, write a todo plan, fix it, run the project's
pytest, repair again if it fails, and summarize the diff plus the
verification result - all without a human in the loop (yolo mode; the
dangerous-command guardrail still denies in every mode). Gated on a
configured API key; the 2-of-3 pass rule is judged at the confirmation
gate by running this suite three times, not inside the test.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from alkaid.agent.run_once import run_task


def _api_key_available() -> bool:
    try:
        from alkaid.config import get_settings

        return bool(get_settings().api_key.get_secret_value())
    except Exception:  # noqa: BLE001 - a broken environment just skips
        return False


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not _api_key_available(), reason="no ALKAI_API_KEY configured"),
]


async def test_unattended_bug_fix_loop(demo_project_copy: Path, tmp_path: Path, monkeypatch):
    # Keep run logs out of the repository's logs/ directory.
    monkeypatch.chdir(tmp_path)
    task = (
        "The function mean() in calculator/core.py has a bug: it divides by "
        "len(values) - 1 instead of len(values). Your FIRST tool call must be "
        "todo_write with a short plan (locate, fix, verify, summarize), and "
        "you must update the list as each item starts or completes. Then read "
        "the file, fix the bug, run python -m pytest -q in the workspace to "
        "verify, fix again if any test still fails, and finish with a summary "
        "of the change and the verification result."
    )
    outcome = await run_task(
        task,
        workspace=str(demo_project_copy),
        permission_mode="yolo",
        thread_id="e2e-fix-bug",
    )

    # The bug is fixed in the file itself (the module docstring may still
    # quote the old expression, so the assertion targets the fixed form).
    core = (demo_project_copy / "calculator" / "core.py").read_text(encoding="utf-8")
    assert "return sum(values) / len(values)" in core

    # The project's own suite is green in a fresh interpreter (no stale
    # bytecode: the copy fixture excluded __pycache__).
    verify = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(demo_project_copy),
        capture_output=True,
        timeout=180,
    )
    assert verify.returncode == 0, verify.stdout.decode("utf-8", errors="replace")[-2000:]

    # The run did not die on the budget, and the loop stayed honest.
    final = outcome["messages"][-1]
    assert final.additional_kwargs.get("run_termination") != "budget"

    # The final reply is a real summary: it names the change and the
    # verification, not a bare acknowledgement.
    final_text = final.content if isinstance(final.content, str) else str(final.content)
    assert len(final_text) > 120
    assert "mean" in final_text or "len(values)" in final_text
    assert "pytest" in final_text or "test" in final_text.lower()

    # Todo TRANSITIONS were observable: the task list must have been
    # written more than once with changing statuses (a plan recorded and
    # then progressed), not merely touched once.
    import re

    todo_lines = [line for line in outcome["trace"] if "todo_write(" in line]
    assert len(todo_lines) >= 2, f"expected >=2 todo_write calls, trace had {len(todo_lines)}"
    first_statuses = set(re.findall(r"'status': '(\w+)'", todo_lines[0]))
    last_statuses = set(re.findall(r"'status': '(\w+)'", todo_lines[-1]))
    assert first_statuses != last_statuses, (
        f"todo statuses never transitioned: first={sorted(first_statuses)} "
        f"last={sorted(last_statuses)}"
    )
