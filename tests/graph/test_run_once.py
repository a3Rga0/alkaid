"""Smoke tests for the run_once task runner and CLI (fake model, no provider)."""

import json
import logging
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.errors import GraphRecursionError

from alkaid.agent.run_once import _terminal_approval, main, run_task
from alkaid.permissions.policy import PermissionPolicy
from fakes import FakeToolCallingModel


async def test_run_task_success_trace_and_final_state(workspace: Path, caplog):
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"path": "README.md"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage("readme summary"),
        ]
    )
    echoed: list[str] = []
    caplog.set_level(logging.INFO)
    outcome = await run_task(
        "read the readme", workspace=str(workspace), model=model, echo=echoed.append
    )

    assert len(outcome["trace"]) == 3
    assert outcome["trace"] == echoed  # echo receives each line as produced
    assert "tool_call read_file" in outcome["trace"][0]
    assert "status=success" in outcome["trace"][1]
    assert outcome["trace"][1].startswith("[2] executor: read_file id=call_1")
    assert "text (14 chars)" in outcome["trace"][2]

    assert len(outcome["messages"]) == 4
    assert outcome["messages"][-1].content == "readme summary"
    assert outcome["duration_s"] >= 0

    # The success path must emit the full event pair (failure emits run.failed).
    event_types = [getattr(r, "event", {}).get("type") for r in caplog.records]
    assert "run.started" in event_types
    assert "run.completed" in event_types


async def test_run_task_error_path_surfaces_in_trace(workspace: Path):
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"path": "missing.md"},
                        "id": "call_e",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage("it failed"),
        ]
    )
    outcome = await run_task("read the missing file", workspace=str(workspace), model=model)
    assert "status=error" in outcome["trace"][1]
    assert "FILE_NOT_FOUND" in outcome["trace"][1]
    assert json.loads(outcome["messages"][2].content)["error"]["code"] == "FILE_NOT_FOUND"


async def test_run_task_failure_logs_run_failed_and_reraises(workspace: Path, caplog):
    class ExplodingModel(FakeToolCallingModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("provider outage")

    caplog.set_level(logging.INFO)
    with pytest.raises(RuntimeError, match="provider outage"):
        await run_task(
            "anything", workspace=str(workspace), model=ExplodingModel(responses=[AIMessage("x")])
        )

    event_types = [getattr(r, "event", {}).get("type") for r in caplog.records]
    assert "run.failed" in event_types
    assert "run.completed" not in event_types
    failed = next(r for r in caplog.records if getattr(r, "event", {}).get("type") == "run.failed")
    assert "RuntimeError" in failed.event["error"]


def _read_file_call(call_id: str, path: str) -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[{"name": "read_file", "args": {"path": path}, "id": call_id, "type": "tool_call"}],
    )


async def test_run_task_echoes_edit_diff_into_trace(workspace: Path):
    model = FakeToolCallingModel(
        responses=[
            AIMessage("", tool_calls=[
                {
                    "name": "write_file",
                    "args": {"path": "new.txt", "content": "hello\nworld\n"},
                    "id": "call_w",
                    "type": "tool_call",
                }
            ]),
            AIMessage("created it"),
        ]
    )
    outcome = await run_task(
        "create new.txt", workspace=str(workspace), model=model, policy=PermissionPolicy(mode="yolo")
    )
    assert (workspace / "new.txt").read_bytes() == b"hello\nworld\n"
    trace_text = "\n".join(outcome["trace"])
    assert "--- a/new.txt" in trace_text
    assert "+++ b/new.txt" in trace_text
    assert "+hello" in trace_text
    # Read-only results must not grow diff lines.
    outcome_read = await run_task("read it", workspace=str(workspace), model=FakeToolCallingModel(
        responses=[_read_file_call("call_r", "new.txt"), AIMessage("ok")]
    ))
    read_trace = "\n".join(outcome_read["trace"])
    assert "+++" not in read_trace


def test_main_rejects_missing_workspace(tmp_path: Path, capsys):
    rc = main(["x", "--workspace", str(tmp_path / "nope")])
    assert rc == 2
    assert "does not exist" in capsys.readouterr().err


def test_main_success_with_injected_model(tmp_path: Path, monkeypatch, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "README.md").write_bytes(b"hello readme\n")
    # Isolate CWD so the run's logs/ directory and any .env lookup stay in tmp.
    monkeypatch.chdir(tmp_path)
    fake = FakeToolCallingModel(
        responses=[_read_file_call("call_1", "README.md"), AIMessage("all done")]
    )
    monkeypatch.setattr("alkaid.agent.run_once.build_chat_model", lambda settings=None: fake)

    rc = main(["read it", "--workspace", str(ws)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "tool_call read_file" in out
    assert "status=success" in out
    assert "all done" in out


def test_main_yes_all_runs_write_tools(tmp_path: Path, monkeypatch, capsys):
    """--yes-all maps to the yolo permission mode: a write tool call runs
    where the default mode would have refused it."""
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(tmp_path)
    fake = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": "made.txt", "content": "yolo\n"},
                        "id": "call_y",
                        "type": "tool_call",
                    }
                ]
            ),
            AIMessage("wrote it"),
        ]
    )
    monkeypatch.setattr("alkaid.agent.run_once.build_chat_model", lambda settings=None: fake)

    rc = main(["create made.txt", "--workspace", str(ws), "--yes-all"])
    assert rc == 0
    assert (ws / "made.txt").read_bytes() == b"yolo\n"
    assert "status=success" in capsys.readouterr().out


def test_main_default_mode_refuses_write_tools(tmp_path: Path, monkeypatch, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(tmp_path)
    fake = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": "made.txt", "content": "no\n"},
                        "id": "call_n",
                        "type": "tool_call",
                    }
                ]
            ),
            AIMessage("was refused"),
        ]
    )
    monkeypatch.setattr("alkaid.agent.run_once.build_chat_model", lambda settings=None: fake)

    rc = main(["create made.txt", "--workspace", str(ws)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "PERMISSION_DENIED" in out
    assert "approval" in out  # the policy reason, not the no-decision fallback
    assert not (ws / "made.txt").exists()


def test_main_permission_mode_accept_edits_runs_write_tools(tmp_path: Path, monkeypatch, capsys):
    """--permission-mode plumbing is exercised directly (not only through
    the --yes-all alias)."""
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(tmp_path)
    fake = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": "edits.txt", "content": "edited\n"},
                        "id": "call_e",
                        "type": "tool_call",
                    }
                ]
            ),
            AIMessage("edited"),
        ]
    )
    monkeypatch.setattr("alkaid.agent.run_once.build_chat_model", lambda settings=None: fake)

    rc = main(["edit it", "--workspace", str(ws), "--permission-mode", "accept-edits"])
    assert rc == 0
    assert (ws / "edits.txt").read_bytes() == b"edited\n"


def test_main_yes_all_takes_precedence_over_permission_mode(tmp_path: Path, monkeypatch, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(tmp_path)
    fake = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": "prec.txt", "content": "wins\n"},
                        "id": "call_p",
                        "type": "tool_call",
                    }
                ]
            ),
            AIMessage("written"),
        ]
    )
    monkeypatch.setattr("alkaid.agent.run_once.build_chat_model", lambda settings=None: fake)

    rc = main(
        ["write it", "--workspace", str(ws), "--permission-mode", "default", "--yes-all"]
    )
    assert rc == 0
    assert (ws / "prec.txt").read_bytes() == b"wins\n"


async def test_run_task_approval_loop_allows_and_resumes(tmp_path: Path, caplog):
    """The full loop: ask interrupts, the prompt answers allow, the run
    resumes and completes; the audit carries approval.resumed."""
    ws = tmp_path / "ws"
    ws.mkdir()
    caplog.set_level(logging.INFO)
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": "approved.txt", "content": "yes\n"},
                        "id": "call_ap",
                        "type": "tool_call",
                    }
                ]
            ),
            AIMessage("approved and written"),
        ]
    )
    prompts: list[list[dict]] = []

    def approve(payloads):
        prompts.append(payloads)
        return [{"tool_call_id": payloads[0]["calls"][0]["tool_call_id"], "decision": "allow"}]

    outcome = await run_task(
        "write it",
        workspace=str(ws),
        model=model,
        policy=PermissionPolicy(mode="default"),
        approval_prompt=approve,
    )
    assert (ws / "approved.txt").read_bytes() == b"yes\n"
    assert len(prompts) == 1
    assert prompts[0][0]["calls"][0]["tool"] == "write_file"
    event_types = [getattr(r, "event", {}).get("type") for r in caplog.records]
    assert "approval.resumed" in event_types
    resumed = next(r for r in caplog.records if r.event.get("type") == "approval.resumed")
    assert resumed.event["decisions"][0]["decision"] == "allow"
    assert outcome["messages"][-1].content == "approved and written"


async def test_run_task_approval_remember_skips_the_second_ask(tmp_path: Path, monkeypatch):
    """An 'always allow' answer persists the exact path and takes effect
    inside the same run: the second write to that path never asks."""
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(
        "alkaid.permissions.policy.PERMISSIONS_FILE", tmp_path / "permissions.json"
    )
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": "memo.txt", "content": "first\n"},
                        "id": "call_r1",
                        "type": "tool_call",
                    }
                ]
            ),
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": "memo.txt", "content": "second\n"},
                        "id": "call_r2",
                        "type": "tool_call",
                    }
                ]
            ),
            AIMessage("both written"),
        ]
    )
    asked: list[str] = []

    def approve(payloads):
        asked.extend(call["tool_call_id"] for call in payloads[0]["calls"])
        return [
            {"tool_call_id": call["tool_call_id"], "decision": "allow", "remember": True}
            for call in payloads[0]["calls"]
        ]

    await run_task(
        "write twice",
        workspace=str(ws),
        model=model,
        policy=PermissionPolicy(mode="default"),
        approval_prompt=approve,
    )
    assert asked == ["call_r1"]  # the second write was remembered, not asked
    assert (ws / "memo.txt").read_bytes() == b"second\n"
    on_disk = json.loads((tmp_path / "permissions.json").read_text(encoding="utf-8"))
    assert on_disk["allow"] == [{"tool": "write_file", "path": "memo.txt", "command": None}]


async def test_run_task_approval_deny_refuses_and_unanswered_fails_closed(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": "nope.txt", "content": "x\n"},
                        "id": "call_dn",
                        "type": "tool_call",
                    }
                ]
            ),
            AIMessage("was refused"),
        ]
    )

    outcome = await run_task(
        "write it",
        workspace=str(ws),
        model=model,
        policy=PermissionPolicy(mode="default"),
        approval_prompt=lambda payloads: [{"tool_call_id": "call_dn", "decision": "deny"}],
    )
    error = json.loads(outcome["messages"][2].content)["error"]
    assert error["code"] == "PERMISSION_DENIED"
    assert "denied by the operator" in error["message"]
    assert not (ws / "nope.txt").exists()

    # An empty answer sheet also refuses - with its own provenance.
    outcome2 = await run_task(
        "write it again",
        workspace=str(ws),
        model=model,
        policy=PermissionPolicy(mode="default"),
        approval_prompt=lambda payloads: [],
    )
    error2 = json.loads(outcome2["messages"][2].content)["error"]
    assert error2["code"] == "PERMISSION_DENIED"
    assert "no answer received" in error2["message"]


def test_terminal_approval_maps_choices(monkeypatch, capsys):
    answers = iter(["a", "A", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    decisions = _terminal_approval(
        [
            {
                "calls": [
                    {"tool_call_id": "c1", "tool": "write_file", "args": {"path": "x"}, "reason": "r"},
                    {
                        "tool_call_id": "c2",
                        "tool": "run_command",
                        "args": {"command": "ls"},
                        "reason": "r",
                    },
                    {"tool_call_id": "c3", "tool": "write_file", "args": {"path": "y"}, "reason": "r"},
                ]
            }
        ]
    )
    assert decisions == [
        {"tool_call_id": "c1", "decision": "allow", "remember": False},
        {"tool_call_id": "c2", "decision": "allow", "remember": True},
        {"tool_call_id": "c3", "decision": "deny"},
    ]
    out = capsys.readouterr().out
    assert "approval needed (1/3): write_file" in out
    assert "approval needed (3/3): write_file" in out
    assert "reason: r" in out
    assert "recorded: always allow" in out and "recorded: deny" in out


def test_terminal_approval_fails_closed_on_eof(monkeypatch, capsys):
    """A closed stdin denies everything instead of crashing the run."""

    def closed(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", closed)
    decisions = _terminal_approval(
        [
            {
                "calls": [
                    {"tool_call_id": "c1", "tool": "write_file", "args": {"path": "x"}, "reason": "r"},
                    {"tool_call_id": "c2", "tool": "write_file", "args": {"path": "y"}, "reason": "r"},
                ]
            }
        ]
    )
    assert decisions == [
        {"tool_call_id": "c1", "decision": "deny"},
        {"tool_call_id": "c2", "decision": "deny"},
    ]
    assert "stdin closed" in capsys.readouterr().out


async def test_approval_loop_is_bounded(tmp_path: Path):
    """A model that keeps re-proposing what an approver keeps denying
    must hit the round cap and fail, not spin forever."""
    ws = tmp_path / "ws"
    ws.mkdir()

    class ReproposingModel(FakeToolCallingModel):
        turns: int = 0

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.turns += 1
            message = AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": f"spin{self.turns}.txt", "content": "x\n"},
                        "id": f"call_spin_{self.turns}",
                        "type": "tool_call",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=message)])

    with pytest.raises(GraphRecursionError, match="approval rounds exceeded"):
        await run_task(
            "keep trying",
            workspace=str(ws),
            model=ReproposingModel(responses=[AIMessage("x")]),
            policy=PermissionPolicy(mode="default"),
            approval_prompt=lambda payloads: [],  # deny everything by silence
            recursion_limit=4,
        )
    assert not list(ws.iterdir())  # nothing ever executed


def test_main_non_tty_denies_without_prompting(tmp_path: Path, monkeypatch, capsys):
    """Pinned explicitly, not by ambient capture: without a TTY the CLI
    never asks and refuses approval-needing calls."""
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", type("FakeStdin", (), {"isatty": staticmethod(lambda: False)})())
    fake = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": "made.txt", "content": "no\n"},
                        "id": "call_nt",
                        "type": "tool_call",
                    }
                ]
            ),
            AIMessage("refused"),
        ]
    )
    monkeypatch.setattr("alkaid.agent.run_once.build_chat_model", lambda settings=None: fake)

    def no_input(prompt=""):
        raise AssertionError("the non-TTY path must never prompt")

    monkeypatch.setattr("builtins.input", no_input)
    rc = main(["write it", "--workspace", str(ws)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "PERMISSION_DENIED" in out and "approval" in out
    assert not (ws / "made.txt").exists()


def test_main_tty_prompts_and_allow_executes(tmp_path: Path, monkeypatch, capsys):
    """With a TTY the terminal approval path runs end to end: an 'a'
    answer executes the write."""
    import io

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(tmp_path)
    fake_stdin = io.StringIO("a\n")
    fake_stdin.isatty = lambda: True
    monkeypatch.setattr("sys.stdin", fake_stdin)
    fake = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": "tty.txt", "content": "approved\n"},
                        "id": "call_tty",
                        "type": "tool_call",
                    }
                ]
            ),
            AIMessage("approved and written"),
        ]
    )
    monkeypatch.setattr("alkaid.agent.run_once.build_chat_model", lambda settings=None: fake)

    rc = main(["write it", "--workspace", str(ws)])
    assert rc == 0
    assert (ws / "tty.txt").read_bytes() == b"approved\n"
    out = capsys.readouterr().out
    assert "approval needed (1/1)" in out


def test_main_yes_all_never_prompts(tmp_path: Path, monkeypatch, capsys):
    """An allowing mode never pauses for approval - the prompt is wired
    but must not fire."""
    import io

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(tmp_path)
    fake_stdin = io.StringIO()
    fake_stdin.isatty = lambda: True
    monkeypatch.setattr("sys.stdin", fake_stdin)
    fake = FakeToolCallingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"path": "q.txt", "content": "quiet\n"},
                        "id": "call_q",
                        "type": "tool_call",
                    }
                ]
            ),
            AIMessage("done"),
        ]
    )
    monkeypatch.setattr("alkaid.agent.run_once.build_chat_model", lambda settings=None: fake)

    def no_input(prompt=""):
        raise AssertionError("an allowing mode must never prompt for approval")

    monkeypatch.setattr("builtins.input", no_input)
    rc = main(["write it", "--workspace", str(ws), "--yes-all"])
    assert rc == 0
    assert (ws / "q.txt").read_bytes() == b"quiet\n"


def test_main_runaway_loop_stops_at_tool_budget(tmp_path: Path, monkeypatch, capsys):
    """A model that proposes a tool call on every turn is stopped by the
    graceful tool-round budget - before the recursion backstop, and with a
    progress report instead of an aborted run (exit 0, not 1)."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "README.md").write_bytes(b"loop fodder\n")
    monkeypatch.chdir(tmp_path)

    # Each turn must return a FRESH AIMessage: replaying one shared object
    # would reuse its id, and add_messages would replace the earlier state
    # entry in place instead of appending, ending the "loop" immediately.
    class LoopingModel(FakeToolCallingModel):
        # FakeMessagesListChatModel is a pydantic model: extra state must be
        # declared as fields, ad-hoc attributes are rejected.
        path: str = ""
        turns: int = 0

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.turns += 1
            message = AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"path": self.path},
                        "id": f"call_loop_{self.turns}",
                        "type": "tool_call",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=message)])

    looping = LoopingModel(responses=[AIMessage("x")], path="README.md")
    monkeypatch.setattr(
        "alkaid.agent.run_once.build_chat_model",
        lambda settings=None: looping,
    )

    rc = main(["loop forever", "--workspace", str(ws)])
    captured = capsys.readouterr()
    assert rc == 0
    # The budget fired after exactly its round count, then the run ended
    # with the synthesized report instead of a recursion abort.
    assert captured.out.count("tool_call read_file") == 24
    assert "budget stop report" in captured.out
    assert "recursion limit" not in captured.err
    assert "tool-round budget" in captured.out


def test_main_rejects_memory_db(tmp_path: Path, capsys):
    """--db :memory: would silently give each store its own empty private
    database; the CLI refuses it before any run starts."""
    ws = tmp_path / "ws"
    ws.mkdir()
    rc = main(["x", "--workspace", str(ws), "--db", ":memory:"])
    assert rc == 2
    assert "cannot back persistence" in capsys.readouterr().err


def test_main_reports_a_workspace_mismatch_as_usage_error(
    tmp_path: Path, monkeypatch, capsys
):
    """Resuming a thread inside a different workspace is guidance (exit 2),
    not a run failure (exit 1)."""
    ws_a = tmp_path / "ws-a"
    ws_b = tmp_path / "ws-b"
    ws_a.mkdir()
    ws_b.mkdir()
    monkeypatch.chdir(tmp_path)
    fake = FakeToolCallingModel(responses=[AIMessage("a done")])
    monkeypatch.setattr("alkaid.agent.run_once.build_chat_model", lambda settings=None: fake)

    db = "sessions.db"
    rc = main(["task a", "--workspace", str(ws_a), "--thread", "t", "--db", db])
    assert rc == 0

    rc = main(["task b", "--workspace", str(ws_b), "--thread", "t", "--db", db])
    assert rc == 2
    err = capsys.readouterr().err
    assert "belongs to workspace" in err


async def test_durable_run_carries_profile_context_limits(tmp_path: Path, monkeypatch):
    """A durable CLI run resolves the profile chain the server would and
    hands its context limits to the runner: the run records the
    activated profile's window instead of the environment default."""
    from alkaid.agent.events import EventStore
    from alkaid.runtime.storage import AppSettingsStore, ModelProfileStore

    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "limits.db"
    profiles = ModelProfileStore(str(db))
    try:
        profiles.upsert(
            "pro",
            label="Pro",
            model="pro-model",
            base_url="https://p/v1",
            api_key=None,
            extra_body=None,
            context_window=131_072,
            max_output_tokens=None,
            compaction_ratio=None,
            fallback_profile=None,
            input_price_per_million=None,
            output_price_per_million=None,
        )
    finally:
        profiles.close()
    settings_store = AppSettingsStore(str(db))
    try:
        settings_store.set_many({"model_profile": "pro"})
    finally:
        settings_store.close()

    fake = FakeToolCallingModel(responses=[AIMessage("done")])
    monkeypatch.setattr("alkaid.agent.run_once.build_chat_model", lambda settings=None: fake)

    await run_task("hi", workspace=str(ws), thread_id="t-limits", db_path=db)

    store = EventStore(str(db))
    try:
        started = [
            e for e in store.events_for_thread("t-limits") if e["type"] == "run.started"
        ]
    finally:
        store.close()
    assert started, "the durable run recorded no start event"
    assert started[0]["context_window"] == 131_072
