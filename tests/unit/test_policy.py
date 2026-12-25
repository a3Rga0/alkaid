"""Unit tests for the permission policy (modes, dangers, memory, order)."""

import json
import os
import threading
import time
from pathlib import Path

import pytest

from alkaid.permissions.policy import (
    _domain_matches,
    AllowEntry,
    PermissionPolicy,
    PermissionVerdict,
    RuleEntry,
    append_rule,
    load_document,
    remember_entry_for,
    remove_allow_entry,
    remove_rule,
)

READ_ARGS = {"path": "README.md"}
WRITE_ARGS = {"path": "src/app.py", "content": "x\n"}
CMD_ARGS = {"command": "python -m pytest -q"}


@pytest.mark.parametrize(
    ("mode", "tool", "args", "expected"),
    [
        ("default", "read_file", READ_ARGS, "allow"),
        ("default", "search_text", {"pattern": "x"}, "allow"),
        ("default", "write_file", WRITE_ARGS, "ask"),
        ("default", "run_command", CMD_ARGS, "ask"),
        ("default", "web_search", {"query": "x"}, "ask"),
        ("default", "web_fetch", {"url": "https://example.com/a"}, "ask"),
        ("accept-edits", "read_file", READ_ARGS, "allow"),
        ("accept-edits", "write_file", WRITE_ARGS, "allow"),
        ("accept-edits", "multi_edit", {"path": "a", "edits": []}, "allow"),
        ("accept-edits", "run_command", CMD_ARGS, "ask"),
        ("accept-edits", "web_search", {"query": "x"}, "ask"),
        ("accept-edits", "web_fetch", {"url": "https://example.com/a"}, "ask"),
        ("yolo", "read_file", READ_ARGS, "allow"),
        ("yolo", "glob_files", {"pattern": "x"}, "allow"),
        ("yolo", "write_file", WRITE_ARGS, "allow"),
        ("yolo", "run_command", CMD_ARGS, "allow"),
        ("yolo", "web_search", {"query": "x"}, "allow"),
        ("yolo", "web_fetch", {"url": "https://example.com/a"}, "allow"),
    ],
)
def test_mode_matrix(mode: str, tool: str, args: dict, expected: str):
    verdict = PermissionPolicy(mode=mode).decide(tool, args)
    assert verdict.decision == expected
    assert verdict.rule_id
    assert verdict.reason


def test_read_allow_rule_id_is_stable():
    assert PermissionPolicy().decide("read_file", READ_ARGS).rule_id == "read-tools"


def test_unknown_tool_fails_closed():
    verdict = PermissionPolicy(mode="yolo").decide("matrix_overwrite", {})
    assert verdict.decision == "deny"
    assert verdict.rule_id == "unknown-tool"


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf ./build",
        "rm -fr build",
        "rm -r -f build",
        "Remove-Item -Recurse -Force node_modules",
        "Remove-Item -Force -Recurse node_modules",
        "Remove-Item -Recurse -Force:$true node_modules",
        "rd -recurse -force old",
        "rm -r .",
        "rm -r '.'",
        "rm -r .\\",
        'Remove-Item -Recurse "."',
        "gci -Recurse | rm",
        "Get-ChildItem -Recurse -Force | Remove-Item",
        "format c:",
        "format /fs:ntfs d:",
        "FORMAT.COM D:",
        "cleanmgr /verylowdisk",
        "RM -RF build",
    ],
)
def test_dangerous_commands_are_denied_in_every_mode(command: str):
    for mode in ("default", "accept-edits", "yolo"):
        verdict = PermissionPolicy(mode=mode).decide("run_command", {"command": command})
        assert verdict.decision == "deny", (mode, command)
        assert verdict.rule_id.startswith("danger:")


@pytest.mark.parametrize(
    "command",
    [
        "rm one-file.txt",  # no recursion
        "Remove-Item one-file.txt",
        "Remove-Item -Force single.txt",  # force without recursion is a plain delete
        "del -Confirm:$false junk.txt",  # neither flag reads as the other
        "Remove-Item -Recurse node_modules",  # targeted recursion without force
        "python -m pytest -q",
        "Write-Output 'the format command erases volumes'",  # no volume letter behind it
        "rm -r dir | Select-Object name",  # recursion and delete share one segment
    ],
)
def test_benign_commands_are_not_danger_denied(command: str):
    verdict = PermissionPolicy(mode="yolo").decide("run_command", {"command": command})
    assert verdict.decision == "allow", command


def test_remembered_path_entry_allows_matching_write_only():
    policy = PermissionPolicy(
        mode="default",
        allow_entries=[AllowEntry(tool="write_file", path="src/**", command=None)],
    )
    assert policy.decide("write_file", {"path": "src/app.py", "content": "x"}).decision == "allow"
    assert policy.decide("write_file", {"path": "docs/x.md", "content": "x"}).decision == "ask"


def test_remembered_command_entry_allows_matching_commands():
    policy = PermissionPolicy(
        mode="default",
        allow_entries=[AllowEntry(tool="run_command", path=None, command="pytest*")],
    )
    assert policy.decide("run_command", {"command": "pytest -q"}).decision == "allow"
    assert policy.decide("run_command", {"command": "rm -rf x"}).decision == "deny"  # danger wins
    assert policy.decide("run_command", {"command": "git status"}).decision == "ask"


def test_remembered_path_entry_does_not_match_dotdot_escapes():
    """A remembered scope is lexical: '..' components never match, so
    'src/**' cannot be widened to the whole workspace."""
    policy = PermissionPolicy(
        mode="default",
        allow_entries=[AllowEntry(tool="write_file", path="src/**", command=None)],
    )
    assert policy.decide("write_file", {"path": "src/../evil.txt", "content": "x"}).decision == "ask"
    assert policy.decide("write_file", {"path": "src/a/../b.py", "content": "x"}).decision == "ask"


def test_tool_wide_remembered_entry_allows_every_call_of_that_tool():
    policy = PermissionPolicy(
        mode="default",
        allow_entries=[AllowEntry(tool="write_file", path=None, command=None)],
    )
    assert policy.decide("write_file", {"path": "any/x.txt", "content": "x"}).decision == "allow"
    assert policy.decide("run_command", CMD_ARGS).decision == "ask"  # other tools unaffected


def test_remembered_entry_cannot_bypass_danger_patterns():
    policy = PermissionPolicy(
        mode="yolo",
        allow_entries=[AllowEntry(tool="run_command", path=None, command="*")],
    )
    verdict = policy.decide("run_command", {"command": "rm -rf ."})
    assert verdict.decision == "deny"
    assert verdict.rule_id.startswith("danger:")


def test_from_file_loads_entries_and_missing_file_is_empty(tmp_path: Path):
    missing = tmp_path / "absent.json"
    assert PermissionPolicy.from_file(mode="default", path=missing).allow_entries == []
    file = tmp_path / "permissions.json"
    file.write_text(
        json.dumps({"version": 1, "allow": [{"tool": "write_file", "path": "src/**"}]}),
        encoding="utf-8",
    )
    policy = PermissionPolicy.from_file(mode="default", path=file)
    assert policy.decide("write_file", {"path": "src/x.py", "content": ""}).decision == "allow"


BROKEN_PERMISSIONS_FILES = [
    "{not json",
    '{"allow": "nope"}',
    "[]",
    '{"allow": ["trust me"]}',
    '{"allow": [{"tool": "write_file", "path": 7}]}',
]


@pytest.mark.parametrize("broken", BROKEN_PERMISSIONS_FILES)
def test_broken_permissions_file_raises(tmp_path: Path, broken: str):
    file = tmp_path / "permissions.json"
    file.write_text(broken, encoding="utf-8")
    with pytest.raises(ValueError, match="permissions file"):
        PermissionPolicy.from_file(mode="default", path=file)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="permission mode"):
        PermissionPolicy(mode="sudo")


# ---------------------------------------------------------------------------
# remembering allowances ("always allow")
# ---------------------------------------------------------------------------


def test_remember_entry_for_maps_tools_to_exact_values():
    assert remember_entry_for("write_file", {"path": "src/a.py"}) == AllowEntry(
        tool="write_file", path="src/a.py", command=None
    )
    assert remember_entry_for("run_command", {"command": "pytest -q"}) == AllowEntry(
        tool="run_command", path=None, command="pytest -q"
    )
    assert remember_entry_for("read_file", {"path": ".env"}) == AllowEntry(
        tool="read_file", path=".env", command=None
    )  # reads can ask for sensitive paths, so they remember too
    assert remember_entry_for("write_file", {"path": ""}) is None  # nothing to remember


def test_remember_persists_to_file_and_takes_effect_immediately(tmp_path: Path, monkeypatch):
    file = tmp_path / "permissions.json"
    monkeypatch.setattr("alkaid.permissions.policy.PERMISSIONS_FILE", file)
    policy = PermissionPolicy(mode="default")
    policy.remember(AllowEntry(tool="write_file", path="src/a.py", command=None))
    assert policy.decide("write_file", {"path": "src/a.py", "content": "x"}).decision == "allow"
    assert policy.decide("write_file", {"path": "other/b.py", "content": "x"}).decision == "ask"
    on_disk = json.loads(file.read_text(encoding="utf-8"))
    assert on_disk["allow"] == [{"tool": "write_file", "path": "src/a.py", "command": None}]
    # A fresh policy loading the same file sees the remembered entry.
    reloaded = PermissionPolicy.from_file(mode="default", path=file)
    assert reloaded.decide("write_file", {"path": "src/a.py", "content": "x"}).decision == "allow"


def test_remember_is_idempotent(tmp_path: Path, monkeypatch):
    file = tmp_path / "permissions.json"
    monkeypatch.setattr("alkaid.permissions.policy.PERMISSIONS_FILE", file)
    policy = PermissionPolicy(mode="default")
    entry = AllowEntry(tool="run_command", path=None, command="pytest*")
    policy.remember(entry)
    policy.remember(entry)
    on_disk = json.loads(file.read_text(encoding="utf-8"))
    assert len(on_disk["allow"]) == 1


def test_remember_creates_missing_directory(tmp_path: Path, monkeypatch):
    file = tmp_path / "nested" / "dir" / "permissions.json"
    monkeypatch.setattr("alkaid.permissions.policy.PERMISSIONS_FILE", file)
    PermissionPolicy(mode="default").remember(
        AllowEntry(tool="write_file", path="x.txt", command=None)
    )
    assert file.is_file()


def test_remember_appends_to_a_populated_file(tmp_path: Path, monkeypatch):
    """One 'always allow' click must never erase the other entries."""
    file = tmp_path / "permissions.json"
    monkeypatch.setattr("alkaid.permissions.policy.PERMISSIONS_FILE", file)
    file.write_text(
        json.dumps(
            {"version": 1, "allow": [{"tool": "run_command", "path": None, "command": "pytest*"}]}
        ),
        encoding="utf-8",
    )
    PermissionPolicy(mode="default").remember(
        AllowEntry(tool="write_file", path="src/a.py", command=None)
    )
    on_disk = json.loads(file.read_text(encoding="utf-8"))
    assert {item["tool"] for item in on_disk["allow"]} == {"run_command", "write_file"}


def test_remember_refuses_to_silent_overwrite_a_broken_file(tmp_path: Path, monkeypatch):
    """A corrupted permissions file is never destroyed by a remember
    write: the breach is loud, matching the loader's philosophy."""
    file = tmp_path / "permissions.json"
    monkeypatch.setattr("alkaid.permissions.policy.PERMISSIONS_FILE", file)
    file.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="permissions file"):
        PermissionPolicy(mode="default").remember(
            AllowEntry(tool="write_file", path="x.txt", command=None)
        )
    assert file.read_text(encoding="utf-8") == "{not json"  # untouched


def test_remember_honors_the_policy_source_path(tmp_path: Path, monkeypatch):
    """A policy loaded from a custom file persists there, not into the
    global default location."""
    custom = tmp_path / "custom-permissions.json"
    monkeypatch.setattr("alkaid.permissions.policy.PERMISSIONS_FILE", tmp_path / "global.json")
    policy = PermissionPolicy.from_file(mode="default", path=custom)  # missing file: fresh
    policy.remember(AllowEntry(tool="write_file", path="a.txt", command=None))
    assert custom.is_file()
    assert not (tmp_path / "global.json").exists()


def test_concurrent_remembers_all_land(tmp_path: Path, monkeypatch):
    """Concurrent writers merge under the lock: every distinct entry
    survives, none is lost to a read-merge-write race."""
    file = tmp_path / "permissions.json"
    monkeypatch.setattr("alkaid.permissions.policy.PERMISSIONS_FILE", file)
    errors: list[Exception] = []

    def writer(index: int) -> None:
        try:
            for n in range(5):
                PermissionPolicy(mode="default").remember(
                    AllowEntry(tool="write_file", path=f"t{index}-{n}.txt", command=None)
                )
        except Exception as e:  # noqa: BLE001 - recorded for the assertion
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    on_disk = json.loads(file.read_text(encoding="utf-8"))
    assert len(on_disk["allow"]) == 20  # 4 writers x 5 distinct entries, zero lost


def test_stale_lock_is_broken_and_remember_proceeds(tmp_path: Path, monkeypatch):
    """A lock left behind by a crashed holder does not block forever:
    past the stale window it is broken and replaced."""
    file = tmp_path / "permissions.json"
    monkeypatch.setattr("alkaid.permissions.policy.PERMISSIONS_FILE", file)
    lock = tmp_path / "permissions.json.lock"
    lock.write_text("stale", encoding="utf-8")
    old = time.time() - 60
    os.utime(lock, (old, old))
    PermissionPolicy(mode="default").remember(
        AllowEntry(tool="write_file", path="after-stale.txt", command=None)
    )
    assert json.loads(file.read_text(encoding="utf-8"))["allow"]


# --- read-only git views and agent-state tools (always-allow categories) ---

GIT_ARGS_CASES = [
    ("git_status", {}),
    ("git_diff", {}),
    ("git_diff", {"path": "README.md", "staged": True}),
]
TODO_ARGS = {"todos": [{"content": "fix mean()", "status": "in_progress"}]}


@pytest.mark.parametrize(("mode", "tool", "args"), [
    (mode, tool, args)
    for mode in ("default", "accept-edits", "yolo")
    for tool, args in GIT_ARGS_CASES
])
def test_git_views_are_read_tools_allowed_in_every_mode(mode, tool, args):
    verdict = PermissionPolicy(mode=mode).decide(tool, args)
    assert verdict.decision == "allow"
    assert verdict.rule_id == "read-tools"


LSP_READ_CASES = [
    ("lsp_definition", {"file": "src/app.py", "line": 3, "column": 9}),
    ("lsp_references", {"file": "src/app.py", "line": 3}),
    ("lsp_diagnostics", {"file": "src/app.py"}),
]


@pytest.mark.parametrize(("mode", "tool", "args"), [
    (mode, tool, args)
    for mode in ("default", "accept-edits", "yolo")
    for tool, args in LSP_READ_CASES
])
def test_lsp_read_tools_allowed_in_every_mode(mode, tool, args):
    """The language-server queries only ask a local child process about
    files already inside the cage - the same allowance class as a
    search_text - so every mode lets them run."""
    verdict = PermissionPolicy(mode=mode).decide(tool, args)
    assert verdict.decision == "allow"
    assert verdict.rule_id == "read-tools"


@pytest.mark.parametrize(
    ("mode", "expected", "rule_id"),
    [
        ("default", "ask", "mode:default"),
        ("accept-edits", "allow", "mode:accept-edits"),
        ("yolo", "allow", "mode:yolo"),
    ],
)
def test_lsp_rename_follows_edit_modes(mode, expected, rule_id):
    """A rename rewrites workspace files through the same write path as
    replace_in_file, so it inherits the write class exactly: ask by
    default, allowed where edits are."""
    verdict = PermissionPolicy(mode=mode).decide(
        "lsp_rename", {"file": "src/app.py", "line": 3, "new_name": "renamed"}
    )
    assert verdict.decision == expected
    assert verdict.rule_id == rule_id


def test_lsp_names_partition_across_the_permission_sets():
    """The read trio sits in READ_TOOL_NAMES only, the rename in
    WRITE_TOOL_NAMES only, and all four are known tools; every one of
    them carries its target under ``file``, so an always-allow choice
    pins that exact file like any path tool."""
    from alkaid.permissions.policy import (
        KNOWN_TOOL_NAMES,
        PATH_TOOL_NAMES,
        READ_TOOL_NAMES,
        WRITE_TOOL_NAMES,
    )

    reads = {"lsp_definition", "lsp_references", "lsp_diagnostics"}
    assert reads <= READ_TOOL_NAMES
    assert not reads & WRITE_TOOL_NAMES
    assert "lsp_rename" in WRITE_TOOL_NAMES
    assert "lsp_rename" not in READ_TOOL_NAMES
    assert reads | {"lsp_rename"} <= KNOWN_TOOL_NAMES
    assert reads | {"lsp_rename"} <= PATH_TOOL_NAMES
    assert remember_entry_for(
        "lsp_rename", {"file": "a.py", "line": 1, "new_name": "b"}
    ) == AllowEntry(tool="lsp_rename", path="a.py", command=None)
    assert remember_entry_for("lsp_diagnostics", {"file": "a.py"}) == AllowEntry(
        tool="lsp_diagnostics", path="a.py", command=None
    )


@pytest.mark.parametrize("mode", ("default", "accept-edits", "yolo"))
def test_todo_write_is_a_state_tool_allowed_in_every_mode(mode):
    verdict = PermissionPolicy(mode=mode).decide("todo_write", TODO_ARGS)
    assert verdict.decision == "allow"
    assert verdict.rule_id == "state-tools"


@pytest.mark.parametrize("mode", ("default", "accept-edits", "yolo"))
def test_task_dispatch_is_allowed_in_every_mode(mode):
    """The subagent dispatch tool rides its own constant-allow branch:
    never the read-only set's rule, never a mode default, and nothing an
    approval flow could ever need to remember."""
    verdict = PermissionPolicy(mode=mode).decide("task", {"description": "survey"})
    assert verdict.decision == "allow"
    assert verdict.rule_id == "subagent-tools"
    assert remember_entry_for("task", {"description": "survey"}) is None


def test_state_tools_produce_no_remembered_entries():
    """Nothing about task-tracking is worth persisting: an always-allow
    category has no approval flow that could remember. Path-bearing
    observers (git_diff) do remember: a sensitive ask can reach them."""
    assert remember_entry_for("todo_write", TODO_ARGS) is None
    assert remember_entry_for("git_diff", {"path": "README.md", "staged": True}) == AllowEntry(
        tool="git_diff", path="README.md", command=None
    )


# --- background terminal task tools ---

TASK_START_ARGS = {"command": "python -m http.server 8000", "name": "dev server"}
TASK_STOP_ARGS = {"task_id": "0f4c81"}
TASK_OBSERVERS = [
    ("task_list", {}),
    ("task_output", {"task_id": "0f4c81"}),
    ("check_ports", {"ports": [8000]}),
]


def test_terminal_task_verdicts_follow_the_command_rules():
    """Starting and stopping background tasks are command-class actions:
    asked for by default, allowed under yolo."""
    assert PermissionPolicy(mode="default").decide("task_start", TASK_START_ARGS).decision == "ask"
    assert PermissionPolicy(mode="default").decide("task_stop", TASK_STOP_ARGS).decision == "ask"
    assert (
        PermissionPolicy(mode="accept-edits").decide("task_start", TASK_START_ARGS).decision
        == "ask"
    )
    assert PermissionPolicy(mode="yolo").decide("task_start", TASK_START_ARGS).decision == "allow"
    assert PermissionPolicy(mode="yolo").decide("task_stop", TASK_STOP_ARGS).decision == "allow"


@pytest.mark.parametrize("mode", ("default", "accept-edits", "yolo"))
def test_dangerous_task_start_commands_are_denied_in_every_mode(mode):
    """task_start's command argument goes through the same danger scan as
    run_command's: a recursive-force delete stays denied everywhere."""
    verdict = PermissionPolicy(mode=mode).decide(
        "task_start", {"command": "Remove-Item -Recurse -Force ."}
    )
    assert verdict.decision == "deny"
    assert verdict.rule_id.startswith("danger:")


@pytest.mark.parametrize("mode", ("default", "accept-edits", "yolo"))
def test_terminal_observers_are_read_tools_in_every_mode(mode):
    """Listing tasks, reading buffered output, and probing loopback ports
    are observation: always allowed."""
    for tool, args in TASK_OBSERVERS:
        verdict = PermissionPolicy(mode=mode).decide(tool, args)
        assert verdict.decision == "allow", (mode, tool)
        assert verdict.rule_id == "read-tools"


def test_remembered_task_start_command_allows_exactly_that_command():
    policy = PermissionPolicy(
        mode="default",
        allow_entries=[
            AllowEntry(tool="task_start", path=None, command="python -m http.server 8000")
        ],
    )
    assert policy.decide("task_start", TASK_START_ARGS).decision == "allow"
    assert (
        policy.decide("task_start", {"command": "python -m http.server 8001"}).decision == "ask"
    )
    assert policy.decide("task_stop", TASK_STOP_ARGS).decision == "ask"  # other tool untouched
    # and a remembered command never lifts the danger guard
    assert (
        policy.decide("task_start", {"command": "Remove-Item -Recurse -Force ."}).decision
        == "deny"
    )


def test_task_stop_remembering_persists_a_tool_wide_entry():
    """task_stop carries no command to pin, so an always-allow choice
    remembers a tool-wide entry: remembered, it stops asking for every
    later stop; task_start still remembers its exact command text."""
    entry = remember_entry_for("task_stop", TASK_STOP_ARGS)
    assert entry == AllowEntry(tool="task_stop", path=None, command=None)
    assert remember_entry_for("task_start", TASK_START_ARGS) == AllowEntry(
        tool="task_start", path=None, command="python -m http.server 8000"
    )

    # the remembered entry is effective immediately and across policies
    policy = PermissionPolicy(mode="default", allow_entries=[entry])
    assert policy.decide("task_stop", TASK_STOP_ARGS) == PermissionVerdict(
        "allow", "remembered", "always allowed by the permissions file"
    )
    assert policy.decide("task_stop", {"task_id": "another"}).decision == "allow"
    assert policy.decide("task_start", TASK_START_ARGS).decision == "ask"
    # while an unremembered policy keeps asking for stops
    assert PermissionPolicy(mode="default").decide("task_stop", TASK_STOP_ARGS).decision == "ask"


# --- sensitive path protection: key material and env files ---

KEY_MATERIAL_CASES = [
    ("read_file", {"path": "id_rsa"}),
    ("read_file", {"path": "~/.ssh/id_ed25519"}),
    ("read_file", {"path": "keys/server.pem"}),
    ("write_file", {"path": "certs/bundle.p12", "content": "x"}),
    ("write_file", {"path": "out.pfx", "content": "x"}),
    ("read_file", {"path": ".aws/credentials"}),
    ("read_file", {"path": ".git-credentials"}),
    ("read_file", {"path": ".netrc"}),
    ("read_file", {"path": "deploy/.ssh/config"}),
    ("run_command", {"command": "type .\\id_rsa"}),
    ("run_command", {"command": "Get-Content C:/users/x/.ssh/id_ed25519"}),
    ("task_start", {"command": "cat keys/server.pem"}),
    ("lsp_definition", {"file": "id_rsa", "line": 1, "column": 7}),
    ("lsp_references", {"file": "keys/server.pem", "line": 1, "column": 5}),
    ("lsp_diagnostics", {"file": ".ssh/id_ed25519"}),
    ("lsp_rename", {"file": "ca.p12", "line": 1, "new_name": "helper"}),
]


@pytest.mark.parametrize(("mode", "tool", "args"), [
    (mode, tool, args)
    for mode in ("default", "accept-edits", "yolo")
    for tool, args in KEY_MATERIAL_CASES
])
def test_sensitive_key_files_denied_in_every_mode(mode, tool, args):
    """Key material refuses everything: every mode, and no remembered
    entry or user rule can cross the guard (same rank as the danger
    layer)."""
    verdict = PermissionPolicy(mode=mode).decide(tool, args)
    assert verdict.decision == "deny", (mode, tool, args)
    assert verdict.rule_id == "sensitive:key-material"
    assert verdict.reason


def test_remembered_entry_cannot_bypass_key_material():
    """Even a tool-wide remembered allowance stops at key material: a
    path entry for the very same file, a command wildcard, and a
    tool-wide entry all refuse."""
    for entries in (
        [AllowEntry(tool="read_file", path="id_rsa", command=None)],
        [AllowEntry(tool="read_file", path=None, command=None)],
        [AllowEntry(tool="run_command", path=None, command="*")],
    ):
        policy = PermissionPolicy(mode="yolo", allow_entries=entries)
        assert policy.decide("read_file", {"path": "id_rsa"}).decision == "deny"
        assert (
            policy.decide("run_command", {"command": "type id_rsa"}).rule_id
            == "sensitive:key-material"
        )


ENV_FILE_CASES = [
    ("read_file", {"path": ".env"}),
    ("read_file", {"path": "config/.env.production"}),
    ("write_file", {"path": ".env.local", "content": "K=V\n"}),
    ("run_command", {"command": 'Get-Content ".ENV"'}),
    ("lsp_diagnostics", {"file": ".env"}),
    ("lsp_definition", {"file": "config/.env.production", "line": 1}),
    ("lsp_references", {"file": ".env.local", "line": 3, "column": 9}),
    ("lsp_rename", {"file": ".env", "line": 1, "new_name": "helper"}),
]


@pytest.mark.parametrize(("mode", "tool", "args"), [
    (mode, tool, args)
    for mode in ("default", "accept-edits", "yolo")
    for tool, args in ENV_FILE_CASES
])
def test_env_files_ask_in_every_mode(mode, tool, args):
    """Env files ask even under yolo - but ask means a human decides, and
    that decision can be durable."""
    verdict = PermissionPolicy(mode=mode).decide(tool, args)
    assert verdict.decision == "ask", (mode, tool, args)
    assert verdict.rule_id == "sensitive:env-file"
    assert "sensitive:env-file" in verdict.reason


def test_remembered_exact_entry_or_allow_rule_satisfies_env_ask():
    remembered = PermissionPolicy(
        mode="yolo",
        allow_entries=[AllowEntry(tool="read_file", path=".env", command=None)],
    )
    assert remembered.decide("read_file", {"path": ".env"}).decision == "allow"
    assert remembered.decide("read_file", {"path": "other/.env"}).decision == "ask"
    ruled = PermissionPolicy(
        mode="yolo",
        rules=[
            RuleEntry(
                id="env-ok",
                effect="allow",
                tool="*",
                path_glob="**/.env*",
            )
        ],
    )
    assert ruled.decide("write_file", {"path": "config/.env", "content": "x"}).decision == "allow"


@pytest.mark.parametrize(
    ("tool", "args", "expected_rule"),
    [
        ("read_file", {"path": '".ENV"'}, "sensitive:env-file"),
        ("read_file", {"path": "src/.\\..\\.env"}, "sensitive:env-file"),
        ("read_file", {"path": "x/./.env.production"}, "sensitive:env-file"),
        ("read_file", {"path": '".ENV..."'}, "sensitive:env-file"),
        ("read_file", {"path": "SRC\\..\\ID_RSA"}, "sensitive:key-material"),
        ("write_file", {"path": "A.PEM", "content": "x"}, "sensitive:key-material"),
        ("write_file", {"path": "\".\\\\SSH\\\\id_rsa.\"", "content": "x"}, "sensitive:key-material"),
        ("write_file", {"path": "a/b/.p12", "content": "x"}, "sensitive:key-material"),
        ("run_command", {"command": "type .\\id_rsa"}, "sensitive:key-material"),
        ("run_command", {"command": "`t`ype .\\ID_RSA"}, "sensitive:key-material"),
        ("run_command", {"command": "Get-Content ./.netrc"}, "sensitive:key-material"),
        ("run_command", {"command": "copy x.pem y.pem"}, "sensitive:key-material"),
        ("lsp_definition", {"file": "ID_RSA", "line": 1}, "sensitive:key-material"),
        ("lsp_references", {"file": "src/.\\..\\.env", "line": 1}, "sensitive:env-file"),
        ("lsp_diagnostics", {"file": '".ENV"'}, "sensitive:env-file"),
    ],
)
def test_sensitive_matching_survives_obfuscation(tool, args, expected_rule):
    """Quotes, case, separators, trailing dots, and ./ or .. detours are
    all folded away before the sensitive globs run."""
    verdict = PermissionPolicy(mode="yolo").decide(tool, args)
    assert verdict.decision == ("deny" if expected_rule == "sensitive:key-material" else "ask")
    assert verdict.rule_id == expected_rule


def test_lsp_file_argument_feeds_the_sensitive_layers():
    """The language-server tools name their target ``file`` instead of
    ``path``; both sensitive layers must see that argument exactly as
    they see a path tool's, and a remembered always-allow entry pinned
    to the file satisfies the env-file ask like any durable human
    decision."""
    for mode in ("default", "accept-edits", "yolo"):
        env = PermissionPolicy(mode=mode).decide(
            "lsp_diagnostics", {"file": ".env"}
        )
        assert env.decision == "ask", mode
        assert env.rule_id == "sensitive:env-file"
        key = PermissionPolicy(mode=mode).decide(
            "lsp_definition", {"file": "id_rsa", "line": 1}
        )
        assert key.decision == "deny", mode
        assert key.rule_id == "sensitive:key-material"
    remembered = PermissionPolicy(
        mode="yolo",
        allow_entries=[AllowEntry(tool="lsp_diagnostics", path=".env", command=None)],
    )
    assert remembered.decide("lsp_diagnostics", {"file": ".env"}).decision == "allow"
    assert remembered.decide("lsp_diagnostics", {"file": "other/.env"}).decision == "ask"
    denied_rule = PermissionPolicy(
        mode="yolo",
        rules=[RuleEntry(id="no-keys", effect="deny", tool="lsp_rename", path_glob="*.pem")],
    )
    assert (
        denied_rule.decide(
            "lsp_rename", {"file": "ca.pem", "line": 1, "new_name": "helper"}
        ).decision
        == "deny"
    )


def test_plain_paths_stay_clear_of_the_sensitive_layers():
    """Ordinary files and commands do not trip the sensitive tables."""
    policy = PermissionPolicy(mode="yolo")
    assert policy.decide("read_file", {"path": "README.md"}).decision == "allow"
    assert policy.decide("read_file", {"path": "src/env.py"}).decision == "allow"
    assert policy.decide("write_file", {"path": "rsa_notes.txt", "content": "x"}).decision == "allow"
    assert policy.decide("run_command", {"command": "pytest -q"}).decision == "allow"


# --- user rules (the permissions file's rule table) ---


def _rule(rule_id: str, effect: str, **dimensions) -> RuleEntry:
    return RuleEntry(id=rule_id, effect=effect, tool="*", **dimensions)


def test_user_rule_allow_can_replace_the_mode_default():
    policy = PermissionPolicy(
        mode="default", rules=[_rule("tests", "allow", command_prefix="pytest")]
    )
    assert policy.decide("run_command", {"command": "pytest -q"}).decision == "allow"
    verdict = policy.decide("run_command", {"command": "pytest -q tests/"})
    assert verdict.decision == "allow"
    assert verdict.rule_id == "rule:tests"
    assert policy.decide("run_command", {"command": "git status"}).decision == "ask"


def test_user_deny_rule_outranks_remembered_entries():
    policy = PermissionPolicy(
        mode="accept-edits",
        allow_entries=[AllowEntry(tool="write_file", path="src/**", command=None)],
        rules=[_rule("freeze-src", "deny", path_glob="src/**")],
    )
    verdict = policy.decide("write_file", {"path": "src/a.py", "content": "x"})
    assert verdict.decision == "deny"
    assert verdict.rule_id == "rule:freeze-src"
    assert policy.decide("write_file", {"path": "docs/a.md", "content": "x"}).decision == "allow"


def test_user_allow_rule_cannot_cross_danger_or_key_material():
    policy = PermissionPolicy(
        mode="yolo",
        allow_entries=[AllowEntry(tool="run_command", path=None, command="*")],
        rules=[
            _rule("shells", "allow", command_prefix="rm"),
            _rule("everything", "allow", path_glob="**"),
        ],
    )
    assert policy.decide("run_command", {"command": "rm -rf x"}).rule_id.startswith("danger:")
    assert (
        policy.decide("read_file", {"path": "id_rsa"}).rule_id == "sensitive:key-material"
    )


def test_user_ask_rule_gates_a_mode_allowed_category():
    policy = PermissionPolicy(
        mode="yolo", rules=[_rule("confirm-writes", "ask", path_glob="src/**")]
    )
    verdict = policy.decide("write_file", {"path": "src/a.py", "content": "x"})
    assert verdict.decision == "ask"
    assert verdict.rule_id == "rule:confirm-writes"


def test_user_rules_first_match_wins_in_file_order():
    policy = PermissionPolicy(
        mode="yolo",
        rules=[
            _rule("no-git", "deny", command_prefix="git"),
            _rule("git-ok", "allow", command_prefix="git status"),
        ],
    )
    assert policy.decide("run_command", {"command": "git status"}).rule_id == "rule:no-git"


def test_command_prefix_matches_on_token_boundaries():
    """'py' is not a prefix of 'python -V': the first token must equal,
    not merely start with, its counterpart."""
    policy = PermissionPolicy(
        mode="default", rules=[_rule("py", "allow", command_prefix="py")]
    )
    assert policy.decide("run_command", {"command": "python -V"}).decision == "ask"
    assert policy.decide("run_command", {"command": "pytest -q"}).decision == "ask"
    assert policy.decide("run_command", {"command": "py script.py"}).decision == "allow"


def test_rule_tool_limit_and_env_var_and_domain_dimensions():
    """The tool field limits a rule to one tool; env_var watches the
    command's variable references; domain_glob matches the web tools'
    url host (and an unregistered tool name still fails closed before
    any rule can widen it)."""
    policy = PermissionPolicy(
        rules=[
            RuleEntry(id="only-cmd", effect="deny", tool="run_command", command_prefix="del"),
            RuleEntry(id="secret-var", effect="deny", tool="*", env_var="API_KEY"),
            RuleEntry(id="docs-host", effect="ask", tool="*", domain_glob="*.example.com"),
        ]
    )
    assert policy.decide("run_command", {"command": "del x"}).decision == "deny"
    assert policy.decide("task_start", {"command": "del x"}).decision == "ask"  # not the tool
    assert policy.decide("run_command", {"command": "echo $env:API_KEY"}).rule_id == "rule:secret-var"
    assert policy.decide("run_command", {"command": "echo %api_key%"}).rule_id == "rule:secret-var"
    assert policy.decide("run_command", {"command": "echo $API_KEY"}).rule_id == "rule:secret-var"
    assert policy.decide("run_command", {"command": "echo safe"}).decision == "ask"
    assert _domain_matches("https://Docs.Example.COM/x", "*.example.com")
    assert not _domain_matches("https://other.org/x", "*.example.com")
    # The registered web consumer: web_fetch carries a url, so the
    # domain rule reaches it through the same decide() path.
    assert policy.decide(
        "web_fetch", {"url": "https://Docs.Example.COM/x"}
    ).rule_id == "rule:docs-host"
    # An unregistered tool name fails closed before any rule runs - a
    # wide rule (tool "*", some dimension) must not soften that.
    assert policy.decide("web_scrape", {"url": "https://Docs.Example.COM/x"}).rule_id == (
        "unknown-tool"
    )


def test_v1_files_load_with_an_empty_rule_table(tmp_path: Path):
    file = tmp_path / "permissions.json"
    file.write_text(
        json.dumps({"version": 1, "allow": [{"tool": "write_file", "path": "src/**"}]}),
        encoding="utf-8",
    )
    policy = PermissionPolicy.from_file(mode="default", path=file)
    assert policy.rules == []
    assert policy.decide("write_file", {"path": "src/a.py", "content": "x"}).decision == "allow"


@pytest.mark.parametrize(
    "broken",
    [
        '{"version": 2, "rules": [{}]}',
        '{"version": 2, "rules": [{"id": "x", "effect": "maybe", "path_glob": "a"}]}',
        '{"version": 2, "rules": [{"id": "x", "effect": "allow", "note": "no dimension"}]}',
        '{"version": 2, "rules": [{"id": "", "effect": "allow", "path_glob": "a"}]}',
        '{"version": 2, "rules": "nope"}',
        '{"version": 3, "allow": []}',
        '{"rules": [{"id": "x", "effect": "allow", "path_glob": "a"}], "version": 9}',
    ],
)
def test_rule_file_validation_raises(tmp_path: Path, broken: str):
    file = tmp_path / "permissions.json"
    file.write_text(broken, encoding="utf-8")
    with pytest.raises(ValueError, match="permissions file"):
        PermissionPolicy.from_file(mode="default", path=file)


def test_v2_file_loads_rules_and_allow_entries(tmp_path: Path):
    file = tmp_path / "permissions.json"
    file.write_text(
        json.dumps(
            {
                "version": 2,
                "allow": [{"tool": "run_command", "path": None, "command": "pytest*"}],
                "rules": [
                    {
                        "id": "tests",
                        "effect": "allow",
                        "tool": "run_command",
                        "command_prefix": "pytest -q",
                        "note": "let the test suite run",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    policy = PermissionPolicy.from_file(mode="default", path=file)
    assert policy.decide("run_command", {"command": "pytest -q tests/"}).decision == "allow"
    assert policy.decide("run_command", {"command": "pytest -x"}).decision == "allow"  # remembered
    assert policy.decide("run_command", {"command": "git status"}).decision == "ask"


def test_remember_entry_for_covers_read_tools():
    assert remember_entry_for("read_file", {"path": ".env"}) == AllowEntry(
        tool="read_file", path=".env", command=None
    )
    assert remember_entry_for("git_diff", {"path": "a.py"}) == AllowEntry(
        tool="git_diff", path="a.py", command=None
    )
    assert remember_entry_for("read_file", {"path": ""}) is None


# --- rule and entry file helpers (the management API's primitives) ---


def test_append_rule_remove_rule_and_disk_shape(tmp_path: Path):
    file = tmp_path / "permissions.json"
    rule = RuleEntry(
        id="tests", effect="allow", tool="run_command", command_prefix="pytest", note=None
    )
    append_rule(rule, file)
    on_disk = json.loads(file.read_text(encoding="utf-8"))
    assert on_disk["version"] == 2
    assert on_disk["rules"] == [
        {
            "id": "tests",
            "effect": "allow",
            "tool": "run_command",
            "command_prefix": "pytest",
            "path_glob": None,
            "env_var": None,
            "domain_glob": None,
            "note": None,
        }
    ]
    assert on_disk["allow"] == []
    with pytest.raises(ValueError, match="already exists"):
        append_rule(rule, file)
    assert remove_rule("tests", file) is True
    assert json.loads(file.read_text(encoding="utf-8"))["rules"] == []
    assert remove_rule("tests", file) is False  # unknown id: no write, no error


def test_append_rule_preserves_allow_entries_and_v1_files(tmp_path: Path):
    file = tmp_path / "permissions.json"
    file.write_text(
        json.dumps({"version": 1, "allow": [{"tool": "write_file", "path": "src/**"}]}),
        encoding="utf-8",
    )
    append_rule(RuleEntry(id="gate", effect="deny", path_glob="secret/**"), file)
    on_disk = json.loads(file.read_text(encoding="utf-8"))
    assert on_disk["allow"] == [
        {"tool": "write_file", "path": "src/**", "command": None}
    ]
    assert [rule["id"] for rule in on_disk["rules"]] == ["gate"]
    # and the merged document still drives a policy
    policy = PermissionPolicy.from_file(mode="yolo", path=file)
    assert policy.decide("write_file", {"path": "src/a.py", "content": ""}).decision == "allow"
    assert policy.decide("write_file", {"path": "secret/a.py", "content": ""}).decision == "deny"


def test_remove_allow_entry_by_natural_key(tmp_path: Path):
    file = tmp_path / "permissions.json"
    file.write_text(
        json.dumps(
            {
                "version": 2,
                "allow": [
                    {"tool": "write_file", "path": "src/a.py", "command": None},
                    {"tool": "run_command", "path": None, "command": "pytest*"},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert remove_allow_entry("write_file", path="src/a.py", file=file) is True
    on_disk = json.loads(file.read_text(encoding="utf-8"))
    assert on_disk["allow"] == [{"tool": "run_command", "path": None, "command": "pytest*"}]
    assert remove_allow_entry("write_file", path="src/a.py", file=file) is False
    assert remove_allow_entry("run_command", command="pytest*", file=file) is True
    assert json.loads(file.read_text(encoding="utf-8"))["allow"] == []


def test_broken_file_refuses_rule_and_entry_writes(tmp_path: Path):
    """Rule and entry helpers keep the loader's philosophy: a corrupted
    file raises instead of being reset, byte for byte."""
    file = tmp_path / "permissions.json"
    file.write_text("{not json", encoding="utf-8")
    rule = RuleEntry(id="x", effect="allow", path_glob="a")
    with pytest.raises(ValueError, match="permissions file"):
        append_rule(rule, file)
    with pytest.raises(ValueError, match="permissions file"):
        remove_rule("x", file)
    with pytest.raises(ValueError, match="permissions file"):
        remove_allow_entry("write_file", path="a", file=file)
    with pytest.raises(ValueError, match="permissions file"):
        load_document(file)
    assert file.read_text(encoding="utf-8") == "{not json"


def test_load_document_returns_json_ready_dicts(tmp_path: Path):
    file = tmp_path / "permissions.json"
    file.write_text(
        json.dumps(
            {
                "version": 2,
                "allow": [{"tool": "write_file", "path": "a", "command": None}],
                "rules": [{"id": "r", "effect": "deny", "path_glob": "b"}],
            }
        ),
        encoding="utf-8",
    )
    document = load_document(file)
    assert document["version"] == 2
    assert document["allow"] == [{"tool": "write_file", "path": "a", "command": None}]
    assert document["rules"][0]["id"] == "r"
    assert document["rules"][0]["effect"] == "deny"
    missing = tmp_path / "absent.json"
    empty = load_document(missing)
    assert empty == {"version": 2, "allow": [], "rules": []}


# --- security regressions: obfuscated spellings and chained statements ---


@pytest.mark.parametrize(
    ("tool", "args", "expected_rule"),
    [
        # stream-suffixed spellings of exact sensitive names
        ("read_file", {"path": ".env::$DATA"}, "sensitive:env-file"),
        ("write_file", {"path": ".env:x", "content": "K=V"}, "sensitive:env-file"),
        ("read_file", {"path": ".aws/credentials::$DATA"}, "sensitive:key-material"),
        ("read_file", {"path": ".netrc::$DATA"}, "sensitive:key-material"),
        ("read_file", {"path": ".git-credentials::$DATA"}, "sensitive:key-material"),
        ("run_command", {"command": "type .env::$DATA"}, "sensitive:env-file"),
        # trailing-dot directory components punch past anchored globs
        ("read_file", {"path": ".aws./credentials"}, "sensitive:key-material"),
        ("read_file", {"path": ".ssh./config"}, "sensitive:key-material"),
        ("read_file", {"path": "a/.ssh./b/id_rsa"}, "sensitive:key-material"),
        # cmd dialect delete shapes the flag tables must speak
        ("run_command", {"command": "rd /s /q ."}, "danger:recursive-delete-at-root"),
        ("run_command", {"command": "rmdir /s /q ."}, "danger:recursive-delete-at-root"),
        ("run_command", {"command": "del /s /q *.*"}, "danger:recursive-delete-at-root"),
        ("run_command", {"command": "cmd /c format c:"}, "danger:format-volume"),
        # a bare parent hop stays a parent hop, and recursive deletes
        # aimed above the workspace are root-class
        ("run_command", {"command": "rm -r .."}, "danger:recursive-delete-at-root"),
        ("run_command", {"command": "rm -r ../.."}, "danger:recursive-delete-at-root"),
        ("run_command", {"command": "rm -r ../neighbor"}, "danger:recursive-delete-at-root"),
    ],
)
def test_obfuscated_spellings_still_hit_their_layer(tool, args, expected_rule):
    """Every spelling the adversarial review smuggled past the lexical
    layers: stream suffixes, trailing-dot components, cmd.exe delete
    switches, launcher-buried format, and bare/climbing parent hops."""
    for mode in ("default", "accept-edits", "yolo"):
        verdict = PermissionPolicy(mode=mode).decide(tool, args)
        expected = "deny" if expected_rule.startswith(("sensitive:key", "danger:")) else "ask"
        assert verdict.decision == expected, (mode, tool, args)
        assert verdict.rule_id == expected_rule, (mode, tool, args)


def test_plain_stream_suffixed_reads_stay_allowed():
    """The stream-suffix cut must not make ordinary files sensitive: a
    benign name with a stream suffix reads as the benign name."""
    assert (
        PermissionPolicy(mode="yolo").decide("read_file", {"path": "notes.md:hidden"}).decision
        == "allow"
    )
    assert (
        PermissionPolicy(mode="yolo").decide("read_file", {"path": "docs/report.txt::$DATA"})
        .decision
        == "allow"
    )


def test_chained_statement_cannot_ride_a_prefix_rule():
    """``pytest -q; type .env`` is not "running the tests": a command
    allowance must cover every statement, or the tail keeps the env ask."""
    policy = PermissionPolicy(
        mode="yolo",
        rules=[_rule("tests", "allow", command_prefix="pytest")],
    )
    verdict = policy.decide("run_command", {"command": "pytest -q; type .env"})
    assert verdict.decision == "ask"
    assert verdict.rule_id == "sensitive:env-file"
    # every statement matching the prefix stays allowed
    assert policy.decide("run_command", {"command": "pytest -q; pytest -x"}).decision == "allow"
    assert policy.decide("run_command", {"command": "pytest -q"}).decision == "allow"


def test_chained_statement_cannot_ride_a_remembered_wildcard():
    policy = PermissionPolicy(
        mode="yolo",
        allow_entries=[AllowEntry(tool="run_command", path=None, command="pytest*")],
    )
    verdict = policy.decide("run_command", {"command": "pytest -q; type .env"})
    assert verdict.decision == "ask"
    assert verdict.rule_id == "sensitive:env-file"
    # a pipeline whose statements all match the wildcard stays allowed
    assert policy.decide("run_command", {"command": "pytest -q | pytest -x"}).decision == "allow"


def test_remembered_current_directory_entry_cannot_cover_parent_hop():
    """A remembered ``cp a .`` must not silently widen to ``cp a ..``:
    the parent hop keeps its spelling instead of collapsing to '.'."""
    policy = PermissionPolicy(
        mode="default",
        allow_entries=[AllowEntry(tool="run_command", path=None, command="cp a .")],
    )
    assert policy.decide("run_command", {"command": "cp a ."}).decision == "allow"
    assert policy.decide("run_command", {"command": "cp a .."}).decision == "ask"


def test_unknown_tool_denies_before_wide_allow_rules():
    """Fail-closed first: a rule with tool '*' and path_glob '**' must
    not flip an unregistered tool name to allow."""
    policy = PermissionPolicy(
        mode="default",
        rules=[_rule("wide", "allow", path_glob="**")],
    )
    verdict = policy.decide("matrix_overwrite", {"path": "x"})
    assert verdict.decision == "deny"
    assert verdict.rule_id == "unknown-tool"


def test_v1_file_with_rules_key_is_refused(tmp_path: Path):
    """A version-1 file cannot express rules; carrying a non-empty rules
    key is a loud error, never a silently dropped deny list."""
    file = tmp_path / "permissions.json"
    file.write_text(
        json.dumps(
            {
                "version": 1,
                "allow": [],
                "rules": [{"id": "no", "effect": "deny", "path_glob": "secret/**"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="silently dropped"):
        PermissionPolicy.from_file(mode="default", path=file)
    # an empty rules key loses nothing and still loads
    file.write_text(json.dumps({"version": 1, "allow": [], "rules": []}), encoding="utf-8")
    assert PermissionPolicy.from_file(mode="default", path=file).rules == []


# --- resolved-path recheck: aliases the lexical globs cannot see ---


def test_decide_judges_the_resolved_form_of_sensitive_paths():
    """A path argument is judged on both spellings: an in-cage alias
    (``key`` -> ``.ssh/id_rsa``, an 8.3 short name -> ``id_ed25519``)
    carries the resolved target into the deny layer, ahead of every
    rule and remembered entry."""
    policy = PermissionPolicy(mode="yolo")
    verdict = policy.decide("read_file", {"path": "key"}, resolved_path=".ssh/id_rsa")
    assert verdict.decision == "deny"
    assert verdict.rule_id == "sensitive:key-material:resolved"
    assert ".ssh/id_rsa" in verdict.reason

    short = policy.decide("read_file", {"path": "ID_ED2~1"}, resolved_path="id_ed25519")
    assert short.decision == "deny"
    assert short.rule_id == "sensitive:key-material:resolved"

    # env-class targets ask through the resolved form too - in every
    # mode, yolo included, like their plainly spelled siblings
    env = policy.decide("read_file", {"path": "ENV~1"}, resolved_path=".env")
    assert env.decision == "ask"
    assert env.rule_id == "sensitive:env-file"
    assert ".env" in env.reason


def test_resolved_env_ask_still_yields_to_explicit_human_decisions():
    """The resolved form feeds the SAME env-ask layer, so an allowance
    that covers the call's own spelling still satisfies it - the
    recheck widens what asks, never what refuses a human choice. (A
    rule written for ``.env`` spellings does not cover the alias: it
    never matched this call lexically, resolved or not.)"""
    ruled = PermissionPolicy(
        mode="yolo", rules=[_rule("alias-ok", "allow", path_glob="ENV~1")]
    )
    assert (
        ruled.decide("read_file", {"path": "ENV~1"}, resolved_path=".env").decision == "allow"
    )
    remembered = PermissionPolicy(
        mode="yolo", allow_entries=[AllowEntry(tool="read_file", path="ENV~1", command=None)]
    )
    assert (
        remembered.decide("read_file", {"path": "ENV~1"}, resolved_path=".env").decision
        == "allow"
    )


def test_resolved_key_material_outranks_every_allowance():
    """Key material denies in every mode and by every other source: the
    resolved form feeds the deny layer, so neither a wide rule nor a
    tool-wide remembered entry can carry an aliased key file through."""
    for policy in (
        PermissionPolicy(mode="yolo", rules=[_rule("wide", "allow", path_glob="**")]),
        PermissionPolicy(
            mode="yolo", allow_entries=[AllowEntry(tool="read_file", path=None, command=None)]
        ),
    ):
        verdict = policy.decide("read_file", {"path": "key"}, resolved_path=".ssh/id_rsa")
        assert verdict.decision == "deny"
        assert verdict.rule_id == "sensitive:key-material:resolved"


def test_resolved_key_material_hit_helper():
    """The executor's last-word recheck helper: workspace-relative
    resolved paths hit the key-material table, plain paths do not."""
    from alkaid.permissions.policy import resolved_key_material_hit

    assert resolved_key_material_hit(".ssh/id_rsa") == "*/id_rsa*"
    assert resolved_key_material_hit("id_ed25519") == "id_ed25519*"
    assert resolved_key_material_hit("docs/notes.txt") is None
    assert resolved_key_material_hit("") is None


def test_stale_lock_is_broken_only_when_unchanged(tmp_path: Path, monkeypatch):
    """The stale-lock break rechecks the mtime it read: a lock replaced
    by a fresh holder between read and unlink is left alone."""
    from alkaid.permissions.policy import _unlink_if_unchanged

    lock = tmp_path / "permissions.json.lock"
    lock.write_text("stale", encoding="utf-8")
    observed = lock.stat().st_mtime
    # a different (replaced) lock: refused, still on disk
    assert _unlink_if_unchanged(lock, observed - 500) is False
    assert lock.exists()
    # the very lock that was read: broken
    assert _unlink_if_unchanged(lock, observed) is True
    assert not lock.exists()

    # end to end: a stale lock is broken and the write proceeds, and a
    # refreshed lock (a live holder) blocks until its own cleanup.
    file = tmp_path / "permissions.json"
    monkeypatch.setattr("alkaid.permissions.policy.PERMISSIONS_FILE", file)
    lock.write_text("stale", encoding="utf-8")
    old = time.time() - 60
    os.utime(lock, (old, old))
    PermissionPolicy(mode="default").remember(
        AllowEntry(tool="write_file", path="after-stale.txt", command=None)
    )
    assert json.loads(file.read_text(encoding="utf-8"))["allow"]


# ---------------------------------------------------------------------------
# the web tools: mode verdicts, remembered hosts, and file compatibility
# ---------------------------------------------------------------------------

FETCH_DOCS = {"url": "https://docs.python.org/3/library/html.parser.html"}


def test_web_tools_ask_by_default_allowed_in_yolo():
    """Both web tools sit behind approval in default and accept-edits
    modes and are allowed only under yolo - reaching the network is not
    the read-only observation the read set names."""
    for mode in ("default", "accept-edits"):
        for tool, args in (
            ("web_search", {"query": "html.parser tutorial"}),
            ("web_fetch", FETCH_DOCS),
        ):
            verdict = PermissionPolicy(mode=mode).decide(tool, args)
            assert verdict.decision == "ask"
            assert verdict.rule_id == f"mode:{mode}"
            assert "web tools need approval" in verdict.reason
    for tool, args in (("web_search", {"query": "x"}), ("web_fetch", FETCH_DOCS)):
        verdict = PermissionPolicy(mode="yolo").decide(tool, args)
        assert verdict.decision == "allow"
        assert verdict.rule_id == "mode:yolo"


def test_web_fetch_remembered_domain_exact_host():
    """A remembered web_fetch approval covers its exact host and nothing
    wider: subdomains and other hosts ask again."""
    policy = PermissionPolicy(
        mode="default",
        allow_entries=[
            AllowEntry(tool="web_fetch", path=None, command=None, domain="docs.python.org")
        ],
    )
    verdict = policy.decide("web_fetch", FETCH_DOCS)
    assert verdict.decision == "allow"
    assert verdict.rule_id == "remembered"
    # Case differences in the incoming host do not widen or narrow it.
    assert policy.decide(
        "web_fetch", {"url": "https://DOCS.PYTHON.ORG/3/"}
    ).decision == "allow"
    # A subdomain is a different host: exact means exact.
    assert policy.decide(
        "web_fetch", {"url": "https://dev.docs.python.org/3/"}
    ).decision == "ask"
    # Another domain is nobody's approval.
    assert policy.decide(
        "web_fetch", {"url": "https://example.com/"}
    ).decision == "ask"
    # And the entry covers only web_fetch, no other tool.
    assert policy.decide("web_search", {"query": "x"}).decision == "ask"


def test_web_search_remembered_tool_wide():
    """An always-allow on web_search has no finer key to pin, so the
    whole tool is remembered."""
    policy = PermissionPolicy(
        mode="default",
        allow_entries=[AllowEntry(tool="web_search", path=None, command=None)],
    )
    verdict = policy.decide("web_search", {"query": "anything at all"})
    assert verdict.decision == "allow"
    assert verdict.rule_id == "remembered"


def test_domain_glob_user_rule_covers_web_fetch_subdomains():
    """The rule engine's domain dimension consumes the web tools' url:
    a hand-written glob allows a whole site family, denied effect
    included."""
    policy = PermissionPolicy(
        mode="default",
        rules=[_rule("allow-python-docs", "allow", domain_glob="*.python.org")],
    )
    assert policy.decide("web_fetch", FETCH_DOCS).rule_id == "rule:allow-python-docs"
    deny_policy = PermissionPolicy(
        mode="yolo",
        rules=[_rule("deny-python-docs", "deny", domain_glob="*.python.org")],
    )
    verdict = deny_policy.decide("web_fetch", FETCH_DOCS)
    assert verdict.decision == "deny"
    assert verdict.rule_id == "rule:deny-python-docs"


def test_permissions_file_with_domain_key_loads(tmp_path: Path):
    """A file carrying the domain key loads into AllowEntry.domain, and
    a remember round-trips the same key back to disk."""
    file = tmp_path / "permissions.json"
    file.write_text(
        json.dumps(
            {
                "version": 2,
                "allow": [
                    {
                        "tool": "web_fetch",
                        "path": None,
                        "command": None,
                        "domain": "docs.python.org",
                    }
                ],
                "rules": [],
            }
        ),
        encoding="utf-8",
    )
    policy = PermissionPolicy.from_file(mode="default", path=file)
    assert policy.allow_entries == [
        AllowEntry(tool="web_fetch", path=None, command=None, domain="docs.python.org")
    ]
    assert policy.decide("web_fetch", FETCH_DOCS).decision == "allow"

    # Old files without the key still load, domain reading as None.
    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps({"version": 2, "allow": [{"tool": "run_command", "command": "git status"}]}),
        encoding="utf-8",
    )
    legacy_policy = PermissionPolicy.from_file(mode="default", path=legacy)
    assert legacy_policy.allow_entries == [
        AllowEntry(tool="run_command", path=None, command="git status", domain=None)
    ]

    # A remembered web entry persists with the domain key and reloads.
    remember_file = tmp_path / "remember.json"
    monkey = pytest.MonkeyPatch()
    monkey.setattr("alkaid.permissions.policy.PERMISSIONS_FILE", remember_file)
    try:
        PermissionPolicy(mode="default").remember(
            remember_entry_for("web_fetch", FETCH_DOCS)
        )
    finally:
        monkey.undo()
    stored = json.loads(remember_file.read_text(encoding="utf-8"))["allow"]
    assert stored == [
        {
            "tool": "web_fetch",
            "path": None,
            "command": None,
            "domain": "docs.python.org",
        }
    ]
    reloaded = PermissionPolicy.from_file(mode="default", path=remember_file)
    assert reloaded.decide("web_fetch", FETCH_DOCS).decision == "allow"


def test_remember_entry_for_web_tools_pins_tool_and_host():
    """web_search remembers tool-wide; web_fetch remembers the exact
    host of the url, and nothing when the url has none."""
    search_entry = remember_entry_for("web_search", {"query": "x"})
    assert search_entry == AllowEntry(tool="web_search", path=None, command=None)
    fetch_entry = remember_entry_for("web_fetch", FETCH_DOCS)
    assert fetch_entry == AllowEntry(
        tool="web_fetch", path=None, command=None, domain="docs.python.org"
    )
    assert remember_entry_for("web_fetch", {"url": "not a url"}) is None


def test_unknown_web_tool_still_fail_closed():
    """A web-shaped name the policy never registered denies as
    unknown-tool, whatever the mode and any wide allow rule."""
    verdict = PermissionPolicy(mode="yolo").decide("web_scrape", {"url": "https://x/"})
    assert verdict.decision == "deny"
    assert verdict.rule_id == "unknown-tool"
    wide = PermissionPolicy(
        mode="yolo",
        rules=[_rule("allow-all-web", "allow", domain_glob="*")],
    )
    assert wide.decide("web_scrape", {"url": "https://x/"}).rule_id == "unknown-tool"


def test_deny_domain_rule_outranks_remembered_host():
    """Layering on the web dimension: user rules are decided before
    remembered allowances, so a deny rule over the site family wins even
    against a remembered always-allow for the exact host - remembering
    an approval can never cross a refusal written after it."""
    remembered_only = PermissionPolicy(
        mode="default",
        allow_entries=[
            AllowEntry(tool="web_fetch", path=None, command=None, domain="docs.python.org")
        ],
    )
    assert remembered_only.decide("web_fetch", FETCH_DOCS).rule_id == "remembered"
    layered = PermissionPolicy(
        mode="default",
        allow_entries=[
            AllowEntry(tool="web_fetch", path=None, command=None, domain="docs.python.org")
        ],
        rules=[_rule("deny-python-docs", "deny", domain_glob="*.python.org")],
    )
    verdict = layered.decide("web_fetch", FETCH_DOCS)
    assert verdict.decision == "deny"
    assert verdict.rule_id == "rule:deny-python-docs"
    # Outside the denied family the remembered host still allows.
    assert layered.decide("web_fetch", {"url": "https://example.com/"}).decision == "ask"


def test_blank_domain_entry_loads_as_absent(tmp_path: Path):
    """A hand-edited entry carrying an empty (or whitespace) domain
    string loads as no domain at all, so the four-part delete key -
    which normalizes the same way - can still remove the entry instead
    of leaving an undeletable record behind."""
    file = tmp_path / "blank-domain.json"
    file.write_text(
        json.dumps(
            {
                "version": 2,
                "allow": [
                    {"tool": "web_fetch", "path": None, "command": None, "domain": ""},
                    {"tool": "run_command", "path": None, "command": "git status", "domain": "  "},
                ],
                "rules": [],
            }
        ),
        encoding="utf-8",
    )
    policy = PermissionPolicy.from_file(mode="default", path=file)
    assert policy.allow_entries == [
        AllowEntry(tool="web_fetch", path=None, command=None, domain=None),
        AllowEntry(tool="run_command", path=None, command="git status", domain=None),
    ]
    assert load_document(path=file)["allow"] == [
        {"tool": "web_fetch", "path": None, "command": None},
        {"tool": "run_command", "path": None, "command": "git status"},
    ]
    assert remove_allow_entry("web_fetch", file=file) is True
    assert load_document(path=file)["allow"] == [
        {"tool": "run_command", "path": None, "command": "git status"}
    ]
