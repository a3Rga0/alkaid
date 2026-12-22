"""Unit tests for the permission policy (modes, dangers, memory, order)."""

import json
import os
import threading
import time
from pathlib import Path

import pytest

from alkaid.permissions.policy import AllowEntry, PermissionPolicy, remember_entry_for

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
        ("accept-edits", "read_file", READ_ARGS, "allow"),
        ("accept-edits", "write_file", WRITE_ARGS, "allow"),
        ("accept-edits", "multi_edit", {"path": "a", "edits": []}, "allow"),
        ("accept-edits", "run_command", CMD_ARGS, "ask"),
        ("yolo", "read_file", READ_ARGS, "allow"),
        ("yolo", "glob_files", {"pattern": "x"}, "allow"),
        ("yolo", "write_file", WRITE_ARGS, "allow"),
        ("yolo", "run_command", CMD_ARGS, "allow"),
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
        "Write-Output 'format c: is just text'",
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
    assert remember_entry_for("read_file", {"path": "x"}) is None  # reads never ask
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


@pytest.mark.parametrize("mode", ("default", "accept-edits", "yolo"))
def test_todo_write_is_a_state_tool_allowed_in_every_mode(mode):
    verdict = PermissionPolicy(mode=mode).decide("todo_write", TODO_ARGS)
    assert verdict.decision == "allow"
    assert verdict.rule_id == "state-tools"


def test_read_and_state_tools_produce_no_remembered_entries():
    """Nothing about observing or task-tracking is worth persisting: an
    always-allow category has no approval flow that could remember."""
    for tool, args in [*GIT_ARGS_CASES, ("todo_write", TODO_ARGS)]:
        assert remember_entry_for(tool, args) is None
