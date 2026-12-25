"""Credential hygiene for environments inherited by agent child processes."""

from __future__ import annotations

import pytest

from alkaid.runtime.process_env import sanitized_child_env
from alkaid.tools.shell import utf8_child_env


def test_child_env_removes_credentials_but_preserves_toolchain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALKAI_API_KEY", "parent-provider-key")
    monkeypatch.setenv("BOCHA_API_KEY", "parent-search-key")
    monkeypatch.setenv("AUTH_TOKEN", "parent-token")
    monkeypatch.setenv("CLIENT_SECRET", "parent-secret")
    monkeypatch.setenv("DB_PASSWORD", "parent-password")
    monkeypatch.setenv("AWS_CREDENTIALS", "parent-credentials")
    monkeypatch.setenv("PATH", r"C:\Tools;C:\Windows")
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    monkeypatch.setenv("PKG_CONFIG_PATH", r"C:\Tools\pkgconfig")

    env = sanitized_child_env()
    for name in (
        "ALKAI_API_KEY",
        "BOCHA_API_KEY",
        "AUTH_TOKEN",
        "CLIENT_SECRET",
        "DB_PASSWORD",
        "AWS_CREDENTIALS",
    ):
        assert name not in env
    folded = {name.upper(): value for name, value in env.items()}
    assert folded["PATH"] == r"C:\Tools;C:\Windows"
    assert folded["SYSTEMROOT"] == r"C:\Windows"
    assert folded["PKG_CONFIG_PATH"] == r"C:\Tools\pkgconfig"

    shell_env = utf8_child_env()
    assert "ALKAI_API_KEY" not in shell_env
    assert shell_env["PYTHONUTF8"] == "1"
    assert shell_env["PYTHONIOENCODING"] == "utf-8"
