"""Environment construction for child processes the agent starts.

The server holds provider credentials in its own environment.  Those values
belong to the parent process, not to an arbitrary shell command, background
terminal, or language server.  A targeted denylist keeps normal development
variables (PATH, PATHEXT, SystemRoot, compiler and package-manager settings)
working while withholding credential-shaped names.
"""

from __future__ import annotations

import os
import re

_SECRET_NAME_FRAGMENTS = (
    "API_KEY",
    "APIKEY",
    "ACCESS_KEY",
    "ACCESSKEY",
    "PRIVATE_KEY",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "CREDENTIAL",
    "CREDENTIALS",
)
"""Case-insensitive name fragments that mark a value as credential material.

Unambiguous on their own: no ordinary toolchain variable contains them."""

_SECRET_NAME_WORDS = frozenset({"TOKEN", "PAT", "KEY"})
"""Whole ``_``-separated words that mark a value as credential material.

Matched as whole words, not fragments, so ``TOKENIZER_PATH`` and
``KEYBOARD_LAYOUT`` - ordinary toolchain settings - survive while
``GITHUB_TOKEN``, ``GITHUB_PAT`` and ``AZURE_KEY`` do not."""

_AGENT_SOCKET_NAMES = frozenset({"SSH_AUTH_SOCK", "SSH_AGENT_PID", "GPG_AGENT_INFO"})
"""Names that hand a child the parent's authentication agent instead of a
value. An agent socket authorizes signing and login without exposing the key
itself, which grants a child the same privilege a credential would."""


def _normalized_name(name: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", name.upper()).strip("_")


def is_credential_environment_name(name: str) -> bool:
    """Whether an environment variable name conventionally carries a secret."""
    normalized = _normalized_name(name)
    if normalized in _AGENT_SOCKET_NAMES:
        return True
    if any(fragment in normalized for fragment in _SECRET_NAME_FRAGMENTS):
        return True
    return bool(_SECRET_NAME_WORDS.intersection(normalized.split("_")))


def sanitized_child_env() -> dict[str, str]:
    """Copy the parent environment without credential-shaped variables.

    This is intentionally not a narrow allowlist: shells and language servers
    need platform variables and user toolchain configuration to start and find
    their dependencies.  Only names that explicitly denote credentials are
    removed, including provider API keys inherited by the server itself.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if not is_credential_environment_name(name)
    }