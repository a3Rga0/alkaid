"""Shared workspace cage: path resolution, containment, and the error wire.

Every toolset - the read-only filesystem tools, the file-editing tools, and
whatever comes next - funnels model-supplied paths through safe_resolve and
reports every failure through tool_error, so the security contract and the
error shape cannot drift apart between toolsets. This module is
package-internal (the leading underscore); its functions form the shared
surface toolsets may import.

The cage rules, stated once for all toolsets: paths are resolved against the
workspace root following symlinks and junctions, and containment is checked
case-insensitively on Windows with any Win32 verbatim ``\\?`` prefix
stripped, so a domain-internal verbatim path is accepted while every
escaping form is rejected.

Errors follow one wire format everywhere:

    {"error": {"code": "PATH_OUTSIDE_WORKSPACE", "message": "..."}}

The error is raised as a ToolException carrying that JSON as its first
constructor argument; with tool-level error handling enabled the payload
reaches the model verbatim in a ToolMessage whose status is "error".
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from langchain_core.tools import ToolException

_VERBATIM_PREFIX = "\\\\?\\"
_VERBATIM_UNC_PREFIX = "\\\\?\\UNC\\"


def error_payload(code: str, message: str) -> str:
    """Serialize one structured error envelope in the shared wire format.

    Producers that report an error as message content rather than a raised
    ToolException (an executor refusing a call, say) build their payload
    here, so the wire shape stays defined in exactly one place.
    """
    return json.dumps({"error": {"code": code, "message": message}}, ensure_ascii=False)


def tool_error(code: str, message: str) -> ToolException:
    """Build a ToolException whose payload is a structured JSON error object.

    The exception is returned, not raised, so the call site owns the raise
    (and its "from" chaining) while this helper stays a pure factory.
    """
    return ToolException(error_payload(code, message))


def decode(data: bytes) -> tuple[str, str]:
    """Decode file bytes tolerantly and report the codec actually applied.

    Every path must be total: undecodable bytes are replaced and the label
    says so - a raw UnicodeDecodeError here would crash the whole agent run.
    """
    codec = "utf-8-sig" if data.startswith(b"\xef\xbb\xbf") else "utf-8"
    try:
        return data.decode(codec), codec
    except UnicodeDecodeError:
        return data.decode(codec, errors="replace"), f"{codec} (lossy replacement)"


def strip_verbatim_prefix(path_str: str) -> str:
    """Drop Win32 verbatim prefixes so plain containment comparison works.

    ``\\?\\C:\\x`` becomes ``C:\\x`` and ``\\?\\UNC\\server\\share`` becomes
    ``\\\\server\\share``; everything else is returned unchanged. resolve()
    keeps such prefixes on Windows, and normcase does not remove them.
    """
    if path_str.startswith(_VERBATIM_UNC_PREFIX):
        return "\\\\" + path_str[len(_VERBATIM_UNC_PREFIX) :]
    if path_str.startswith(_VERBATIM_PREFIX):
        return path_str[len(_VERBATIM_PREFIX) :]
    return path_str


def normcase_plain(path: Path | str) -> str:
    """normcase applied to a path with any verbatim prefix removed first."""
    return os.path.normcase(strip_verbatim_prefix(str(path)))


def inside_cage(root_norm: str, path: Path | str) -> bool:
    """True iff ``path`` (already resolved) is the cage root or under it.

    ``root_norm`` must be precomputed with ``normcase_plain``. A separator is
    appended only when needed so that drive-root cages (``E:\\``) work too.
    """
    cand = normcase_plain(path)
    sep = "" if root_norm.endswith(os.sep) else os.sep
    return cand == root_norm or cand.startswith(root_norm + sep)


def safe_resolve(root: Path, path: str) -> Path:
    """Resolve a model-supplied path against the workspace root, or reject it.

    The candidate is resolved (following symlinks and junctions) and must
    land inside the root; comparison is case-insensitive on Windows and
    blind to verbatim prefixes. NUL bytes never reach the filesystem API.
    Raises PATH_OUTSIDE_WORKSPACE for escapes and IO_ERROR when resolution
    itself fails; both are structured ToolExceptions.
    """
    if "\x00" in path:
        raise tool_error("INVALID_ARGUMENT", f"path contains a NUL byte: {path!r}")
    try:
        root_norm = normcase_plain(root.resolve())
        candidate = Path(strip_verbatim_prefix(str((root / path).resolve())))
    except OSError as e:
        raise tool_error("IO_ERROR", f"cannot resolve {path!r}: {e.strerror or e}") from None
    if not inside_cage(root_norm, candidate):
        raise tool_error("PATH_OUTSIDE_WORKSPACE", f"{path!r} resolves outside the workspace root")
    return candidate


def rel_posix(root: Path, candidate: Path) -> str:
    """Workspace-relative posix path for an already-caged candidate.

    Callers run their stat-type checks on the candidate before calling this:
    Windows device names (NUL, CON, ...) stat as character devices and are
    refused there, while relpath on their device-shaped paths raises a bare
    ValueError that would escape the structured error contract.
    """
    rel = os.path.relpath(str(candidate), str(root))
    return rel.replace("\\", "/")
