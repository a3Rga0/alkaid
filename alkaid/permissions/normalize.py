"""Pure lexical normalization for permission matching.

Commands and paths proposed by the model are free text: quotes,
backticks, backslash separators, trailing dots, and ``./`` detours can
all spell the same target. Every permission layer that matches text
(dangerous-command patterns, sensitive-path globs, user rules) folds
its input through these helpers first, so an obfuscated spelling cannot
slip past a rule the plain spelling trips. Alternate-data-stream
suffixes (``.env::$DATA``) are cut for the same reason: the filesystem
opens them as the plain file.

The transforms are lexical only - no filesystem access, and no
variable, alias, or subexpression expansion: a command that assembles a
path from ``$env:`` pieces stays invisible to path matching, and the
ask-by-default of command tools is the backstop for that gap. Case is
preserved here; the layers that need case-insensitive comparison
(Windows paths) fold case themselves at match time.
"""

from __future__ import annotations

import re

_QUOTE_CHARS = "\"'`"
"""Quote characters worth erasing: PowerShell quoting ("..." and '...')
and its escape character (the backtick) - ``f`ormat`` is ``format``."""

_TRAILING_JUNK = ". \t"
"""What a path component may end with and still mean the same file on
Windows (trailing dots and spaces are stripped by the filesystem, per
component - not only at the end of the whole path)."""


def _without_quotes(text: str) -> str:
    """Quote characters removed wherever they appear: a quote in the
    middle of a token can only be spelling, never structure."""
    return "".join(char for char in text if char not in _QUOTE_CHARS)


def _strip_stream_suffix(text: str) -> str:
    """Cut an NTFS alternate-data-stream suffix off the last component.

    ``.env::$DATA`` and ``.env:x`` both name a stream of the file
    ``.env`` - opening them reads ``.env`` - so permission matching must
    see the plain file name or every exact-name glob has a spelling that
    slips past it. A colon beyond the drive-letter position starts the
    stream name; everything from the first such colon on is cut, and
    only in the LAST component (a colon anywhere else belongs to a
    drive specification and rides through).
    """
    head, sep, last = text.rpartition("/")
    if not sep:
        head, last = "", text
    for index, char in enumerate(last):
        if char == ":" and index >= 2:
            return f"{head}/{last[:index]}" if head else last[:index]
    return text


def fold_lexical(text: str) -> str:
    """Fold ``.`` and ``..`` components of a ``/``-separated path.

    No filesystem is touched - this is the algebra of path components:
    ``.`` disappears, ``..`` cancels the component before it, and the
    parts that survive rejoin with ``/``. Each component first sheds its
    own trailing dots and spaces (``.ssh.`` IS ``.ssh`` on Windows, at
    any depth); a component made entirely of junk characters keeps its
    original spelling, so a bare ``..`` stays a parent hop instead of
    collapsing into the current directory. A folding that would climb
    above the first component keeps its leading ``..`` parts (so
    ``../x`` stays visibly outside), and an empty result is the current
    directory ``.``. A leading ``/`` marks an absolute path and is
    restored on the way out; drive letters ride through as ordinary
    components.
    """
    absolute = text.startswith("/")
    kept: list[str] = []
    for part in text.split("/"):
        stripped = part.rstrip(_TRAILING_JUNK)
        if not stripped:
            stripped = part  # ".." and "." keep their meaning, never fold to ""
        if stripped == "." or stripped == "":
            continue
        if stripped == "..":
            if kept and kept[-1] != "..":
                kept.pop()
            else:
                kept.append("..")
            continue
        kept.append(stripped)
    if not kept:
        return "/" if absolute else "."
    return ("/" if absolute else "") + "/".join(kept)


def normalize_command(command: str) -> str:
    """The canonical form of one shell command line for matching.

    Backslashes become ``/`` (both are path separators to the tools the
    model drives), each whitespace-separated token loses its quote
    characters and its trailing dots/spaces and gets its ``./`` detours
    folded, and whitespace collapses to single spaces. A token that is
    nothing but junk after stripping (a bare ``..``) keeps its original
    spelling, so ``cp a ..`` cannot masquerade as ``cp a .``. Case is
    kept - command-name comparison happens case-insensitively at match
    time.
    """
    tokens = []
    # Shells execute CR/LF as statement separators. Preserve that structure
    # explicitly before whitespace collapsing so an approved first line can
    # never carry an unreviewed second line through prefix matching.
    structured = command.replace("\\", "/")
    structured = re.sub(r"[\r\n]+", " ; ", structured)
    for piece in structured.split():
        bare = _without_quotes(piece)
        stripped = bare.rstrip(_TRAILING_JUNK)
        token = fold_lexical(stripped if stripped else bare)
        if token:
            tokens.append(token)
    return " ".join(tokens)


def normalize_path(path: str) -> str:
    """The canonical form of one path for matching.

    Quotes go away, separators unify to ``/``, an alternate-data-stream
    suffix drops off the last component, trailing dots and spaces drop
    from every component, ``.``/``..`` components fold lexically, and
    the result folds case (Windows paths compare case-insensitively).
    The output is the string every path-shaped comparison in the
    permission layer uses: sensitive globs, user path rules, and nothing
    else - remembered entries still match on the raw shape the human
    approved. A path that is nothing but junk characters (a bare ``..``)
    keeps that spelling: folding it to the empty string would read the
    parent directory as the current one.
    """
    bare = _without_quotes(path.strip()).replace("\\", "/")
    stripped = bare.rstrip(_TRAILING_JUNK)
    text = stripped if stripped else bare
    return fold_lexical(_strip_stream_suffix(text)).lower()
