"""Unit tests for the lexical normalizer that permission matching sees."""

import pytest

from alkaid.permissions.normalize import fold_lexical, normalize_command, normalize_path


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("`f`ormat c:", "format c:"),
        ('"rm" -rf "./build"', "rm -rf build"),
        ("TYPE .\\CONFIG\\ENV ", "TYPE CONFIG/ENV"),
        ("rm  -r   .\\", "rm -r ."),
        ("Remove-Item -Recurse \".\"", "Remove-Item -Recurse ."),
        ("'pytest'   -q", "pytest -q"),
        ("echo  done", "echo done"),
        ("", ""),
        ("   ", ""),
        # separators inside one token unify, quotes anywhere in it vanish
        ("copy a\\b.TXT c:\\d", "copy a/b.TXT c:/d"),
        # trailing dots drop only at the token's end
        ("del ENV. junk...", "del ENV junk"),
        # a bare current-directory token survives (root-target detection)
        ("rm -r .", "rm -r ."),
        ("rm -r *", "rm -r *"),
    ],
)
def test_normalize_command_strips_quotes_backticks_and_separators(raw, expected):
    assert normalize_command(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('".\\SRC\\..\\.env "', ".env"),
        ("'./.env'", ".env"),
        ("a/./b/../../c", "c"),
        ("src//app.py", "src/app.py"),
        ("./././x", "x"),
        # case folds: Windows paths compare case-insensitively
        ("SRC/App.PY", "src/app.py"),
        (".ENV...", ".env"),
        ('  "Id_RSA"  ', "id_rsa"),
        # a folding that climbs above the start keeps its leading ..
        ("../keys/id_rsa", "../keys/id_rsa"),
        ("a/../../c", "../c"),
        # absolute and drive-letter shapes survive
        ("/etc/passwd", "/etc/passwd"),
        ("C:\\Users\\x\\.ssh", "c:/users/x/.ssh"),
        (".", "."),
        ("./", "."),
        ("", "."),
    ],
)
def test_normalize_path_lexical_collapse(raw, expected):
    assert normalize_path(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a/./b", "a/b"),
        ("a/b/../c", "a/c"),
        ("a/b/../../c", "c"),
        ("..", ".."),
        (".", "."),
        ("/", "/"),
        ("C:/x/../y", "C:/y"),
        # per-component trailing junk folds away, at any depth
        ("a/.ssh./b", "a/.ssh/b"),
        (".aws./credentials", ".aws/credentials"),
        ("build../out", "build/out"),
    ],
)
def test_fold_lexical_is_pure_component_algebra(raw, expected):
    assert fold_lexical(raw) == expected


def test_normalize_preserves_case_in_commands_but_paths_fold():
    """Command case is a match-time concern (the danger patterns compile
    case-insensitively); path case folds at normalization because Windows
    filesystems do not see it."""
    assert normalize_command("FORMAT C:") == "FORMAT C:"
    assert normalize_path("Format D:/X") == "format d:/x"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Alternate-data-stream suffixes open the plain file, so the
        # matching form is the plain name.
        (".env::$DATA", ".env"),
        (".env:x", ".env"),
        (".env:stream:$DATA", ".env"),
        ("config/.env.local:hidden", "config/.env.local"),
        (".AWS/CREDENTIALS::$DATA", ".aws/credentials"),
        ("ID_RSA:hidden", "id_rsa"),
        # a colon at the drive-letter position (index 1) is not a stream
        ("C:", "c:"),
        ("c:/users/x/.env", "c:/users/x/.env"),
        # the cut applies to the last component only
        ("c:.env::$DATA", "c:.env"),
    ],
)
def test_normalize_path_cuts_stream_suffixes(raw, expected):
    assert normalize_path(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Trailing dots and spaces are per-component on Windows: ".ssh."
        # IS ".ssh" at any depth, anchored or nested.
        (".aws./credentials", ".aws/credentials"),
        (".ssh./config", ".ssh/config"),
        ("a/.ssh./b/id_rsa", "a/.ssh/b/id_rsa"),
        ("src./docs./a.md", "src/docs/a.md"),
        ("keys./server.pem", "keys/server.pem"),
        # a bare parent hop keeps its spelling instead of collapsing
        ("..", ".."),
        ("a/../b", "b"),
    ],
)
def test_normalize_path_strips_trailing_junk_per_component(raw, expected):
    assert normalize_path(raw) == expected


def test_normalize_command_keeps_a_bare_parent_hop():
    """A bare '..' token is not folded to '.': ``cp a ..`` must stay
    visibly a parent-directory target, not the working directory."""
    assert normalize_command("cp a ..") == "cp a .."
    assert normalize_command("cp a ..") != normalize_command("cp a .")
    assert normalize_command("rm -r ..") == "rm -r .."
    assert normalize_command('cp a ".."') == "cp a .."
