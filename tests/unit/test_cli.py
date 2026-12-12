"""Unit tests for the alkaid CLI entry point."""

from typer.testing import CliRunner

from alkaid import __version__
from alkaid.cli import app


def test_version_flag_prints_version():
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert f"alkaid {__version__}" in result.output


def test_help_lists_version_option():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "--version" in result.output
