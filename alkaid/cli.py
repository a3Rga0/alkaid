"""Alkaid CLI entry point."""

from __future__ import annotations

import typer

from alkaid import __version__

app = typer.Typer(
    help="Alkaid - a Claude Code-like coding agent",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback(invoke_without_command=True)
def _root(
    version: bool = typer.Option(False, "--version", help="Print version and exit."),
) -> None:
    if version:
        typer.echo(f"alkaid {__version__}")
        raise typer.Exit()
