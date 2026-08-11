from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import anthropic
import typer
from rich.console import Console

from . import events as ev
from .session import Session
from .transcript import Transcript

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="allyq: a coding agent you can read in an afternoon.")
out = Console()                                             # 1
err = Console(stderr=True)


class TerminalRenderer:
    """Turns events into terminal output. One of several possible consumers."""

    async def handle(self, event: ev.Event) -> None:
        match event:                                        # 2
            case ev.AssistantText(text):
                out.print(text, end="", highlight=False, markup=False)
            case ev.ToolStarted(_, name, args, _):
                err.print(f"\n[cyan].[/cyan] {name} [dim]{_brief(args)}[/dim]")
            case ev.ToolFinished(_, name, output, True, _, _):
                first = output.splitlines()[0] if output else ""
                err.print(f"  [red]{name} failed:[/red] {first}")
            case ev.Notice(level, text):
                colour = {"error": "red", "warning": "yellow"}.get(level, "dim")
                err.print(f"[{colour}]{text}[/{colour}]")
            case ev.SessionFinished(turns, usage, stopped_by):
                err.print(
                    f"\n[dim]{turns} turns | {usage.input} in / "
                    f"{usage.output} out | {stopped_by}[/dim]"
                )


def _brief(args: Mapping[str, Any], limit: int = 70) -> str:
    text = " ".join(f"{k}={v!r}" for k, v in args.items())
    return text if len(text) <= limit else text[: limit - 3] + "..."


READ_FILE = {
    "name": "read_file",
    "description": "Read a text file from the project and return its contents.",
    "input_schema": {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Relative path."}},
        "required": ["path"],
    },
}


def run_tool(root: Path, name: str, args: Mapping[str, Any]) -> str:
    if name != "read_file":
        raise ValueError(f"no such tool: {name}")
    return (root / args["path"]).read_text(encoding="utf-8")


async def drive(session: Session, prompt: str, renderer: Any) -> None:
    async for event in session.run(prompt):
        await renderer.handle(event)
    out.print()


@app.callback()                                             # 3
def root_callback() -> None:
    """allyq: a coding agent you can read in an afternoon."""


@app.command()
def run(
    prompt: str = typer.Argument(..., help="What you want done."),
    root: Path = typer.Option(Path.cwd(), "--root", "-C", help="Project directory."),  # noqa: B008
) -> None:
    """Run one task and exit."""
    session = Session(
        client=anthropic.AsyncAnthropic(),
        tools=[READ_FILE],
        run_tool=lambda name, args: run_tool(root, name, args),
        transcript=Transcript(),
    )
    asyncio.run(drive(session, prompt, TerminalRenderer()))


def main() -> None:
    app()
