"""CLI entry point for the autonomous AI agent.

Usage
-----
Run a single instruction:
    python main.py "Create a sample employee CSV and import it into Excel and Google Sheets."

Use Gemini backend (free tier):
    python main.py --model gemini "Create a sample employee CSV..."

Use GPT backend:
    python main.py --model gpt "Create a sample employee CSV..."

List run history:
    python main.py --history

Machine-readable progress events (for UI integration):
    python main.py --json-output "Generate only the CSV."

Interactive multi-turn session:
    python main.py --interactive
"""

from __future__ import annotations

import argparse
import json
import os
import sys

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console
from rich.table import Table
from rich import box

from agent_core import AgentLoop, build_default_registry
from history import HistoryDB
from llm_client import create_llm_client
from log_config import setup_logging

_console = Console()

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Autonomous AI agent: generate employee data and import to Excel / Google Sheets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "instruction",
        nargs="?",
        help="Natural-language task instruction for the agent.",
    )
    parser.add_argument(
        "--model",
        choices=["claude", "gpt", "gemini"],
        default=None,
        help="LLM backend to use (default from config.yaml). 'gemini' is free-tier via Google AI Studio.",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="List the 20 most recent agent runs and exit.",
    )
    parser.add_argument(
        "--json-output",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON progress events on stdout.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive multi-turn mode (REPL loop).",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: ./config.yaml).",
    )
    return parser


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------


def _load_config(config_path: str) -> dict[str, Any]:
    """Load and return the YAML config, with environment-variable overrides.

    Supported env var overrides (all uppercase, snake_case):
        AGENT_MODEL, AGENT_MAX_ITERATIONS, AGENT_LOG_LEVEL,
        ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, GEMINI_MODEL,
        EXCEL_BACKEND, GSHEETS_CREDENTIALS_PATH.
    """
    cfg_file = Path(config_path)
    if cfg_file.exists():
        with cfg_file.open() as fh:
            config: dict[str, Any] = yaml.safe_load(fh) or {}
    else:
        config = {}

    # Apply env var overrides
    agent_cfg = config.setdefault("agent", {})
    if model := os.environ.get("AGENT_MODEL"):
        agent_cfg["model"] = model
    if level := os.environ.get("AGENT_LOG_LEVEL") or os.environ.get("LOG_LEVEL"):
        agent_cfg["log_level"] = level
    if max_iter := os.environ.get("AGENT_MAX_ITERATIONS"):
        agent_cfg["max_iterations"] = int(max_iter)

    tools_cfg = config.setdefault("tools", {})
    sheets_cfg = tools_cfg.setdefault("import_csv_to_google_sheets", {})
    if creds := os.environ.get("GSHEETS_CREDENTIALS_PATH"):
        sheets_cfg["credentials_path"] = creds

    excel_cfg = tools_cfg.setdefault("import_csv_to_excel", {})
    if backend := os.environ.get("EXCEL_BACKEND"):
        excel_cfg["backend"] = backend

    # Gemini model override (GEMINI_API_KEY is read directly by GeminiLLMClient)
    llm_cfg = config.setdefault("llm", {})
    gemini_cfg = llm_cfg.setdefault("gemini", {})
    if gemini_model := os.environ.get("GEMINI_MODEL"):
        gemini_cfg["model"] = gemini_model

    return config


# ---------------------------------------------------------------------------
# History display
# ---------------------------------------------------------------------------


def _print_history(db: HistoryDB) -> None:
    """Print recent runs as a rich table."""
    runs = db.list_runs(limit=20)
    if not runs:
        _console.print("[yellow]No runs found in history.[/yellow]")
        return

    table = Table(
        title="Recent Agent Runs",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Run ID", style="cyan", no_wrap=True)
    table.add_column("Timestamp", style="dim")
    table.add_column("Status", width=10)
    table.add_column("Duration", justify="right")
    table.add_column("Instruction")

    for run in runs:
        status = run.get("status", "unknown")
        status_str = (
            f"[green]{status}[/green]" if status == "success"
            else f"[yellow]{status}[/yellow]" if status == "partial"
            else f"[red]{status}[/red]"
        )
        instruction = run.get("instruction", "")
        if len(instruction) > 60:
            instruction = instruction[:57] + "…"

        table.add_row(
            run.get("run_id", ""),
            run.get("timestamp", "")[:19],
            status_str,
            f"{run.get('duration_ms', 0)}ms",
            instruction,
        )

    _console.print(table)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> int:
    """Parse CLI args, set up the agent, and run the requested instruction.

    Returns:
        Exit code: 0 for success, 1 for failure.
    """
    parser = _build_parser()
    args = parser.parse_args()

    # Load config
    config = _load_config(args.config)
    agent_cfg = config.get("agent", {})

    # Set up structured logging
    setup_logging(level=agent_cfg.get("log_level"))

    # Open history DB
    db_path = agent_cfg.get("history_db", "agent_history.db")
    db = HistoryDB(db_path=db_path)

    # --history flag: list runs and exit
    if args.history:
        _print_history(db)
        db.close()
        return 0

    # Determine model
    model = args.model or agent_cfg.get("model", "claude")

    # Validate API key is present before constructing the client
    if model == "claude" and not os.environ.get("ANTHROPIC_API_KEY"):
        _console.print(
            "[red]Error:[/red] ANTHROPIC_API_KEY environment variable is not set.\n"
            "Set it with: export ANTHROPIC_API_KEY=sk-ant-..."
        )
        db.close()
        return 1
    if model == "gpt" and not os.environ.get("OPENAI_API_KEY"):
        _console.print(
            "[red]Error:[/red] OPENAI_API_KEY environment variable is not set.\n"
            "Set it with: export OPENAI_API_KEY=sk-..."
        )
        db.close()
        return 1
    if model == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        _console.print(
            "[red]Error:[/red] GEMINI_API_KEY environment variable is not set.\n"
            "Get a free key (no credit card) at https://aistudio.google.com -> Get API key.\n"
            "Then: set GEMINI_API_KEY=your-key-here"
        )
        db.close()
        return 1

    # Build components
    llm_client = create_llm_client(model=model, llm_config=config.get("llm", {}))
    registry = build_default_registry(config)
    agent = AgentLoop(
        registry=registry,
        llm_client=llm_client,
        max_iterations=agent_cfg.get("max_iterations", 20),
        history_db=db,
        json_output=args.json_output,
    )

    try:
        if args.interactive:
            return _run_interactive(agent)
        else:
            if not args.instruction:
                parser.error("An instruction is required unless using --history or --interactive.")
            report = agent.run(args.instruction)
            return 0 if report["status"] in ("success", "partial") else 1
    finally:
        db.close()


def _run_interactive(agent: AgentLoop) -> int:
    """Run an interactive multi-turn REPL session.

    Conversation history is preserved across turns within the session.
    Type 'exit' or 'quit' to end.
    """
    _console.print("[bold cyan]Autonomous AI Agent — Interactive Mode[/bold cyan]")
    _console.print("Type your instruction, or 'reset' to clear history, or 'exit' to quit.\n")

    while True:
        try:
            instruction = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            _console.print("\n[yellow]Session ended.[/yellow]")
            break

        if not instruction:
            continue
        if instruction.lower() in ("exit", "quit"):
            _console.print("[yellow]Goodbye.[/yellow]")
            break
        if instruction.lower() == "reset":
            agent.reset_conversation()
            _console.print("[dim]Conversation history cleared.[/dim]")
            continue

        report = agent.run(instruction)
        if args_json := os.environ.get("JSON_OUTPUT"):
            print(json.dumps(report, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
