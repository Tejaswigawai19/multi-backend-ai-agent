"""Agent core: ToolRegistry and AgentLoop.

Design principles (from the brief + refinements):
  * No hardcoded step sequencing — the LLM drives all tool selection/ordering.
  * ``ToolRegistry`` is the single source of truth for available tools.
  * ``AgentLoop`` is model-agnostic: it calls ``LLMClient.plan()`` and
    ``LLMClient.call_with_tools()`` only; no ``if model == ...`` anywhere.
  * Planning phase runs first and is validated against the registry before
    any tool executes (refinement #2).
  * All run history is persisted to SQLite only (refinement #3).
  * Progress is streamed via ``rich`` Live display, or as JSON events on
    stdout when ``--json-output`` is active (bonus requirement #10).
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich import box

from history import HistoryDB
from llm_client import LLMResponse, create_llm_client

logger = logging.getLogger(__name__)
_console = Console(stderr=True)  # progress goes to stderr; stdout stays clean

# ---------------------------------------------------------------------------
# Tool schema helpers
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "generate_employee_csv": {
        "type": "function",
        "function": {
            "name": "generate_employee_csv",
            "description": (
                "Generate a CSV file containing realistic sample employee data "
                "(employee_id, name, department, email, salary). "
                "Use this first when the user wants employee data created."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "output_path": {
                        "type": "string",
                        "description": "Filesystem path where the CSV will be saved.",
                    },
                    "num_rows": {
                        "type": "integer",
                        "description": "Number of employee rows to generate (default 20).",
                        "default": 20,
                    },
                },
            },
        },
    },
    "import_csv_to_excel": {
        "type": "function",
        "function": {
            "name": "import_csv_to_excel",
            "description": (
                "Import a CSV file into a Microsoft Excel .xlsx workbook. "
                "Requires an existing CSV file (call generate_employee_csv first). "
                "Supports 'openpyxl' (portable) and 'com' (Windows Excel) backends."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "csv_path": {
                        "type": "string",
                        "description": "Path to the source CSV file.",
                    },
                    "xlsx_path": {
                        "type": "string",
                        "description": "Destination path for the .xlsx file.",
                    },
                    "backend": {
                        "type": "string",
                        "enum": ["openpyxl", "com"],
                        "description": "Backend to use. Default is 'openpyxl'.",
                    },
                },
                "required": ["csv_path"],
            },
        },
    },
    "import_csv_to_google_sheets": {
        "type": "function",
        "function": {
            "name": "import_csv_to_google_sheets",
            "description": (
                "Import CSV data into a new Google Sheets spreadsheet via the "
                "Google Sheets API v4. Requires a service account credentials file. "
                "Use this when the user mentions Google Sheets or cloud spreadsheets."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "csv_path": {
                        "type": "string",
                        "description": "Path to the source CSV file.",
                    },
                    "spreadsheet_title": {
                        "type": "string",
                        "description": "Title for the new Google Spreadsheet.",
                    },
                    "share_with_email": {
                        "type": "string",
                        "description": "Optional: share the sheet with this email address.",
                    },
                    "credentials_path": {
                        "type": "string",
                        "description": "Path to service_account.json. Default: credentials/service_account.json",
                    },
                },
                "required": ["csv_path", "spreadsheet_title"],
            },
        },
    },
    "export_data": {
        "type": "function",
        "function": {
            "name": "export_data",
            "description": (
                "Export tabular data to a file. Supports csv, xlsx, and ods formats. "
                "Use this when the user explicitly requests a specific output format "
                "other than the default xlsx."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "data": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "List of row dicts to export.",
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Destination file path.",
                    },
                    "fmt": {
                        "type": "string",
                        "enum": ["csv", "xlsx", "ods"],
                        "description": "Output format. Default: 'xlsx'.",
                    },
                },
                "required": ["data", "output_path"],
            },
        },
    },
}


# ---------------------------------------------------------------------------
# ToolRegistry
# ---------------------------------------------------------------------------


@dataclass
class ToolRegistry:
    """Registry mapping tool names to their Python callables and schemas.

    Tools can be added or removed dynamically.  The agent loop queries the
    registry for active schemas and dispatches calls — no hardcoded routing.
    """

    _tools: dict[str, Callable[..., dict[str, Any]]] = field(default_factory=dict)
    _schemas: dict[str, dict[str, Any]] = field(default_factory=dict)

    def register(
        self,
        name: str,
        fn: Callable[..., dict[str, Any]],
        schema: dict[str, Any],
    ) -> None:
        """Register a tool with its callable and JSON schema.

        Args:
            name:   Tool name (must match the schema's ``function.name``).
            fn:     Python function implementing the tool.  Must return a dict
                    with at minimum a ``"status"`` key.
            schema: OpenAI-format function-calling schema dict.
        """
        self._tools[name] = fn
        self._schemas[name] = schema
        logger.debug("Registered tool: %s", name)

    def unregister(self, name: str) -> None:
        """Remove a tool from the registry.

        Args:
            name: Tool name to remove.

        Raises:
            KeyError: If the tool is not registered.
        """
        self._tools.pop(name)
        self._schemas.pop(name)
        logger.debug("Unregistered tool: %s", name)

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke a registered tool by name.

        Args:
            name:      Tool name.
            arguments: Keyword arguments to pass to the tool function.

        Returns:
            The tool's return dict (always has ``"status"``).

        Raises:
            KeyError: If the tool is not registered.
        """
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered. Available: {self.tool_names}")
        return self._tools[name](**arguments)

    def validate_plan(self, plan: str) -> list[str]:
        """Check that every tool name mentioned in *plan* is registered.

        Extracts plausible tool names (snake_case identifiers) from the plan
        text and returns a list of any that are not in the registry.

        Args:
            plan: Plain-text plan string from the LLM planning phase.

        Returns:
            List of unrecognised tool names (empty list → plan is valid).
        """
        mentioned = set(re.findall(r"\b([a-z][a-z0-9_]{3,})\b", plan))
        unknown = [name for name in mentioned if name in _PLAUSIBLE_TOOL_NAMES and name not in self._tools]
        return unknown

    @property
    def tool_names(self) -> list[str]:
        """Sorted list of all registered tool names."""
        return sorted(self._tools.keys())

    @property
    def schemas(self) -> list[dict[str, Any]]:
        """List of all active tool schemas (passed to the LLM on each call)."""
        return list(self._schemas.values())

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)


# Heuristic set: identifiers that look like real tool names (≥5 chars, snake_case)
# Used to filter false-positives when scanning the plan text.
_PLAUSIBLE_TOOL_NAMES = {
    "generate_employee_csv",
    "import_csv_to_excel",
    "import_csv_to_google_sheets",
    "export_data",
}


# ---------------------------------------------------------------------------
# Step record
# ---------------------------------------------------------------------------


@dataclass
class StepRecord:
    """Record of a single tool invocation during a run."""

    step_index: int
    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    duration_ms: int
    status: str  # "success" | "failed"


# ---------------------------------------------------------------------------
# AgentLoop
# ---------------------------------------------------------------------------


class AgentLoop:
    """Drives the agent reasoning cycle for one or more user turns.

    The loop is model-agnostic: all LLM-specific behaviour is encapsulated
    in the ``LLMClient`` interface.  The loop itself never branches on the
    model type.

    Lifecycle of a single :meth:`run` call:
    1. **Plan** — ask the LLM for a textual plan (no tools executed yet).
    2. **Validate** — check the plan against the tool registry; abort if
       unrecognised tool names appear.
    3. **Execute** — enter the tool-calling loop until the LLM signals
       ``end_turn`` / ``stop``, or ``max_iterations`` is reached.
    4. **Report** — build and log the final report; persist to SQLite.
    """

    SYSTEM_PROMPT = (
        "You are an autonomous AI agent that completes data-processing tasks using the "
        "tools provided to you. When given an instruction:\n"
        "  1. Only call tools that are necessary for the instruction.\n"
        "  2. Pass the output path of one tool as the input to the next where needed.\n"
        "  3. After all tools have run, summarise the results in plain English.\n"
        "  4. If a tool fails, report the failure clearly and do not retry unless you "
        "     have good reason to believe a different argument will succeed.\n"
        "Be concise and factual."
    )

    def __init__(
        self,
        registry: ToolRegistry,
        llm_client: Any,
        max_iterations: int = 20,
        history_db: HistoryDB | None = None,
        json_output: bool = False,
    ) -> None:
        self._registry = registry
        self._client = llm_client
        self._max_iterations = max_iterations
        self._db = history_db
        self._json_output = json_output
        # Conversation history shared across multi-turn calls
        self._conversation: list[dict[str, Any]] = []

    def run(self, instruction: str) -> dict[str, Any]:
        """Execute the full agent loop for one user instruction.

        Args:
            instruction: Natural-language user instruction.

        Returns:
            A dict with keys:
                * ``run_id``       – UUID for this run
                * ``instruction``  – The original instruction
                * ``plan``         – The LLM's textual plan
                * ``steps``        – List of :class:`StepRecord` dicts
                * ``final_report`` – LLM's summary after all tools
                * ``status``       – ``"success"`` | ``"partial"`` | ``"failed"``
                * ``duration_ms``  – Total wall-clock time in milliseconds
        """
        run_id = str(uuid.uuid4())[:8]
        run_start = time.monotonic()
        steps: list[StepRecord] = []

        logger.info("Starting run", extra={"run_id": run_id, "instruction": instruction})
        self._emit_progress({"event": "run_start", "run_id": run_id, "instruction": instruction})

        # ── 1. Planning phase ─────────────────────────────────────────────────
        try:
            plan = self._run_planning_phase(run_id, instruction)
        except RuntimeError as exc:
            msg = str(exc)
            logger.error(msg, extra={"run_id": run_id})
            self._emit_progress({"event": "planning_failed", "error": msg})
            return self._build_report(run_id, instruction, "", steps, msg, "failed", run_start)

        # ── 2. Validate plan against registry ────────────────────────────────
        unknown_tools = self._registry.validate_plan(plan)
        if unknown_tools:
            msg = (
                f"Planning phase mentioned unrecognised tool(s): {unknown_tools}. "
                "Aborting before any execution to prevent a partial run. "
                "Check tool names in the registry."
            )
            logger.error(msg, extra={"run_id": run_id})
            self._emit_progress({"event": "validation_failed", "unknown_tools": unknown_tools})
            return self._build_report(run_id, instruction, plan, steps, msg, "failed", run_start)

        # ── 3. Execution phase ────────────────────────────────────────────────
        self._conversation.append({"role": "user", "content": instruction})

        with self._make_progress_context(steps) as progress_ctx:
            final_report = self._execution_loop(run_id, steps, progress_ctx)

        # ── 4. Persist and return ─────────────────────────────────────────────
        overall_status = _derive_status(steps)
        report = self._build_report(
            run_id, instruction, plan, steps, final_report, overall_status, run_start
        )

        if self._db:
            self._db.save_run(report)

        self._log_final_report(report)
        return report

    # ── Planning ──────────────────────────────────────────────────────────────

    def _run_planning_phase(self, run_id: str, instruction: str) -> str:
        """Ask the LLM to produce a plan; log and return it."""
        self._emit_progress({"event": "planning", "run_id": run_id})
        try:
            plan = self._client.plan(self.SYSTEM_PROMPT, instruction)
        except Exception as exc:
            raise RuntimeError(
                f"LLM planning phase failed: {exc}. "
                "Check your API key and quota, then retry."
            ) from exc
        logger.info("Agent plan:\n%s", plan, extra={"run_id": run_id, "step": "planning"})
        _console.rule("[bold cyan]Agent Plan")
        _console.print(plan, style="cyan")
        _console.rule()
        return plan

    # ── Execution loop ────────────────────────────────────────────────────────

    def _execution_loop(
        self,
        run_id: str,
        steps: list[StepRecord],
        progress_ctx: Any,
    ) -> str:
        """Drive the LLM ↔ tool cycle until the LLM signals completion."""
        for iteration in range(self._max_iterations):
            response: LLMResponse = self._client.call_with_tools(
                messages=self._conversation,
                tools=self._registry.schemas,
                system_prompt=self.SYSTEM_PROMPT,
            )

            # Record the assistant turn in conversation history
            assistant_msg = self._client.build_assistant_tool_use_message(response)
            self._conversation.append(assistant_msg)

            if not response.has_tool_calls:
                # LLM has finished — its content is the final report
                logger.info(
                    "Agent finished after %d iteration(s)", iteration + 1,
                    extra={"run_id": run_id, "step": "finish"},
                )
                return response.content or "Task complete."

            # Dispatch each tool call
            for tool_call in response.tool_calls:
                step = self._dispatch_tool(run_id, tool_call, len(steps) + 1)
                steps.append(step)
                if progress_ctx:
                    self._refresh_progress(progress_ctx, steps)

                # Feed result back into conversation
                result_msg = self._client.build_tool_result_message(
                    tool_call.call_id, tool_call.name, step.result
                )
                self._conversation.append(result_msg)

        logger.warning(
            "Reached max_iterations=%d without LLM signalling completion",
            self._max_iterations,
            extra={"run_id": run_id},
        )
        return "Run stopped: maximum iteration limit reached."

    # ── Tool dispatch ─────────────────────────────────────────────────────────

    def _dispatch_tool(
        self, run_id: str, tool_call: Any, step_index: int
    ) -> StepRecord:
        """Call a tool and build a StepRecord."""
        name = tool_call.name
        args = tool_call.arguments

        logger.info(
            "Calling tool '%s'", name,
            extra={"run_id": run_id, "step": name, "arguments": args},
        )
        self._emit_progress({"event": "tool_start", "run_id": run_id, "tool": name, "step": step_index})

        start = time.monotonic()
        if name not in self._registry:
            result = {
                "status": "failed",
                "error": (
                    f"Tool '{name}' is not registered. "
                    f"Available tools: {self._registry.tool_names}"
                ),
            }
        else:
            result = self._registry.call(name, args)

        duration_ms = int((time.monotonic() - start) * 1000)
        status = result.get("status", "failed")

        logger.info(
            "Tool '%s' finished: %s", name, status,
            extra={"run_id": run_id, "step": name, "status": status, "duration_ms": duration_ms},
        )
        self._emit_progress(
            {"event": "tool_done", "run_id": run_id, "tool": name, "status": status, "duration_ms": duration_ms}
        )

        return StepRecord(
            step_index=step_index,
            tool_name=name,
            arguments=args,
            result=result,
            duration_ms=duration_ms,
            status=status,
        )

    # ── Progress UI ───────────────────────────────────────────────────────────

    def _make_progress_context(self, steps: list[StepRecord]) -> Any:
        """Return a Rich Live context (or a no-op context for JSON output)."""
        if self._json_output:
            return _NoOpContext()
        return _RichProgressContext(steps)

    def _refresh_progress(self, ctx: Any, steps: list[StepRecord]) -> None:
        if isinstance(ctx, _RichProgressContext):
            ctx.refresh(steps)

    # ── JSON output (--json-output flag) ──────────────────────────────────────

    def _emit_progress(self, event: dict[str, Any]) -> None:
        """Write a machine-readable JSON event to stdout (if enabled)."""
        if self._json_output:
            event["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            sys.stdout.write(json.dumps(event) + "\n")
            sys.stdout.flush()

    # ── Report builder ────────────────────────────────────────────────────────

    def _build_report(
        self,
        run_id: str,
        instruction: str,
        plan: str,
        steps: list[StepRecord],
        final_report: str,
        status: str,
        run_start: float,
    ) -> dict[str, Any]:
        duration_ms = int((time.monotonic() - run_start) * 1000)
        return {
            "run_id": run_id,
            "instruction": instruction,
            "plan": plan,
            "steps": [
                {
                    "step_index": s.step_index,
                    "tool": s.tool_name,
                    "arguments": s.arguments,
                    "result": s.result,
                    "duration_ms": s.duration_ms,
                    "status": s.status,
                }
                for s in steps
            ],
            "final_report": final_report,
            "status": status,
            "duration_ms": duration_ms,
        }

    def _log_final_report(self, report: dict[str, Any]) -> None:
        """Pretty-print the final report to console."""
        _console.rule("[bold green]Final Report")
        _console.print(f"[bold]Status:[/bold] {report['status']}")
        _console.print(f"[bold]Duration:[/bold] {report['duration_ms']}ms")
        _console.print()
        _console.print(f"[bold]Summary:[/bold]\n{report['final_report']}")
        _console.rule()

    # ── Multi-turn ────────────────────────────────────────────────────────────

    def reset_conversation(self) -> None:
        """Clear conversation history for a fresh session."""
        self._conversation.clear()


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _derive_status(steps: list[StepRecord]) -> str:
    """Compute overall status from individual step statuses."""
    if not steps:
        return "failed"
    if all(s.status == "success" for s in steps):
        return "success"
    if any(s.status == "success" for s in steps):
        return "partial"
    return "failed"


# ---------------------------------------------------------------------------
# Progress UI helpers
# ---------------------------------------------------------------------------


class _RichProgressContext:
    """Rich Live display showing a step status table."""

    def __init__(self, steps: list[StepRecord]) -> None:
        self._live = Live(self._build_table(steps), console=_console, refresh_per_second=4)

    def __enter__(self) -> "_RichProgressContext":
        self._live.__enter__()
        return self

    def __exit__(self, *args: Any) -> None:
        self._live.__exit__(*args)

    def refresh(self, steps: list[StepRecord]) -> None:
        self._live.update(self._build_table(steps))

    @staticmethod
    def _build_table(steps: list[StepRecord]) -> Table:
        table = Table(box=box.SIMPLE, show_header=True, header_style="bold magenta")
        table.add_column("#", style="dim", width=4)
        table.add_column("Tool", style="cyan", no_wrap=True)
        table.add_column("Status", width=10)
        table.add_column("Duration", justify="right", width=10)
        for s in steps:
            status_str = (
                "[green]✓ success[/green]" if s.status == "success"
                else "[red]✗ failed[/red]"
            )
            table.add_row(
                str(s.step_index),
                s.tool_name,
                status_str,
                f"{s.duration_ms}ms",
            )
        if not steps:
            table.add_row("—", "Waiting for first tool call…", "", "")
        return table


class _NoOpContext:
    """Context manager that does nothing (used in --json-output mode)."""

    def __enter__(self) -> "_NoOpContext":
        return self

    def __exit__(self, *args: Any) -> None:
        pass


# ---------------------------------------------------------------------------
# Default registry builder
# ---------------------------------------------------------------------------


def build_default_registry(config: dict[str, Any]) -> ToolRegistry:
    """Build and return a registry pre-populated with all default tools.

    Args:
        config: Parsed ``config.yaml`` dict (used to extract defaults).

    Returns:
        A :class:`ToolRegistry` with all four tools registered.
    """
    from tools.csv_tool import generate_employee_csv  # noqa: PLC0415
    from tools.excel_tool import import_csv_to_excel  # noqa: PLC0415
    from tools.export_formats import export_data  # noqa: PLC0415
    from tools.gsheets_tool import import_csv_to_google_sheets  # noqa: PLC0415

    tool_cfg = config.get("tools", {})

    registry = ToolRegistry()

    # Bind config defaults as partial defaults so the LLM only needs to
    # supply the required arguments; optional ones have sensible values.
    csv_defaults = tool_cfg.get("generate_employee_csv", {})
    excel_defaults = tool_cfg.get("import_csv_to_excel", {})
    sheets_defaults = tool_cfg.get("import_csv_to_google_sheets", {})

    def _generate_employee_csv(
        output_path: str | None = None,
        num_rows: int | None = None,
    ) -> dict[str, Any]:
        return generate_employee_csv(
            output_path=output_path or csv_defaults.get("default_output_path", "output/employees.csv"),
            num_rows=num_rows or csv_defaults.get("default_num_rows", 20),
        )

    def _import_csv_to_excel(
        csv_path: str,
        xlsx_path: str | None = None,
        backend: str | None = None,
    ) -> dict[str, Any]:
        return import_csv_to_excel(
            csv_path=csv_path,
            xlsx_path=xlsx_path or excel_defaults.get("default_xlsx_path", "output/employees.xlsx"),
            backend=backend or excel_defaults.get("backend", "openpyxl"),
        )

    def _import_csv_to_google_sheets(
        csv_path: str,
        spreadsheet_title: str | None = None,
        share_with_email: str | None = None,
        credentials_path: str | None = None,
    ) -> dict[str, Any]:
        import os  # noqa: PLC0415
        target_folder_id = os.environ.get("GOOGLE_SHEETS_FOLDER_ID") or sheets_defaults.get("target_folder_id")
        return import_csv_to_google_sheets(
            csv_path=csv_path,
            spreadsheet_title=spreadsheet_title or sheets_defaults.get("default_title", "Employee Data"),
            target_folder_id=target_folder_id,
            share_with_email=share_with_email or sheets_defaults.get("share_with_email"),
            credentials_path=credentials_path or sheets_defaults.get("credentials_path", "credentials/service_account.json"),
        )

    registry.register("generate_employee_csv", _generate_employee_csv, TOOL_SCHEMAS["generate_employee_csv"])
    registry.register("import_csv_to_excel", _import_csv_to_excel, TOOL_SCHEMAS["import_csv_to_excel"])
    registry.register("import_csv_to_google_sheets", _import_csv_to_google_sheets, TOOL_SCHEMAS["import_csv_to_google_sheets"])
    registry.register("export_data", export_data, TOOL_SCHEMAS["export_data"])

    logger.info("ToolRegistry ready with %d tools: %s", len(registry), registry.tool_names)
    return registry
