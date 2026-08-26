"""MCP (Model Context Protocol) server.

Exposes the agent's three primary tools as MCP tools so they can be
invoked by any MCP-compatible client (e.g. Claude Desktop, Cursor, etc.)
independently of this agent's own loop.

Run standalone:
    python mcp_server.py

The server communicates over stdio using the MCP protocol.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import yaml
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types

from log_config import setup_logging
from tools.csv_tool import generate_employee_csv
from tools.excel_tool import import_csv_to_excel
from tools.export_formats import export_data
from tools.gsheets_tool import import_csv_to_google_sheets

setup_logging()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Load config
# ---------------------------------------------------------------------------

_CONFIG_PATH = Path(__file__).parent / "config.yaml"
_config: dict[str, Any] = {}
if _CONFIG_PATH.exists():
    with _CONFIG_PATH.open() as _fh:
        _config = yaml.safe_load(_fh) or {}

_tool_cfg = _config.get("tools", {})
_sheets_cfg = _tool_cfg.get("import_csv_to_google_sheets", {})
_CREDS_PATH = _sheets_cfg.get("credentials_path", "credentials/service_account.json")

# ---------------------------------------------------------------------------
# MCP Server setup
# ---------------------------------------------------------------------------

app = Server("autonomous-agent-tools")


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    """Return the list of tools available via MCP."""
    return [
        types.Tool(
            name="generate_employee_csv",
            description=(
                "Generate a CSV file containing realistic sample employee data "
                "(employee_id, name, department, email, salary)."
            ),
            inputSchema={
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
                "required": ["output_path"],
            },
        ),
        types.Tool(
            name="import_csv_to_excel",
            description=(
                "Import a CSV file into a Microsoft Excel .xlsx workbook. "
                "Supports 'openpyxl' (portable) and 'com' (Windows Excel) backends."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "csv_path": {"type": "string", "description": "Path to the source CSV file."},
                    "xlsx_path": {"type": "string", "description": "Destination path for the .xlsx file."},
                    "backend": {
                        "type": "string",
                        "enum": ["openpyxl", "com"],
                        "description": "Backend to use. Default: 'openpyxl'.",
                    },
                },
                "required": ["csv_path", "xlsx_path"],
            },
        ),
        types.Tool(
            name="import_csv_to_google_sheets",
            description=(
                "Create a new Google Spreadsheet and import CSV data into it "
                "via the Google Sheets API v4. Requires a service account credentials file."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "csv_path": {"type": "string", "description": "Path to the source CSV file."},
                    "spreadsheet_title": {"type": "string", "description": "Title for the new spreadsheet."},
                    "share_with_email": {
                        "type": "string",
                        "description": "Optional: share the sheet with this email address.",
                    },
                    "credentials_path": {
                        "type": "string",
                        "description": f"Path to service_account.json. Default: {_CREDS_PATH}",
                    },
                },
                "required": ["csv_path", "spreadsheet_title"],
            },
        ),
        types.Tool(
            name="export_data",
            description=(
                "Export tabular data (list of row dicts) to csv, xlsx, or ods format."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "data": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "List of row dicts to export.",
                    },
                    "output_path": {"type": "string", "description": "Destination file path."},
                    "fmt": {
                        "type": "string",
                        "enum": ["csv", "xlsx", "ods"],
                        "description": "Output format. Default: 'xlsx'.",
                    },
                },
                "required": ["data", "output_path"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.TextContent]:
    """Dispatch a tool call and return the result as MCP TextContent."""
    logger.info("MCP tool call: %s", name, extra={"step": name})

    try:
        if name == "generate_employee_csv":
            result = generate_employee_csv(
                output_path=arguments["output_path"],
                num_rows=arguments.get("num_rows", 20),
            )
        elif name == "import_csv_to_excel":
            result = import_csv_to_excel(
                csv_path=arguments["csv_path"],
                xlsx_path=arguments["xlsx_path"],
                backend=arguments.get("backend", "openpyxl"),
            )
        elif name == "import_csv_to_google_sheets":
            result = import_csv_to_google_sheets(
                csv_path=arguments["csv_path"],
                spreadsheet_title=arguments["spreadsheet_title"],
                share_with_email=arguments.get("share_with_email"),
                credentials_path=arguments.get("credentials_path", _CREDS_PATH),
            )
        elif name == "export_data":
            result = export_data(
                data=arguments["data"],
                output_path=arguments["output_path"],
                fmt=arguments.get("fmt", "xlsx"),
            )
        else:
            result = {"status": "failed", "error": f"Unknown tool: {name}"}
    except Exception as exc:
        logger.error("MCP tool '%s' raised unexpected exception: %s", name, exc)
        result = {"status": "failed", "error": str(exc)}

    return [types.TextContent(type="text", text=json.dumps(result, indent=2))]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def _main() -> None:
    """Run the MCP server over stdio."""
    logger.info("MCP server starting — listening on stdio")
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    import asyncio
    asyncio.run(_main())
