"""Extended export formats tool.

Provides a unified ``export_data`` function that writes tabular data
(supplied as a list of dicts, or read from a CSV source) to one of:
  * ``.csv``  — always available, no extra dependencies
  * ``.xlsx`` — via openpyxl
  * ``.ods``  — via odfpy

This makes CSV a first-class citizen alongside Excel formats and lets the
LLM select the output format from the user's instruction.
"""

from __future__ import annotations

import csv
import logging
import time
from pathlib import Path
from typing import Any

from tools.retry_utils import retry_on_transient

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS: frozenset[str] = frozenset({"csv", "xlsx", "ods"})

# ---------------------------------------------------------------------------
# Public tool function
# ---------------------------------------------------------------------------


def export_data(
    data: list[dict[str, Any]],
    output_path: str,
    fmt: str = "xlsx",
) -> dict[str, Any]:
    """Export *data* rows to *output_path* in the requested format.

    Args:
        data:        List of dicts (each dict is one row; keys are column
                     names taken from the first item's keys).
        output_path: Destination file path.  The file extension is updated
                     to match *fmt* if they differ.
        fmt:         Output format — one of ``"csv"``, ``"xlsx"``, ``"ods"``.

    Returns:
        A dict with keys:
            * ``status``       – ``"success"`` or ``"failed"``
            * ``path``         – Absolute path to the written file (success)
            * ``format``       – Format string that was used
            * ``rows_written`` – Number of data rows written (success)
            * ``error``        – Human-readable message (failure)
    """
    fmt = fmt.lower().lstrip(".")
    if fmt not in SUPPORTED_FORMATS:
        return {
            "status": "failed",
            "error": f"Unsupported format '{fmt}'. Supported: {sorted(SUPPORTED_FORMATS)}",
            "format": fmt,
            "path": output_path,
            "rows_written": 0,
        }

    # Ensure the output path has the correct extension
    out = Path(output_path).with_suffix(f".{fmt}")

    try:
        return _export_impl(data, str(out), fmt)
    except Exception as exc:
        logger.error("export_data failed after retries: %s", exc)
        return {
            "status": "failed",
            "error": str(exc),
            "format": fmt,
            "path": str(out),
            "rows_written": 0,
        }


# ---------------------------------------------------------------------------
# Internal implementation (retried on transient errors)
# ---------------------------------------------------------------------------


@retry_on_transient(max_attempts=3, wait_multiplier=1.0, wait_min=1.0, wait_max=10.0)
def _export_impl(data: list[dict[str, Any]], output_path: str, fmt: str) -> dict[str, Any]:
    """Dispatch to the correct format writer."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not data:
        raise ValueError("data list is empty — nothing to export")

    start = time.monotonic()

    if fmt == "csv":
        _write_csv(data, out)
    elif fmt == "xlsx":
        _write_xlsx(data, out)
    elif fmt == "ods":
        _write_ods(data, out)
    else:  # pragma: no cover  — guarded by caller
        raise ValueError(f"Unknown format: {fmt}")

    duration_ms = int((time.monotonic() - start) * 1000)
    logger.info(
        "export_data succeeded",
        extra={"status": "success", "format": fmt, "path": str(out.resolve()), "duration_ms": duration_ms},
    )
    return {
        "status": "success",
        "path": str(out.resolve()),
        "format": fmt,
        "rows_written": len(data),
    }


# ---------------------------------------------------------------------------
# Format writers
# ---------------------------------------------------------------------------


def _write_csv(data: list[dict[str, Any]], out: Path) -> None:
    """Write data to a CSV file."""
    fieldnames = list(data[0].keys())
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)


def _write_xlsx(data: list[dict[str, Any]], out: Path) -> None:
    """Write data to an xlsx workbook via openpyxl."""
    import openpyxl  # noqa: PLC0415

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Data"

    headers = list(data[0].keys())
    ws.append(headers)
    for row_dict in data:
        ws.append([row_dict.get(h) for h in headers])

    wb.save(out)


def _write_ods(data: list[dict[str, Any]], out: Path) -> None:
    """Write data to an ODS spreadsheet via odfpy."""
    try:
        from odf.opendocument import OpenDocumentSpreadsheet  # noqa: PLC0415
        from odf.style import Style, TextProperties  # noqa: PLC0415
        from odf.table import Table, TableCell, TableRow  # noqa: PLC0415
        from odf.text import P  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "odfpy is required for ODS export. Install it with: pip install odfpy"
        ) from exc

    doc = OpenDocumentSpreadsheet()
    table = Table(name="Data")

    # Header row
    headers = list(data[0].keys())
    header_row = TableRow()
    for header in headers:
        cell = TableCell()
        cell.addElement(P(text=str(header)))
        header_row.addElement(cell)
    table.addElement(header_row)

    # Data rows
    for row_dict in data:
        row = TableRow()
        for header in headers:
            cell = TableCell()
            cell.addElement(P(text=str(row_dict.get(header, ""))))
            row.addElement(cell)
        table.addElement(row)

    doc.spreadsheet.addElement(table)
    doc.save(str(out))
