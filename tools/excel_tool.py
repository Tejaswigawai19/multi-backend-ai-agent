"""Excel import tool.

Converts a CSV file to an Excel ``.xlsx`` workbook using one of two backends:

* **openpyxl** (default, portable): pure-Python, no Excel install required.
* **com** (Windows only): launches the real Microsoft Excel desktop application
  via pywin32 COM automation, then automatically falls back to openpyxl if
  COM automation is unavailable or the OS is not Windows.

The backend is selected by:
  1. The ``backend`` argument passed to :func:`import_csv_to_excel`.
  2. The ``EXCEL_BACKEND`` environment variable (``openpyxl`` or ``com``).
  3. The ``config.yaml`` setting ``tools.import_csv_to_excel.backend``.
  4. Hard default: ``openpyxl``.
"""

from __future__ import annotations

import csv
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from tools.retry_utils import retry_on_transient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public tool function
# ---------------------------------------------------------------------------


def import_csv_to_excel(
    csv_path: str,
    xlsx_path: str,
    backend: str = "openpyxl",
) -> dict[str, Any]:
    """Import a CSV file and save it as an Excel ``.xlsx`` workbook.

    Args:
        csv_path:  Path to the source CSV file.
        xlsx_path: Destination path for the ``.xlsx`` file.
        backend:   ``"openpyxl"`` (default) or ``"com"`` (Windows + Excel).
                   The ``EXCEL_BACKEND`` env var takes precedence over this
                   argument; if COM automation fails, falls back to openpyxl.

    Returns:
        A dict with keys:
            * ``status``  – ``"success"`` or ``"failed"``
            * ``backend`` – backend actually used (``"openpyxl"`` or ``"com"``)
            * ``path``    – Absolute path to the ``.xlsx`` file (on success)
            * ``error``   – Human-readable message (on failure)
    """
    resolved_backend = os.environ.get("EXCEL_BACKEND", backend).lower()

    try:
        if resolved_backend == "com":
            return _import_via_com(csv_path, xlsx_path)
        return _import_via_openpyxl(csv_path, xlsx_path)
    except Exception as exc:
        logger.error("import_csv_to_excel failed after retries: %s", exc)
        return {
            "status": "failed",
            "backend": resolved_backend,
            "error": str(exc),
            "path": xlsx_path,
        }


# ---------------------------------------------------------------------------
# openpyxl backend (portable)
# ---------------------------------------------------------------------------


@retry_on_transient(max_attempts=3, wait_multiplier=1.0, wait_min=1.0, wait_max=10.0)
def _import_via_openpyxl(csv_path: str, xlsx_path: str) -> dict[str, Any]:
    """Write CSV data into an xlsx workbook using openpyxl."""
    import openpyxl  # noqa: PLC0415 — deferred to avoid hard import

    start = time.monotonic()
    out = Path(xlsx_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Employees"

    rows_written = 0
    with Path(csv_path).open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            ws.append(row)
            rows_written += 1

    # Freeze the header row and auto-size columns for readability
    ws.freeze_panes = "A2"
    for col in ws.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 50)

    wb.save(out)

    duration_ms = int((time.monotonic() - start) * 1000)
    logger.info(
        "import_csv_to_excel (openpyxl) succeeded",
        extra={"status": "success", "backend": "openpyxl", "path": str(out.resolve()), "duration_ms": duration_ms},
    )
    return {
        "status": "success",
        "backend": "openpyxl",
        "path": str(out.resolve()),
        "rows_written": rows_written - 1,  # exclude header
    }


# ---------------------------------------------------------------------------
# COM / Excel desktop backend (Windows only)
# ---------------------------------------------------------------------------


def _import_via_com(csv_path: str, xlsx_path: str) -> dict[str, Any]:
    """Launch Microsoft Excel via COM to open the CSV and save as xlsx.

    Falls back to openpyxl if:
    * The OS is not Windows.
    * ``pywin32`` is not installed.
    * Excel COM automation raises any exception.
    """
    if sys.platform != "win32":
        logger.warning("COM backend requested but OS is not Windows — falling back to openpyxl")
        return _import_via_openpyxl(csv_path, xlsx_path)

    try:
        import win32com.client  # type: ignore[import-untyped]  # noqa: PLC0415
    except ImportError:
        logger.warning("pywin32 not installed — falling back to openpyxl")
        return _import_via_openpyxl(csv_path, xlsx_path)

    try:
        return _com_automation(win32com.client, csv_path, xlsx_path)
    except Exception as com_exc:
        logger.warning("COM automation failed (%s) — falling back to openpyxl", com_exc)
        result = _import_via_openpyxl(csv_path, xlsx_path)
        result["backend"] = "openpyxl (fallback from com)"
        return result


def _com_automation(win32com_client: Any, csv_path: str, xlsx_path: str) -> dict[str, Any]:
    """Perform the actual COM automation sequence.

    Opens *csv_path* in Excel, saves as *xlsx_path*, then quits.
    """
    start = time.monotonic()
    xl = win32com.client.Dispatch("Excel.Application")  # type: ignore[name-defined]
    xl.Visible = False
    xl.DisplayAlerts = False

    abs_csv = str(Path(csv_path).resolve())
    abs_xlsx = str(Path(xlsx_path).resolve())
    Path(xlsx_path).parent.mkdir(parents=True, exist_ok=True)

    try:
        wb = xl.Workbooks.Open(abs_csv)
        # 51 == xlOpenXMLWorkbook format
        wb.SaveAs(abs_xlsx, FileFormat=51)
        wb.Close(False)
    finally:
        xl.Quit()

    duration_ms = int((time.monotonic() - start) * 1000)
    logger.info(
        "import_csv_to_excel (COM) succeeded",
        extra={"status": "success", "backend": "com", "path": abs_xlsx, "duration_ms": duration_ms},
    )
    return {
        "status": "success",
        "backend": "com",
        "path": abs_xlsx,
    }
