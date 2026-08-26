"""Tests for tools/excel_tool.py."""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import MagicMock, patch

import openpyxl
import pytest

from tools.excel_tool import import_csv_to_excel, _import_via_openpyxl


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_csv(tmp_path: Path) -> Path:
    """Create a small employee CSV file for testing."""
    out = tmp_path / "employees.csv"
    rows = [
        {"employee_id": "EMP1001", "name": "Alice Smith", "department": "Engineering", "email": "alice@example.com", "salary": "90000"},
        {"employee_id": "EMP1002", "name": "Bob Jones", "department": "Marketing", "email": "bob@example.com", "salary": "65000"},
        {"employee_id": "EMP1003", "name": "Carol White", "department": "Finance", "email": "carol@example.com", "salary": "80000"},
    ]
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out


# ---------------------------------------------------------------------------
# openpyxl backend tests
# ---------------------------------------------------------------------------


class TestImportCsvToExcelOpenpyxl:
    """Tests for the default openpyxl backend."""

    def test_creates_xlsx_file(self, sample_csv: Path, tmp_path: Path) -> None:
        """A valid CSV produces a .xlsx file on disk."""
        out = tmp_path / "employees.xlsx"
        result = import_csv_to_excel(str(sample_csv), str(out), backend="openpyxl")

        assert result["status"] == "success"
        assert result["backend"] == "openpyxl"
        assert Path(result["path"]).exists()

    def test_xlsx_contains_correct_data(self, sample_csv: Path, tmp_path: Path) -> None:
        """The xlsx workbook must contain all header + data rows from the CSV."""
        out = tmp_path / "employees.xlsx"
        import_csv_to_excel(str(sample_csv), str(out), backend="openpyxl")

        wb = openpyxl.load_workbook(out)
        ws = wb.active
        # Row 1 = header, rows 2-4 = data
        assert ws.max_row == 4  # header + 3 data rows
        assert ws.cell(1, 1).value == "employee_id"
        assert ws.cell(2, 1).value == "EMP1001"

    def test_header_row_is_frozen(self, sample_csv: Path, tmp_path: Path) -> None:
        """The header row must be frozen for readability."""
        out = tmp_path / "employees.xlsx"
        import_csv_to_excel(str(sample_csv), str(out), backend="openpyxl")

        wb = openpyxl.load_workbook(out)
        ws = wb.active
        assert ws.freeze_panes == "A2"

    def test_worksheet_named_employees(self, sample_csv: Path, tmp_path: Path) -> None:
        """The worksheet tab must be named 'Employees'."""
        out = tmp_path / "employees.xlsx"
        import_csv_to_excel(str(sample_csv), str(out), backend="openpyxl")

        wb = openpyxl.load_workbook(out)
        assert "Employees" in wb.sheetnames

    def test_result_dict_keys_on_success(self, sample_csv: Path, tmp_path: Path) -> None:
        """Success result must contain status, backend, and path."""
        out = tmp_path / "employees.xlsx"
        result = import_csv_to_excel(str(sample_csv), str(out))
        assert set(result.keys()) >= {"status", "backend", "path"}

    def test_parent_directory_created(self, sample_csv: Path, tmp_path: Path) -> None:
        """Parent directories of xlsx_path are created if they don't exist."""
        out = tmp_path / "nested" / "dir" / "employees.xlsx"
        result = import_csv_to_excel(str(sample_csv), str(out))
        assert result["status"] == "success"
        assert out.exists()

    def test_missing_csv_returns_failed(self, tmp_path: Path) -> None:
        """A missing CSV path returns status=failed, not an exception."""
        result = import_csv_to_excel(
            csv_path=str(tmp_path / "nonexistent.csv"),
            xlsx_path=str(tmp_path / "out.xlsx"),
        )
        assert result["status"] == "failed"
        assert "error" in result


# ---------------------------------------------------------------------------
# COM backend fallback tests
# ---------------------------------------------------------------------------


class TestComBackendFallback:
    """Verify COM backend falls back gracefully to openpyxl."""

    def test_falls_back_when_not_windows(
        self, sample_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """On non-Windows platforms, COM backend silently falls back to openpyxl."""
        monkeypatch.setattr("sys.platform", "linux")
        out = tmp_path / "employees.xlsx"
        result = import_csv_to_excel(str(sample_csv), str(out), backend="com")

        assert result["status"] == "success"
        assert "openpyxl" in result["backend"]

    def test_falls_back_when_pywin32_missing(
        self, sample_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When pywin32 is not installed, COM backend falls back to openpyxl."""
        monkeypatch.setattr("sys.platform", "win32")
        out = tmp_path / "employees.xlsx"

        # Simulate missing pywin32 by making win32com import fail
        with patch.dict("sys.modules", {"win32com": None, "win32com.client": None}):
            result = import_csv_to_excel(str(sample_csv), str(out), backend="com")

        assert result["status"] == "success"
        assert "openpyxl" in result["backend"]

    def test_env_var_overrides_backend(
        self, sample_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """EXCEL_BACKEND env var takes precedence over the backend argument."""
        monkeypatch.setenv("EXCEL_BACKEND", "openpyxl")
        out = tmp_path / "employees.xlsx"
        result = import_csv_to_excel(str(sample_csv), str(out), backend="com")
        assert result["backend"] == "openpyxl"
        monkeypatch.delenv("EXCEL_BACKEND", raising=False)


# ---------------------------------------------------------------------------
# Export formats (.ods) tests
# ---------------------------------------------------------------------------


class TestExportFormatsOds:
    """Test ODS output via export_formats.export_data."""

    def test_ods_file_created(self, tmp_path: Path) -> None:
        """export_data with fmt='ods' should create a valid .ods file."""
        from tools.export_formats import export_data

        data = [
            {"employee_id": "EMP1001", "name": "Alice", "salary": 90000},
            {"employee_id": "EMP1002", "name": "Bob", "salary": 65000},
        ]
        out = tmp_path / "output.ods"
        result = export_data(data, str(out), fmt="ods")

        assert result["status"] == "success"
        assert Path(result["path"]).exists()
        assert result["format"] == "ods"
        assert result["rows_written"] == 2

    def test_xlsx_output(self, tmp_path: Path) -> None:
        """export_data with fmt='xlsx' should create a valid xlsx file."""
        from tools.export_formats import export_data
        import openpyxl

        data = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
        out = tmp_path / "output.xlsx"
        result = export_data(data, str(out), fmt="xlsx")

        assert result["status"] == "success"
        wb = openpyxl.load_workbook(result["path"])
        assert wb.active.max_row == 3  # header + 2 data rows

    def test_csv_output(self, tmp_path: Path) -> None:
        """export_data with fmt='csv' should create a valid CSV file."""
        from tools.export_formats import export_data

        data = [{"name": "Alice"}, {"name": "Bob"}]
        out = tmp_path / "output.csv"
        result = export_data(data, str(out), fmt="csv")

        assert result["status"] == "success"
        with Path(result["path"]).open() as fh:
            lines = fh.readlines()
        assert len(lines) == 3  # header + 2 rows

    def test_unsupported_format_fails(self, tmp_path: Path) -> None:
        """An unsupported format string returns status=failed."""
        from tools.export_formats import export_data

        result = export_data([{"a": 1}], str(tmp_path / "out.pdf"), fmt="pdf")
        assert result["status"] == "failed"
        assert "Unsupported format" in result["error"]

    def test_empty_data_fails(self, tmp_path: Path) -> None:
        """Empty data list returns status=failed."""
        from tools.export_formats import export_data

        result = export_data([], str(tmp_path / "out.xlsx"), fmt="xlsx")
        assert result["status"] == "failed"
