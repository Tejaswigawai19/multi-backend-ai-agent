"""Tests for tools/csv_tool.py."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest

from tools.csv_tool import (
    CSV_HEADERS,
    DEPARTMENTS,
    _build_employee_rows,
    _unique_id,
    generate_employee_csv,
)


# ---------------------------------------------------------------------------
# generate_employee_csv tests
# ---------------------------------------------------------------------------


class TestGenerateEmployeeCsv:
    """Tests for the public generate_employee_csv function."""

    def test_happy_path_creates_file(self, tmp_path: Path) -> None:
        """A successful call creates the CSV file on disk."""
        out = tmp_path / "employees.csv"
        result = generate_employee_csv(str(out), num_rows=20)

        assert result["status"] == "success"
        assert Path(result["path"]).exists()
        assert result["rows_written"] == 20

    def test_correct_headers(self, tmp_path: Path) -> None:
        """The CSV file must contain exactly the required headers."""
        out = tmp_path / "employees.csv"
        generate_employee_csv(str(out), num_rows=5)

        with out.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == CSV_HEADERS

    def test_correct_row_count(self, tmp_path: Path) -> None:
        """The CSV must contain exactly num_rows data rows (excluding header)."""
        out = tmp_path / "employees.csv"
        generate_employee_csv(str(out), num_rows=25)

        with out.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 25

    def test_minimum_twenty_rows(self, tmp_path: Path) -> None:
        """Default num_rows must be at least 20."""
        out = tmp_path / "employees.csv"
        result = generate_employee_csv(str(out))
        assert result["rows_written"] >= 20

    def test_custom_row_count(self, tmp_path: Path) -> None:
        """num_rows=50 should produce exactly 50 data rows."""
        out = tmp_path / "employees.csv"
        result = generate_employee_csv(str(out), num_rows=50)
        assert result["rows_written"] == 50

    def test_parent_directory_created(self, tmp_path: Path) -> None:
        """Parent directories that don't exist are created automatically."""
        out = tmp_path / "deep" / "nested" / "dir" / "employees.csv"
        result = generate_employee_csv(str(out))
        assert result["status"] == "success"
        assert out.exists()

    def test_employee_id_format(self, tmp_path: Path) -> None:
        """Every employee_id must start with 'EMP' followed by 4 digits."""
        out = tmp_path / "employees.csv"
        generate_employee_csv(str(out), num_rows=20)

        with out.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                emp_id = row["employee_id"]
                assert emp_id.startswith("EMP"), f"Bad id: {emp_id}"
                assert len(emp_id) == 7, f"Bad id length: {emp_id}"
                assert emp_id[3:].isdigit(), f"Non-numeric suffix: {emp_id}"

    def test_employee_ids_are_unique(self, tmp_path: Path) -> None:
        """All employee IDs in the file must be unique."""
        out = tmp_path / "employees.csv"
        generate_employee_csv(str(out), num_rows=20)

        with out.open(newline="", encoding="utf-8") as fh:
            ids = [row["employee_id"] for row in csv.DictReader(fh)]
        assert len(ids) == len(set(ids))

    def test_department_values_are_valid(self, tmp_path: Path) -> None:
        """All departments must be from the known DEPARTMENTS list."""
        out = tmp_path / "employees.csv"
        generate_employee_csv(str(out), num_rows=20)

        with out.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                assert row["department"] in DEPARTMENTS, f"Unknown dept: {row['department']}"

    def test_salary_is_numeric(self, tmp_path: Path) -> None:
        """Salary column must contain a valid positive integer."""
        out = tmp_path / "employees.csv"
        generate_employee_csv(str(out), num_rows=10)

        with out.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                salary = int(row["salary"])
                assert salary > 0

    def test_email_contains_at_symbol(self, tmp_path: Path) -> None:
        """Each email must be a plausible address containing '@'."""
        out = tmp_path / "employees.csv"
        generate_employee_csv(str(out), num_rows=10)

        with out.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                assert "@" in row["email"], f"Bad email: {row['email']}"

    def test_failure_returns_failed_status(self, tmp_path: Path) -> None:
        """When the path is invalid, the function returns status=failed, not an exception."""
        # Use a path that cannot be created (null byte in name → OS error)
        invalid_path = str(tmp_path / "sub\x00invalid.csv")
        result = generate_employee_csv(invalid_path)
        assert result["status"] == "failed"
        assert "error" in result

    def test_result_dict_keys(self, tmp_path: Path) -> None:
        """On success, the result dict must contain exactly the documented keys."""
        out = tmp_path / "employees.csv"
        result = generate_employee_csv(str(out))
        assert "status" in result
        assert "path" in result
        assert "rows_written" in result


# ---------------------------------------------------------------------------
# Helper function tests
# ---------------------------------------------------------------------------


class TestBuildEmployeeRows:
    """Unit tests for the internal _build_employee_rows helper."""

    def test_returns_correct_count(self) -> None:
        rows = _build_employee_rows(10)
        assert len(rows) == 10

    def test_all_required_keys_present(self) -> None:
        rows = _build_employee_rows(5)
        for row in rows:
            for key in CSV_HEADERS:
                assert key in row, f"Missing key '{key}' in row: {row}"


class TestUniqueId:
    """Unit tests for the _unique_id helper."""

    def test_returns_value_in_range(self) -> None:
        seen: set[int] = set()
        val = _unique_id(seen, lo=100, hi=200)
        assert 100 <= val <= 200

    def test_adds_to_seen_set(self) -> None:
        seen: set[int] = set()
        val = _unique_id(seen, lo=1, hi=1000)
        assert val in seen

    def test_avoids_duplicates(self) -> None:
        seen: set[int] = set(range(1, 10))  # 1-9 already taken
        val = _unique_id(seen, lo=1, hi=10)
        assert val == 10
