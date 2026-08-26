"""CSV generation tool.

Generates a realistic sample employee CSV file with the following columns:
  employee_id, name, department, email, salary

All public functions return a ``{"status": "success"|"failed", ...}`` dict
and never raise an uncaught exception to the caller.
"""

from __future__ import annotations

import csv
import logging
import random
import time
from pathlib import Path
from typing import Any

from faker import Faker

from tools.retry_utils import retry_on_transient

logger = logging.getLogger(__name__)
_fake = Faker()
Faker.seed(0)  # reproducible names in tests; overridden by random.seed in prod

# ---------------------------------------------------------------------------
# Domain data
# ---------------------------------------------------------------------------

DEPARTMENTS: list[str] = [
    "Engineering",
    "Marketing",
    "Sales",
    "Human Resources",
    "Finance",
    "Operations",
    "Product",
    "Legal",
    "Design",
    "Customer Support",
]

# Salary ranges (lo, hi) in whole dollars, per department
_SALARY_RANGES: dict[str, tuple[int, int]] = {
    "Engineering": (80_000, 180_000),
    "Marketing": (55_000, 120_000),
    "Sales": (50_000, 130_000),
    "Human Resources": (50_000, 100_000),
    "Finance": (65_000, 140_000),
    "Operations": (55_000, 110_000),
    "Product": (75_000, 160_000),
    "Legal": (80_000, 170_000),
    "Design": (60_000, 130_000),
    "Customer Support": (40_000, 75_000),
}

CSV_HEADERS: list[str] = ["employee_id", "name", "department", "email", "salary"]

# ---------------------------------------------------------------------------
# Public tool function
# ---------------------------------------------------------------------------


def generate_employee_csv(output_path: str, num_rows: int = 20) -> dict[str, Any]:
    """Generate a CSV file with realistic sample employee data.

    Wraps :func:`_generate_impl` with retry logic for transient I/O errors.
    Auth / config errors propagate immediately without retrying.

    Args:
        output_path: Filesystem path where the CSV file will be written.
            Parent directories are created automatically.
        num_rows: Number of employee rows to generate.  Defaults to 20.

    Returns:
        A dict with keys:
            * ``status`` – ``"success"`` or ``"failed"``
            * ``path``   – Absolute path to the written file (on success)
            * ``rows_written`` – Number of rows actually written (on success)
            * ``error``  – Human-readable error message (on failure)
    """
    try:
        return _generate_impl(output_path, num_rows)
    except Exception as exc:
        logger.error("generate_employee_csv failed after retries: %s", exc)
        return {
            "status": "failed",
            "error": str(exc),
            "path": output_path,
            "rows_written": 0,
        }


# ---------------------------------------------------------------------------
# Internal implementation (retried on transient errors)
# ---------------------------------------------------------------------------


@retry_on_transient(max_attempts=3, wait_multiplier=1.0, wait_min=1.0, wait_max=10.0)
def _generate_impl(output_path: str, num_rows: int) -> dict[str, Any]:
    """Write the CSV to disk; may raise on I/O failure (handled by caller)."""
    start = time.monotonic()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = _build_employee_rows(num_rows)

    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_HEADERS)
        writer.writeheader()
        writer.writerows(rows)

    duration_ms = int((time.monotonic() - start) * 1000)
    logger.info(
        "generate_employee_csv succeeded",
        extra={
            "status": "success",
            "path": str(out.resolve()),
            "rows_written": num_rows,
            "duration_ms": duration_ms,
        },
    )
    return {
        "status": "success",
        "path": str(out.resolve()),
        "rows_written": num_rows,
    }


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _build_employee_rows(num_rows: int) -> list[dict[str, Any]]:
    """Build *num_rows* employee dicts with realistic, varied data."""
    rows: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    for _ in range(num_rows):
        emp_id = _unique_id(seen_ids, lo=1000, hi=9999)
        dept = random.choice(DEPARTMENTS)
        lo, hi = _SALARY_RANGES[dept]
        first = _fake.first_name()
        last = _fake.last_name()
        # Derive a plausible corporate email
        domain = _fake.free_email_domain()
        email = f"{first.lower()}.{last.lower()}@{domain}"
        # Round salary to nearest $1 000
        salary = (random.randint(lo // 1000, hi // 1000)) * 1000

        rows.append(
            {
                "employee_id": f"EMP{emp_id}",
                "name": f"{first} {last}",
                "department": dept,
                "email": email,
                "salary": salary,
            }
        )

    return rows


def _unique_id(seen: set[int], lo: int, hi: int) -> int:
    """Return a random integer in [lo, hi] that is not already in *seen*."""
    while True:
        val = random.randint(lo, hi)
        if val not in seen:
            seen.add(val)
            return val
