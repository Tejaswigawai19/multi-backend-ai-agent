"""Google Sheets import tool.

Authenticates with a Google service account, creates a new spreadsheet,
writes all rows from a CSV file, and optionally shares the sheet with a
human-readable email address.

Auth prerequisites (from refinement #5):
  If ``credentials/service_account.json`` is missing, the error message
  includes the exact Cloud Console steps to create the key so the user can
  resolve the problem immediately.

Retry policy:
  * Network / 5xx errors  → retried up to 3×.
  * Missing credentials   → fast-fail with an actionable message (no retry).
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

from tools.retry_utils import retry_on_transient

logger = logging.getLogger(__name__)

# Module-level lazy imports — kept at top so tests can patch them via
# 'tools.gsheets_tool.service_account' and 'tools.gsheets_tool.build'.
import os

try:
    from google.oauth2 import service_account  # type: ignore[import-untyped]
    from googleapiclient.discovery import build  # type: ignore[import-untyped]
    from googleapiclient.errors import HttpError  # type: ignore[import-untyped]
    from google_auth_oauthlib.flow import InstalledAppFlow  # type: ignore[import-untyped]
    from google.auth.transport.requests import Request  # type: ignore[import-untyped]
    from google.oauth2.credentials import Credentials as UserCredentials  # type: ignore[import-untyped]
except ImportError:
    service_account = None  # type: ignore[assignment]
    build = None  # type: ignore[assignment]
    HttpError = Exception  # type: ignore[assignment]
    InstalledAppFlow = None  # type: ignore[assignment]
    Request = None  # type: ignore[assignment]
    UserCredentials = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Public tool function
# ---------------------------------------------------------------------------

_CREDENTIALS_HELP = (
    "service_account.json not found at '{path}'. "
    "To create one: "
    "1) Go to https://console.cloud.google.com → APIs & Services → Credentials. "
    "2) Click 'Create Credentials' → Service Account. "
    "3) Open the service account → Keys tab → Add Key → Create New Key → JSON. "
    "4) Download the JSON and place it at '{path}'. "
    "5) Enable the Google Sheets API and Google Drive API for your project. "
    "6) Share the target Google Drive folder (or leave blank to auto-create)."
)

_OAUTH_SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.file",
]

def get_oauth_credentials(oauth_client_path: str, token_path: str) -> Any:
    """Get or refresh OAuth user credentials."""
    creds = None
    if os.path.exists(token_path):
        creds = UserCredentials.from_authorized_user_file(token_path, _OAUTH_SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(oauth_client_path, _OAUTH_SCOPES)
            creds = flow.run_local_server(port=0)  # opens browser once for consent
        with open(token_path, 'w') as f:
            f.write(creds.to_json())
    return creds


def import_csv_to_google_sheets(
    csv_path: str,
    spreadsheet_title: str,
    target_folder_id: str | None = None,
    share_with_email: str | None = None,
    auth_method: str = "oauth",
    oauth_client_path: str = "credentials/oauth_client.json",
    token_path: str = "credentials/token.json",
    credentials_path: str = "credentials/service_account.json",
) -> dict[str, Any]:
    """Create a new Google Spreadsheet and import CSV data into it.

    Args:
        csv_path:           Path to the source CSV file.
        spreadsheet_title:  Title for the new Google Spreadsheet.
        share_with_email:   If provided, the sheet is shared (editor role)
                            with this email address after creation.
        credentials_path:   Path to the Google service account JSON key.
                            Defaults to ``credentials/service_account.json``.

    Returns:
        A dict with keys:
            * ``status``           – ``"success"`` or ``"failed"``
            * ``spreadsheet_url``  – URL to open the sheet (on success)
            * ``rows_written``     – Number of data rows written (on success)
            * ``error``            – Human-readable message (on failure)
    """
    # ── Fast-fail on missing credentials (do NOT retry) ──────────────────────
    if auth_method == "oauth":
        if not Path(oauth_client_path).exists() and not Path(token_path).exists():
            msg = (
                f"OAuth client JSON not found at '{oauth_client_path}'. "
                "Download it from Google Cloud Console -> Credentials -> OAuth client ID (Desktop app)."
            )
            logger.error("import_csv_to_google_sheets: credentials missing — %s", msg)
            return {"status": "failed", "error": msg}
    else:
        creds_path = Path(credentials_path)
        if not creds_path.exists():
            msg = _CREDENTIALS_HELP.format(path=credentials_path)
            logger.error("import_csv_to_google_sheets: credentials missing — %s", msg)
            return {"status": "failed", "error": msg}
            
        if not target_folder_id:
            msg = (
                "Missing 'target_folder_id'. You must create a folder in Google Drive, share it "
                "with your service account email as Editor, and set its ID via the "
                "GOOGLE_SHEETS_FOLDER_ID environment variable or in config.yaml."
            )
            logger.error("import_csv_to_google_sheets: folder id missing — %s", msg)
            return {"status": "failed", "error": msg}

    try:
        return _import_impl(
            csv_path, spreadsheet_title, target_folder_id, share_with_email, 
            auth_method, oauth_client_path, token_path, credentials_path
        )
    except FileNotFoundError as exc:
        # e.g. csv_path not found — config error, no retry
        logger.error("import_csv_to_google_sheets: file not found — %s", exc)
        return {"status": "failed", "error": str(exc)}
    except PermissionError as exc:
        logger.error("import_csv_to_google_sheets: permission error — %s", exc)
        return {"status": "failed", "error": str(exc)}
    except ValueError as exc:
        logger.error("import_csv_to_google_sheets: config error — %s", exc)
        return {"status": "failed", "error": str(exc)}
    except HttpError as exc:
        logger.error("import_csv_to_google_sheets: API error — %s", exc)
        if hasattr(exc, "resp") and exc.resp.status == 403:
            # Try to extract the detailed reason from the error response
            error_details = []
            try:
                content = json.loads(exc.content)
                error_details = content.get("error", {}).get("errors", [])
            except Exception:
                pass
            
            reasons = [d.get("reason", "") for d in error_details if isinstance(d, dict)]
            
            if "storageQuotaExceeded" in str(exc) or "storageQuotaExceeded" in reasons:
                msg = (
                    "The service account's Google Drive storage quota has been exceeded. "
                    "Service accounts have limited storage. You may need to delete old files "
                    "or use a Google Workspace Shared Drive where files inherit the drive's quota."
                )
            else:
                msg = (
                    f"Google Sheets/Drive API permission denied (403): {exc.reason}. "
                    "Ensure the API is enabled and the service account has Editor access to the folder."
                )
            return {"status": "failed", "error": msg}
        logger.error("import_csv_to_google_sheets failed: %s", exc)
        return {"status": "failed", "error": str(exc)}
    except Exception as exc:
        logger.error("import_csv_to_google_sheets failed: %s", exc)
        return {"status": "failed", "error": str(exc)}


# ---------------------------------------------------------------------------
# Internal implementation (retried on transient/network errors)
# ---------------------------------------------------------------------------


@retry_on_transient(max_attempts=3, wait_multiplier=1.0, wait_min=1.0, wait_max=10.0)
def _import_impl(
    csv_path: str,
    spreadsheet_title: str,
    target_folder_id: str | None,
    share_with_email: str | None,
    auth_method: str,
    oauth_client_path: str,
    token_path: str,
    credentials_path: str,
) -> dict[str, Any]:
    """Core implementation: authenticate, create sheet, write rows, share."""
    start = time.monotonic()

    # ── Authenticate ─────────────────────────────────────────────────────────
    if build is None:
        raise ImportError(
            "Google API libraries are not installed. "
            "Run: pip install google-auth google-api-python-client google-auth-httplib2 google-auth-oauthlib"
        )

    if auth_method == "oauth":
        credentials = get_oauth_credentials(oauth_client_path, token_path)
    else:
        scopes = [
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive",
        ]
        credentials = service_account.Credentials.from_service_account_file(
            credentials_path, scopes=scopes
        )

    sheets_svc = build("sheets", "v4", credentials=credentials, cache_discovery=False)

    # ── Read CSV ──────────────────────────────────────────────────────────────
    rows = _read_csv_rows(csv_path)
    if not rows:
        raise ValueError(f"CSV file is empty: {csv_path}")

    # ── Create Spreadsheet ────────────────────────────────────────────────────
    if auth_method == "oauth":
        created = sheets_svc.spreadsheets().create(
            body={"properties": {"title": spreadsheet_title}}
        ).execute()
        spreadsheet_id: str = created["spreadsheetId"]
        spreadsheet_url: str = created.get("spreadsheetUrl", f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}")
        logger.debug("Created spreadsheet id=%s via OAuth", spreadsheet_id)
    else:
        drive_svc = build("drive", "v3", credentials=credentials, cache_discovery=False)
        file_metadata = {
            "name": spreadsheet_title,
            "mimeType": "application/vnd.google-apps.spreadsheet",
            "parents": [target_folder_id],
        }
        created = (
            drive_svc.files()
            .create(body=file_metadata, fields="id, webViewLink")
            .execute()
        )
        spreadsheet_id = created["id"]
        spreadsheet_url = created.get("webViewLink", f"https://docs.google.com/spreadsheets/d/{spreadsheet_id}")
        logger.debug("Created spreadsheet id=%s in folder=%s", spreadsheet_id, target_folder_id)

    # ── Write Rows ────────────────────────────────────────────────────────────
    sheets_svc.spreadsheets().values().update(
        spreadsheetId=spreadsheet_id,
        range="A1",
        valueInputOption="RAW",
        body={"values": rows},
    ).execute()

    rows_written = len(rows) - 1  # exclude header

    # ── Share (optional) ──────────────────────────────────────────────────────
    if share_with_email:
        if auth_method == "oauth":
            drive_svc = build("drive", "v3", credentials=credentials, cache_discovery=False)
        _share_spreadsheet(drive_svc, spreadsheet_id, share_with_email)

    duration_ms = int((time.monotonic() - start) * 1000)
    logger.info(
        "import_csv_to_google_sheets succeeded",
        extra={
            "status": "success",
            "spreadsheet_url": spreadsheet_url,
            "rows_written": rows_written,
            "duration_ms": duration_ms,
        },
    )
    return {
        "status": "success",
        "spreadsheet_url": spreadsheet_url,
        "rows_written": rows_written,
    }


def _read_csv_rows(csv_path: str) -> list[list[str]]:
    """Read a CSV file and return all rows (including header) as lists."""
    rows: list[list[str]] = []
    with Path(csv_path).open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            rows.append(row)
    return rows


def _share_spreadsheet(drive_svc: Any, spreadsheet_id: str, email: str) -> None:
    """Grant *email* editor access to the spreadsheet via Drive API."""
    drive_svc.permissions().create(
        fileId=spreadsheet_id,
        body={"type": "user", "role": "writer", "emailAddress": email},
        fields="id",
    ).execute()
    logger.info("Shared spreadsheet with %s", email)
