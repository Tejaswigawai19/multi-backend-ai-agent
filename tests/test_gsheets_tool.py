"""Tests for tools/gsheets_tool.py.

All Google API calls are mocked — no network access in these tests.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch, call
import csv

import pytest

from tools.gsheets_tool import import_csv_to_google_sheets, _CREDENTIALS_HELP


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_csv(tmp_path: Path) -> Path:
    """Create a small employee CSV for testing."""
    out = tmp_path / "employees.csv"
    rows = [
        {"employee_id": "EMP1001", "name": "Alice", "department": "Engineering",
         "email": "alice@example.com", "salary": "90000"},
        {"employee_id": "EMP1002", "name": "Bob", "department": "Marketing",
         "email": "bob@example.com", "salary": "65000"},
    ]
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out


@pytest.fixture()
def fake_credentials_file(tmp_path: Path) -> Path:
    """Create a dummy credentials JSON file so the file-existence check passes."""
    creds = tmp_path / "service_account.json"
    creds.write_text('{"type": "service_account"}')
    return creds


# ---------------------------------------------------------------------------
# Fast-fail tests (no credentials)
# ---------------------------------------------------------------------------


class TestMissingCredentials:
    """Verify the tool fails fast and cleanly when credentials are absent."""

    def test_missing_creds_returns_failed(self, sample_csv: Path, tmp_path: Path) -> None:
        """When service_account.json is missing, return status=failed immediately."""
        missing = str(tmp_path / "nonexistent" / "service_account.json")
        result = import_csv_to_google_sheets(
            csv_path=str(sample_csv),
            spreadsheet_title="Test Sheet",
            target_folder_id="fake-folder",
            auth_method="service_account",
            credentials_path=missing,
        )
        assert result["status"] == "failed"

    def test_error_message_is_actionable(self, sample_csv: Path, tmp_path: Path) -> None:
        """The error message must mention Cloud Console steps."""
        missing = str(tmp_path / "service_account.json")
        result = import_csv_to_google_sheets(
            csv_path=str(sample_csv),
            spreadsheet_title="Test",
            target_folder_id="fake-folder",
            auth_method="service_account",
            credentials_path=missing,
        )
        error = result.get("error", "")
        # Must reference actual setup steps, not just "file not found"
        assert "console.cloud.google.com" in error
        assert "Service Account" in error or "service_account" in error.lower()

    def test_no_retries_on_missing_credentials(
        self, sample_csv: Path, tmp_path: Path
    ) -> None:
        """Missing credentials must NOT trigger any retries (fast-fail)."""
        missing = str(tmp_path / "service_account.json")
        call_count = 0

        # Patch _import_impl to detect if it is called at all
        with patch("tools.gsheets_tool._import_impl") as mock_impl:
            import_csv_to_google_sheets(
                csv_path=str(sample_csv),
                spreadsheet_title="Test",
                target_folder_id="fake-folder",
                auth_method="service_account",
                credentials_path=missing,
            )
            # _import_impl should NOT be called — fast-fail happens before it
            mock_impl.assert_not_called()


class TestMissingFolderId:
    """Verify fast-fail when target_folder_id is missing."""

    def test_missing_folder_id_returns_failed(
        self, sample_csv: Path, fake_credentials_file: Path
    ) -> None:
        """When target_folder_id is empty, fail fast with a clear message."""
        result = import_csv_to_google_sheets(
            csv_path=str(sample_csv),
            spreadsheet_title="Test",
            target_folder_id=None,
            auth_method="service_account",
            credentials_path=str(fake_credentials_file),
        )
        assert result["status"] == "failed"
        assert "target_folder_id" in result["error"]
        assert "editor" in result["error"].lower()

# ---------------------------------------------------------------------------
# Happy-path tests (mocked Google API)
# ---------------------------------------------------------------------------


class TestImportCsvToGoogleSheets:
    """Tests with fully mocked Google APIs."""

    def _make_mocked_services(self) -> tuple[MagicMock, MagicMock]:
        """Build mock Sheets and Drive service objects."""
        sheets_svc = MagicMock()
        drive_svc = MagicMock()

        # Drive: files().create() returns a spreadsheet with id and URL
        create_resp = {"id": "fake-sheet-id-123", "webViewLink": "https://docs.google.com/spreadsheets/d/fake-sheet-id-123"}
        drive_svc.files.return_value.create.return_value.execute.return_value = create_resp

        # Sheets: values().update() returns something (we don't use the result)
        sheets_svc.spreadsheets.return_value.values.return_value.update.return_value.execute.return_value = {}

        # Drive: permissions().create() succeeds
        drive_svc.permissions.return_value.create.return_value.execute.return_value = {"id": "perm-id"}

        return sheets_svc, drive_svc

    def test_success_result_structure(
        self, sample_csv: Path, fake_credentials_file: Path
    ) -> None:
        """On success, the result must contain status, spreadsheet_url, rows_written."""
        sheets_svc, drive_svc = self._make_mocked_services()

        with (
            patch("tools.gsheets_tool.service_account") as mock_sa,
            patch("tools.gsheets_tool.build") as mock_build,
        ):
            mock_sa.Credentials.from_service_account_file.return_value = MagicMock()
            mock_build.side_effect = [sheets_svc, drive_svc]

            result = import_csv_to_google_sheets(
                csv_path=str(sample_csv),
                spreadsheet_title="Employee Data",
                target_folder_id="fake-folder",
                auth_method="service_account",
                credentials_path=str(fake_credentials_file),
            )

        assert result["status"] == "success"
        assert "spreadsheet_url" in result
        assert result["rows_written"] == 2  # 2 data rows (excluding header)

    def test_spreadsheet_title_is_used(
        self, sample_csv: Path, fake_credentials_file: Path
    ) -> None:
        """The title argument must be passed to the Sheets API create call."""
        sheets_svc, drive_svc = self._make_mocked_services()

        with (
            patch("tools.gsheets_tool.service_account") as mock_sa,
            patch("tools.gsheets_tool.build") as mock_build,
        ):
            mock_sa.Credentials.from_service_account_file.return_value = MagicMock()
            mock_build.side_effect = [sheets_svc, drive_svc]

            import_csv_to_google_sheets(
                csv_path=str(sample_csv),
                spreadsheet_title="My Custom Title",
                target_folder_id="fake-target-folder",
                auth_method="service_account",
                credentials_path=str(fake_credentials_file),
            )

        create_call_kwargs = drive_svc.files.return_value.create.call_args
        body = create_call_kwargs.kwargs.get("body") or create_call_kwargs[1].get("body") or create_call_kwargs[0][0]
        assert body["name"] == "My Custom Title"
        assert body["parents"] == ["fake-target-folder"]

    def test_share_with_email_calls_drive_api(
        self, sample_csv: Path, fake_credentials_file: Path
    ) -> None:
        """When share_with_email is provided, the Drive permissions API is called."""
        sheets_svc, drive_svc = self._make_mocked_services()

        with (
            patch("tools.gsheets_tool.service_account") as mock_sa,
            patch("tools.gsheets_tool.build") as mock_build,
        ):
            mock_sa.Credentials.from_service_account_file.return_value = MagicMock()
            mock_build.side_effect = [sheets_svc, drive_svc]

            import_csv_to_google_sheets(
                csv_path=str(sample_csv),
                spreadsheet_title="Shared Sheet",
                target_folder_id="fake-folder",
                share_with_email="user@example.com",
                auth_method="service_account",
                credentials_path=str(fake_credentials_file),
            )

        drive_svc.permissions.return_value.create.assert_called_once()
        create_args = drive_svc.permissions.return_value.create.call_args
        # body may be a positional or keyword argument
        perm_body = (
            create_args.kwargs.get("body")
            or (create_args[1].get("body") if create_args[1] else None)
            or (create_args[0][0] if create_args[0] else None)
        )
        assert perm_body is not None
        assert perm_body["emailAddress"] == "user@example.com"

    def test_no_share_skips_drive_api(
        self, sample_csv: Path, fake_credentials_file: Path
    ) -> None:
        """When share_with_email is None, the Drive permissions API is NOT called."""
        sheets_svc, drive_svc = self._make_mocked_services()

        with (
            patch("tools.gsheets_tool.service_account") as mock_sa,
            patch("tools.gsheets_tool.build") as mock_build,
        ):
            mock_sa.Credentials.from_service_account_file.return_value = MagicMock()
            mock_build.side_effect = [sheets_svc, drive_svc]

            import_csv_to_google_sheets(
                csv_path=str(sample_csv),
                spreadsheet_title="No Share",
                target_folder_id="fake-folder",
                share_with_email=None,
                auth_method="service_account",
                credentials_path=str(fake_credentials_file),
            )

        drive_svc.permissions.return_value.create.assert_not_called()

    def test_missing_csv_returns_failed(self, fake_credentials_file: Path) -> None:
        """A missing CSV path should return status=failed without exception."""
        result = import_csv_to_google_sheets(
            csv_path="/nonexistent/employees.csv",
            spreadsheet_title="Test",
            target_folder_id="fake-folder",
            auth_method="service_account",
            credentials_path=str(fake_credentials_file),
        )
        assert result["status"] == "failed"
        assert "error" in result

class TestOAuthFlow:
    """Verify the OAuth authentication paths."""
    
    def test_missing_oauth_client_json_returns_failed(self, sample_csv: Path, tmp_path: Path) -> None:
        """When auth_method is oauth and client json is missing, return failed."""
        missing_client = str(tmp_path / "nonexistent_client.json")
        missing_token = str(tmp_path / "nonexistent_token.json")
        
        result = import_csv_to_google_sheets(
            csv_path=str(sample_csv),
            spreadsheet_title="Test Sheet",
            auth_method="oauth",
            oauth_client_path=missing_client,
            token_path=missing_token,
        )
        assert result["status"] == "failed"
        assert "OAuth client JSON not found" in result["error"]

    def _make_mocked_sheets_svc(self) -> MagicMock:
        sheets_svc = MagicMock()
        create_resp = {"spreadsheetId": "fake-oauth-sheet-id", "spreadsheetUrl": "https://docs.google.com/spreadsheets/d/fake-oauth-sheet-id"}
        sheets_svc.spreadsheets.return_value.create.return_value.execute.return_value = create_resp
        sheets_svc.spreadsheets.return_value.values.return_value.update.return_value.execute.return_value = {}
        return sheets_svc

    def test_oauth_fresh_consent_path(self, sample_csv: Path, tmp_path: Path) -> None:
        """Test the fresh consent path (no token.json, runs local server)."""
        client_path = tmp_path / "oauth_client.json"
        client_path.write_text('{"installed": {}}')
        token_path = tmp_path / "token.json"
        
        sheets_svc = self._make_mocked_sheets_svc()

        with (
            patch("tools.gsheets_tool.InstalledAppFlow") as mock_flow,
            patch("tools.gsheets_tool.build") as mock_build,
        ):
            mock_creds = MagicMock()
            mock_creds.to_json.return_value = '{"token": "fake"}'
            mock_flow.from_client_secrets_file.return_value.run_local_server.return_value = mock_creds
            mock_build.return_value = sheets_svc

            result = import_csv_to_google_sheets(
                csv_path=str(sample_csv),
                spreadsheet_title="OAuth Sheet",
                auth_method="oauth",
                oauth_client_path=str(client_path),
                token_path=str(token_path),
            )

        assert result["status"] == "success"
        assert result["spreadsheet_url"] == "https://docs.google.com/spreadsheets/d/fake-oauth-sheet-id"
        mock_flow.from_client_secrets_file.assert_called_once()
        mock_flow.from_client_secrets_file.return_value.run_local_server.assert_called_once_with(port=0)
        assert token_path.exists()

    def test_oauth_cached_token_reuse_path(self, sample_csv: Path, tmp_path: Path) -> None:
        """Test the cached token path (token.json exists, valid)."""
        client_path = tmp_path / "oauth_client.json"
        client_path.write_text('{"installed": {}}')
        token_path = tmp_path / "token.json"
        token_path.write_text('{"token": "fake"}')
        
        sheets_svc = self._make_mocked_sheets_svc()

        with (
            patch("tools.gsheets_tool.UserCredentials") as mock_user_creds,
            patch("tools.gsheets_tool.InstalledAppFlow") as mock_flow,
            patch("tools.gsheets_tool.build") as mock_build,
        ):
            mock_creds = MagicMock()
            mock_creds.valid = True
            mock_user_creds.from_authorized_user_file.return_value = mock_creds
            mock_build.return_value = sheets_svc

            result = import_csv_to_google_sheets(
                csv_path=str(sample_csv),
                spreadsheet_title="OAuth Cached Sheet",
                auth_method="oauth",
                oauth_client_path=str(client_path),
                token_path=str(token_path),
            )

        assert result["status"] == "success"
        mock_user_creds.from_authorized_user_file.assert_called_once()
        mock_flow.from_client_secrets_file.assert_not_called()
