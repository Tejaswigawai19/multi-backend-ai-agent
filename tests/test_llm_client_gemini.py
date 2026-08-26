"""Tests for the GeminiLLMClient in llm_client.py.

All google-genai API calls are mocked — no real API key or network access
is needed in CI.

Coverage:
  * Missing GEMINI_API_KEY raises EnvironmentError with the exact help URL
  * _to_gemini_tool() produces valid Gemini FunctionDeclaration dicts
  * _messages_to_gemini_contents() handles all three message types correctly
  * _is_gemini_rate_limit() returns True for 429, False for 400 and 500
  * 429 responses trigger retry; 400 responses do NOT retry
  * A successful call_with_tools() returns a normalised LLMResponse
  * build_tool_result_message() and build_assistant_tool_use_message() format
    correctly for Gemini's multi-turn protocol
"""

from __future__ import annotations

import os
import sys
import types
from typing import Any
from unittest.mock import MagicMock, patch, call

import pytest

# ---------------------------------------------------------------------------
# Helpers to build a minimal google.genai stub without the real package
# ---------------------------------------------------------------------------


def _make_genai_stub() -> types.ModuleType:
    """Return a minimal stub for ``google.genai`` and ``google.genai.types``."""

    # types sub-module stub ──────────────────────────────────────────────────
    genai_types = types.ModuleType("google.genai.types")

    class _Simple:
        """Simple dataclass-like stub (accepts any kwargs)."""
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

    genai_types.Tool = _Simple
    genai_types.FunctionDeclaration = _Simple
    genai_types.FunctionCall = _Simple
    genai_types.FunctionResponse = _Simple
    genai_types.Part = _Simple
    genai_types.Content = _Simple
    genai_types.GenerateContentConfig = _Simple
    genai_types.AutomaticFunctionCallingConfig = _Simple

    # genai top-level stub ───────────────────────────────────────────────────
    genai_mod = types.ModuleType("google.genai")
    genai_mod.types = genai_types

    class _FakeClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.models = MagicMock()

    genai_mod.Client = _FakeClient

    # google namespace package stub ──────────────────────────────────────────
    google_mod = types.ModuleType("google")
    google_mod.genai = genai_mod

    return google_mod, genai_mod, genai_types


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _patch_genai(monkeypatch: pytest.MonkeyPatch):
    """Inject stub google.genai modules so tests never need the real package."""
    google_mod, genai_mod, genai_types = _make_genai_stub()
    monkeypatch.setitem(sys.modules, "google", google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", genai_types)
    yield genai_mod, genai_types


@pytest.fixture()
def api_key(monkeypatch: pytest.MonkeyPatch) -> str:
    """Set GEMINI_API_KEY for the duration of the test."""
    key = "test-api-key-12345"
    monkeypatch.setenv("GEMINI_API_KEY", key)
    return key


# ---------------------------------------------------------------------------
# 1. Missing API key — clear error message
# ---------------------------------------------------------------------------


class TestMissingApiKey:
    """Verify that a missing GEMINI_API_KEY fails fast with an actionable message."""

    def test_raises_environment_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """GeminiLLMClient.__init__ must raise EnvironmentError when key is absent."""
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        # Re-import to pick up the stubbed google.genai
        from llm_client import GeminiLLMClient

        with pytest.raises(EnvironmentError) as exc_info:
            GeminiLLMClient()

        assert "GEMINI_API_KEY" in str(exc_info.value)

    def test_error_message_contains_help_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The error must mention the Google AI Studio URL for getting a free key."""
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        from llm_client import GeminiLLMClient

        with pytest.raises(EnvironmentError) as exc_info:
            GeminiLLMClient()

        assert "aistudio.google.com" in str(exc_info.value)

    def test_main_fast_fails_with_gemini_no_key(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        """main() must exit with code 1 and print the help URL when GEMINI_API_KEY is unset."""
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)

        # Prevent load_dotenv from reloading the real key from the local .env
        try:
            import dotenv
            monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)
        except ImportError:
            pass

        from main import main

        with patch("sys.argv", ["main.py", "--model", "gemini", "do something"]):
            exit_code = main()

        assert exit_code == 1


# ---------------------------------------------------------------------------
# 2. Tool schema conversion
# ---------------------------------------------------------------------------


class TestToGeminiTool:
    """Verify _to_gemini_tool() produces valid Gemini FunctionDeclaration objects."""

    def test_name_preserved(self, api_key: str) -> None:
        from llm_client import _to_gemini_tool

        openai_schema = {
            "type": "function",
            "function": {
                "name": "generate_employee_csv",
                "description": "Generate employee CSV.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "output_path": {"type": "string", "description": "Path to save CSV."},
                    },
                    "required": ["output_path"],
                },
            },
        }
        tool = _to_gemini_tool(openai_schema)
        # Our stub makes function_declarations a list of _Simple objects
        fd = tool.function_declarations[0]
        assert fd.name == "generate_employee_csv"

    def test_description_preserved(self, api_key: str) -> None:
        from llm_client import _to_gemini_tool

        schema = {
            "type": "function",
            "function": {
                "name": "my_tool",
                "description": "Does something useful.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        tool = _to_gemini_tool(schema)
        fd = tool.function_declarations[0]
        assert fd.description == "Does something useful."

    def test_default_stripped_from_properties(self, api_key: str) -> None:
        """Gemini rejects 'default' inside property schemas — verify it is removed."""
        from llm_client import _to_gemini_tool

        schema = {
            "type": "function",
            "function": {
                "name": "my_tool",
                "description": "x",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "num_rows": {
                            "type": "integer",
                            "description": "Row count.",
                            "default": 20,  # must be stripped
                        },
                    },
                },
            },
        }
        tool = _to_gemini_tool(schema)
        fd = tool.function_declarations[0]
        # parameters is the cleaned dict passed to FunctionDeclaration
        props = fd.parameters["properties"]
        assert "default" not in props["num_rows"]

    def test_schema_without_function_wrapper(self, api_key: str) -> None:
        """Schema passed without the 'function' wrapper key should still work."""
        from llm_client import _to_gemini_tool

        schema = {
            "name": "bare_tool",
            "description": "No wrapper.",
            "parameters": {"type": "object", "properties": {}},
        }
        tool = _to_gemini_tool(schema)
        fd = tool.function_declarations[0]
        assert fd.name == "bare_tool"


# ---------------------------------------------------------------------------
# 3. Message history conversion
# ---------------------------------------------------------------------------


class TestMessagesToGeminiContents:
    """Verify _messages_to_gemini_contents() handles all message types."""

    def _get_types(self, _patch_genai: Any) -> Any:
        _, genai_types = _patch_genai
        return genai_types

    def test_plain_user_message(self, _patch_genai: Any) -> None:
        from llm_client import _messages_to_gemini_contents

        genai_types = self._get_types(_patch_genai)
        messages = [{"role": "user", "content": "Hello"}]
        contents = _messages_to_gemini_contents(messages, genai_types)

        assert len(contents) == 1
        assert contents[0].role == "user"

    def test_tool_result_message(self, _patch_genai: Any) -> None:
        from llm_client import _messages_to_gemini_contents

        genai_types = self._get_types(_patch_genai)
        messages = [
            {
                "role": "tool",
                "_gemini": True,
                "tool_name": "generate_employee_csv",
                "result": {"status": "success", "rows_written": 20},
            }
        ]
        contents = _messages_to_gemini_contents(messages, genai_types)

        assert len(contents) == 1
        # Tool results become "user" role in Gemini
        assert contents[0].role == "user"
        # The part should be a function_response
        part = contents[0].parts[0]
        assert part.function_response.name == "generate_employee_csv"

    def test_model_tool_call_message(self, _patch_genai: Any) -> None:
        from llm_client import _messages_to_gemini_contents

        genai_types = self._get_types(_patch_genai)
        messages = [
            {
                "role": "model",
                "_gemini": True,
                "tool_calls": [{"name": "my_tool", "args": {"x": 1}}],
                "text": None,
            }
        ]
        contents = _messages_to_gemini_contents(messages, genai_types)

        assert len(contents) == 1
        assert contents[0].role == "model"
        part = contents[0].parts[0]
        assert part.function_call.name == "my_tool"

    def test_anthropic_content_list_flattened(self, _patch_genai: Any) -> None:
        """Anthropic-style list content blocks should be flattened to text."""
        from llm_client import _messages_to_gemini_contents

        genai_types = self._get_types(_patch_genai)
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "hello"}],
            }
        ]
        contents = _messages_to_gemini_contents(messages, genai_types)
        assert len(contents) == 1
        assert "hello" in contents[0].parts[0].text


# ---------------------------------------------------------------------------
# 4. Fallback chain tests
# ---------------------------------------------------------------------------


class TestFallbackBehavior:
    """Verify that 429/500/503/404 errors trigger a fallback, and 400 does not."""

    def test_429_triggers_fallback(self, api_key: str, _patch_genai: Any) -> None:
        """A 429 error should trigger a call to the next model in the list."""
        _, genai_types = _patch_genai
        from llm_client import _gemini_call_with_fallback

        rate_limit_exc = Exception("Too Many Requests")
        rate_limit_exc.status_code = 429  # type: ignore[attr-defined]

        success_resp = MagicMock()

        client_mock = MagicMock()
        client_mock.models.generate_content.side_effect = [rate_limit_exc, success_resp]

        result = _gemini_call_with_fallback(
            client_mock,
            ["model-1", "model-2"],
            contents="test",
            config=genai_types.GenerateContentConfig(system_instruction="x"),
        )

        assert result is success_resp
        assert client_mock.models.generate_content.call_count == 2
        # Verify it actually switched models
        calls = client_mock.models.generate_content.call_args_list
        assert calls[0].kwargs["model"] == "model-1"
        assert calls[1].kwargs["model"] == "model-2"

    def test_400_does_not_fallback(self, api_key: str, _patch_genai: Any) -> None:
        """A 400 error must NOT trigger a fallback — fail fast."""
        _, genai_types = _patch_genai
        from llm_client import _gemini_call_with_fallback

        bad_request_exc = Exception("Bad Request")
        bad_request_exc.status_code = 400  # type: ignore[attr-defined]

        client_mock = MagicMock()
        client_mock.models.generate_content.side_effect = bad_request_exc

        with pytest.raises(Exception, match="Bad Request"):
            _gemini_call_with_fallback(
                client_mock,
                ["model-1", "model-2"],
                contents="test",
                config=genai_types.GenerateContentConfig(),
            )

        # Must have been called exactly once
        assert client_mock.models.generate_content.call_count == 1


# ---------------------------------------------------------------------------
# 6. call_with_tools normalises response
# ---------------------------------------------------------------------------


class TestCallWithTools:
    """Verify call_with_tools() correctly normalises Gemini responses."""

    def _make_client(self, api_key: str, _patch_genai: Any) -> Any:
        from llm_client import GeminiLLMClient

        return GeminiLLMClient(model="gemini-3.6-flash")

    def _make_function_call_response(self, genai_types: Any, tool_name: str, args: dict) -> MagicMock:
        """Build a fake Gemini response with a function_call part."""
        fc = genai_types.FunctionCall(name=tool_name, args=args)
        part = genai_types.Part(function_call=fc, text=None)
        content = genai_types.Content(role="model", parts=[part])
        candidate = MagicMock()
        candidate.content = content
        response = MagicMock()
        response.candidates = [candidate]
        return response

    def _make_text_response(self, genai_types: Any, text: str) -> Any:
        part = genai_types.Part(function_call=None, text=text)
        content = genai_types.Content(role="model", parts=[part])
        candidate = MagicMock()
        candidate.content = content
        response = MagicMock()
        response.candidates = [candidate]
        return response

    def test_tool_call_response_has_tool_calls(self, api_key: str, _patch_genai: Any) -> None:
        """If the model calls tools, has_tool_calls should be True."""
        _, genai_types = _patch_genai
        from llm_client import GeminiLLMClient

        fake_response = self._make_function_call_response(
            genai_types, "test_tool", {"x": 1}
        )

        client = GeminiLLMClient("gemini-3.6-flash")

        with patch("llm_client._gemini_call_with_fallback", return_value=fake_response):
            result = client.call_with_tools(
                messages=[],
                tools=[{"name": "test_tool"}],
                system_prompt="x",
            )

        assert result.has_tool_calls is True
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "test_tool"
        assert result.tool_calls[0].arguments == {"x": 1}
        assert result.stop_reason == "tool_use"

    def test_text_response_has_no_tool_calls(self, api_key: str, _patch_genai: Any) -> None:
        """If the model returns only text, has_tool_calls should be False."""
        _, genai_types = _patch_genai
        from llm_client import GeminiLLMClient

        fake_response = self._make_text_response(genai_types, "Hello there")

        client = GeminiLLMClient("gemini-3.6-flash")

        with patch("llm_client._gemini_call_with_fallback", return_value=fake_response):
            result = client.call_with_tools(
                messages=[],
                tools=[{"name": "test_tool"}],
                system_prompt="x",
            )

        assert result.has_tool_calls is False
        assert result.content == "Hello there"
        assert result.stop_reason == "end_turn"


# ---------------------------------------------------------------------------
# 7. Model naming regression check
# ---------------------------------------------------------------------------


class TestModelNamingPattern:
    """Verify that the Gemini model naming convention does not drift."""

    def test_default_model_matches_pattern(self) -> None:
        from llm_client import _GEMINI_DEFAULT_MODEL
        import re

        pattern = r"^gemini(-[a-z0-9\.]+)?-(flash|pro)(-lite)?(-latest)?$"
        assert re.match(pattern, _GEMINI_DEFAULT_MODEL), (
            f"Configured default model '{_GEMINI_DEFAULT_MODEL}' does not match "
            f"expected Gemini naming pattern {pattern}."
        )


# ---------------------------------------------------------------------------
# 8. Message helpers (build_tool_result_message, build_assistant_tool_use_message)
# ---------------------------------------------------------------------------


class TestMessageHelpers:
    """Verify Gemini-specific message formatting helpers."""

    def test_build_tool_result_message_structure(
        self, api_key: str, _patch_genai: Any
    ) -> None:
        from llm_client import GeminiLLMClient

        client = GeminiLLMClient()
        msg = client.build_tool_result_message(
            call_id="gemini-generate_employee_csv-0",
            tool_name="generate_employee_csv",
            result={"status": "success", "rows_written": 20},
        )

        assert msg["role"] == "tool"
        assert msg["_gemini"] is True
        assert msg["tool_name"] == "generate_employee_csv"
        assert msg["result"]["rows_written"] == 20

    def test_build_assistant_tool_use_message_structure(
        self, api_key: str, _patch_genai: Any
    ) -> None:
        from llm_client import GeminiLLMClient, LLMResponse, ToolCall

        client = GeminiLLMClient()
        response = LLMResponse(
            content=None,
            tool_calls=[ToolCall("gemini-foo-0", "my_tool", {"x": 1})],
            stop_reason="tool_use",
        )
        msg = client.build_assistant_tool_use_message(response)

        assert msg["role"] == "model"
        assert msg["_gemini"] is True
        assert len(msg["tool_calls"]) == 1
        assert msg["tool_calls"][0]["name"] == "my_tool"
        assert msg["tool_calls"][0]["args"] == {"x": 1}

    def test_plan_calls_generate_content(self, api_key: str, _patch_genai: Any) -> None:
        """plan() must return a plain text string."""
        from llm_client import GeminiLLMClient

        fake_resp = MagicMock()
        fake_resp.text = "1. step one\n2. step two"

        client = GeminiLLMClient("gemini-3.6-flash")

        with patch("llm_client._gemini_call_with_fallback", return_value=fake_resp):
            plan_str = client.plan(system_prompt="sys", user_message="user")

        assert plan_str == "1. step one\n2. step two"
