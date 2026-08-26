"""Tests for agent_core.py — ToolRegistry and AgentLoop.

Uses a stubbed LLMClient to verify:
  * Planning phase is called before any tool execution
  * Plan validation catches unknown tool names and aborts
  * Tool dispatch is driven entirely by the LLM's tool_calls
  * Step log structure is correct
  * History is persisted to the DB
  * Single-tool routing works (e.g. "CSV only" → only csv tool called)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from agent_core import AgentLoop, ToolRegistry, StepRecord, build_default_registry
from llm_client import LLMResponse, ToolCall


# ---------------------------------------------------------------------------
# Stub LLM client
# ---------------------------------------------------------------------------


class StubLLMClient:
    """Deterministic LLM client for testing.

    Configured with a sequence of responses to return from call_with_tools.
    The last response in the sequence must have no tool_calls (end_turn).
    """

    def __init__(
        self,
        plan_text: str,
        call_sequence: list[LLMResponse],
    ) -> None:
        self._plan_text = plan_text
        self._call_sequence = list(call_sequence)
        self._call_index = 0
        self.plan_calls: int = 0
        self.tool_calls_log: list[list[ToolCall]] = []

    def plan(self, system_prompt: str, user_message: str) -> str:
        self.plan_calls += 1
        return self._plan_text

    def call_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
    ) -> LLMResponse:
        if self._call_index >= len(self._call_sequence):
            # Safeguard: return end_turn if exhausted
            return LLMResponse(content="Done.", tool_calls=[], stop_reason="end_turn")
        resp = self._call_sequence[self._call_index]
        self.tool_calls_log.append(resp.tool_calls)
        self._call_index += 1
        return resp

    def build_tool_result_message(
        self, call_id: str, tool_name: str, result: dict[str, Any]
    ) -> dict[str, Any]:
        return {"role": "user", "content": json.dumps(result)}

    def build_assistant_tool_use_message(
        self, response: LLMResponse
    ) -> dict[str, Any]:
        return {"role": "assistant", "content": response.content or ""}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def registry() -> ToolRegistry:
    """Registry with two dummy tools."""
    reg = ToolRegistry()

    def tool_a(**kwargs: Any) -> dict[str, Any]:
        return {"status": "success", "tool": "a", "args": kwargs}

    def tool_b(**kwargs: Any) -> dict[str, Any]:
        return {"status": "success", "tool": "b", "args": kwargs}

    schema_a = {"type": "function", "function": {"name": "tool_a", "description": "Tool A", "parameters": {}}}
    schema_b = {"type": "function", "function": {"name": "tool_b", "description": "Tool B", "parameters": {}}}

    reg.register("tool_a", tool_a, schema_a)
    reg.register("tool_b", tool_b, schema_b)
    return reg


# ---------------------------------------------------------------------------
# ToolRegistry tests
# ---------------------------------------------------------------------------


class TestToolRegistry:
    """Unit tests for ToolRegistry."""

    def test_register_and_contains(self, registry: ToolRegistry) -> None:
        assert "tool_a" in registry
        assert "tool_b" in registry
        assert "tool_c" not in registry

    def test_call_returns_result(self, registry: ToolRegistry) -> None:
        result = registry.call("tool_a", {"x": 1})
        assert result["status"] == "success"

    def test_call_unknown_tool_raises(self, registry: ToolRegistry) -> None:
        with pytest.raises(KeyError, match="tool_c"):
            registry.call("tool_c", {})

    def test_unregister_removes_tool(self, registry: ToolRegistry) -> None:
        registry.unregister("tool_a")
        assert "tool_a" not in registry

    def test_schemas_returns_list(self, registry: ToolRegistry) -> None:
        schemas = registry.schemas
        assert len(schemas) == 2

    def test_tool_names_sorted(self, registry: ToolRegistry) -> None:
        assert registry.tool_names == ["tool_a", "tool_b"]

    def test_validate_plan_no_unknown(self, registry: ToolRegistry) -> None:
        plan = "1. Call tool_a to do X\n2. Call tool_b to do Y"
        unknown = registry.validate_plan(plan)
        assert unknown == []

    def test_validate_plan_catches_unknown(self, registry: ToolRegistry) -> None:
        plan = "1. Call generate_employee_csv\n2. Call import_csv_to_excel"
        unknown = registry.validate_plan(plan)
        # Neither tool is in this registry
        assert "generate_employee_csv" in unknown or "import_csv_to_excel" in unknown

    def test_len(self, registry: ToolRegistry) -> None:
        assert len(registry) == 2


# ---------------------------------------------------------------------------
# AgentLoop tests
# ---------------------------------------------------------------------------


class TestAgentLoop:
    """Integration-style tests for AgentLoop with stub LLM client."""

    def _make_loop(
        self,
        registry: ToolRegistry,
        plan_text: str,
        call_sequence: list[LLMResponse],
        history_db: Any = None,
    ) -> tuple[AgentLoop, StubLLMClient]:
        client = StubLLMClient(plan_text=plan_text, call_sequence=call_sequence)
        loop = AgentLoop(
            registry=registry,
            llm_client=client,
            max_iterations=10,
            history_db=history_db,
            json_output=False,
        )
        return loop, client

    def test_plan_is_called_before_tools(self, registry: ToolRegistry) -> None:
        """The planning phase must be invoked exactly once, before any tool calls."""
        call_seq = [
            LLMResponse(
                content=None,
                tool_calls=[ToolCall("id1", "tool_a", {})],
                stop_reason="tool_use",
            ),
            LLMResponse(content="Done.", tool_calls=[], stop_reason="end_turn"),
        ]
        loop, client = self._make_loop(registry, "1. Call tool_a", call_seq)
        loop.run("do something")
        assert client.plan_calls == 1

    def test_step_log_has_correct_structure(self, registry: ToolRegistry) -> None:
        """Each step in the report must have the required keys."""
        call_seq = [
            LLMResponse(
                content=None,
                tool_calls=[ToolCall("id1", "tool_a", {"x": 42})],
                stop_reason="tool_use",
            ),
            LLMResponse(content="All done.", tool_calls=[], stop_reason="end_turn"),
        ]
        loop, _ = self._make_loop(registry, "1. Call tool_a", call_seq)
        report = loop.run("do something")

        assert len(report["steps"]) == 1
        step = report["steps"][0]
        assert "step_index" in step
        assert "tool" in step
        assert "arguments" in step
        assert "result" in step
        assert "duration_ms" in step
        assert "status" in step

    def test_two_tool_calls_sequential(self, registry: ToolRegistry) -> None:
        """When LLM returns two sequential tool call turns, both are executed."""
        call_seq = [
            LLMResponse(
                content=None,
                tool_calls=[ToolCall("id1", "tool_a", {})],
                stop_reason="tool_use",
            ),
            LLMResponse(
                content=None,
                tool_calls=[ToolCall("id2", "tool_b", {})],
                stop_reason="tool_use",
            ),
            LLMResponse(content="Done.", tool_calls=[], stop_reason="end_turn"),
        ]
        loop, _ = self._make_loop(registry, "1. tool_a\n2. tool_b", call_seq)
        report = loop.run("do both tools")

        assert len(report["steps"]) == 2
        assert report["steps"][0]["tool"] == "tool_a"
        assert report["steps"][1]["tool"] == "tool_b"

    def test_single_tool_routing_csv_only(self, registry: ToolRegistry) -> None:
        """If LLM only calls tool_a, tool_b must NOT appear in the step log."""
        call_seq = [
            LLMResponse(
                content=None,
                tool_calls=[ToolCall("id1", "tool_a", {})],
                stop_reason="tool_use",
            ),
            LLMResponse(content="Only did tool_a.", tool_calls=[], stop_reason="end_turn"),
        ]
        loop, _ = self._make_loop(registry, "1. Only call tool_a", call_seq)
        report = loop.run("only use tool_a")

        tool_names = [s["tool"] for s in report["steps"]]
        assert "tool_a" in tool_names
        assert "tool_b" not in tool_names

    def test_plan_validation_aborts_on_unknown_tool(self, registry: ToolRegistry) -> None:
        """Plan mentioning a non-existent tool causes immediate abort (no tool calls)."""
        # Plan mentions 'generate_employee_csv' which is not in this registry
        call_seq = [
            LLMResponse(content="Done.", tool_calls=[], stop_reason="end_turn"),
        ]
        loop, client = self._make_loop(
            registry,
            "1. Call generate_employee_csv\n2. Call import_csv_to_excel",
            call_seq,
        )
        report = loop.run("do stuff")

        # Status must be "failed" and no tools executed
        assert report["status"] == "failed"
        assert len(report["steps"]) == 0

    def test_overall_status_success(self, registry: ToolRegistry) -> None:
        """When all steps succeed, overall status is 'success'."""
        call_seq = [
            LLMResponse(
                content=None,
                tool_calls=[ToolCall("id1", "tool_a", {})],
                stop_reason="tool_use",
            ),
            LLMResponse(content="Done.", tool_calls=[], stop_reason="end_turn"),
        ]
        loop, _ = self._make_loop(registry, "1. tool_a", call_seq)
        report = loop.run("succeed")
        assert report["status"] == "success"

    def test_overall_status_partial_on_one_failure(self, registry: ToolRegistry) -> None:
        """When one step fails and another succeeds, overall status is 'partial'."""
        def failing_tool(**kwargs: Any) -> dict[str, Any]:
            return {"status": "failed", "error": "oh no"}

        registry.register(
            "failing_tool",
            failing_tool,
            {"type": "function", "function": {"name": "failing_tool", "description": "x", "parameters": {}}},
        )

        call_seq = [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCall("id1", "tool_a", {}),
                    ToolCall("id2", "failing_tool", {}),
                ],
                stop_reason="tool_use",
            ),
            LLMResponse(content="Partial done.", tool_calls=[], stop_reason="end_turn"),
        ]
        loop, _ = self._make_loop(registry, "1. tool_a\n2. failing_tool", call_seq)
        report = loop.run("partial")
        assert report["status"] == "partial"

    def test_final_report_field_present(self, registry: ToolRegistry) -> None:
        """The report dict must have a non-empty final_report field."""
        call_seq = [
            LLMResponse(content="My final summary.", tool_calls=[], stop_reason="end_turn"),
        ]
        loop, _ = self._make_loop(registry, "Nothing to do", call_seq)
        report = loop.run("summarise")
        assert report["final_report"] == "My final summary."

    def test_history_is_saved(self, registry: ToolRegistry, tmp_path: Path) -> None:
        """On successful run, the report is persisted to the history DB."""
        from history import HistoryDB

        db_path = str(tmp_path / "test_history.db")
        db = HistoryDB(db_path=db_path)

        call_seq = [
            LLMResponse(content="Done.", tool_calls=[], stop_reason="end_turn"),
        ]
        loop, _ = self._make_loop(registry, "plan", call_seq, history_db=db)
        report = loop.run("save this run")

        runs = db.list_runs()
        assert len(runs) == 1
        assert runs[0]["run_id"] == report["run_id"]
        db.close()

    def test_unknown_tool_call_returns_failed_step(self, registry: ToolRegistry) -> None:
        """If the LLM calls a tool not in the registry during execution, that step is failed."""
        call_seq = [
            LLMResponse(
                content=None,
                tool_calls=[ToolCall("id1", "nonexistent_tool", {})],
                stop_reason="tool_use",
            ),
            LLMResponse(content="Done.", tool_calls=[], stop_reason="end_turn"),
        ]
        # Plan mentions tool_a so validation passes
        loop, _ = self._make_loop(registry, "1. Call tool_a", call_seq)
        report = loop.run("call unknown tool")

        failed_steps = [s for s in report["steps"] if s["status"] == "failed"]
        assert len(failed_steps) == 1
        assert "nonexistent_tool" in failed_steps[0]["result"].get("error", "")

    def test_report_keys(self, registry: ToolRegistry) -> None:
        """The returned report dict must contain all required top-level keys."""
        call_seq = [
            LLMResponse(content="Done.", tool_calls=[], stop_reason="end_turn"),
        ]
        loop, _ = self._make_loop(registry, "plan", call_seq)
        report = loop.run("check keys")

        required_keys = {"run_id", "instruction", "plan", "steps", "final_report", "status", "duration_ms"}
        assert required_keys.issubset(report.keys())

    def test_multi_turn_preserves_history(self, registry: ToolRegistry) -> None:
        """Second call to run() within same AgentLoop session adds to conversation."""
        call_seq_1 = [
            LLMResponse(content="First done.", tool_calls=[], stop_reason="end_turn"),
        ]
        call_seq_2 = [
            LLMResponse(content="Second done.", tool_calls=[], stop_reason="end_turn"),
        ]

        client = StubLLMClient(plan_text="plan", call_sequence=call_seq_1 + call_seq_2)
        loop = AgentLoop(registry=registry, llm_client=client, max_iterations=10)

        loop.run("first instruction")
        # After first run, conversation has history
        assert len(loop._conversation) > 0
        loop.run("second instruction")
        # Conversation grows
        assert len(loop._conversation) > 2

    def test_reset_clears_conversation(self, registry: ToolRegistry) -> None:
        """reset_conversation() must empty the conversation history."""
        call_seq = [
            LLMResponse(content="Done.", tool_calls=[], stop_reason="end_turn"),
        ]
        loop, _ = self._make_loop(registry, "plan", call_seq)
        loop.run("first")
        assert len(loop._conversation) > 0

        loop.reset_conversation()
        assert len(loop._conversation) == 0


# ---------------------------------------------------------------------------
# build_default_registry tests
# ---------------------------------------------------------------------------


class TestBuildDefaultRegistry:
    """Smoke test that the default registry factory works."""

    def test_all_tools_registered(self) -> None:
        config = {"tools": {}, "agent": {}}
        reg = build_default_registry(config)
        assert "generate_employee_csv" in reg
        assert "import_csv_to_excel" in reg
        assert "import_csv_to_google_sheets" in reg
        assert "export_data" in reg

    def test_registry_has_four_tools(self) -> None:
        reg = build_default_registry({})
        assert len(reg) == 4
