"""LLM client abstraction layer.

Provides a unified ``LLMClient`` interface (refinement #1) so that the
agent loop contains zero branching on model type.  Adding a new LLM
backend means implementing ``LLMClient`` — the agent loop code never changes.

Supported backends:
  * ``ClaudeLLMClient``  — Anthropic Claude (default)
  * ``GPTLLMClient``     — OpenAI GPT-4o
  * ``GeminiLLMClient`` — Google Gemini (free tier via Google AI Studio)

All clients share the same calling convention:

    client.plan(system_prompt, user_message)             → str
    client.call_with_tools(messages, tools, system_prompt) → LLMResponse
    client.build_tool_result_message(call_id, name, result) → dict
    client.build_assistant_tool_use_message(response)      → dict
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared data structures
# ---------------------------------------------------------------------------


class ToolCall:
    """A single tool call request returned by the LLM."""

    __slots__ = ("call_id", "name", "arguments")

    def __init__(self, call_id: str, name: str, arguments: dict[str, Any]) -> None:
        self.call_id = call_id
        self.name = name
        self.arguments = arguments

    def __repr__(self) -> str:  # pragma: no cover
        return f"ToolCall(name={self.name!r}, arguments={self.arguments!r})"


class LLMResponse:
    """Normalised response from any LLM backend."""

    __slots__ = ("content", "tool_calls", "stop_reason", "raw_response")

    def __init__(
        self,
        content: str | None,
        tool_calls: list[ToolCall],
        stop_reason: str,
        raw_response: Any = None,
    ) -> None:
        self.content = content
        self.tool_calls = tool_calls
        #: ``"tool_use"`` | ``"end_turn"`` | ``"stop"``
        self.stop_reason = stop_reason
        self.raw_response = raw_response

    @property
    def has_tool_calls(self) -> bool:
        """True when the LLM wants to call one or more tools."""
        return bool(self.tool_calls)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"LLMResponse(stop_reason={self.stop_reason!r}, "
            f"tool_calls={self.tool_calls!r}, content={self.content!r})"
        )


# ---------------------------------------------------------------------------
# Protocol (structural interface)
# ---------------------------------------------------------------------------


@runtime_checkable
class LLMClient(Protocol):
    """Abstract interface every LLM backend must satisfy."""

    def plan(self, system_prompt: str, user_message: str) -> str:
        """Ask the LLM to produce a short textual plan and return it as a string.

        This is called BEFORE any tools execute.  The plan is logged and
        validated against the tool registry.

        Args:
            system_prompt: Instructions that set the agent's role/context.
            user_message:  The user's natural-language instruction.

        Returns:
            A plain-text plan string.
        """
        ...

    def call_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
    ) -> LLMResponse:
        """Send a multi-turn conversation + tool schemas to the LLM.

        Args:
            messages:      Full conversation history in the LLM's native format.
            tools:         List of tool schema dicts (OpenAI / Anthropic format).
            system_prompt: System-level context injected on every call.

        Returns:
            An :class:`LLMResponse` with normalised tool_calls and stop_reason.
        """
        ...


# ---------------------------------------------------------------------------
# Claude (Anthropic) backend
# ---------------------------------------------------------------------------


class ClaudeLLMClient:
    """LLM client backed by Anthropic Claude with native tool use."""

    def __init__(self, model: str = "claude-3-5-sonnet-20241022", max_tokens: int = 4096) -> None:
        import anthropic  # noqa: PLC0415 — deferred; optional at import

        self._client = anthropic.Anthropic()
        self._model = model
        self._max_tokens = max_tokens
        logger.debug("ClaudeLLMClient initialised with model=%s", model)

    # ── plan ─────────────────────────────────────────────────────────────────

    def plan(self, system_prompt: str, user_message: str) -> str:
        """Ask Claude to produce a step-by-step plan for the user's instruction."""
        import anthropic  # noqa: PLC0415

        planning_prompt = (
            "Before using any tools, think through the user's request and produce a "
            "concise numbered plan listing which tools you will call and why, in order. "
            "Return ONLY the plan as plain text — do NOT call any tools yet.\n\n"
            f"User instruction: {user_message}"
        )
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": planning_prompt}],
        )
        return response.content[0].text.strip()

    # ── call_with_tools ───────────────────────────────────────────────────────

    def call_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
    ) -> LLMResponse:
        """Call Claude with tool schemas; return normalised LLMResponse."""
        import anthropic  # noqa: PLC0415

        # Convert OpenAI-style tool schemas to Anthropic format if needed
        anthropic_tools = [_to_anthropic_tool(t) for t in tools]

        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt,
            tools=anthropic_tools,
            messages=messages,
        )

        tool_calls: list[ToolCall] = []
        text_content: list[str] = []

        for block in response.content:
            if block.type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        call_id=block.id,
                        name=block.name,
                        arguments=dict(block.input),
                    )
                )
            elif block.type == "text":
                text_content.append(block.text)

        stop_reason = "tool_use" if tool_calls else "end_turn"
        return LLMResponse(
            content=" ".join(text_content) or None,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
        )

    # ── helpers ───────────────────────────────────────────────────────────────

    def build_tool_result_message(
        self, call_id: str, tool_name: str, result: dict[str, Any]
    ) -> dict[str, Any]:
        """Format a tool result as an Anthropic ``tool_result`` message."""
        import json

        return {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": json.dumps(result),
                }
            ],
        }

    def build_assistant_tool_use_message(
        self, response: "LLMResponse"
    ) -> dict[str, Any]:
        """Format the assistant's tool-call turn for Anthropic message history."""
        content: list[dict[str, Any]] = []
        if response.content:
            content.append({"type": "text", "text": response.content})
        for tc in response.tool_calls:
            content.append(
                {
                    "type": "tool_use",
                    "id": tc.call_id,
                    "name": tc.name,
                    "input": tc.arguments,
                }
            )
        return {"role": "assistant", "content": content}


# ---------------------------------------------------------------------------
# OpenAI GPT backend
# ---------------------------------------------------------------------------


class GPTLLMClient:
    """LLM client backed by OpenAI GPT-4o with function calling."""

    def __init__(self, model: str = "gpt-4o", max_tokens: int = 4096) -> None:
        import openai  # noqa: PLC0415

        self._client = openai.OpenAI()
        self._model = model
        self._max_tokens = max_tokens
        logger.debug("GPTLLMClient initialised with model=%s", model)

    # ── plan ─────────────────────────────────────────────────────────────────

    def plan(self, system_prompt: str, user_message: str) -> str:
        """Ask GPT-4o to produce a step-by-step plan."""
        import openai  # noqa: PLC0415

        planning_prompt = (
            "Before using any tools, think through the user's request and produce a "
            "concise numbered plan listing which tools you will call and why, in order. "
            "Return ONLY the plan as plain text — do NOT call any tools yet.\n\n"
            f"User instruction: {user_message}"
        )
        response = self._client.chat.completions.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": planning_prompt},
            ],
        )
        return response.choices[0].message.content.strip()

    # ── call_with_tools ───────────────────────────────────────────────────────

    def call_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
    ) -> LLMResponse:
        """Call GPT-4o with tool schemas; return normalised LLMResponse."""
        import json
        import openai  # noqa: PLC0415

        all_messages = [{"role": "system", "content": system_prompt}] + messages

        response = self._client.chat.completions.create(
            model=self._model,
            max_tokens=self._max_tokens,
            tools=tools,  # OpenAI format used natively
            messages=all_messages,
        )

        choice = response.choices[0]
        msg = choice.message
        tool_calls: list[ToolCall] = []

        if msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls.append(
                    ToolCall(
                        call_id=tc.id,
                        name=tc.function.name,
                        arguments=json.loads(tc.function.arguments),
                    )
                )

        stop_reason = "tool_use" if tool_calls else "stop"
        return LLMResponse(
            content=msg.content,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            raw_response=response,
        )

    # ── helpers ───────────────────────────────────────────────────────────────

    def build_tool_result_message(
        self, call_id: str, tool_name: str, result: dict[str, Any]
    ) -> dict[str, Any]:
        """Format a tool result as an OpenAI ``tool`` role message."""
        import json

        return {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(result),
        }

    def build_assistant_tool_use_message(
        self, response: "LLMResponse"
    ) -> dict[str, Any]:
        """Format the assistant's tool-call turn for OpenAI message history."""
        import json

        tool_calls_payload = [
            {
                "id": tc.call_id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments),
                },
            }
            for tc in response.tool_calls
        ]
        return {
            "role": "assistant",
            "content": response.content,
            "tool_calls": tool_calls_payload if tool_calls_payload else None,
        }


# ---------------------------------------------------------------------------
# Google Gemini backend
# ---------------------------------------------------------------------------


# Free-tier Gemini models
_GEMINI_DEFAULT_MODEL = "gemini-flash-latest"


class GeminiLLMClient:
    """LLM client backed by Google Gemini via the ``google-genai`` SDK.

    Auth
    ----
    Reads ``GEMINI_API_KEY`` from the environment.  Free-tier keys are
    available at https://aistudio.google.com with no credit card required.

    Free-tier rate limits
    ---------------------
    The free tier allows roughly 15 RPM.  HTTP 429 responses are retried
    with exponential backoff via ``tenacity``.  4xx auth / validation
    errors are NOT retried (fail fast, consistent with refinement #4).
    """

    def __init__(
        self,
        model: str = _GEMINI_DEFAULT_MODEL,
        fallbacks: list[str] | None = None,
    ) -> None:
        import os  # noqa: PLC0415

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY not set. "
                "Get a free key at https://aistudio.google.com -> Get API key."
            )

        try:
            from google import genai  # noqa: PLC0415
            from google.genai import types as genai_types  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "google-genai is not installed. Run: pip install google-genai"
            ) from exc

        self._client = genai.Client(
            api_key=api_key,
            http_options={'timeout': 15000.0}
        )
        
        # Build the ordered list of models to try (primary + fallbacks, uniquified)
        self._models = [model]
        for fb in (fallbacks or []):
            if fb not in self._models:
                self._models.append(fb)
                
        self._genai_types = genai_types
        logger.debug("GeminiLLMClient initialised with models=%s", self._models)

    # ── plan ─────────────────────────────────────────────────────────────────

    def plan(self, system_prompt: str, user_message: str) -> str:
        """Ask Gemini to produce a step-by-step plan (no tools called yet)."""
        planning_prompt = (
            "Before using any tools, think through the user's request and produce a "
            "concise numbered plan listing which tools you will call and why, in order. "
            "Return ONLY the plan as plain text — do NOT call any tools yet.\n\n"
            f"User instruction: {user_message}"
        )
        response = _gemini_call_with_fallback(
            self._client,
            self._models,
            contents=planning_prompt,
            config=self._genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                automatic_function_calling=self._genai_types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )
        return response.text.strip()

    # ── call_with_tools ───────────────────────────────────────────────────────

    def call_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
    ) -> LLMResponse:
        """Call Gemini with native function-calling; return normalised LLMResponse.

        Converts the internal OpenAI-style tool schemas to Gemini
        ``FunctionDeclaration`` objects before each call, since Gemini's
        function-calling schema uses different field names.
        """
        gemini_tools = [_to_gemini_tool(t) for t in tools]
        gemini_contents = _messages_to_gemini_contents(messages, self._genai_types)

        response = _gemini_call_with_fallback(
            self._client,
            self._models,
            contents=gemini_contents,
            config=self._genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=gemini_tools,
                automatic_function_calling=self._genai_types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )

        tool_calls: list[ToolCall] = []
        text_parts: list[str] = []

        for candidate in response.candidates or []:
            for part in (candidate.content.parts or []):
                if part.function_call is not None:
                    fc = part.function_call
                    tool_calls.append(
                        ToolCall(
                            # Gemini does not return a stable call-id; synthesise one.
                            call_id=f"gemini-{fc.name}-{len(tool_calls)}",
                            name=fc.name,
                            arguments=dict(fc.args or {}),
                        )
                    )
                elif part.text:
                    text_parts.append(part.text)

        stop_reason = "tool_use" if tool_calls else "end_turn"
        return LLMResponse(
            content=" ".join(text_parts) or None,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            raw_response=response,
        )

    # ── history helpers ───────────────────────────────────────────────────────

    def build_tool_result_message(
        self, call_id: str, tool_name: str, result: dict[str, Any]
    ) -> dict[str, Any]:
        """Format a tool result for Gemini's multi-turn function-response format.

        Gemini expects tool results as ``function_response`` parts inside a
        ``user`` role turn (distinct from OpenAI/Anthropic approaches).
        We store a tagged dict that :func:`_messages_to_gemini_contents` knows
        how to convert back to a native Gemini content object.
        """
        return {
            "role": "tool",
            "_gemini": True,  # flag for conversion in _messages_to_gemini_contents
            "tool_name": tool_name,
            "result": result,
        }

    def build_assistant_tool_use_message(
        self, response: "LLMResponse"
    ) -> dict[str, Any]:
        """Format the assistant's tool-call turn for Gemini history.

        Stored as a tagged dict; converted by :func:`_messages_to_gemini_contents`.
        """
        msg: dict[str, Any] = {
            "role": "model",
            "_gemini": True,
            "tool_calls": [
                {"name": tc.name, "args": tc.arguments}
                for tc in response.tool_calls
            ],
            "text": response.content,
        }
        if response.raw_response and hasattr(response.raw_response, "candidates") and response.raw_response.candidates:
            # Save the raw parts so we don't lose thought_signature etc.
            msg["_gemini_raw_parts"] = response.raw_response.candidates[0].content.parts
        return msg


# ---------------------------------------------------------------------------
# Gemini internal helpers
# ---------------------------------------------------------------------------


def _gemini_call_with_fallback(
    client: Any,
    models: list[str],
    contents: Any,
    config: Any,
) -> Any:
    """Call ``client.models.generate_content``, falling back on 429/503/404.
    
    This replaces the previous tenacity retry loop which could exhaust quota
    by repeatedly retrying the same model. Instead, we move to the next model
    in the fallback chain.
    """
    import httpx  # noqa: PLC0415

    last_exc = None
    for i, model in enumerate(models):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last_exc = exc
            
            # Determine HTTP status code or if it's a timeout
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            is_timeout = isinstance(exc, httpx.TimeoutException)
            if status is None and isinstance(exc, httpx.HTTPStatusError):
                status = exc.response.status_code
                
            if status in (429, 500, 503, 504, 404) or is_timeout:
                if i < len(models) - 1:
                    next_model = models[i + 1]
                    err_msg = "Timeout" if is_timeout else f"HTTP {status}"
                    logger.warning(
                        "Gemini model '%s' failed with %s. Falling back to '%s'.",
                        model, err_msg, next_model
                    )
                    continue
                else:
                    err_msg = "Timeout" if is_timeout else f"HTTP {status}"
                    logger.warning(
                        "Gemini model '%s' failed with %s. No fallbacks remaining.",
                        model, err_msg
                    )
            
            # If it's not a fallbackable error (e.g. 400 Bad Request), or we ran out of models, stop.
            raise

    # If the loop somehow finishes without returning or raising (should only happen if models is empty)
    if last_exc:
        raise last_exc
    raise RuntimeError("No Gemini models were provided to call.")


def _to_gemini_tool(openai_tool: dict[str, Any]) -> Any:
    """Convert an OpenAI function-calling schema to a Gemini ``Tool`` object.

    Gemini's ``FunctionDeclaration`` uses:
      * ``name``        — same
      * ``description`` — same
      * ``parameters``  — same JSON Schema shape, but the field is called
                         ``parameters`` (not ``input_schema`` as in Anthropic)

    The Gemini SDK accepts a plain ``dict`` with a ``function_declarations``
    list, so no special class instantiation is required here.
    """
    from google.genai import types as genai_types  # noqa: PLC0415

    fn = openai_tool.get("function", openai_tool)
    params = fn.get("parameters", {"type": "object", "properties": {}})

    # Remove 'default' from individual property schemas — Gemini rejects them.
    cleaned_properties: dict[str, Any] = {}
    for prop_name, prop_schema in params.get("properties", {}).items():
        cleaned_properties[prop_name] = {
            k: v for k, v in prop_schema.items() if k != "default"
        }
    cleaned_params = {**params, "properties": cleaned_properties}

    return genai_types.Tool(
        function_declarations=[
            genai_types.FunctionDeclaration(
                name=fn["name"],
                description=fn.get("description", ""),
                parameters=cleaned_params,
            )
        ]
    )


def _messages_to_gemini_contents(messages: list[dict[str, Any]], genai_types: Any) -> list[Any]:
    """Convert the agent's internal message history to Gemini ``Content`` objects.

    The agent stores three kinds of messages:

    1. ``{"role": "user", "content": str}``        — plain user turn
    2. ``{"role": "model", "_gemini": True, ...}`` — assistant tool-call turn
    3. ``{"role": "tool", "_gemini": True, ...}``  — tool result turn
    """
    contents: list[Any] = []

    for msg in messages:
        role = msg.get("role", "user")
        is_gemini = msg.get("_gemini", False)

        if is_gemini and role == "model":
            # Assistant turn
            if "_gemini_raw_parts" in msg:
                contents.append(genai_types.Content(role="model", parts=msg["_gemini_raw_parts"]))
            else:
                # Reconstruct function_call parts (fallback)
                parts = []
                for tc in msg.get("tool_calls", []):
                    parts.append(
                        genai_types.Part(
                            function_call=genai_types.FunctionCall(
                                name=tc["name"],
                                args=tc["args"],
                            )
                        )
                    )
                if msg.get("text"):
                    parts.append(genai_types.Part(text=msg["text"]))
                contents.append(genai_types.Content(role="model", parts=parts))

        elif is_gemini and role == "tool":
            # Tool result turn: Gemini expects a "user" role with function_response parts
            contents.append(
                genai_types.Content(
                    role="user",
                    parts=[
                        genai_types.Part(
                            function_response=genai_types.FunctionResponse(
                                name=msg["tool_name"],
                                response=msg["result"],
                            )
                        )
                    ],
                )
            )

        else:
            # Plain user or assistant text turn
            text = msg.get("content", "")
            if isinstance(text, list):
                # Anthropic-style content blocks — flatten to text
                text = " ".join(
                    b.get("text", "") if isinstance(b, dict) else str(b)
                    for b in text
                )
            gemini_role = "model" if role == "assistant" else "user"
            contents.append(
                genai_types.Content(
                    role=gemini_role,
                    parts=[genai_types.Part(text=str(text))],
                )
            )

    return contents


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_llm_client(model: str, llm_config: dict[str, Any]) -> Any:
    """Instantiate the correct LLM client from *model* name.

    Args:
        model:      ``"claude"``, ``"gpt"``, or ``"gemini"``.
        llm_config: Nested config dict from ``config.yaml`` under the
                    ``llm`` key.

    Returns:
        A concrete LLM client instance satisfying the :class:`LLMClient` protocol.

    Raises:
        ValueError: If *model* is not a recognised backend name.
    """
    if model == "claude":
        cfg = llm_config.get("claude", {})
        return ClaudeLLMClient(
            model=cfg.get("model", "claude-3-5-sonnet-20241022"),
            max_tokens=cfg.get("max_tokens", 4096),
        )
    if model == "gpt":
        cfg = llm_config.get("gpt", {})
        return GPTLLMClient(
            model=cfg.get("model", "gpt-4o"),
            max_tokens=cfg.get("max_tokens", 4096),
        )
    if model == "gemini":
        import os  # noqa: PLC0415
        cfg = llm_config.get("gemini", {})
        # Allow override via GEMINI_MODEL env var, then config, then default.
        gemini_model = (
            os.environ.get("GEMINI_MODEL")
            or cfg.get("model", _GEMINI_DEFAULT_MODEL)
        )
        fallbacks = cfg.get("gemini_model_fallbacks", [])
        return GeminiLLMClient(model=gemini_model, fallbacks=fallbacks)
    raise ValueError(f"Unknown LLM backend '{model}'. Choose 'claude', 'gpt', or 'gemini'.")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _to_anthropic_tool(openai_tool: dict[str, Any]) -> dict[str, Any]:
    """Convert an OpenAI function-calling tool schema to Anthropic format."""
    fn = openai_tool.get("function", openai_tool)
    return {
        "name": fn["name"],
        "description": fn.get("description", ""),
        "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
    }
