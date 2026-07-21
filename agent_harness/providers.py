"""Optional SDK adapters that normalize OpenAI and Anthropic tool calls."""

from __future__ import annotations

import json
import os
from typing import Any

from .models import Message, ModelResponse, TextBlock, ToolCall, ToolUseBlock


class OpenAIModel:
    """Adapter for the OpenAI Chat Completions API, including parallel tool calls."""

    def __init__(self, client: Any, model: str, verbose: bool | None = None) -> None:
        """Wrap an initialized OpenAI client and select its chat-completions model."""
        self._client = client
        self._model = model
        self._verbose = _verbose_enabled() if verbose is None else verbose

    def respond(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        """Call Chat Completions and normalize text plus function calls into model blocks."""
        request = {
            "model": self._model,
            "messages": self._messages(messages),
            "tools": [{"type": "function", "function": tool} for tool in tools],
            "parallel_tool_calls": True,
        }
        _trace(self._verbose, "openai request", request)
        response = self._client.chat.completions.create(**request)
        _trace(self._verbose, "openai response", _serializable(response))
        message = response.choices[0].message
        blocks = tuple(
            ([TextBlock(message.content)] if message.content else []) + [
                ToolUseBlock(ToolCall(item.id, item.function.name, json.loads(item.function.arguments)))
                for item in (message.tool_calls or [])
            ]
        )
        return ModelResponse(blocks=blocks)

    def respond_json(self, messages: list[Message], schema: dict[str, Any]) -> dict[str, Any]:
        """Use OpenAI Structured Outputs for callers that require a schema-valid response."""
        request = {"model": self._model, "messages": self._messages(messages),
                   "response_format": {"type": "json_schema", "json_schema": schema}}
        _trace(self._verbose, "openai structured request", request)
        response = self._client.chat.completions.create(**request)
        _trace(self._verbose, "openai structured response", _serializable(response))
        content = response.choices[0].message.content
        if not content:
            raise ValueError("Structured response did not contain content")
        return json.loads(content)

    @staticmethod
    def _messages(messages: list[Message]) -> list[dict[str, Any]]:
        """Convert provider-neutral conversation records into Chat Completions messages."""
        rendered: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "tool":
                rendered.extend(
                    {"role": "tool", "tool_call_id": result.call_id,
                     "content": json.dumps(result.value if result.ok else {"error": result.error})}
                    for result in message.tool_results
                )
            elif message.model_blocks:
                text = "".join(block.text for block in message.model_blocks if isinstance(block, TextBlock))
                calls = [block.call for block in message.model_blocks if isinstance(block, ToolUseBlock)]
                rendered.append({
                    "role": "assistant", "content": text or None,
                    "tool_calls": [
                        {"id": call.id, "type": "function", "function": {
                            "name": call.name, "arguments": json.dumps(call.arguments)}}
                        for call in calls
                    ],
                })
            else:
                rendered.append({"role": message.role, "content": message.content})
        return rendered


class AnthropicModel:
    """Adapter for Anthropic Messages API responses containing one or more tool_use blocks."""

    def __init__(self, client: Any, model: str, max_tokens: int = 1024, verbose: bool | None = None) -> None:
        """Wrap an initialized Anthropic client and configure its Messages API limits."""
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._verbose = _verbose_enabled() if verbose is None else verbose

    def respond(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        """Call Messages and preserve ordered text and ``tool_use`` blocks."""
        system, conversation = self._messages(messages)
        request = {"model": self._model, "max_tokens": self._max_tokens, "system": system,
                   "messages": conversation, "tools": tools}
        _trace(self._verbose, "anthropic request", request)
        response = self._client.messages.create(**request)
        _trace(self._verbose, "anthropic response", _serializable(response))
        blocks = tuple(
            TextBlock(block.text) if block.type == "text"
            else ToolUseBlock(ToolCall(block.id, block.name, dict(block.input)))
            for block in response.content if block.type in {"text", "tool_use"}
        )
        return ModelResponse(blocks=blocks)

    @staticmethod
    def _messages(messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
        """Convert provider-neutral records into Anthropic system and conversation payloads."""
        system = "\n\n".join(message.content for message in messages if message.role == "system")
        rendered: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "system":
                continue
            if message.role == "tool":
                rendered.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": result.call_id,
                     "is_error": not result.ok,
                     "content": json.dumps(result.value if result.ok else {"error": result.error})}
                    for result in message.tool_results
                ]})
            elif message.model_blocks:
                content: list[dict[str, Any]] = []
                for block in message.model_blocks:
                    if isinstance(block, TextBlock):
                        content.append({"type": "text", "text": block.text})
                    else:
                        call = block.call
                        content.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments})
                rendered.append({"role": "assistant", "content": content})
            else:
                rendered.append({"role": message.role, "content": message.content})
        return system, rendered


def _verbose_enabled() -> bool:
    """Return whether the ``VERBOSE`` environment variable enables provider tracing."""
    return os.environ.get("VERBOSE", "").strip().lower() in {"1", "true", "yes", "on"}


def _serializable(value: Any) -> Any:
    """Convert common SDK response objects into JSON-printable data for tracing."""
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dict__"):
        return vars(value)
    return value


def _trace(enabled: bool, label: str, payload: Any) -> None:
    """Print a labeled JSON provider payload only when verbose tracing is enabled."""
    if enabled:
        print(f"[provider:{label}]\n{json.dumps(payload, indent=2, default=str)}")
        print(f"============= [provider:{label}] end ====================\n")
