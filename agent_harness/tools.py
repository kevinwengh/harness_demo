from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


class ToolValidationError(ValueError):
    pass


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    invoke: Callable[[dict[str, Any]], Any]
    impact: str = "read"
    parallel_safe: bool = False

    def validate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate a tool-call argument object against this tool's supported subset of JSON Schema."""
        if not isinstance(arguments, dict):
            raise ToolValidationError("Tool arguments must be an object")
        properties = self.input_schema.get("properties", {})
        required = self.input_schema.get("required", [])
        missing = [key for key in required if key not in arguments]
        unknown = set(arguments) - set(properties)
        if missing:
            raise ToolValidationError(f"Missing required arguments: {', '.join(missing)}")
        if unknown:
            raise ToolValidationError(f"Unknown arguments: {', '.join(sorted(unknown))}")
        for key, value in arguments.items():
            expected = properties[key].get("type")
            if expected == "string" and not isinstance(value, str):
                raise ToolValidationError(f"{key} must be a string")
        return arguments

    def schema(self) -> dict[str, Any]:
        """Return the provider-neutral function-calling schema exposed to a model."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


class ToolRegistry:
    def __init__(self) -> None:
        """Create an empty registry keyed by unique tool name."""
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Add a tool, rejecting duplicate names that would make calls ambiguous."""
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        """Look up a registered tool by name."""
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        """Serialize every registered tool for a model-provider request."""
        return [tool.schema() for tool in self._tools.values()]
