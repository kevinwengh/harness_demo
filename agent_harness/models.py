from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import uuid4


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class TextBlock:
    text: str


@dataclass(frozen=True)
class ToolUseBlock:
    call: ToolCall


ContentBlock = TextBlock | ToolUseBlock


@dataclass(frozen=True)
class ModelResponse:
    """Ordered model output, preserved without flattening provider content blocks."""

    blocks: tuple[ContentBlock, ...]

    def __post_init__(self) -> None:
        """Ensure a provider adapter never returns an empty model output."""
        if not self.blocks:
            raise ValueError("A model response must contain at least one content block")

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        """Extract tool-use blocks while preserving their output order."""
        return tuple(block.call for block in self.blocks if isinstance(block, ToolUseBlock))

    def rendered_text(self) -> str:
        """Render final text for the caller without changing the stored block stream."""
        return "".join(block.text for block in self.blocks if isinstance(block, TextBlock))


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    ok: bool
    value: Any = None
    error: str | None = None


@dataclass(frozen=True)
class Message:
    role: str
    content: str
    name: str | None = None
    tool_results: tuple[ToolResult, ...] = ()
    model_blocks: tuple[ContentBlock, ...] = ()


class Model(Protocol):
    """Adapter boundary for a model provider or a local inference engine."""

    def respond(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelResponse:
        """Return an ordered stream of text and tool-use blocks for one model turn."""


@dataclass(frozen=True)
class ToolEvent:
    name: str
    arguments: dict[str, Any]
    status: str
    result_summary: str | None = None


@dataclass(frozen=True)
class CompletedTurn:
    """Immutable learning record for one completed harness turn."""

    id: str
    session_id: str
    request: str
    final_answer: str
    tool_trace: tuple[ToolEvent, ...]
    successful: bool


@dataclass
class Session:
    user_id: str
    id: str = field(default_factory=lambda: str(uuid4()))
    messages: list[Message] = field(default_factory=list)
    tool_trace: list[ToolEvent] = field(default_factory=list)
    complete: bool = False
    successful: bool = False

    def append(self, role: str, content: str, name: str | None = None) -> None:
        """Append one plain conversation message to this session's retained history."""
        self.messages.append(Message(role=role, content=content, name=name))
