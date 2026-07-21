from __future__ import annotations

from .models import Session, ToolCall
from .tools import Tool


class AuthorizationError(PermissionError):
    pass


class Policy:
    """Write-capable tools require an explicit call id approved by the caller."""

    def authorize(self, tool: Tool, call: ToolCall, session: Session, approvals: set[str]) -> None:
        """Reject unapproved write calls while allowing validated read calls."""
        del session
        if tool.impact == "write" and call.id not in approvals:
            raise AuthorizationError(f"Approval is required before running {tool.name}")
