from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from collections.abc import Callable
from typing import Any

from .memory import Memory, MemoryStore
from .models import CompletedTurn, Message, Model, Session, ToolCall, ToolEvent, ToolResult
from .policy import AuthorizationError, Policy
from .skills import Skill, SkillStore
from .tools import ToolRegistry, ToolValidationError


@dataclass(frozen=True)
class HarnessConfig:
    max_steps: int = 8
    recent_message_limit: int = 12
    memory_limit: int = 5
    skill_limit: int = 3
    skill_disclosure_mode: str = "eager"
    skill_catalog_limit: int = 20


class Harness:
    _SKILL_SELECTION_TOOL = "select_active_skills"
    def __init__(
        self, model: Model, memory: MemoryStore, registry: ToolRegistry, policy: Policy,
        config: HarnessConfig = HarnessConfig(),
        skills: SkillStore | None = None,
        on_session_complete: Callable[[CompletedTurn], None] | None = None,
    ) -> None:
        """Configure a harness with its model, local stores, tools, policy, and optional hook."""
        self._model = model
        self._memory = memory
        self._registry = registry
        self._policy = policy
        self._skills = skills
        self._on_session_complete = on_session_complete
        self._config = config
        if config.skill_disclosure_mode not in {"eager", "progressive"}:
            raise ValueError("skill_disclosure_mode must be 'eager' or 'progressive'")

    def run(self, user_message: str, session: Session, approvals: set[str] | None = None) -> str:
        """Run a bounded agent turn until final text or the configured step limit."""
        approvals = approvals or set()
        trace_start = len(session.tool_trace)
        session.append("user", user_message)
        messages, skill_catalog = self._build_context(user_message, session)
        for _ in range(self._config.max_steps):
            tools = self._registry.schemas()
            if skill_catalog:
                tools.append(self._skill_selection_schema())
            response = self._model.respond(messages, tools)
            if not response.tool_calls:
                final_text = response.rendered_text()
                session.append("assistant", final_text)
                session.complete = True
                session.successful = True
                if self._on_session_complete:
                    self._on_session_complete(CompletedTurn(
                        id=f"{session.id}:{len(session.messages)}", session_id=session.id,
                        request=user_message, final_answer=final_text,
                        tool_trace=tuple(session.tool_trace[trace_start:]), successful=True,
                    ))
                return final_text
            selection_calls = tuple(call for call in response.tool_calls if call.name == self._SKILL_SELECTION_TOOL)
            if selection_calls:
                results, selected = self._select_skills(selection_calls, skill_catalog)
                for call in response.tool_calls:
                    if call.name != self._SKILL_SELECTION_TOOL:
                        results.append(ToolResult(call.id, call.name, False, error="deferred_until_skill_selection"))
                messages.append(Message("assistant", "", model_blocks=response.blocks))
                messages.append(Message("tool", "", tool_results=tuple(results)))
                if selected:
                    messages.append(Message("system", self._format_skills(selected)))
                skill_catalog = []
                continue
            results = self._execute_batch(response.tool_calls, session, approvals)
            messages.append(Message("assistant", "", model_blocks=response.blocks))
            messages.append(Message("tool", "", tool_results=tuple(results)))
        session.complete = True
        return "I could not complete the request within the configured step limit."

    def _build_context(self, user_message: str, session: Session) -> tuple[list[Message], list[Skill]]:
        """Assemble the current prompt from instructions, gated stores, and recent history."""
        messages = [Message("system", "Use tools when evidence is needed. Never claim a tool result you did not receive.")]
        if self._should_retrieve(user_message):
            memories = self._memory.search(user_message, self._config.memory_limit)
            if memories:
                messages.append(Message("system", self._format_memories(memories)))
        skill_catalog: list[Skill] = []
        if self._skills and self._config.skill_disclosure_mode == "eager":
            skills = self._skills.retrieve(user_message, self._config.skill_limit)
            if skills:
                messages.append(Message("system", self._format_skills(skills)))
        elif self._skills and self._config.skill_disclosure_mode == "progressive":
            skill_catalog = self._skills.catalog(self._config.skill_catalog_limit)
            if skill_catalog:
                messages.append(Message("system", self._format_skill_catalog(skill_catalog)))
        messages.extend(session.messages[-self._config.recent_message_limit:])
        return messages, skill_catalog

    @staticmethod
    def _should_retrieve(user_message: str) -> bool:
        """Use a transparent local gate to avoid injecting memory into every turn.

        This reference heuristic favors precision and zero extra model calls: only messages
        that visibly refer to prior context or project history trigger a memory lookup.
        Replace it with a pluggable classifier or model-backed gate when recall, semantic
        matching, and recent-conversation context matter more than this simple baseline.
        """
        terms = {term.strip(".,?!").lower() for term in user_message.split()}
        return bool(terms & {"last", "previous", "remember", "preference", "incident", "deployment", "project"})

    @staticmethod
    def _format_memories(memories: list[Memory]) -> str:
        """Render retrieved local memories as a system-context section."""
        entries = [f"- [{item.kind}] {item.content}" for item in memories]
        return "Relevant local memory:\n" + "\n".join(entries)

    @staticmethod
    def _format_skills(skills: list[Skill]) -> str:
        """Render selected active-skill instruction bodies as a system-context section."""
        entries = [f"## Skill: {skill.id}\n{skill.content}" for skill in skills]
        return "Relevant active project skills:\n\n" + "\n\n".join(entries)

    @staticmethod
    def _format_skill_catalog(skills: list[Skill]) -> str:
        """Render active skill metadata without exposing instruction bodies."""
        entries = [f"- {skill.id}: {skill.description}" for skill in skills]
        return "Available active skills (select only when useful):\n" + "\n".join(entries)

    @classmethod
    def _skill_selection_schema(cls) -> dict[str, Any]:
        """Return the reserved tool schema used to request selected skill instructions."""
        return {
            "name": cls._SKILL_SELECTION_TOOL,
            "description": "Load detailed instructions for one or more active skills from the provided catalog before continuing.",
            "input_schema": {"type": "object", "properties": {"skill_ids": {"type": "array", "items": {"type": "string"}}}, "required": ["skill_ids"]},
        }

    def _select_skills(self, calls: tuple[ToolCall, ...], catalog: list[Skill]) -> tuple[list[ToolResult], list[Skill]]:
        """Validate model-selected catalog IDs and return only their active instruction bodies."""
        available = {skill.id for skill in catalog}
        requested: list[str] = []
        results: list[ToolResult] = []
        for call in calls:
            skill_ids = call.arguments.get("skill_ids")
            if not isinstance(skill_ids, list) or not all(isinstance(skill_id, str) for skill_id in skill_ids):
                results.append(ToolResult(call.id, call.name, False, error="skill_ids_must_be_a_string_array"))
                continue
            accepted = [skill_id for skill_id in skill_ids if skill_id in available]
            requested.extend(skill_id for skill_id in accepted if skill_id not in requested)
            rejected = sorted(set(skill_ids) - available)
            results.append(ToolResult(call.id, call.name, True, value={"loaded": accepted, "unknown": rejected}))
        return results, self._skills.load(requested) if self._skills else []

    def _execute_batch(
        self, calls: tuple[ToolCall, ...], session: Session, approvals: set[str]
    ) -> list[ToolResult]:
        """Execute explicitly parallel-safe reads concurrently and all other calls in order."""
        read_calls = [call for call in calls if (tool := self._registry.get(call.name)) and tool.impact == "read" and tool.parallel_safe]
        other_calls = [call for call in calls if call not in read_calls]
        with ThreadPoolExecutor(max_workers=len(read_calls) or 1) as executor:
            read_results = list(executor.map(lambda call: self._execute(call, session, approvals), read_calls))
        ordered_reads = {result.call_id: result for result in read_results}
        ordered_others = {call.id: self._execute(call, session, approvals) for call in other_calls}
        return [ordered_reads[call.id] if call.id in ordered_reads else ordered_others[call.id] for call in calls]

    def _execute(self, call: ToolCall, session: Session, approvals: set[str]) -> ToolResult:
        """Validate, authorize, invoke, and audit one requested tool call."""
        tool = self._registry.get(call.name)
        if tool is None:
            session.tool_trace.append(ToolEvent(call.name, call.arguments, "unknown_tool"))
            return ToolResult(call.id, call.name, False, error="unknown_tool")
        try:
            arguments = tool.validate(call.arguments)
            self._policy.authorize(tool, call, session, approvals)
            value = tool.invoke(arguments)
            session.tool_trace.append(ToolEvent(call.name, self._sanitize(arguments), "ok", self._summary(value)))
            return ToolResult(call.id, call.name, True, value=value)
        except (ToolValidationError, AuthorizationError) as error:
            session.tool_trace.append(ToolEvent(call.name, call.arguments, "rejected"))
            return ToolResult(call.id, call.name, False, error=str(error))
        except Exception:
            session.tool_trace.append(ToolEvent(call.name, call.arguments, "failed"))
            return ToolResult(call.id, call.name, False, error="tool_failure")

    @staticmethod
    def _sanitize(value: Any, depth: int = 0) -> Any:
        """Bound and recursively redact values retained for learning and audit summaries."""
        if depth > 4:
            return "[TRUNCATED]"
        if isinstance(value, dict):
            return {key: "[REDACTED]" if any(word in key.lower() for word in ("token", "secret", "password", "key"))
                    else Harness._sanitize(item, depth + 1) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [Harness._sanitize(item, depth + 1) for item in value[:20]]
        if isinstance(value, str):
            return value[:500]
        return value

    @staticmethod
    def _summary(value: Any) -> str:
        """Create a bounded, sanitized textual summary of a tool result."""
        text = repr(Harness._sanitize(value))
        return text[:500]
