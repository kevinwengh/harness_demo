from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .models import CompletedTurn, Message, Model


@dataclass(frozen=True)
class LearningArtifact:
    workflow_signature: tuple[str, ...]
    session_ids: tuple[str, ...]
    requests: tuple[str, ...]
    final_answers: tuple[str, ...]
    tool_trace: tuple[dict[str, object], ...]

    def as_json(self) -> str:
        """Serialize the bounded learning evidence supplied to a skill evaluator."""
        return json.dumps({"workflow_signature": self.workflow_signature, "session_ids": self.session_ids, "requests": self.requests,
                           "final_answers": self.final_answers, "successful_tool_trace": self.tool_trace})


@dataclass(frozen=True)
class SkillDecision:
    skill_id: str
    description: str
    title: str
    when_to_use: str
    steps: tuple[str, ...]
    verification: tuple[str, ...]
    stop_conditions: tuple[str, ...]


class SkillEvaluator(Protocol):
    def evaluate(self, artifact: LearningArtifact) -> SkillDecision | None:
        """Return a reusable-skill decision or reject the supplied learning artifact."""
        ...


class LlmSkillEvaluator:
    """Uses an LLM to reject one-off work and propose only durable procedures."""

    _SYSTEM_PROMPT = """You are a cautious workflow curator. Decide whether repeated successful
agent sessions justify a reusable project skill. Reject one-off requests, trivial single-step work,
insufficient evidence, or workflows that rely on unstated private context. Reply with JSON only.
For a worthy skill use: {"worthy":true,"skill_id":"lowercase-kebab-case","description":"what it does and when to use it",
"title":"...",
"when_to_use":"...","steps":["..."],"verification":["..."],"stop_conditions":["..."],"reason":""}.
Otherwise use: {"worthy":false,"reason":"..."}. Never include secrets or raw sensitive output.
Require human approval for consequential write actions."""
    _JSON_SCHEMA = {
        "name": "skill_worthiness_decision",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "worthy": {"type": "boolean"}, "reason": {"type": "string"},
                "skill_id": {"type": "string"}, "description": {"type": "string"},
                "title": {"type": "string"}, "when_to_use": {"type": "string"},
                "steps": {"type": "array", "items": {"type": "string"}},
                "verification": {"type": "array", "items": {"type": "string"}},
                "stop_conditions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["worthy", "reason", "skill_id", "description", "title", "when_to_use", "steps", "verification", "stop_conditions"],
            "additionalProperties": False,
        },
    }

    def __init__(self, model: Model) -> None:
        """Use ``model`` to make structured skill-worthiness decisions."""
        self._model = model
        self.last_reason = "Not evaluated yet."

    def evaluate(self, artifact: LearningArtifact) -> SkillDecision | None:
        """Ask the evaluator model whether evidence merits a validated skill proposal."""
        try:
            messages = [Message("system", self._SYSTEM_PROMPT), Message("user", artifact.as_json())]
            structured = getattr(self._model, "respond_json", None)
            if callable(structured):
                data = structured(messages, self._JSON_SCHEMA)
            else:
                response = self._model.respond(messages, [])
                if response.tool_calls:
                    self.last_reason = "Evaluator requested tools instead of returning a decision."
                    return None
                data = json.loads(response.rendered_text())
            if not isinstance(data, dict) or data.get("worthy") is not True:
                self.last_reason = str(data.get("reason", "The evaluator did not recommend a reusable skill.")) if isinstance(data, dict) else "Evaluator returned an invalid decision."
                return None
            decision = SkillDecision(
                skill_id=self._skill_id(data["skill_id"]), description=self._text(data["description"]), title=self._text(data["title"]),
                when_to_use=self._text(data["when_to_use"]), steps=self._texts(data["steps"]),
                verification=self._texts(data["verification"]), stop_conditions=self._texts(data["stop_conditions"]),
            )
            self.last_reason = "Evaluator recommended a reusable skill."
            return decision
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            self.last_reason = "Evaluator returned malformed or incomplete JSON."
            return None

    @staticmethod
    def _skill_id(value: object) -> str:
        """Validate an evaluator-proposed Agent Skills folder identifier."""
        if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", value):
            raise ValueError("Invalid skill id")
        return value

    @staticmethod
    def _text(value: object) -> str:
        """Require one non-empty textual field from an evaluator response."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Expected text")
        return value.strip()

    @classmethod
    def _texts(cls, value: object) -> tuple[str, ...]:
        """Require a non-empty list of textual evaluator fields."""
        if not isinstance(value, list) or not value:
            raise ValueError("Expected non-empty list")
        return tuple(cls._text(item) for item in value)


@dataclass(frozen=True)
class SkillDraft:
    decision: SkillDecision
    source_session_ids: tuple[str, ...]

    @property
    def id(self) -> str:
        """Return the skill identifier used for draft and active folder names."""
        return self.decision.skill_id

    def markdown(self) -> str:
        """Render this decision as a frontmatter-compliant reviewable ``SKILL.md`` file."""
        bullets = lambda title, items: f"## {title}\n" + "\n".join(f"- {item}" for item in items)
        return (f"---\nname: {self.decision.skill_id}\n"
                f"description: {json.dumps(self.decision.description)}\n"
                "metadata:\n  generated_by: agent-harness-reference\n  source: session-derived\n---\n\n"
                f"# {self.decision.title}\n\n## When to use\n{self.decision.when_to_use}\n\n"
                f"{bullets('Procedure', self.decision.steps)}\n\n"
                f"{bullets('Verification', self.decision.verification)}\n\n"
                f"{bullets('Stop conditions', self.decision.stop_conditions)}\n\n"
                f"## Provenance\nDerived from successful sessions: {', '.join(self.source_session_ids)}.\n")


class SkillLearner:
    """Builds redacted evidence and writes only evaluator-approved drafts."""

    def __init__(self, project_dir: Path, minimum_occurrences: int = 2) -> None:
        """Configure draft and active-skill directories plus the recurrence threshold."""
        self._draft_dir = project_dir / "skills-draft"
        self._active_dir = project_dir / "skills"
        self._minimum_occurrences = minimum_occurrences

    def candidates(self, turns: list[CompletedTurn]) -> list[LearningArtifact]:
        """Group repeated successful tool workflows into evaluator-ready evidence artifacts."""
        groups: dict[tuple[str, ...], list[CompletedTurn]] = {}
        for turn in turns:
            sequence = tuple(event.name for event in turn.tool_trace if event.status == "ok")
            if turn.successful and sequence:
                groups.setdefault(sequence, []).append(turn)
        return [self._artifact(sequence, group) for sequence, group in groups.items()
                if len(group) >= self._minimum_occurrences]

    def write_draft(self, decision: SkillDecision, artifact: LearningArtifact) -> SkillDraft:
        """Write one evaluator-approved skill draft beneath ``skills-draft/``."""
        draft = SkillDraft(decision, artifact.session_ids)
        directory = self._draft_dir / draft.id
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "SKILL.md").write_text(draft.markdown(), encoding="utf-8")
        return draft

    def approve(self, skill_id: str) -> Path:
        """Copy a reviewed draft into the active ``skills/`` directory."""
        if not re.fullmatch(r"[a-z0-9-]+", skill_id):
            raise ValueError("Invalid skill id")
        draft = self._draft_dir / skill_id / "SKILL.md"
        if not draft.is_file():
            raise FileNotFoundError(f"Draft does not exist: {skill_id}")
        target = self._active_dir / skill_id / "SKILL.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(draft.read_text(encoding="utf-8"), encoding="utf-8")
        return target

    @staticmethod
    def _artifact(sequence: tuple[str, ...], turns: list[CompletedTurn]) -> LearningArtifact:
        """Create a redacted immutable evidence record from matching completed turns."""
        requests = tuple(_sanitize_text(turn.request) for turn in turns)
        answers = tuple(_sanitize_text(turn.final_answer) for turn in turns)
        trace = tuple({"tool": event.name, "arguments": _redact(event.arguments),
                       "result_summary": _sanitize_text(event.result_summary or "")} for turn in turns for event in turn.tool_trace
                      if event.status == "ok")
        return LearningArtifact(sequence, tuple(turn.id for turn in turns), requests, answers, trace)


class PostSessionImprover:
    """Post-session callback that asks an evaluator before writing any draft."""

    def __init__(self, learner: SkillLearner, evaluator: SkillEvaluator) -> None:
        """Connect a learner and evaluator for post-turn skill improvement."""
        self._learner, self._evaluator = learner, evaluator
        self._turns: list[CompletedTurn] = []
        self._evaluated: set[tuple[str, ...]] = set()
        self.drafts: list[SkillDraft] = []
        self.events: list[ImprovementEvent] = []

    def on_session_complete(self, turn: CompletedTurn) -> None:
        """Collect a completed turn and evaluate newly repeated workflows once."""
        if not turn.successful:
            self.events.append(ImprovementEvent("skipped", "Session did not complete successfully."))
            return
        self._turns.append(turn)
        candidates = self._learner.candidates(self._turns)
        if not candidates:
            self.events.append(ImprovementEvent("collecting_evidence", "Waiting for the same successful workflow to recur."))
        for artifact in candidates:
            if artifact.workflow_signature in self._evaluated:
                continue
            self._evaluated.add(artifact.workflow_signature)
            self.events.append(ImprovementEvent("evaluating", f"Evaluating repeated workflow: {' -> '.join(artifact.workflow_signature)}."))
            decision = self._evaluator.evaluate(artifact)
            if decision:
                draft = self._learner.write_draft(decision, artifact)
                self.drafts.append(draft)
                self.events.append(ImprovementEvent("draft_created", f"Created draft: {draft.id}."))
            else:
                reason = getattr(self._evaluator, "last_reason", "Evaluator did not recommend a reusable skill.")
                self.events.append(ImprovementEvent("rejected", str(reason)))


@dataclass(frozen=True)
class ImprovementEvent:
    status: str
    detail: str


def _redact(value: object) -> object:
    """Recursively mask sensitive key values and bound strings in learning evidence."""
    if isinstance(value, dict):
        return {key: "[REDACTED]" if re.search(r"token|secret|password|api[_-]?key", key, re.I)
                else _redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value[:500] if isinstance(value, str) else value


def _sanitize_text(value: str) -> str:
    """Mask common credential patterns and bound transcript text for evaluator input."""
    value = re.sub(r"(?i)(api[_-]?key|token|password|secret)\s*[:=]\s*\S+", r"\1=[REDACTED]", value)
    value = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[REDACTED_API_KEY]", value)
    return value[:500]
