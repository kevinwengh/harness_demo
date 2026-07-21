from __future__ import annotations

import argparse
from pathlib import Path
from uuid import uuid4

from .harness import Harness
from .improvement import LlmSkillEvaluator, PostSessionImprover, SkillLearner
from .memory import Memory, MemoryStore
from .models import Message, ModelResponse, Session, TextBlock, ToolCall, ToolUseBlock
from .policy import Policy
from .skills import SkillStore
from .tools import Tool, ToolRegistry


_DEMO_SKILLS = {
    "incident-evidence-summary": """---
name: incident-evidence-summary
description: Gather verified incident evidence before writing an incident summary.
---
# Incident evidence summary

## When to use

Use when a user asks for an incident summary, status update, root-cause note, or other
incident-facing communication.

## Procedure

1. Search the incident source before making factual claims.
2. Separate verified evidence from assumptions or missing information.
3. Write a concise summary that names the incident and its observed outcome.

## Verification

- Ensure each factual claim is supported by a returned tool result.

## Stop conditions

- If no incident record is found, say that the evidence is unavailable instead of inferring it.
""",
    "deployment-status-update": """---
name: deployment-status-update
description: Prepare concise, evidence-based updates about software deployments and rollbacks.
---
# Deployment status update

## When to use

Use when a user asks about a deployment, release, rollback, or its current status.

## Procedure

1. Search for the deployment or incident record using the deployment context from the request.
2. Report the verified deployment outcome and any documented rollback or impact.
3. Keep the update concise and clearly identify unknown details.

## Verification

- Confirm that the deployment outcome comes from a returned tool result or retrieved memory.

## Stop conditions

- Do not invent a deployment status when the available evidence does not identify one.
""",
}


class DemoModel:
    """Deterministic model adapter that demonstrates request -> tool -> answer."""

    def respond(self, messages: list[Message], tools: list[dict]) -> ModelResponse:
        """Deterministically emulate normal tool use and evaluator decisions for the offline demo."""
        del tools
        if "cautious workflow curator" in messages[0].content:
            return ModelResponse(blocks=(TextBlock(
                '{"worthy":true,"skill_id":"payment-incident-triage",'
                '"description":"Use for evidence-based summaries of payment deployment incidents.","title":"Payment incident triage",'
                '"when_to_use":"Use for payment deployment incidents that need an evidence-based summary.",'
                '"steps":["Search incident records for the deployment context.","Summarize verified findings."],'
                '"verification":["Confirm the incident record matches the deployment."],'
                '"stop_conditions":["Stop and ask for help when no matching incident is found."]}'
            ),))
        latest = messages[-1]
        if latest.role == "tool":
            result = latest.tool_results[0]
            context = "\n".join(message.content for message in messages if message.role == "system")
            memory_used = "Relevant local memory" in context
            skill_used = "Relevant active project skills" in context
            if result.ok:
                return ModelResponse(blocks=(TextBlock(
                    f"I found these incidents: {result.value}. "
                    f"Memory retrieved: {memory_used}; active skill retrieved: {skill_used}."
                ),))
            return ModelResponse(blocks=(TextBlock(f"I could not retrieve incidents: {result.error}"),))
        user_text = next(message.content for message in reversed(messages) if message.role == "user")
        return ModelResponse(blocks=(ToolUseBlock(ToolCall(str(uuid4()), "search_incidents", {"query": user_text})),))


def bootstrap(project_dir: Path) -> tuple[MemoryStore, ToolRegistry]:
    """Create an idempotent demo project with memory, a read-only tool, and two active skills.

    Existing skill files are deliberately preserved, making it safe to rerun either demo after
    experimenting with their instructions. The bundled skills give progressive disclosure a
    useful initial catalog and let eager disclosure demonstrate query-based skill retrieval.
    """
    project_dir.mkdir(parents=True, exist_ok=True)
    database = project_dir / "memory.db"
    is_new_project = not database.exists()
    memory = MemoryStore(database)
    if is_new_project:
        memory.add(Memory("semantic", "Incident updates should be concise and evidence-based."))
        memory.add(Memory("episodic", "A payment deployment was rolled back after elevated 5xx errors."))

    for skill_id, content in _DEMO_SKILLS.items():
        path = project_dir / "skills" / skill_id / "SKILL.md"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

    registry = ToolRegistry()
    registry.register(
        Tool(
            name="search_incidents",
            description="Search incident records by keywords.",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            invoke=lambda arguments: [
                {"id": "INC-42", "summary": "Payment deployment rollback", "query": arguments["query"]}
            ],
        )
    )
    return memory, registry


def main() -> None:
    """Run the offline end-to-end demonstration from bootstrap through skill retrieval."""
    parser = argparse.ArgumentParser(description="Run the complete local agent-harness demonstration.")
    parser.add_argument("--project-dir", type=Path, default=Path("demo-runtime"))
    args = parser.parse_args()
    project_dir = args.project_dir
    memory, registry = bootstrap(project_dir)
    learner = SkillLearner(project_dir)
    model = DemoModel()
    improver = PostSessionImprover(learner, LlmSkillEvaluator(model))
    harness = Harness(
        model, memory, registry, Policy(), skills=SkillStore(project_dir),
        on_session_complete=improver.on_session_complete,
    )

    request = "Summarize the last payment deployment incident for this project."
    print("\n1. Two sessions: memory retrieval -> tool call -> post-session improvement")
    for number in range(1, 3):
        print(f"\nSession {number}: {harness.run(request, Session(user_id='demo'))}")

    if not improver.drafts:
        raise RuntimeError("Expected a skill draft after two matching successful sessions")
    draft = improver.drafts[0]
    draft_path = project_dir / "skills-draft" / draft.id / "SKILL.md"
    print(f"\n2. New draft created: {draft_path}")
    active_path = learner.approve(draft.id)
    print(f"3. Draft approved into active skills: {active_path}")

    print("\n4. A later session retrieves the newly active skill before its tool call")
    print(harness.run("Find incidents for the payment deployment.", Session(user_id="demo")))
    memory.close()


if __name__ == "__main__":
    main()
