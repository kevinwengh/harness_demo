from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent_harness.improvement import PostSessionImprover, SkillDecision, SkillLearner
from agent_harness.models import CompletedTurn, ToolEvent


class ApprovingEvaluator:
    def __init__(self) -> None:
        self.artifacts = []

    def evaluate(self, artifact):
        self.artifacts.append(artifact)
        return SkillDecision(
            skill_id="incident-triage", description="Use for repeated incident summaries.", title="Incident triage",
            when_to_use="Use for repeated incident summaries.",
            steps=("Search incident records.", "Summarize verified evidence."),
            verification=("Confirm the record matches the incident.",),
            stop_conditions=("Stop when no matching incident is found.",),
        )


class RejectingEvaluator:
    def evaluate(self, artifact):
        del artifact
        return None


def successful_turn(number: int) -> CompletedTurn:
    return CompletedTurn(
        id=f"turn-{number}", session_id="u-1", request="Summarize the payment deployment incident.",
        final_answer="The incident was verified.",
        tool_trace=(ToolEvent("search_incidents", {"query": "payment", "api_key": "secret"}, "ok", "one incident found"),),
        successful=True,
    )


class ImprovementTests(unittest.TestCase):
    def test_repeated_sessions_create_detailed_draft_from_evaluator_decision(self) -> None:
        with TemporaryDirectory() as directory:
            evaluator = ApprovingEvaluator()
            improver = PostSessionImprover(SkillLearner(Path(directory)), evaluator)
            improver.on_session_complete(successful_turn(1))
            improver.on_session_complete(successful_turn(2))
            improver.on_session_complete(successful_turn(3))

            self.assertEqual(1, len(improver.drafts))
            self.assertEqual(1, len(evaluator.artifacts))
            self.assertIn("draft_created", [event.status for event in improver.events])
            artifact = evaluator.artifacts[0]
            self.assertIn("Summarize the payment deployment incident.", artifact.requests)
            self.assertEqual("[REDACTED]", artifact.tool_trace[0]["arguments"]["api_key"])
            draft_path = Path(directory) / "skills-draft" / "incident-triage" / "SKILL.md"
            draft = draft_path.read_text(encoding="utf-8")
            self.assertIn("## Verification", draft)
            self.assertIn("## Stop conditions", draft)
            self.assertTrue(SkillLearner(Path(directory)).approve("incident-triage").is_file())

    def test_rejected_candidate_never_creates_a_draft(self) -> None:
        with TemporaryDirectory() as directory:
            improver = PostSessionImprover(SkillLearner(Path(directory)), RejectingEvaluator())
            improver.on_session_complete(successful_turn(1))
            improver.on_session_complete(successful_turn(2))

            self.assertEqual([], improver.drafts)
            self.assertFalse((Path(directory) / "skills-draft").exists())
            self.assertEqual("rejected", improver.events[-1].status)
