from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent_harness.harness import Harness, HarnessConfig
from agent_harness.memory import Memory, MemoryStore
from agent_harness.models import Message, ModelResponse, Session, TextBlock, ToolCall, ToolUseBlock
from agent_harness.policy import Policy
from agent_harness.skills import SkillStore
from agent_harness.tools import Tool, ToolRegistry


class ToolThenTextModel:
    def respond(self, messages: list[Message], tools: list[dict]) -> ModelResponse:
        del tools
        if messages[-1].role == "tool":
            return ModelResponse(blocks=(TextBlock("Done with the verified result."),))
        return ModelResponse(blocks=(ToolUseBlock(ToolCall("call-1", "lookup", {"query": "release"})),))


class HarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.memory = MemoryStore(Path(self.temp_dir.name) / "memory.db")
        self.registry = ToolRegistry()
        self.registry.register(
            Tool("lookup", "Look up a record", {"properties": {"query": {"type": "string"}}, "required": ["query"]}, lambda args: args["query"], parallel_safe=True)
        )

    def tearDown(self) -> None:
        self.memory.close()
        self.temp_dir.cleanup()

    def test_loop_returns_text_after_a_tool_result(self) -> None:
        session = Session(user_id="u-1")
        result = Harness(ToolThenTextModel(), self.memory, self.registry, Policy()).run("Find release", session)

        self.assertEqual("Done with the verified result.", result)
        self.assertTrue(session.successful)
        self.assertEqual(["lookup"], [event.name for event in session.tool_trace])

    def test_write_tool_requires_explicit_approval(self) -> None:
        registry = ToolRegistry()
        registry.register(
            Tool("change", "Change a record", {"properties": {}, "required": []}, lambda _: "changed", impact="write")
        )

        class WriteModel:
            def respond(self, messages: list[Message], tools: list[dict]) -> ModelResponse:
                del tools
                if messages[-1].role == "tool":
                    return ModelResponse(blocks=(TextBlock(messages[-1].tool_results[0].error or ""),))
                return ModelResponse(blocks=(ToolUseBlock(ToolCall("approval-needed", "change", {})),))

        result = Harness(WriteModel(), self.memory, registry, Policy()).run("Change it", Session(user_id="u-1"))
        self.assertIn("Approval is required", result)

    def test_memory_search_is_local_and_ranked(self) -> None:
        self.memory.add(Memory("episodic", "The release rollback happened on Tuesday."))
        self.assertEqual(1, len(self.memory.search("release rollback")))

    def test_memory_search_treats_fts_operators_as_literal_user_text(self) -> None:
        self.memory.add(Memory("semantic", "OR is a valid text value."))
        self.assertEqual(1, len(self.memory.search("OR")))
        self.assertEqual(1, len(self.memory.search("release OR")))

    def test_only_active_relevant_skills_are_added_to_context(self) -> None:
        project_dir = Path(self.temp_dir.name)
        active_skill = project_dir / "skills" / "incident-triage" / "SKILL.md"
        active_skill.parent.mkdir(parents=True)
        active_skill.write_text(
            "---\nname: incident-triage\ndescription: \"Use for incident triage and updates.\"\n---\n"
            "# Incident triage\nSearch incidents before drafting an update.", encoding="utf-8"
        )
        draft_skill = project_dir / "skills-draft" / "ignore-me" / "SKILL.md"
        draft_skill.parent.mkdir(parents=True)
        draft_skill.write_text("# Secret draft\nNever load this draft.", encoding="utf-8")

        class CapturingModel:
            def __init__(self) -> None:
                self.messages: list[Message] = []

            def respond(self, messages: list[Message], tools: list[dict]) -> ModelResponse:
                del tools
                self.messages = messages
                return ModelResponse(blocks=(TextBlock("done"),))

        model = CapturingModel()
        Harness(model, self.memory, self.registry, Policy(), skills=SkillStore(project_dir)).run(
            "Please triage this incident", Session(user_id="u-1")
        )
        context = "\n".join(message.content for message in model.messages)
        self.assertIn("Incident triage", context)
        self.assertNotIn("Secret draft", context)

    def test_skill_store_supports_folded_yaml_descriptions(self) -> None:
        project_dir = Path(self.temp_dir.name)
        skill = project_dir / "skills" / "release-summary" / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(
            "---\nname: release-summary\ndescription: >\n  Prepare concise release summaries\n  when users ask about deployments.\n---\n"
            "# Release summary\nUse verified deployment evidence.", encoding="utf-8"
        )
        self.assertEqual(["release-summary"], [item.id for item in SkillStore(project_dir).retrieve("deployment summary")])

    def test_progressive_skill_disclosure_loads_body_only_after_model_selection(self) -> None:
        project_dir = Path(self.temp_dir.name)
        skill = project_dir / "skills" / "incident-triage" / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(
            "---\nname: incident-triage\ndescription: \"Use for incident triage.\"\n---\n"
            "# Incident triage\nPRIVATE_SKILL_INSTRUCTIONS", encoding="utf-8"
        )

        case = self

        class SelectingModel:
            def __init__(self) -> None:
                self.calls = 0

            def respond(self, messages: list[Message], tools: list[dict]) -> ModelResponse:
                self.calls += 1
                context = "\n".join(message.content for message in messages)
                if self.calls == 1:
                    case.assertNotIn("PRIVATE_SKILL_INSTRUCTIONS", context)
                    case.assertTrue(any(tool["name"] == "select_active_skills" for tool in tools))
                    return ModelResponse(blocks=(ToolUseBlock(ToolCall("select", "select_active_skills", {"skill_ids": ["incident-triage"]})),))
                case.assertIn("PRIVATE_SKILL_INSTRUCTIONS", context)
                case.assertFalse(any(tool["name"] == "select_active_skills" for tool in tools))
                return ModelResponse(blocks=(TextBlock("done"),))

        model = SelectingModel()
        result = Harness(
            model, self.memory, self.registry, Policy(),
            config=HarnessConfig(skill_disclosure_mode="progressive"), skills=SkillStore(project_dir),
        ).run("Please triage an incident", Session(user_id="u-1"))
        self.assertEqual("done", result)

    def test_multiple_read_tools_are_returned_to_the_model_together(self) -> None:
        self.registry.register(
            Tool("second_lookup", "Look up another record", {"properties": {}, "required": []}, lambda _: "second", parallel_safe=True)
        )

        class TwoCallModel:
            def respond(self, messages: list[Message], tools: list[dict]) -> ModelResponse:
                del tools
                if messages[-1].role == "tool":
                    return ModelResponse(blocks=(TextBlock(str(len(messages[-1].tool_results))),))
                return ModelResponse(blocks=(
                    ToolUseBlock(ToolCall("first", "lookup", {"query": "release"})),
                    ToolUseBlock(ToolCall("second", "second_lookup", {})),
                ))

        result = Harness(TwoCallModel(), self.memory, self.registry, Policy()).run("Find both", Session(user_id="u-1"))
        self.assertEqual("2", result)

    def test_completion_callback_receives_immutable_per_turn_records(self) -> None:
        class FinalModel:
            def respond(self, messages: list[Message], tools: list[dict]) -> ModelResponse:
                del messages, tools
                return ModelResponse(blocks=(TextBlock("done"),))

        turns = []
        harness = Harness(FinalModel(), self.memory, self.registry, Policy(), on_session_complete=turns.append)
        session = Session(user_id="u-1")
        harness.run("first request", session)
        harness.run("second request", session)

        self.assertEqual(["first request", "second request"], [turn.request for turn in turns])
        self.assertNotEqual(turns[0].id, turns[1].id)

    def test_learning_trace_redacts_nested_tool_output(self) -> None:
        registry = ToolRegistry()
        registry.register(Tool("lookup", "Lookup", {"properties": {}, "required": []}, lambda _: {"api_key": "secret-value"}))

        class ToolModel:
            def respond(self, messages: list[Message], tools: list[dict]) -> ModelResponse:
                del tools
                if messages[-1].role == "tool":
                    return ModelResponse(blocks=(TextBlock("done"),))
                return ModelResponse(blocks=(ToolUseBlock(ToolCall("call", "lookup", {})),))

        turns = []
        Harness(ToolModel(), self.memory, registry, Policy(), on_session_complete=turns.append).run("lookup", Session(user_id="u-1"))
        self.assertNotIn("secret-value", turns[0].tool_trace[0].result_summary or "")
