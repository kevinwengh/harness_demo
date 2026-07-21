import unittest
from unittest import mock
from types import SimpleNamespace

from agent_harness.models import Message, TextBlock, ToolCall, ToolResult, ToolUseBlock
from agent_harness.providers import AnthropicModel, OpenAIModel


TOOLS = [{"name": "lookup", "description": "Lookup", "input_schema": {"type": "object"}}]


class ProviderAdapterTests(unittest.TestCase):
    def test_openai_adapter_normalizes_multiple_calls_and_results(self) -> None:
        first = SimpleNamespace(id="one", function=SimpleNamespace(name="lookup", arguments='{"q": "a"}'))
        second = SimpleNamespace(id="two", function=SimpleNamespace(name="lookup", arguments='{"q": "b"}'))
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[first, second]))])
        create = mock.Mock(return_value=response)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        result = OpenAIModel(client, "test").respond([Message("user", "find")], TOOLS)

        self.assertEqual(["one", "two"], [call.id for call in result.tool_calls])
        self.assertTrue(create.call_args.kwargs["parallel_tool_calls"])

    def test_openai_adapter_uses_json_schema_for_structured_calls(self) -> None:
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"worthy": false}'))])
        create = mock.Mock(return_value=response)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        result = OpenAIModel(client, "test").respond_json([Message("user", "judge")], {"name": "decision", "schema": {}})

        self.assertEqual({"worthy": False}, result)
        self.assertEqual("json_schema", create.call_args.kwargs["response_format"]["type"])

    def test_anthropic_adapter_normalizes_multiple_tool_use_blocks(self) -> None:
        blocks = [
            SimpleNamespace(type="tool_use", id="one", name="lookup", input={"q": "a"}),
            SimpleNamespace(type="tool_use", id="two", name="lookup", input={"q": "b"}),
        ]
        create = mock.Mock(return_value=SimpleNamespace(content=blocks))
        client = SimpleNamespace(messages=SimpleNamespace(create=create))

        result = AnthropicModel(client, "test").respond([Message("user", "find")], TOOLS)

        self.assertEqual(["one", "two"], [call.id for call in result.tool_calls])
        self.assertEqual(TOOLS, create.call_args.kwargs["tools"])

    def test_anthropic_adapter_batches_tool_results_as_one_user_message(self) -> None:
        messages = [
            Message("assistant", "", model_blocks=(ToolUseBlock(ToolCall("one", "lookup", {"q": "a"})),)),
            Message("tool", "", tool_results=(ToolResult("one", "lookup", True, value={"id": 1}),)),
        ]

        _, converted = AnthropicModel._messages(messages)

        self.assertEqual("user", converted[-1]["role"])
        self.assertEqual("one", converted[-1]["content"][0]["tool_use_id"])

    def test_anthropic_adapter_preserves_text_and_tool_block_order(self) -> None:
        blocks = [
            SimpleNamespace(type="text", text="First. "),
            SimpleNamespace(type="tool_use", id="one", name="lookup", input={"q": "a"}),
            SimpleNamespace(type="text", text="Then this."),
        ]
        client = SimpleNamespace(messages=SimpleNamespace(create=mock.Mock(return_value=SimpleNamespace(content=blocks))))

        result = AnthropicModel(client, "test").respond([Message("user", "find")], TOOLS)

        self.assertEqual((TextBlock("First. "), ToolUseBlock(ToolCall("one", "lookup", {"q": "a"})), TextBlock("Then this.")), result.blocks)
