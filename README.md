# Agent Harness Reference

A runnable Python implementation of the architecture described in the accompanying article. It demonstrates:

- a bounded model/tool loop;
- local SQLite + FTS5 memory with a retrieval gate;
- one validated, policy-controlled tool registry;
- structured tool results and per-session audit traces; and
- post-session extraction of reviewable project skill drafts and gated retrieval of active skills.

It is intentionally provider-agnostic, with optional adapters for OpenAI Chat Completions and Anthropic Messages. Both normalize provider responses into a list of tool calls. `DemoModel` exists only to make the complete loop executable without credentials or network access.

Internally, model output is represented as an ordered stream of `TextBlock` and `ToolUseBlock` values. This preserves Anthropic content-block order instead of flattening multiple text blocks into one string. The harness renders text into a final string only when no more tool calls are requested.

## Run

Requires Python 3.11 or newer.

```bash
python -m pip install .
python -m agent_harness.demo
python -m unittest discover -s tests -v
```

Run the commands from this directory. The demo bootstraps a local project under `./demo-runtime/` (or `--project-dir <path>`). It seeds local memory, the `search_incidents` read-only tool, and these two approved, active example skills:

- `incident-evidence-summary` — collect tool-backed evidence before communicating an incident.
- `deployment-status-update` — report a deployment or rollback concisely and distinguish unknowns.

The bootstrap is idempotent: it creates a skill only when that `SKILL.md` does not already exist, so your local edits are preserved. The demo then demonstrates the full lifecycle:

1. retrieves relevant local memory;
2. makes a read-only tool call;
3. observes two matching successful sessions and creates `skills-draft/payment-incident-triage/SKILL.md`;
4. approves that draft into `skills/payment-incident-triage/SKILL.md`; and
5. retrieves the newly active skill in a later session.

The demo project directory is ignored by Git.

## Use a model provider

The core package uses PyYAML to parse standard skill frontmatter but has no model-provider dependency. Install exactly the adapter you need:

```bash
pip install '.[openai]'
# or
pip install '.[anthropic]'
```

Both adapters implement the same `Model` protocol and can be passed to `Harness` unchanged. Set the provider's API-key environment variable before running your application; never put a key in source code or a committed configuration file.

### OpenAI

```bash
export OPENAI_API_KEY='...'
```

```python
from openai import OpenAI

from agent_harness.providers import OpenAIModel

model = OpenAIModel(
    client=OpenAI(),
    model="your-openai-model",
)
```

The OpenAI adapter uses Chat Completions and enables parallel tool calls. It normalizes every returned function call into the harness's `ToolCall` list.

### Anthropic

```bash
export ANTHROPIC_API_KEY='...'
```

```python
from anthropic import Anthropic

from agent_harness.providers import AnthropicModel

model = AnthropicModel(
    client=Anthropic(),
    model="your-anthropic-model",
    max_tokens=1024,
)
```

The Anthropic adapter uses the Messages API and preserves its ordered `text` and `tool_use` content blocks. Tool-use blocks are also exposed through the shared `ToolCall` list for execution.

### Wire either adapter into the harness

The remaining setup is provider-independent:

```python
from pathlib import Path

from agent_harness import Harness, MemoryStore, Policy, SkillStore, ToolRegistry

project_dir = Path("runtime")
memory = MemoryStore(project_dir / "memory.db")
registry = ToolRegistry()
# Register application tools here.
harness = Harness(
    model=model,
    memory=memory,
    registry=registry,
    policy=Policy(),
    skills=SkillStore(project_dir),
)
```

The harness batches all tool results back to the model. It may execute multiple read-only calls concurrently; write-capable calls stay sequential and require an explicit approval token.

### Skill disclosure modes

`HarnessConfig(skill_disclosure_mode="eager")` is the default: the local store ranks active skills from the user query and injects their instruction bodies before the first model call.

Set `skill_disclosure_mode="progressive"` to use a two-step pattern instead. The first request contains only active skill names and descriptions plus a `select_active_skills` tool. When the model calls that tool with catalog IDs, the harness validates the IDs, injects only those selected instruction bodies, and asks the model to continue.

```python
from agent_harness.harness import HarnessConfig

config = HarnessConfig(skill_disclosure_mode="progressive")
harness = Harness(model, memory, registry, Policy(), config=config, skills=SkillStore(project_dir))
```

## Project skill convention

Active skills live in `skills/<skill-id>/SKILL.md`. Each file starts with standard YAML frontmatter containing a `name` that matches `<skill-id>` and a specific `description` explaining what it does and when it applies. `SkillStore` validates those fields, uses the name and description for retrieval, then injects only the Markdown instruction body into the next turn's context.

Post-session learning writes generated candidates to `skills-draft/<skill-id>/SKILL.md`. Drafts are deliberately excluded from runtime retrieval. Calling `SkillLearner.approve(skill_id)` copies a reviewed draft to `skills/<skill-id>/SKILL.md`, where it becomes active.

Before writing a draft, `PostSessionImprover` sends a redacted, bounded artifact from repeated successful sessions to `LlmSkillEvaluator`. The artifact includes the user requests, final answers, successful tool names and arguments, and bounded result summaries. With the OpenAI adapter, the evaluation uses Structured Outputs; the evaluator can reject a one-off workflow, and only a schema-valid `worthy: true` proposal with procedure, verification, and stop conditions becomes a draft.

## Safety model

Tools declare an impact level. Read tools execute after schema validation; write tools require an explicit approval token passed to `Harness.run`. Generated skills are always written under `skills-draft/`. A caller must explicitly approve a draft before it is copied into the active `skills/` directory.

The reference does not send transcripts, memory, or tool input anywhere. A production model adapter must redact data and apply its organization’s security and retention rules before making a provider request.

## End-to-end OpenAI example

Run [openai_demo.py](openai_demo.py), which contains the maintained end-to-end setup for `gpt-5.4-nano`, local memory, tools, active skills, and LLM-gated skill drafting. It reads the API key only from the environment.

On its first run, it bootstraps `./openai_demo/` with the same two active demo skills listed above. This makes `--skill-disclosure progressive` immediately usable: the model receives the two skill names and descriptions, and can call `select_active_skills` to load either instruction body.

```bash
pip install '.[openai]'
export OPENAI_API_KEY='your-key-here'

# Run one local-memory-and-tool-backed question.
python openai_demo.py

# Run two matching sessions to create a reviewable skill draft.
python openai_demo.py --repeat 2

# Print the full request payload and raw provider response for debugging.
VERBOSE=1 python openai_demo.py --repeat 2

# Try metadata-first progressive skill disclosure.
python openai_demo.py --skill-disclosure progressive
```

`--repeat 2` makes two normal model calls plus one LLM evaluation call for the skill-worthiness decision.
The script prints `[improvement:...]` events after each session, so a rejected candidate is visible rather than looking like the improvement cycle was skipped.
`VERBOSE=1` enables provider tracing for both adapters. It can print user messages, retrieved memory, active skills, tool arguments, and tool results, so use it only in a trusted local environment and never paste that output into an untrusted system.
