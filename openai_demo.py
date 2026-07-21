"""Run the local agent harness with OpenAI and the bundled demo memory and tool."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from agent_harness import Harness, Policy, Session, SkillStore
from agent_harness.harness import HarnessConfig
from agent_harness.demo import bootstrap
from agent_harness.improvement import LlmSkillEvaluator, PostSessionImprover, SkillLearner
from agent_harness.providers import OpenAIModel


DEFAULT_QUESTION = "Summarize the last payment deployment incident for this project. Use available tools to verify the evidence."


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the OpenAI-backed local demonstration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path("openai_demo"))
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--repeat", type=int, default=1, help="Run fresh matching sessions; use 2 to create a skill draft.")
    parser.add_argument("--skill-disclosure", choices=("eager", "progressive"), default="eager",
                        help="Inject matching skill bodies immediately or let the model select metadata-listed skills first.")
    return parser.parse_args()


def main() -> None:
    """Run configured OpenAI sessions and report their improvement lifecycle events."""
    args = parse_args()
    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1")
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required. Export it before running this script.")
    try:
        from openai import OpenAI
    except ImportError as error:
        raise SystemExit("Install the optional dependency first: pip install '.[openai]'") from error

    memory, registry = bootstrap(args.project_dir)
    learner = SkillLearner(args.project_dir)
    model = OpenAIModel(client=OpenAI(), model="gpt-5.4-nano")  # VERBOSE=1 prints provider payloads.
    improver = PostSessionImprover(learner, LlmSkillEvaluator(model))
    harness = Harness(
        model=model,
        memory=memory,
        registry=registry,
        policy=Policy(),
        config=HarnessConfig(skill_disclosure_mode=args.skill_disclosure),
        skills=SkillStore(args.project_dir),
        on_session_complete=improver.on_session_complete,
    )
    try:
        for number in range(1, args.repeat + 1):
            event_count = len(improver.events)
            answer = harness.run(args.question, Session(user_id="openai-demo-user"))
            print(f"\nSession {number}:\n{answer}")
            for event in improver.events[event_count:]:
                print(f"[improvement:{event.status}] {event.detail}")

        if improver.drafts:
            draft = improver.drafts[0]
            draft_path = args.project_dir / "skills-draft" / draft.id / "SKILL.md"
            print(f"\nCreated reviewable skill draft: {draft_path}")
            print(f"Review it, then run: SkillLearner(Path('{args.project_dir}')).approve('{draft.id}')")
        elif args.repeat == 1:
            print("\nRun again with --repeat 2 to create a skill draft from the repeated successful workflow.")
    finally:
        memory.close()


if __name__ == "__main__":
    main()
