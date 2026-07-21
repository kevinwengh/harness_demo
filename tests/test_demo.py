from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent_harness.demo import bootstrap
from agent_harness.skills import SkillStore


class DemoBootstrapTests(unittest.TestCase):
    """Verify that the runnable demos create safe, usable local fixtures."""

    def test_bootstrap_creates_two_valid_active_demo_skills_without_overwriting_them(self) -> None:
        """Seed the two skill examples and preserve a local edit on later bootstraps."""
        with TemporaryDirectory() as directory:
            project_dir = Path(directory)
            memory, _ = bootstrap(project_dir)
            try:
                skills = SkillStore(project_dir).catalog()
                self.assertEqual(
                    ["deployment-status-update", "incident-evidence-summary"],
                    [skill.id for skill in skills],
                )
                skill_path = project_dir / "skills" / "incident-evidence-summary" / "SKILL.md"
                skill_path.write_text("local edit", encoding="utf-8")
            finally:
                memory.close()

            memory, _ = bootstrap(project_dir)
            try:
                self.assertEqual("local edit", skill_path.read_text(encoding="utf-8"))
            finally:
                memory.close()
