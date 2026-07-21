from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml


_SKILL_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass(frozen=True)
class Skill:
    id: str
    description: str
    content: str
    score: int


class SkillStore:
    """Discovers valid active Agent Skills and retrieves their instruction bodies."""

    def __init__(self, project_dir: Path) -> None:
        """Point the store at the project's active ``skills/`` directory."""
        self._active_dir = project_dir / "skills"

    def retrieve(self, query: str, limit: int = 3) -> list[Skill]:
        """Rank active skills by discovery metadata, never by draft contents."""
        query_terms = self._terms(query)
        if not query_terms or not self._active_dir.is_dir():
            return []
        matches: list[Skill] = []
        for path in self._active_dir.glob("*/SKILL.md"):
            parsed = self._parse(path)
            if not parsed:
                continue
            skill_id, description, body = parsed
            score = len(query_terms & self._terms(f"{skill_id} {description}"))
            if score:
                matches.append(Skill(skill_id, description, body, score))
        return sorted(matches, key=lambda skill: (-skill.score, skill.id))[:limit]

    def catalog(self, limit: int = 20) -> list[Skill]:
        """Return valid active skills for metadata-only progressive disclosure."""
        if not self._active_dir.is_dir():
            return []
        skills = [parsed for path in self._active_dir.glob("*/SKILL.md") if (parsed := self._parse(path))]
        return [Skill(skill_id, description, body, 0) for skill_id, description, body in sorted(skills)[:limit]]

    def load(self, skill_ids: list[str]) -> list[Skill]:
        """Load only requested valid active skills, preserving the requested order."""
        available = {skill.id: skill for skill in self.catalog(limit=10_000)}
        return [available[skill_id] for skill_id in skill_ids if skill_id in available]

    @staticmethod
    def _parse(path: Path) -> tuple[str, str, str] | None:
        """Parse and validate one ``SKILL.md`` file, returning its metadata and body."""
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---\n"):
            return None
        end = text.find("\n---\n", 4)
        if end == -1:
            return None
        try:
            fields = yaml.safe_load(text[4:end])
        except yaml.YAMLError:
            return None
        if not isinstance(fields, dict):
            return None
        name, description = fields.get("name"), fields.get("description")
        if not name or not description or not _SKILL_NAME.fullmatch(name) or name != path.parent.name:
            return None
        if not isinstance(description, str) or not description.strip():
            return None
        return name, description, text[end + 5:].strip()

    @staticmethod
    def _terms(value: str) -> set[str]:
        """Normalize searchable alphanumeric terms for lightweight keyword ranking."""
        return {term.lower() for term in re.findall(r"[A-Za-z0-9_]{3,}", value)}
