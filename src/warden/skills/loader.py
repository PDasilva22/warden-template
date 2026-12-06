"""Skill discovery, matching and budget-capped loading.

Design notes (distilled patterns, original implementation):
- Progressive disclosure: `catalog()` returns names + one-line descriptions
  only; `load()` returns the full body when a trigger matches. This keeps
  the always-injected context small (research shows skills should stay ~1%
  of the window).
- Tiered discovery: directories are given in precedence order; an earlier
  tier shadows a later one on name collision (workspace > shared > bundled).
- Deterministic matching: token overlap with triggers (weight 2) and
  description (weight 1). No embeddings, no model calls, stable tie-breaks.
- Zero dependencies: the frontmatter parser is minimal by design (no PyYAML);
  it handles `key: value` scalars and `- item` lists, and tolerates malformed
  input by degrading to an empty metadata dict.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Skill:
    """A single procedural-knowledge document."""

    name: str
    description: str
    triggers: tuple[str, ...]
    path: str
    content: str
    source: str = "workspace"  # workspace | shared | bundled

    @property
    def tokens(self) -> frozenset[str]:
        """Lowercased words from triggers + description (match vocabulary)."""
        words: set[str] = set()
        for trigger in self.triggers:
            words.update(_tokenize(trigger))
        words.update(_tokenize(self.description))
        return frozenset(words)


def _tokenize(text: str) -> list[str]:
    """Split into words longer than 2 chars, lowercased, alphanumeric only."""
    return [w for w in re.split(r"[^a-z0-9_]+", text.lower()) if len(w) > 2]


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Split a SKILL.md into (frontmatter dict, body).

    Minimal parser: `key: value` scalars and `- item` lists. No nested
    structures; surrounding quotes are stripped. Missing or unterminated
    frontmatter yields an empty dict and the whole text as body — a skill
    still loads, it just lacks metadata (fail-soft, never crash discovery).
    """
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta: dict = {}
    current_list: str | None = None
    for line in parts[1].splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("- ") and current_list is not None:
            meta[current_list].append(stripped[2:].strip().strip("\"'"))
            continue
        if ":" in stripped:
            key, _, value = stripped.partition(":")
            key = key.strip().lower().replace("-", "_")
            value = value.strip()
            if value:
                meta[key] = value.strip("\"'")
                current_list = None
            else:
                meta[key] = []
                current_list = key
        # A line without ':' inside frontmatter is ignored (tolerant).
    return meta, parts[2]


class SkillLoader:
    """Discover, match and load skills from tiered directories.

    Tiers are given as {source_name: directory} in precedence order (first
    wins on collision). Only SKILL.md files are read; subdirectories of each
    tier are scanned recursively. A single unreadable file never breaks
    discovery (fail-soft skip).
    """

    def __init__(
        self,
        tiers: dict[str, Path | str],
        max_catalog_chars: int = 2000,
        max_skill_chars: int = 4000,
    ):
        self.tiers = {name: Path(p) for name, p in tiers.items()}
        self.max_catalog_chars = max_catalog_chars
        self.max_skill_chars = max_skill_chars
        self._skills: dict[str, Skill] = {}
        self._loaded = False

    def discover(self) -> list[Skill]:
        """Scan all tiers; earlier tiers shadow later ones on name collision."""
        skills: dict[str, Skill] = {}
        for source, directory in self.tiers.items():
            if not directory.exists():
                continue
            for path in sorted(directory.rglob("SKILL.md")):
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue  # fail-soft: one bad file never breaks discovery
                meta, body = parse_frontmatter(text)
                name = meta.get("name") or path.parent.name
                if name in skills:
                    continue  # shadowed by an earlier tier
                triggers = meta.get("triggers", [])
                if isinstance(triggers, str):
                    triggers = [triggers]
                skills[name] = Skill(
                    name=name,
                    description=meta.get("description", ""),
                    triggers=tuple(triggers),
                    path=str(path),
                    content=body.strip(),
                    source=source,
                )
        self._skills = skills
        self._loaded = True
        return list(skills.values())

    @property
    def skills(self) -> dict[str, Skill]:
        if not self._loaded:
            self.discover()
        return self._skills

    def catalog(self) -> str:
        """Progressive disclosure: name + description only, budget-capped.

        This is what gets injected into the agent's context. Full bodies are
        NOT included — loading one is an explicit choice via match()/load().
        Truncation keeps whole entries and marks how many were dropped.
        """
        lines = [f"- {name}: {skill.description}"
                 for name, skill in sorted(self.skills.items())]
        text = "\n".join(lines)
        if len(text) > self.max_catalog_chars:
            kept: list[str] = []
            size = 0
            for line in lines:
                if size + len(line) + 1 > self.max_catalog_chars - 20:
                    break
                kept.append(line)
                size += len(line) + 1
            text = "\n".join(kept) + f"\n- ... ({len(self.skills) - len(kept)} more skills)"
        return text

    def match(self, query: str, min_score: int = 1, limit: int = 5) -> list[Skill]:
        """Rank skills by token overlap with the query (triggers weigh double).

        Deterministic keyword matching — no embeddings, no model calls.
        Ties break alphabetically by name so results are stable.
        """
        query_tokens = set(_tokenize(query))
        if not query_tokens:
            return []
        scored: list[tuple[int, str, Skill]] = []
        for name, skill in self.skills.items():
            score = 0
            for token in query_tokens:
                trigger_words = {w for t in skill.triggers for w in _tokenize(t)}
                if token in trigger_words:
                    score += 2
                elif token in skill.tokens:
                    score += 1
            if score >= min_score:
                scored.append((score, name, skill))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [skill for _, _, skill in scored[:limit]]

    def load(self, name: str) -> str:
        """Full skill body, budget-capped with a truncation marker."""
        skill = self.skills.get(name)
        if skill is None:
            raise KeyError(f"unknown skill: {name!r}")
        content = skill.content
        if len(content) > self.max_skill_chars:
            content = content[: self.max_skill_chars - 20].rstrip() + "\n... [truncated]"
        return content