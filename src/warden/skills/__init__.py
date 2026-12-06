"""warden.skills — procedural knowledge with progressive disclosure.

Distilled from the OpenClaw and Hermes skill systems (SA-13): a skill is a
SKILL.md document with frontmatter metadata and a markdown body. The loader
injects only a budget-capped catalog (names + descriptions) into context and
loads full bodies on demand — keeping the context window cheap.
"""
from warden.skills.loader import Skill, SkillLoader, parse_frontmatter

__all__ = ["Skill", "SkillLoader", "parse_frontmatter"]