"""Tests for warden.skills: frontmatter, discovery, catalog, match, load."""
import pytest

from warden.skills.loader import SkillLoader, parse_frontmatter

SAMPLE = """---
name: deploy-service
description: Deploy a service to production with rollback plan
triggers:
  - deploy
  - rollout
  - production
---

# Deploy Service

Step 1: run the gate suite.
Step 2: push behind approval.
"""


def _write_skill(directory, name, text=SAMPLE):
    d = directory / name
    d.mkdir(parents=True, exist_ok=True)
    p = d / "SKILL.md"
    p.write_text(text, encoding="utf-8")
    return p


class TestFrontmatter:
    def test_parses_scalars_and_lists(self):
        meta, body = parse_frontmatter(SAMPLE)
        assert meta["name"] == "deploy-service"
        assert meta["description"].startswith("Deploy a service")
        assert meta["triggers"] == ["deploy", "rollout", "production"]
        assert body.strip().startswith("# Deploy Service")  # loader strips; parser keeps raw

    def test_no_frontmatter_is_tolerated(self):
        meta, body = parse_frontmatter("# just content")
        assert meta == {}
        assert body == "# just content"

    def test_unterminated_frontmatter_is_tolerated(self):
        meta, body = parse_frontmatter("---\nname: x")
        assert meta == {}
        assert body == "---\nname: x"

    def test_scalar_triggers_stay_scalar_in_parser(self):
        # The parser yields whatever the frontmatter says; the loader
        # normalizes a scalar `triggers:` into a one-element list.
        text = "---\nname: x\ndescription: d\ntriggers: deploy\n---\nbody"
        meta, _ = parse_frontmatter(text)
        assert meta["triggers"] == "deploy"


class TestDiscovery:
    def test_discovers_skills(self, tmp_path):
        _write_skill(tmp_path, "deploy")
        loader = SkillLoader({"workspace": tmp_path})
        skills = loader.discover()
        assert len(skills) == 1
        assert skills[0].name == "deploy-service"
        assert skills[0].source == "workspace"

    def test_missing_directory_is_skipped(self, tmp_path):
        loader = SkillLoader({"workspace": tmp_path / "nope"})
        assert loader.discover() == []

    def test_earlier_tier_shadows_later(self, tmp_path):
        ws, shared = tmp_path / "ws", tmp_path / "shared"
        _write_skill(ws, "deploy", SAMPLE)
        shadowed = SAMPLE.replace(
            "description: Deploy a service to production with rollback plan",
            "description: SHADOWED description",
        )
        _write_skill(shared, "deploy", shadowed)
        loader = SkillLoader({"workspace": ws, "shared": shared})
        skills = loader.discover()
        assert len(skills) == 1
        assert skills[0].source == "workspace"
        assert "SHADOWED" not in skills[0].description

    def test_bad_file_fail_soft(self, tmp_path):
        _write_skill(tmp_path, "good")
        bad = tmp_path / "bad"
        bad.mkdir()
        (bad / "SKILL.md").write_bytes(b"\xff\xfe\x00bad")
        loader = SkillLoader({"workspace": tmp_path})
        skills = loader.discover()
        assert len(skills) == 1  # bad file skipped, good one loaded

    def test_name_falls_back_to_directory(self, tmp_path):
        text = "---\ndescription: no name field\n---\nbody"
        _write_skill(tmp_path, "fallback-name", text)
        loader = SkillLoader({"workspace": tmp_path})
        skills = loader.discover()
        assert skills[0].name == "fallback-name"


class TestCatalog:
    def test_catalog_has_names_and_descriptions_only(self, tmp_path):
        _write_skill(tmp_path, "deploy")
        loader = SkillLoader({"workspace": tmp_path})
        catalog = loader.catalog()
        assert "deploy-service" in catalog
        assert "Step 1" not in catalog  # body NOT injected (progressive disclosure)

    def test_catalog_budget_truncates(self, tmp_path):
        for i in range(50):
            text = SAMPLE.replace("name: deploy-service", f"name: skill-{i:03d}")
            _write_skill(tmp_path, f"s{i}", text)
        loader = SkillLoader({"workspace": tmp_path}, max_catalog_chars=300)
        catalog = loader.catalog()
        assert len(catalog) <= 320  # truncation marker allowance
        assert "more skills" in catalog


class TestMatch:
    def test_trigger_match_outranks_description(self, tmp_path):
        _write_skill(tmp_path, "deploy", SAMPLE)
        other = """---
name: db-backup
description: deploy-adjacent backup routine that mentions deploy in passing
triggers:
  - backup
---

Body about backups.
"""
        _write_skill(tmp_path, "backup", other)
        loader = SkillLoader({"workspace": tmp_path})
        matches = loader.match("deploy the service")
        assert matches[0].name == "deploy-service"

    def test_no_match_returns_empty(self, tmp_path):
        _write_skill(tmp_path, "deploy", SAMPLE)
        loader = SkillLoader({"workspace": tmp_path})
        assert loader.match("quantum cryptography") == []

    def test_empty_query_returns_empty(self, tmp_path):
        _write_skill(tmp_path, "deploy", SAMPLE)
        loader = SkillLoader({"workspace": tmp_path})
        assert loader.match("") == []

    def test_limit_respected(self, tmp_path):
        for i in range(10):
            text = SAMPLE.replace("name: deploy-service", f"name: skill-{i}")
            text = text.replace("triggers:\n  - deploy", "triggers:\n  - deploy")
            _write_skill(tmp_path, f"s{i}", text)
        loader = SkillLoader({"workspace": tmp_path})
        matches = loader.match("deploy", limit=3)
        assert len(matches) <= 3


class TestLoad:
    def test_load_returns_body(self, tmp_path):
        _write_skill(tmp_path, "deploy", SAMPLE)
        loader = SkillLoader({"workspace": tmp_path})
        assert "Step 1" in loader.load("deploy-service")

    def test_load_unknown_raises(self, tmp_path):
        loader = SkillLoader({"workspace": tmp_path})
        with pytest.raises(KeyError):
            loader.load("nope")

    def test_load_budget_truncates(self, tmp_path):
        long_body = "# Big\n" + ("line\n" * 500)
        full = "---\nname: big\ndescription: d\ntriggers:\n  - x\n---\n" + long_body
        _write_skill(tmp_path, "big", full)
        loader = SkillLoader({"workspace": tmp_path}, max_skill_chars=200)
        content = loader.load("big")
        assert len(content) <= 200
        assert "[truncated]" in content