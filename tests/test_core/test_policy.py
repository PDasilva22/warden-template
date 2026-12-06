"""Tests for the policy engine: ordered rules, fail-closed, audit logging."""

import pytest

from warden.core.bus import EventBus
from warden.core.policy import Action, PolicyEngine, PolicyError, PolicyRule


class TestRuleEvaluation:
    def test_first_match_wins(self):
        engine = PolicyEngine(default_action=Action.DENY)
        engine.add_rule(PolicyRule(condition="action == 'read'", action=Action.ALLOW, name="allow-read"))
        engine.add_rule(PolicyRule(condition="action == 'write'", action=Action.DENY, name="deny-write"))
        d = engine.evaluate("read", {})
        assert d.action == Action.ALLOW
        assert d.rule_name == "allow-read"

    def test_default_action_when_no_match(self):
        engine = PolicyEngine(default_action=Action.DENY)
        engine.add_rule(PolicyRule(condition="action == 'read'", action=Action.ALLOW))
        d = engine.evaluate("unknown", {})
        assert d.action == Action.DENY
        assert d.rule_name == "<default>"

    def test_default_allow_configurable(self):
        engine = PolicyEngine(default_action=Action.ALLOW)
        d = engine.evaluate("anything", {})
        assert d.action == Action.ALLOW

    def test_context_available_in_condition(self):
        engine = PolicyEngine(default_action=Action.DENY)
        engine.add_rule(PolicyRule(
            condition="context.get('risk') == 'low'",
            action=Action.ALLOW,
            name="low-risk",
        ))
        assert engine.evaluate("x", {"risk": "low"}).action == Action.ALLOW
        assert engine.evaluate("x", {"risk": "high"}).action == Action.DENY


class TestFailClosed:
    def test_broken_condition_denies(self):
        engine = PolicyEngine(default_action=Action.ALLOW)
        engine.add_rule(PolicyRule(condition="undefined_name > 5", action=Action.ALLOW))
        d = engine.evaluate("x", {})
        assert d.action == Action.DENY  # fail-closed, not ALLOW

    def test_non_bool_condition_denies(self):
        engine = PolicyEngine(default_action=Action.ALLOW)
        engine.add_rule(PolicyRule(condition="'string'", action=Action.ALLOW))
        d = engine.evaluate("x", {})
        assert d.action == Action.DENY

    def test_empty_rule_rejected(self):
        with pytest.raises(PolicyError):
            PolicyRule(condition="", action=Action.ALLOW)

    def test_require_approval_needs_approvers(self):
        with pytest.raises(PolicyError):
            PolicyRule(condition="True", action=Action.REQUIRE_APPROVAL, approvers=[])


class TestBoundedEvaluation:
    def test_no_file_access(self):
        engine = PolicyEngine(default_action=Action.DENY)
        engine.add_rule(PolicyRule(condition="open('/etc/passwd')", action=Action.ALLOW))
        d = engine.evaluate("x", {})
        assert d.action == Action.DENY  # open is not in safe builtins

    def test_safe_builtins_available(self):
        engine = PolicyEngine(default_action=Action.DENY)
        engine.add_rule(PolicyRule(condition="len(context.get('items', [])) > 2", action=Action.ALLOW))
        assert engine.evaluate("x", {"items": [1, 2, 3]}).action == Action.ALLOW
        assert engine.evaluate("x", {"items": [1]}).action == Action.DENY


class TestAuditLogging:
    def test_decision_logged_to_bus(self, tmp_path):
        bus = EventBus(run_id="r", path=tmp_path / "events.jsonl")
        engine = PolicyEngine(default_action=Action.DENY)
        engine.attach_bus(bus)
        engine.add_rule(PolicyRule(condition="action == 'read'", action=Action.ALLOW, name="allow-read"))
        engine.evaluate("read", {})
        decisions = bus.events("policy.decision")
        assert len(decisions) == 1
        assert decisions[0].payload["decision"] == "ALLOW"
        assert decisions[0].payload["rule"] == "allow-read"

    def test_require_approval_returns_approvers(self):
        engine = PolicyEngine(default_action=Action.DENY)
        engine.add_rule(PolicyRule(
            condition="action == 'delete'",
            action=Action.REQUIRE_APPROVAL,
            approvers=["alice", "bob"],
            name="delete-needs-approval",
        ))
        d = engine.evaluate("delete", {})
        assert d.action == Action.REQUIRE_APPROVAL
        assert d.approvers == ["alice", "bob"]