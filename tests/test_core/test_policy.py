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

    @pytest.mark.parametrize("condition", [
        # Original escape: reached os.getcwd() through the subclass graph.
        "len([c for c in ().__class__.__base__.__subclasses__() "
        "if c.__name__=='_wrap_close'][0].__init__.__globals__['getcwd']())>0",
        "().__class__ is not None",
        "True or ().__class__",  # rejected even though short-circuited
        "context.__class__ is not None",
        "context.get.__self__ is not None",
        "context['f'].__globals__ is not None",
        "context.get('f').__globals__ is not None",
        "len.__self__ is not None",
        "str.__base__ is not None",
        "'{0.__class__}'.format(action) != ''",
        "f'{action.__class__}' != ''",
        "f'{action}' != ''",
        "'%s' % action != ''",
        "len([x for x in (1, 2)]) == 2",
        "len({x for x in (1, 2)}) == 2",
        "len({x: x for x in (1, 2)}) == 2",
        "max(x for x in (1, 2)) == 2",
        "(lambda: True)()",
        "(x := True)",
        "context['f']()",
        "context.get('f')()",
        "context.pop('f') is not None",
        "action.get('x') is None",
        "len is not None",
        "min(1, 2, key=context['f']) == 1",
        "max(*[1, 2]) == 2",
        "len({**context}) > 0",
        "__import__('os') is not None",
        "__builtins__ is not None",
        "True if action else False",
        "b'a' != action",
        "import os",
        "True; True",
    ])
    def test_escape_attempts_deny(self, condition):
        called = []
        engine = PolicyEngine(default_action=Action.ALLOW)
        engine.add_rule(PolicyRule(condition=condition, action=Action.ALLOW))
        d = engine.evaluate("x", {"f": lambda *a: called.append(a) or True})
        assert d.action == Action.DENY
        assert "policy_error" in d.context
        assert called == []

    @pytest.mark.parametrize("condition", [
        "9 ** 9 ** 9 > 0",
        "1 << 10 ** 10 > 0",
        "len('a' * 10000000000) > 0",
        "len([0] * 10000000000) > 0",
        "len('%10000000000d' % 1) > 0",
        "context['big'] * context['big'] > 0",
        "len(" + "str([" * 30 + "'\\\\'" + "])" * 30 + ") > 0",
        "(" * 900 + "True" + ")" * 900,
        "-" * 1900 + "1 < 0",
        "True" + " or True" * 1000,
    ])
    def test_resource_exhaustion_denies(self, condition):
        engine = PolicyEngine(default_action=Action.ALLOW)
        engine.add_rule(PolicyRule(condition=condition, action=Action.ALLOW))
        d = engine.evaluate("x", {"big": 1 << 5000})
        assert d.action == Action.DENY
        assert "policy_error" in d.context

    @pytest.mark.parametrize("condition", [
        "True",
        "  action == 'read_file'  ",
        "action == 'read_file' and context['target'][:5] == 'repo/'",
        "action in ['read_file', 'call_llm']",
        "action not in ('deploy',) and not context.get('blocked', False)",
        "context.get('missing') is None",
        "context.get('meta', {}).get('owner') == 'alice'",
        "context['meta']['owner'] in {'alice', 'bob'}",
        "0 < context['cost'] <= 5",
        "context['cost'] * 2 + 1 < 10 and context['cost'] % 2 == 1",
        "context['cost'] - 5 == -2 and context['cost'] / 2 == 1.5",
        "min(1, context['cost']) == 1 and max([1, 2]) == 2 and abs(-1) == 1",
        "int('3') == 3 and float('1.5') == 1.5 and str(3) == '3' and bool(1)",
        "False or len(context['target']) > 2",
    ])
    def test_supported_syntax(self, condition):
        engine = PolicyEngine(default_action=Action.DENY)
        engine.add_rule(PolicyRule(condition=condition, action=Action.ALLOW))
        context = {"target": "repo/a.py", "cost": 3, "meta": {"owner": "alice"}}
        d = engine.evaluate("read_file", context)
        assert d.action == Action.ALLOW, d.context.get("policy_error")

    def test_boolean_operators_short_circuit(self):
        engine = PolicyEngine(default_action=Action.DENY)
        engine.add_rule(PolicyRule(
            condition="'n' in context and context['n'] > 1", action=Action.ALLOW, name="n",
        ))
        d = engine.evaluate("x", {})
        assert d.rule_name == "<default>"  # no KeyError from the right-hand side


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