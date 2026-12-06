"""Policy engine: declarative policy with fail-closed enforcement.

Policy is DATA, not prompts. Rules are ordered; the first matching rule
decides. The default action is configurable but the safe default is DENY.
A broken condition is a PolicyError — it never silently allows.

Design (distilled from the ecosystem's policy pattern):
- Rules live in a bounded evaluation space (limited builtins), never
  arbitrary code.
- Every decision is logged to the event bus with a hash chain, making the
  governance trail tamper-evident.
- Fail-closed: if anything goes wrong during evaluation, the answer is DENY.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from warden.core.bus import EventBus


class Action(str, Enum):
    ALLOW = "ALLOW"
    DENY = "DENY"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"


class PolicyError(Exception):
    """Raised when policy evaluation fails. Fail-closed: never allows."""


# Bounded builtins available to rule conditions. No file/network/exec access.
_SAFE_BUILTINS = {
    "len": len,
    "min": min,
    "max": max,
    "abs": abs,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "in": lambda a, b: a in b,
}


@dataclass
class PolicyRule:
    """A single policy rule.

    condition: a Python expression evaluated against the action context.
    action: what to do when the condition matches.
    approvers: who approves when action is REQUIRE_APPROVAL.
    """

    condition: str
    action: Action
    approvers: list[str] = field(default_factory=list)
    name: str = ""

    def __post_init__(self) -> None:
        if not self.condition or not self.condition.strip():
            raise PolicyError("Policy rule requires a non-empty condition")
        if self.action == Action.REQUIRE_APPROVAL and not self.approvers:
            raise PolicyError("REQUIRE_APPROVAL rule requires at least one approver")


@dataclass
class PolicyDecision:
    """The outcome of evaluating a policy against an action."""

    action: Action
    rule_name: str
    approvers: list[str]
    context: dict[str, Any]


class PolicyEngine:
    """Evaluates ordered rules against proposed actions.

    Usage::

        engine = PolicyEngine(default_action=Action.DENY)
        engine.add_rule(PolicyRule(
            condition="context['tool'] == 'read_file'",
            action=Action.ALLOW,
            name="allow-reads",
        ))
        decision = engine.evaluate("read_file", {"tool": "read_file"})
    """

    def __init__(self, default_action: Action = Action.DENY):
        self.default_action = default_action
        self.rules: list[PolicyRule] = []
        self._bus: EventBus | None = None

    def attach_bus(self, bus: EventBus) -> None:
        """Attach an event bus so every decision is audited."""
        self._bus = bus

    def add_rule(self, rule: PolicyRule) -> None:
        """Append a rule. Order matters: first match wins."""
        self.rules.append(rule)

    def evaluate(self, action: str, context: dict[str, Any] | None = None) -> PolicyDecision:
        """Evaluate all rules in order; first match decides.

        Fail-closed: any exception during condition evaluation yields DENY.
        """
        context = context or {}
        decision = PolicyDecision(
            action=self.default_action,
            rule_name="<default>",
            approvers=[],
            context=context,
        )
        for rule in self.rules:
            try:
                matched = self._eval_condition(rule.condition, action, context)
            except Exception as exc:  # fail-closed: broken rule -> DENY
                decision = PolicyDecision(
                    action=Action.DENY,
                    rule_name=rule.name or "<broken-rule>",
                    approvers=[],
                    context={**context, "policy_error": str(exc)},
                )
                self._log(decision, action)
                return decision
            if matched:
                decision = PolicyDecision(
                    action=rule.action,
                    rule_name=rule.name or f"rule-{self.rules.index(rule)}",
                    approvers=list(rule.approvers),
                    context=context,
                )
                break
        self._log(decision, action)
        return decision

    def _eval_condition(self, condition: str, action: str, context: dict) -> bool:
        """Evaluate a rule condition in a bounded namespace.

        Available names: action (str), context (dict), plus _SAFE_BUILTINS.
        No file, network, exec, or import access.
        """
        namespace = {"action": action, "context": context, **_SAFE_BUILTINS}
        try:
            result = eval(condition, {"__builtins__": {}}, namespace)  # noqa: S307
        except Exception as exc:
            raise PolicyError(f"Condition evaluation failed: {exc}") from exc
        if not isinstance(result, bool):
            raise PolicyError(f"Condition must return bool, got {type(result).__name__}")
        return result

    def _log(self, decision: PolicyDecision, action: str) -> None:
        """Record the decision on the event bus (if attached)."""
        if self._bus is None:
            return
        self._bus.publish(
            actor="policy-engine",
            type="policy.decision",
            payload={
                "action": action,
                "decision": decision.action.value,
                "rule": decision.rule_name,
                "approvers": decision.approvers,
            },
        )