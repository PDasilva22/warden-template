"""Policy engine: declarative policy with fail-closed enforcement.

Policy is DATA, not prompts. Rules are ordered; the first matching rule
decides. The default action is configurable but the safe default is DENY.
A broken condition is a PolicyError — it never silently allows.

Design (distilled from the ecosystem's policy pattern):
- Rule conditions are a small expression language, not Python code: they are
  parsed with ``ast``, checked against a node whitelist and interpreted here.
  ``eval`` is never used.
- Every decision is logged to the event bus with a hash chain, making the
  governance trail tamper-evident.
- Fail-closed: if anything goes wrong during evaluation, the answer is DENY.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping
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


def _safe_str(value: Any) -> str:
    """str() for non-container values.

    Nested str([...]) calls re-escape backslashes and quotes, so the output
    doubles at every level: a short condition could exhaust memory.
    """
    if isinstance(value, (list, tuple, set, dict)):
        raise PolicyError(f"str() of a {type(value).__name__} is not allowed")
    return str(value)


# Functions a rule condition may call. They are only reachable as direct calls.
_SAFE_BUILTINS: dict[str, Callable[..., Any]] = {
    "len": len,
    "min": min,
    "max": max,
    "abs": abs,
    "str": _safe_str,
    "int": int,
    "float": float,
    "bool": bool,
}

_NAMES = frozenset({"action", "context"})

_COMPARE_OPS: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}

# No **, << or >>: their results can be exponentially larger than the operands.
_ARITHMETIC_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.Not: operator.not_,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Nodes that need no check beyond their type. Name, Constant, Call and Dict are
# checked in _check_node; anything else (attributes, comprehensions, lambdas,
# f-strings, walrus, star-args...) is rejected.
_PLAIN_NODES: tuple[type[ast.AST], ...] = (
    ast.Expression,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.UnaryOp,
    ast.BinOp,
    ast.Compare,
    ast.Subscript,
    ast.Slice,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Load,
    *_COMPARE_OPS,
    *_ARITHMETIC_OPS,
    *_UNARY_OPS,
)

_MAX_CONDITION_LENGTH = 2000
_MAX_INT_BITS = 1024


def _is_get_call(node: ast.Call) -> bool:
    """True for ``<expr>.get(key)`` / ``<expr>.get(key, default)``."""
    return (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and len(node.args) in (1, 2)
    )


def _check_node(node: ast.AST) -> None:
    """Raise PolicyError unless this single node is whitelisted."""
    if isinstance(node, _PLAIN_NODES):
        return
    if isinstance(node, ast.Name):
        if node.id not in _NAMES:
            raise PolicyError(f"Name not allowed: {node.id}")
        return
    if isinstance(node, ast.Constant):
        if node.value is not None and not isinstance(node.value, (str, int, float)):
            raise PolicyError(f"Literal not allowed: {type(node.value).__name__}")
        return
    if isinstance(node, ast.Call):
        if node.keywords:
            raise PolicyError("Keyword arguments are not allowed")
        named = isinstance(node.func, ast.Name) and node.func.id in _SAFE_BUILTINS
        if not named and not _is_get_call(node):
            raise PolicyError("Call not allowed")
        return
    if isinstance(node, ast.Dict):
        if None in node.keys:
            raise PolicyError("Dict unpacking is not allowed")
        return
    raise PolicyError(f"Syntax not allowed: {type(node).__name__}")


def _parse_condition(condition: str) -> ast.expr:
    """Parse a condition and check the whole tree before anything is evaluated.

    Checking up front means a forbidden construct is rejected even when
    short-circuiting would have skipped it.
    """
    if len(condition) > _MAX_CONDITION_LENGTH:
        raise PolicyError(f"Condition longer than {_MAX_CONDITION_LENGTH} characters")
    tree = ast.parse(condition.strip(), mode="eval")
    pending: list[ast.AST] = [tree]
    while pending:
        node = pending.pop()
        _check_node(node)
        if isinstance(node, ast.Call):
            # The callee is not a value: only the object .get() is called on
            # is an expression of its own.
            if isinstance(node.func, ast.Attribute):
                pending.append(node.func.value)
            pending.extend(node.args)
        else:
            pending.extend(ast.iter_child_nodes(node))
    return tree.body


def _check_number(value: Any) -> None:
    """Restrict arithmetic to numbers of bounded size (no 'a' * 10**9)."""
    if not isinstance(value, (int, float)):
        raise PolicyError(f"Arithmetic on {type(value).__name__} is not allowed")
    if isinstance(value, int) and value.bit_length() > _MAX_INT_BITS:
        raise PolicyError("Integer too large for arithmetic")


def _eval_node(node: ast.AST, names: dict[str, Any]) -> Any:
    """Interpret a node already accepted by _parse_condition."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.BoolOp):
        stop_on = isinstance(node.op, ast.Or)
        value: Any = None
        for operand in node.values:
            value = _eval_node(operand, names)
            if bool(value) is stop_on:
                break
        return value
    if isinstance(node, ast.UnaryOp):
        operand_value = _eval_node(node.operand, names)
        if not isinstance(node.op, ast.Not):
            _check_number(operand_value)
        return _UNARY_OPS[type(node.op)](operand_value)
    if isinstance(node, ast.BinOp):
        left, right = _eval_node(node.left, names), _eval_node(node.right, names)
        _check_number(left)
        _check_number(right)
        return _ARITHMETIC_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, names)
        result: Any = True
        for op, comparator in zip(node.ops, node.comparators, strict=True):
            right = _eval_node(comparator, names)
            result = _COMPARE_OPS[type(op)](left, right)
            if not result:
                break
            left = right
        return result
    if isinstance(node, ast.Subscript):
        target = _eval_node(node.value, names)
        return target[_eval_node(node.slice, names)]
    if isinstance(node, ast.Slice):
        parts = (node.lower, node.upper, node.step)
        return slice(*(None if part is None else _eval_node(part, names) for part in parts))
    if isinstance(node, ast.List):
        return [_eval_node(item, names) for item in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(item, names) for item in node.elts)
    if isinstance(node, ast.Set):
        return {_eval_node(item, names) for item in node.elts}
    if isinstance(node, ast.Dict):
        return {
            _eval_node(key, names): _eval_node(value, names)
            for key, value in zip(node.keys, node.values, strict=True)
            if key is not None
        }
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            target = _eval_node(node.func.value, names)
            if not isinstance(target, Mapping):
                raise PolicyError(f".get() on {type(target).__name__} is not allowed")
            return target.get(*(_eval_node(arg, names) for arg in node.args))
        if isinstance(node.func, ast.Name):
            function = _SAFE_BUILTINS[node.func.id]
            return function(*(_eval_node(arg, names) for arg in node.args))
    raise PolicyError(f"Syntax not allowed: {type(node).__name__}")


@dataclass
class PolicyRule:
    """A single policy rule.

    condition: an expression in a restricted subset of Python, evaluated against
        the action context (see PolicyEngine._eval_condition for the subset).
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
        """Interpret a rule condition over a whitelisted subset of Python syntax.

        Available: the names action (str) and context (dict); str, number, bool
        and None literals; list, tuple, set and dict displays; and/or/not;
        comparisons (including in and is); subscripts and slices; + - * / // %
        on numbers; calls to _SAFE_BUILTINS; and .get(key[, default]) on
        mappings.

        Everything else raises PolicyError before evaluation starts, including
        any other attribute access, comprehensions, lambdas, keyword arguments
        and **. Condition length and integer size in arithmetic are capped, and
        str() does not accept containers.

        Values in context are trusted: comparing or indexing a custom object
        runs that object's own methods.
        """
        try:
            result = _eval_node(
                _parse_condition(condition), {"action": action, "context": context}
            )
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
