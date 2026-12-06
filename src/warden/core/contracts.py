"""Executable contracts: the unit of agentic commitment.

A contract is not a prompt. It is a formal commitment with six mandatory
questions answered: why (purpose), where (scope), what it may do
(allowed_effects), what it must NEVER do (forbidden_effects), how much it
costs (budget), and how we will know it worked (success_criteria).

Key properties (distilled from the ecosystem's contract pattern):
- Lifecycle with explicit states: DRAFTING -> ACTIVE -> PAUSED -> COMPLETED/FAILED.
- Fingerprint: the human approves a fingerprint, not a paraphrased summary.
- Versioned amendments with approver and reason; never silent mutation.
- Fail-closed budget checks: exceeded means STOP, never continue-with-debt.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ContractState(str, Enum):
    DRAFTING = "DRAFTING"
    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


# Valid lifecycle transitions. Any transition not listed here raises.
_VALID_TRANSITIONS: dict[ContractState, set[ContractState]] = {
    ContractState.DRAFTING: {ContractState.ACTIVE},
    ContractState.ACTIVE: {ContractState.PAUSED, ContractState.COMPLETED, ContractState.FAILED},
    ContractState.PAUSED: {ContractState.ACTIVE, ContractState.FAILED},
    ContractState.COMPLETED: set(),
    ContractState.FAILED: set(),
}


class ContractError(Exception):
    """Base error for contract violations."""


class InvalidTransitionError(ContractError):
    """Raised when a lifecycle transition is not allowed."""


class BudgetExceededError(ContractError):
    """Raised when a budget check fails (fail-closed)."""


@dataclass
class Amendment:
    """A versioned change to a contract, with approver and reason."""

    version: int
    changes: dict[str, Any]
    approver: str
    reason: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class Contract:
    """An executable contract governing one agentic run.

    The contract is the source of truth: the harness loads it, enforces it,
    and seals it (hash) at the start of the run. Gates and cost read from
    the contract; replay verifies it.
    """

    purpose: str
    scope: str
    allowed_effects: list[str]
    forbidden_effects: list[str]
    budget_usd: float
    budget_steps: int
    timeout_seconds: int
    tools: list[str]
    success_criteria: list[str]
    approval_required: bool = False

    # Runtime state (not part of the fingerprint)
    state: ContractState = ContractState.DRAFTING
    version: int = 1
    amendments: list[Amendment] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        # Fail-closed validation: a contract without purpose, scope, budget,
        # or success criteria is rejected at construction, not at runtime.
        if not self.purpose:
            raise ContractError("Contract requires a purpose (why)")
        if not self.scope:
            raise ContractError("Contract requires a scope (where)")
        if self.budget_usd <= 0:
            raise ContractError("Contract requires a positive budget_usd")
        if self.budget_steps <= 0:
            raise ContractError("Contract requires a positive budget_steps")
        if not self.success_criteria:
            raise ContractError("Contract requires verifiable success_criteria")
        # A forbidden effect that is also allowed is a contradiction.
        overlap = set(self.allowed_effects) & set(self.forbidden_effects)
        if overlap:
            raise ContractError(f"Contradictory effects (both allowed and forbidden): {overlap}")

    # -- fingerprint ----------------------------------------------------

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the commitment fields. The human approves THIS.

        Runtime state (state, version, amendments) is excluded: the
        fingerprint identifies what was agreed, not what happened.
        """
        material = json.dumps({
            "purpose": self.purpose,
            "scope": self.scope,
            "allowed_effects": sorted(self.allowed_effects),
            "forbidden_effects": sorted(self.forbidden_effects),
            "budget_usd": self.budget_usd,
            "budget_steps": self.budget_steps,
            "timeout_seconds": self.timeout_seconds,
            "tools": sorted(self.tools),
            "success_criteria": sorted(self.success_criteria),
            "approval_required": self.approval_required,
        }, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    # -- lifecycle ------------------------------------------------------

    def transition(self, to: ContractState) -> None:
        """Move the contract through its lifecycle. Fail-closed on invalid."""
        if to not in _VALID_TRANSITIONS[self.state]:
            raise InvalidTransitionError(
                f"Cannot transition {self.state.value} -> {to.value}"
            )
        self.state = to

    def activate(self) -> None:
        self.transition(ContractState.ACTIVE)

    def pause(self) -> None:
        self.transition(ContractState.PAUSED)

    def resume(self) -> None:
        self.transition(ContractState.ACTIVE)

    def complete(self) -> None:
        self.transition(ContractState.COMPLETED)

    def fail(self) -> None:
        self.transition(ContractState.FAILED)

    # -- amendments -----------------------------------------------------

    def amend(self, changes: dict[str, Any], approver: str, reason: str) -> "Contract":
        """Create a NEW version with changes. Never mutate in place.

        Returns a new Contract instance; the original is preserved.
        """
        if not approver:
            raise ContractError("Amendments require an approver")
        if not reason:
            raise ContractError("Amendments require a reason")
        new = self._copy()
        new.version = self.version + 1
        for key, value in changes.items():
            if hasattr(new, key) and key not in ("state", "version", "amendments"):
                setattr(new, key, value)
        new.amendments = list(self.amendments) + [
            Amendment(version=new.version, changes=changes, approver=approver, reason=reason)
        ]
        return new

    def _copy(self) -> "Contract":
        return Contract(
            purpose=self.purpose,
            scope=self.scope,
            allowed_effects=list(self.allowed_effects),
            forbidden_effects=list(self.forbidden_effects),
            budget_usd=self.budget_usd,
            budget_steps=self.budget_steps,
            timeout_seconds=self.timeout_seconds,
            tools=list(self.tools),
            success_criteria=list(self.success_criteria),
            approval_required=self.approval_required,
            state=self.state,
            version=self.version,
            amendments=list(self.amendments),
            created_at=self.created_at,
        )

    # -- budget enforcement (fail-closed) -------------------------------

    def check_budget(self, consumed_usd: float, consumed_steps: int) -> bool:
        """Return True iff within budget. Fail-closed: exceeded -> False."""
        if consumed_usd > self.budget_usd:
            return False
        if consumed_steps > self.budget_steps:
            return False
        return True

    def remaining_usd(self, consumed_usd: float) -> float:
        return max(0.0, self.budget_usd - consumed_usd)

    def remaining_steps(self, consumed_steps: int) -> int:
        return max(0, self.budget_steps - consumed_steps)

    # -- effect permissions --------------------------------------------

    def allows_effect(self, effect: str) -> bool:
        """An effect is allowed iff explicitly allowed AND not forbidden.

        Fail-closed: unknown effects are DENIED.
        """
        if effect in self.forbidden_effects:
            return False
        return effect in self.allowed_effects

    def allows_tool(self, tool: str) -> bool:
        """A tool is allowed iff listed. Fail-closed: unlisted tools denied."""
        return tool in self.tools