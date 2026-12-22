"""Decision cascade: cheap providers first, escalation by confidence.

An agent harness needs to decide (which action to take, which option to
pick) without paying for an LLM on every trivial decision. This module
implements the *cascade* pattern: providers are asked in order (cheap to
expensive) and the first ``Decision`` with ``confidence >= threshold`` wins.
Provenance travels in ``decided_by``: who decided is always known.

Fail-closed: if no provider reaches the threshold, the cascade raises
``DecisionError`` instead of deciding under uncertainty — the harness can
then route to HITL (human-in-the-loop).

Ideas distilled from industry model-cascade / router-LLM patterns
(100% original code).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


class DecisionError(Exception):
    """Decision process error (invalid provider, threshold not met)."""


@dataclass
class Decision:
    """A decision with provenance.

    Attributes:
        option: the chosen option.
        probabilities: confidence per option (the provider picks the scale).
        decided_by: name of the provider that decided (provenance).
        rationale: readable explanation of why (auditable).
    """

    option: str
    probabilities: dict[str, float]
    decided_by: str = ""
    rationale: str = ""

    @property
    def confidence(self) -> float:
        """Confidence of the decision: highest probability assigned."""
        if not self.probabilities:
            return 0.0
        return max(self.probabilities.values())


@runtime_checkable
class IDecisionProvider(Protocol):
    """Contract of a decision provider.

    Typical implementations: deterministic heuristic (cheap), rules engine,
    small model, LLM (expensive). Each one exposes ``name`` for provenance.
    """

    def choose(
        self,
        state: dict[str, Any] | None,
        question: str,
        options: list[str],
    ) -> Decision:
        """Choose an option given the state, the question and the options."""
        ...


_TOKEN_RE = re.compile(r"[a-z0-9]+")


class CheapProvider:
    """Deterministic heuristic provider with zero cost.

    Strategy: lexical overlap between the question and each option.
    - Tokens shared by question and option: +1 each.
    - The option's phrase appears literally in the question: +2 extra.
    - No signal at all → uniform probabilities (low confidence) so that the
      cascade escalates to the next provider.

    ``state`` is ignored (the heuristic is purely lexical); it stays in the
    signature for symmetry with the protocol. Deterministic: same input,
    same output, with no randomness or shared state.
    """

    name = "cheap"

    def choose(
        self,
        state: dict[str, Any] | None,
        question: str,
        options: list[str],
    ) -> Decision:
        if not options:
            raise DecisionError("no options to decide between")
        q_lower = question.lower()
        q_tokens = set(_TOKEN_RE.findall(q_lower))
        scores: dict[str, int] = {}
        for opt in options:
            o_tokens = set(_TOKEN_RE.findall(opt.lower()))
            score = len(q_tokens & o_tokens)
            if opt and opt.lower() in q_lower:
                score += 2
            scores[opt] = score
        total = sum(scores.values())
        if total == 0:
            probs = {opt: 1.0 / len(options) for opt in options}
        else:
            probs = {opt: scores[opt] / total for opt in options}
        # max() returns the first maximum in list order: deterministic.
        best = max(options, key=lambda o: probs[o])
        return Decision(
            option=best,
            probabilities=probs,
            decided_by=self.name,
            rationale=f"lexical overlap: {scores}",
        )


class CascadeDecisionProvider:
    """Tries cheap providers first; escalates if confidence is low.

    Args:
        providers: providers in order of increasing cost.
        threshold: minimum confidence (0..1) to accept a decision.

    The first provider with ``confidence >= threshold`` wins and its ``name``
    is kept in ``decided_by``. If none reaches it, ``DecisionError``
    (fail-closed: better to escalate to HITL than to decide blindly).
    """

    name = "cascade"

    def __init__(self, providers: list[IDecisionProvider], threshold: float = 0.7):
        if not providers:
            raise DecisionError("the cascade requires at least one provider")
        if not 0.0 <= threshold <= 1.0:
            raise DecisionError("threshold must be in [0, 1]")
        self.providers = list(providers)
        self.threshold = threshold

    def choose(
        self,
        state: dict[str, Any] | None,
        question: str,
        options: list[str],
    ) -> Decision:
        if not options:
            raise DecisionError("no options to decide between")
        best: Decision | None = None
        for provider in self.providers:
            decision = provider.choose(state, question, options)
            self._validate(decision, options, provider)
            if best is None or decision.confidence > best.confidence:
                best = decision
            if decision.confidence >= self.threshold:
                return decision
        raise DecisionError(
            f"no provider reached the threshold {self.threshold} "
            f"(best confidence: {best.confidence if best else 0.0:.2f})"
        )

    @staticmethod
    def _validate(
        decision: Decision, options: list[str], provider: IDecisionProvider
    ) -> None:
        """Fail-closed: the provider must return a Decision with a valid option."""
        if not isinstance(decision, Decision):
            raise DecisionError(
                f"provider {getattr(provider, 'name', '?')} did not return a Decision"
            )
        if decision.option not in options:
            raise DecisionError(
                f"provider {getattr(provider, 'name', '?')} chose an option "
                f"not in the list: {decision.option!r}"
            )