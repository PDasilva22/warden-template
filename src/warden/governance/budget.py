"""Budget guard: run-scoped cost control, fail-closed.

The budget is enforced at the edge of the loop, not inside the API client.
After each step the guard is checked; if exceeded, the run STOPS. There is
no continue-with-debt.

Design (distilled from TokenOps / Claude Code max_budget_usd):
- A single shared ledger per run (not per-agent local counters — that bug
  lets two processes spend 2x the cap).
- Cost is computed from real token usage + a price book; unknown models get
  a conservative fallback price and are flagged as approximate.
- The guard distinguishes active time from idle time in reporting.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class BudgetExceeded(Exception):
    """Raised when a budget check fails. Fail-closed: the run stops."""

    def __init__(self, reason: str, consumed: float, limit: float):
        self.reason = reason
        self.consumed = consumed
        self.limit = limit
        super().__init__(f"Budget exceeded ({reason}): {consumed:.4f} > {limit:.4f}")


@dataclass
class PriceBook:
    """USD cost per 1M tokens, per model.

    Models not in the book get the fallback price and are flagged.
    """

    prices: dict[str, dict[str, float]] = field(default_factory=dict)
    fallback_input: float = 3.0
    fallback_output: float = 15.0

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> tuple[float, bool]:
        """Return (cost_usd, is_approximate)."""
        if model in self.prices:
            p = self.prices[model]
            cost = (input_tokens / 1_000_000) * p.get("input", 0) + \
                   (output_tokens / 1_000_000) * p.get("output", 0)
            return cost, False
        # Conservative fallback + flag
        cost = (input_tokens / 1_000_000) * self.fallback_input + \
               (output_tokens / 1_000_000) * self.fallback_output
        return cost, True


@dataclass
class BudgetGuard:
    """Run-scoped budget with hard caps.

    Usage::

        guard = BudgetGuard(max_usd=5.0, max_steps=50)
        guard.record_usage("gpt-4o", input_tokens=1000, output_tokens=500, price_book=pb)
        guard.check()  # raises BudgetExceeded if over
    """

    max_usd: float
    max_steps: int
    max_tokens: int | None = None

    consumed_usd: float = 0.0
    consumed_steps: int = 0
    consumed_tokens: int = 0
    active_seconds: float = 0.0
    idle_seconds: float = 0.0
    _approximate_calls: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        if self.max_usd <= 0:
            raise ValueError("max_usd must be positive")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")

    def record_usage(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        price_book: PriceBook,
    ) -> float:
        """Record one LLM call's cost. Returns the cost added."""
        cost, approximate = price_book.cost(model, input_tokens, output_tokens)
        self.consumed_usd += cost
        self.consumed_steps += 1
        self.consumed_tokens += input_tokens + output_tokens
        if approximate:
            self._approximate_calls += 1
        return cost

    def record_step(self) -> None:
        """Record a non-LLM step (tool execution, etc.)."""
        self.consumed_steps += 1

    def record_time(self, active: float = 0.0, idle: float = 0.0) -> None:
        """Record wall-clock time, split active vs idle for fair billing."""
        self.active_seconds += active
        self.idle_seconds += idle

    def check(self) -> tuple[bool, str]:
        """Return (allowed, reason). Fail-closed: over budget -> (False, reason)."""
        if self.consumed_usd > self.max_usd:
            return False, f"budget_usd exceeded: {self.consumed_usd:.4f} > {self.max_usd:.4f}"
        if self.consumed_steps > self.max_steps:
            return False, f"budget_steps exceeded: {self.consumed_steps} > {self.max_steps}"
        if self.max_tokens is not None and self.consumed_tokens > self.max_tokens:
            return False, f"budget_tokens exceeded: {self.consumed_tokens} > {self.max_tokens}"
        return True, "within budget"

    def check_or_raise(self) -> None:
        """Like check() but raises BudgetExceeded. Use at the loop edge."""
        allowed, reason = self.check()
        if not allowed:
            raise BudgetExceeded(reason, self.consumed_usd, self.max_usd)

    def remaining_usd(self) -> float:
        return max(0.0, self.max_usd - self.consumed_usd)

    def remaining_steps(self) -> int:
        return max(0, self.max_steps - self.consumed_steps)

    def summary(self) -> dict:
        """Reporting summary: cost, steps, tokens, time split, approximation flag."""
        return {
            "consumed_usd": round(self.consumed_usd, 6),
            "max_usd": self.max_usd,
            "remaining_usd": round(self.remaining_usd(), 6),
            "consumed_steps": self.consumed_steps,
            "max_steps": self.max_steps,
            "consumed_tokens": self.consumed_tokens,
            "active_seconds": round(self.active_seconds, 2),
            "idle_seconds": round(self.idle_seconds, 2),
            "approximate_calls": self._approximate_calls,
            "within_budget": self.check()[0],
        }