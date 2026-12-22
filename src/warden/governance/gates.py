"""Empirical gates: paired bootstrap significance + value-per-cost.

A gate decides whether a candidate (new prompt, new model, new policy)
may replace its parent. Two independent questions, two numbers:

G1 — Is the improvement REAL?
    Paired bootstrap over per-item score differences (candidate - parent)
    with a seeded RNG: the same data always yields the same verdict.
    `g1_significance` is the fraction of bootstrap resamples where the
    mean delta is positive; it must meet or exceed `g1_min_significance`.

G2 — Is the improvement WORTH its cost?
    value_per_cost = mean improvement / cost delta. If the candidate is
    cheaper or equal (cost_delta <= 0), G2 passes automatically.
    Otherwise the ratio must clear `1 / g2_max_cost_per_unit`: the config
    states the maximum cost tolerated per unit of improvement, and we
    enforce the equivalent minimum value per cost.

Split discipline (the part most harnesses get wrong):
    VALIDATION items decide the verdict. TEST items are reported but
    never touch `passed` — using test data to decide is peeking, and a
    gate that peeks is not a gate.

Design notes:
- Pure stdlib: random (seeded), math, statistics, dataclasses.
- Percentile via linear interpolation, matching the common numpy
  'linear' method so results are comparable across implementations.
- Fail-closed on malformed input: mismatched or empty samples raise.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def percentile(values: list[float], q: float) -> float:
    """Percentile q in [0, 1] with linear interpolation.

    Sorted in place is avoided (callers may reuse the list); we copy.
    Empty input is an error: a percentile of nothing is undefined.
    """
    if not values:
        raise ValueError("percentile() requires a non-empty sample")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


@dataclass
class GateConfig:
    """Thresholds for the two gates.

    g1_min_significance: minimum fraction of bootstrap resamples with a
        positive mean delta (e.g. 0.95 = 95% of resamples improved).
    g2_max_cost_per_unit: maximum cost tolerated per unit of improvement.
        The enforced condition is value_per_cost >= 1 / this value.
    alpha: significance level for the bootstrap confidence interval
        (0.05 -> 95% CI). A wider alpha yields a wider interval, which
        is reported but does not change the verdict.
    n_bootstrap: number of paired resamples. More = steadier verdict.
    seed: RNG seed. Gates MUST be deterministic: same data, same seed,
        same verdict. Auditors re-run gates; flaky gates are un-auditable.
    """

    g1_min_significance: float = 0.95
    g2_max_cost_per_unit: float = 0.01
    alpha: float = 0.05
    n_bootstrap: int = 1000
    seed: int = 20240101

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if not 0.0 < self.g1_min_significance <= 1.0:
            raise ValueError(
                f"g1_min_significance must be in (0, 1], got {self.g1_min_significance}"
            )
        if self.n_bootstrap <= 0:
            raise ValueError(f"n_bootstrap must be positive, got {self.n_bootstrap}")
        if self.g2_max_cost_per_unit <= 0:
            raise ValueError(
                f"g2_max_cost_per_unit must be positive, got {self.g2_max_cost_per_unit}"
            )


@dataclass
class GateResult:
    """The verdict of one gate evaluation, with the numbers behind it."""

    passed: bool
    g1_significance: float
    g2_value_per_cost: float
    reason: str
    ci_low: float = 0.0
    ci_high: float = 0.0
    mean_delta: float = 0.0
    n_items: int = 0
    test_report: dict | None = field(default=None, repr=False)


class EmpiricalGate:
    """Paired-bootstrap gate: significance (G1) and value-per-cost (G2).

    Usage::

        gate = EmpiricalGate(GateConfig(g1_min_significance=0.95))
        result = gate.evaluate(parent_scores, candidate_scores, cost_delta=0.02)
        if result.passed:
            promote(candidate)

    `evaluate` takes VALIDATION samples (they decide) and, optionally,
    TEST samples (they are reported only — see split discipline above).
    """

    def __init__(self, config: GateConfig | None = None):
        self.config = config or GateConfig()

    def evaluate(
        self,
        parent_scores: list[float],
        candidate_scores: list[float],
        cost_delta: float,
        parent_test_scores: list[float] | None = None,
        candidate_test_scores: list[float] | None = None,
    ) -> GateResult:
        """Run G1 + G2 on paired validation scores.

        Raises ValueError on mismatched/empty samples: a gate that guesses
        at malformed input is worse than one that refuses.
        """
        cfg = self.config
        if len(parent_scores) != len(candidate_scores):
            raise ValueError(
                f"Paired samples must have equal length: "
                f"{len(parent_scores)} vs {len(candidate_scores)}"
            )
        if not parent_scores:
            raise ValueError("Cannot evaluate a gate on empty samples")
        if (parent_test_scores is None) != (candidate_test_scores is None):
            raise ValueError("Test samples must be provided as a pair")
        if parent_test_scores is not None and candidate_test_scores is not None \
                and len(parent_test_scores) != len(candidate_test_scores):
            raise ValueError("Paired test samples must have equal length")

        # Per-item deltas: pairing removes between-item variance, which is
        # exactly why we bootstrap paired differences and not raw scores.
        deltas = [c - p for p, c in zip(parent_scores, candidate_scores)]
        n = len(deltas)

        rng = random.Random(cfg.seed)
        resample_means: list[float] = []
        for _ in range(cfg.n_bootstrap):
            sample = [deltas[rng.randrange(n)] for _ in range(n)]
            resample_means.append(sum(sample) / n)

        # G1: fraction of resamples whose mean delta is positive.
        g1 = sum(1 for m in resample_means if m > 0) / cfg.n_bootstrap
        mean_delta = sum(deltas) / n
        ci_low = percentile(resample_means, cfg.alpha / 2)
        ci_high = percentile(resample_means, 1 - cfg.alpha / 2)

        # G2: value per unit cost. Cheaper-or-equal candidates pass free.
        if cost_delta <= 0:
            g2_value = math.inf
            g2_ok = True
        else:
            g2_value = mean_delta / cost_delta
            g2_ok = mean_delta > 0 and g2_value >= 1.0 / cfg.g2_max_cost_per_unit

        passed = g1 >= cfg.g1_min_significance and g2_ok
        reason = self._reason(g1, g2_ok, g2_value, cost_delta, mean_delta)

        test_report = None
        if parent_test_scores is not None and candidate_test_scores is not None:
            test_deltas = [c - p for p, c in
                           zip(parent_test_scores, candidate_test_scores)]
            test_report = {
                "n_items": len(test_deltas),
                "mean_delta": sum(test_deltas) / len(test_deltas) if test_deltas else 0.0,
                # Split discipline, stated in the artifact itself so no
                # reader can mistake the report for a verdict.
                "note": "test items: reported only, they do not decide the verdict",
            }

        return GateResult(
            passed=passed,
            g1_significance=g1,
            g2_value_per_cost=g2_value,
            reason=reason,
            ci_low=ci_low,
            ci_high=ci_high,
            mean_delta=mean_delta,
            n_items=n,
            test_report=test_report,
        )

    def _reason(self, g1: float, g2_ok: bool, g2_value: float,
                cost_delta: float, mean_delta: float) -> str:
        """Human-readable verdict explanation (kept in the result so the
        audit trail carries the 'why', not just the 'what')."""
        cfg = self.config
        parts = [
            f"G1 significance {g1:.4f} "
            f"{'>=' if g1 >= cfg.g1_min_significance else '<'} "
            f"{cfg.g1_min_significance:.4f}",
        ]
        if cost_delta <= 0:
            parts.append(f"G2 free improvement (cost_delta={cost_delta:.4f} <= 0)")
        elif g2_ok:
            parts.append(f"G2 value_per_cost {g2_value:.4f} clears threshold "
                         f"{1.0 / cfg.g2_max_cost_per_unit:.4f}")
        else:
            parts.append(
                f"G2 failed: mean_delta={mean_delta:.4f} over cost_delta="
                f"{cost_delta:.4f} gives value_per_cost={g2_value:.4f}, "
                f"below required {1.0 / cfg.g2_max_cost_per_unit:.4f}"
            )
        return "; ".join(parts)
