"""Tests for the budget guard: run-scoped caps, fail-closed, price book."""

import pytest

from warden.governance.budget import BudgetExceeded, BudgetGuard, PriceBook


@pytest.fixture
def price_book():
    return PriceBook(prices={
        "gpt-4o": {"input": 2.5, "output": 10.0},
        "claude-3": {"input": 3.0, "output": 15.0},
    })


class TestPriceBook:
    def test_known_model_cost(self, price_book):
        cost, approx = price_book.cost("gpt-4o", 1_000_000, 0)
        assert cost == pytest.approx(2.5)
        assert approx is False

    def test_unknown_model_fallback_flagged(self, price_book):
        cost, approx = price_book.cost("mystery-model", 1_000_000, 0)
        assert cost == pytest.approx(3.0)  # fallback input price
        assert approx is True

    def test_input_output_split(self, price_book):
        cost, _ = price_book.cost("gpt-4o", 500_000, 100_000)
        expected = 0.5 * 2.5 + 0.1 * 10.0
        assert cost == pytest.approx(expected)


class TestBudgetGuard:
    def test_valid_construction(self):
        g = BudgetGuard(max_usd=5.0, max_steps=50)
        assert g.check() == (True, "within budget")

    def test_rejects_zero_budget(self):
        with pytest.raises(ValueError):
            BudgetGuard(max_usd=0, max_steps=10)

    def test_record_usage_accumulates(self, price_book):
        g = BudgetGuard(max_usd=5.0, max_steps=50)
        g.record_usage("gpt-4o", 100_000, 50_000, price_book)
        assert g.consumed_usd > 0
        assert g.consumed_steps == 1
        assert g.consumed_tokens == 150_000

    def test_usd_cap_fail_closed(self, price_book):
        g = BudgetGuard(max_usd=1.0, max_steps=100)
        # Spend more than the cap
        g.record_usage("gpt-4o", 500_000, 100_000, price_book)  # 1.25 + 1.0 = 2.25
        allowed, reason = g.check()
        assert allowed is False
        assert "budget_usd" in reason

    def test_steps_cap_fail_closed(self):
        g = BudgetGuard(max_usd=100.0, max_steps=3)
        for _ in range(4):
            g.record_step()
        allowed, reason = g.check()
        assert allowed is False
        assert "budget_steps" in reason

    def test_tokens_cap_fail_closed(self, price_book):
        g = BudgetGuard(max_usd=100.0, max_steps=100, max_tokens=1000)
        g.record_usage("gpt-4o", 600, 600, price_book)
        allowed, reason = g.check()
        assert allowed is False
        assert "budget_tokens" in reason

    def test_check_or_raise(self, price_book):
        g = BudgetGuard(max_usd=0.5, max_steps=100)
        g.record_usage("gpt-4o", 300_000, 0, price_book)  # 0.75 > 0.5
        with pytest.raises(BudgetExceeded):
            g.check_or_raise()

    def test_remaining_never_negative(self):
        g = BudgetGuard(max_usd=1.0, max_steps=5)
        g.record_step()
        g.record_step()
        assert g.remaining_usd() >= 0
        assert g.remaining_steps() >= 0

    def test_time_split_active_idle(self):
        g = BudgetGuard(max_usd=10.0, max_steps=10)
        g.record_time(active=5.0, idle=2.0)
        assert g.active_seconds == 5.0
        assert g.idle_seconds == 2.0

    def test_summary_reports_approximation(self, price_book):
        g = BudgetGuard(max_usd=100.0, max_steps=10)
        g.record_usage("unknown-model", 1000, 500, price_book)
        s = g.summary()
        assert s["approximate_calls"] == 1
        assert s["within_budget"] is True

    def test_shared_ledger_single_source(self, price_book):
        # One guard = one ledger. Two agents sharing a guard cannot double-spend.
        g = BudgetGuard(max_usd=2.0, max_steps=100)
        g.record_usage("gpt-4o", 400_000, 0, price_book)  # agent A: 1.0
        g.record_usage("gpt-4o", 400_000, 0, price_book)  # agent B: +1.0 = 2.0
        assert g.check()[0] is True  # exactly at cap, still allowed
        g.record_usage("gpt-4o", 1, 0, price_book)  # +epsilon
        assert g.check()[0] is False  # over cap