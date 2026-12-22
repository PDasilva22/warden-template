"""Tests for warden.evaluation.scorers: environment-aware scorers + aggregate."""

import sys

import pytest

from warden.evaluation.scorers import (
    AggregateStats,
    ExactMatchScorer,
    Scorer,
    ScoredResult,
    StateChangeScorer,
    TestPassScorer,
    aggregate,
)


class TestScoredResult:
    def test_fields(self):
        r = ScoredResult(scorer="exact", score=1.0, detail="match")
        assert r.scorer == "exact"
        assert r.score == 1.0
        assert r.detail == "match"

    def test_score_bounds(self):
        r = ScoredResult(scorer="s", score=0.5, detail="")
        assert 0.0 <= r.score <= 1.0


class TestExactMatchScorer:
    def test_exact_match_scores_one(self):
        scorer = ExactMatchScorer(expected="hello world")
        result = scorer.score("hello world")
        assert result.score == 1.0

    def test_whitespace_normalized(self):
        scorer = ExactMatchScorer(expected="hello world")
        assert scorer.score("  hello   world\n").score == 1.0

    def test_case_insensitive_option(self):
        scorer = ExactMatchScorer(expected="Hello", case_sensitive=False)
        assert scorer.score("hello").score == 1.0

    def test_mismatch_scores_zero(self):
        scorer = ExactMatchScorer(expected="hello")
        result = scorer.score("goodbye")
        assert result.score == 0.0

    def test_scorer_name(self):
        scorer = ExactMatchScorer(expected="x")
        assert scorer.name == "exact_match"

    def test_accepts_dict_subject_with_output(self):
        scorer = ExactMatchScorer(expected="ok")
        assert scorer.score({"output": "ok"}).score == 1.0


class TestTestPassScorer:
    def test_passing_command_scores_one(self):
        scorer = TestPassScorer(command=[sys.executable, "-c", "raise SystemExit(0)"])
        result = scorer.score(None)
        assert result.score == 1.0
        assert result.score == 1.0

    def test_failing_command_scores_zero(self):
        scorer = TestPassScorer(command=[sys.executable, "-c", "raise SystemExit(3)"])
        result = scorer.score(None)
        assert result.score == 0.0

    def test_detail_contains_exit_code(self):
        scorer = TestPassScorer(command=[sys.executable, "-c", "raise SystemExit(7)"])
        result = scorer.score(None)
        assert "7" in result.detail

    def test_missing_command_scores_zero(self):
        """Nonexistent command: fail-closed, score 0 (no exception)."""
        scorer = TestPassScorer(command=["/nonexistent/binary/xyz"])
        result = scorer.score(None)
        assert result.score == 0.0

    def test_timeout_scores_zero(self):
        scorer = TestPassScorer(
            command=[sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2
        )
        result = scorer.score(None)
        assert result.score == 0.0
        assert "timeout" in result.detail.lower()

    def test_scorer_name(self):
        scorer = TestPassScorer(command=[sys.executable, "-c", "exit(0)"])
        assert scorer.name == "test_pass"

    def test_is_scorer_protocol(self):
        scorer = TestPassScorer(command=[sys.executable, "-c", "exit(0)"])
        assert isinstance(scorer, Scorer)


class TestStateChangeScorer:
    def test_all_expected_changes_met(self):
        scorer = StateChangeScorer(expected_changes={"status": "COMPLETED", "count": 3})
        subject = {"after": {"status": "COMPLETED", "count": 3}}
        result = scorer.score(subject)
        assert result.score == 1.0

    def test_partial_change(self):
        scorer = StateChangeScorer(expected_changes={"status": "COMPLETED", "count": 3})
        subject = {"after": {"status": "COMPLETED", "count": 99}}
        result = scorer.score(subject)
        assert result.score == pytest.approx(0.5)

    def test_no_change(self):
        scorer = StateChangeScorer(expected_changes={"status": "COMPLETED"})
        subject = {"after": {"status": "ACTIVE"}}
        assert scorer.score(subject).score == 0.0

    def test_missing_key_scores_zero_for_that_key(self):
        scorer = StateChangeScorer(expected_changes={"status": "COMPLETED"})
        subject = {"after": {}}
        assert scorer.score(subject).score == 0.0

    def test_subject_without_after_uses_subject(self):
        """If the subject has no 'after' key, the dict itself is used."""
        scorer = StateChangeScorer(expected_changes={"status": "DONE"})
        assert scorer.score({"status": "DONE"}).score == 1.0

    def test_detail_lists_failures(self):
        scorer = StateChangeScorer(expected_changes={"status": "DONE", "x": 1})
        result = scorer.score({"after": {"status": "NO", "x": 1}})
        assert "status" in result.detail

    def test_scorer_name(self):
        scorer = StateChangeScorer(expected_changes={})
        assert scorer.name == "state_change"


class TestAggregate:
    def test_mean_of_simple_values(self):
        stats = aggregate([1.0, 0.0, 1.0])
        assert stats.mean == pytest.approx(2 / 3)

    def test_bootstrap_stderr_positive(self):
        stats = aggregate([1.0, 0.0, 1.0, 0.5])
        assert stats.stderr > 0

    def test_bootstrap_stderr_zero_for_constant(self):
        stats = aggregate([0.7, 0.7, 0.7])
        assert stats.stderr == pytest.approx(0.0)

    def test_deterministic_with_seed(self):
        """The bootstrap uses a fixed seed by default: reproducible results."""
        values = [1.0, 0.0, 1.0, 0.5, 0.25]
        a = aggregate(values)
        b = aggregate(values)
        assert a.stderr == b.stderr

    def test_empty_scores(self):
        stats = aggregate([])
        assert stats.mean == 0.0
        assert stats.stderr == 0.0
        assert stats.n == 0

    def test_returns_aggregate_stats(self):
        stats = aggregate([0.5, 0.5])
        assert isinstance(stats, AggregateStats)
        assert stats.n == 2

    def test_ci_contains_mean(self):
        stats = aggregate([1.0, 0.0, 0.5, 0.25])
        assert stats.ci_low <= stats.mean <= stats.ci_high