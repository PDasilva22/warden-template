"""Tests for empirical gates: paired bootstrap, G1/G2, split discipline."""

import pytest

from warden.governance.gates import (
    EmpiricalGate,
    GateConfig,
    GateResult,
    percentile,
)


class TestPercentile:
    def test_simple_values(self):
        values = [1.0, 2.0, 3.0, 4.0]
        assert percentile(values, 0.5) == pytest.approx(2.5)
        assert percentile(values, 0.0) == 1.0
        assert percentile(values, 1.0) == 4.0

    def test_interpolation(self):
        values = [0.0, 10.0]
        assert percentile(values, 0.25) == pytest.approx(2.5)

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            percentile([], 0.5)

    def test_single_value(self):
        assert percentile([3.0], 0.9) == 3.0


class TestGateConfig:
    def test_defaults_valid(self):
        cfg = GateConfig()
        assert 0 < cfg.alpha < 1
        assert cfg.n_bootstrap > 0

    def test_invalid_alpha_rejected(self):
        with pytest.raises(ValueError):
            GateConfig(alpha=0.0)
        with pytest.raises(ValueError):
            GateConfig(alpha=1.0)

    def test_invalid_significance_rejected(self):
        with pytest.raises(ValueError):
            GateConfig(g1_min_significance=0.0)

    def test_invalid_bootstrap_rejected(self):
        with pytest.raises(ValueError):
            GateConfig(n_bootstrap=0)

    def test_invalid_cost_unit_rejected(self):
        with pytest.raises(ValueError):
            GateConfig(g2_max_cost_per_unit=0.0)


class TestEmpiricalGate:
    def test_deterministic_with_same_seed(self):
        parent = [0.5, 0.4, 0.6, 0.55, 0.45] * 4
        candidate = [0.6, 0.5, 0.7, 0.65, 0.55] * 4
        g1 = EmpiricalGate(GateConfig(seed=7, g2_max_cost_per_unit=1.0))
        g2 = EmpiricalGate(GateConfig(seed=7, g2_max_cost_per_unit=1.0))
        r1 = g1.evaluate(parent, candidate, cost_delta=0.5)
        r2 = g2.evaluate(parent, candidate, cost_delta=0.5)
        assert r1.g1_significance == r2.g1_significance
        assert r1.ci_low == r2.ci_low
        assert r1.ci_high == r2.ci_high
        assert r1.passed == r2.passed

    def test_clear_improvement_passes(self):
        parent = [0.5] * 20
        candidate = [0.6] * 20
        gate = EmpiricalGate(GateConfig(g1_min_significance=0.9,
                                        g2_max_cost_per_unit=1.0))
        result = gate.evaluate(parent, candidate, cost_delta=0.05)
        assert result.passed is True
        assert result.g1_significance == pytest.approx(1.0)
        # 0.1 de mejora por 0.05 de coste = 2.0 de valor por unidad de coste
        assert result.g2_value_per_cost == pytest.approx(2.0)
        assert result.mean_delta == pytest.approx(0.1)

    def test_identical_scores_fail_g1(self):
        scores = [0.5, 0.4, 0.6, 0.55] * 5
        gate = EmpiricalGate(GateConfig(g1_min_significance=0.9))
        result = gate.evaluate(scores, scores, cost_delta=0.1)
        assert result.passed is False
        assert result.g1_significance == pytest.approx(0.0)
        assert "G1" in result.reason

    def test_noisy_candidate_fails_g1(self):
        parent = [0.5] * 20
        candidate = [0.7 if i % 2 == 0 else 0.3 for i in range(20)]
        gate = EmpiricalGate(GateConfig(g1_min_significance=0.95))
        result = gate.evaluate(parent, candidate, cost_delta=0.1)
        assert result.passed is False
        assert result.g1_significance < 0.95

    def test_expensive_candidate_fails_g2(self):
        parent = [0.5] * 20
        candidate = [0.6] * 20  # mejora clara y significativa
        gate = EmpiricalGate(GateConfig(g1_min_significance=0.9,
                                        g2_max_cost_per_unit=1.0))
        result = gate.evaluate(parent, candidate, cost_delta=100.0)
        assert result.g1_significance == pytest.approx(1.0)
        assert result.passed is False
        assert "G2" in result.reason

    def test_negative_cost_delta_passes_g2(self):
        parent = [0.5] * 20
        candidate = [0.6] * 20
        gate = EmpiricalGate(GateConfig(g1_min_significance=0.9))
        result = gate.evaluate(parent, candidate, cost_delta=-1.0)
        assert result.passed is True
        assert result.g2_value_per_cost == float("inf")

    def test_zero_cost_delta_passes_g2(self):
        parent = [0.5] * 20
        candidate = [0.6] * 20
        gate = EmpiricalGate(GateConfig(g1_min_significance=0.9))
        result = gate.evaluate(parent, candidate, cost_delta=0.0)
        assert result.passed is True
        assert result.g2_value_per_cost == float("inf")

    def test_smaller_alpha_wider_ci(self):
        parent = [0.5] * 20
        candidate = [0.7 if i % 2 == 0 else 0.3 for i in range(20)]
        narrow_alpha = EmpiricalGate(GateConfig(alpha=0.05, seed=3))
        wide_alpha = EmpiricalGate(GateConfig(alpha=0.5, seed=3))
        r_narrow = narrow_alpha.evaluate(parent, candidate, cost_delta=0.1)
        r_wide = wide_alpha.evaluate(parent, candidate, cost_delta=0.1)
        # alpha menor = intervalo de confianza más amplio
        assert r_narrow.ci_high - r_narrow.ci_low > r_wide.ci_high - r_wide.ci_low

    def test_split_discipline_val_decides_test_reports(self):
        # val idéntico (debería fallar G1) pero test muestra mejora:
        # el veredicto NO debe cambiar — solo se reporta.
        val = [0.5, 0.4, 0.6, 0.55] * 5
        test_parent = [0.5] * 10
        test_candidate = [0.9] * 10
        gate = EmpiricalGate(GateConfig(g1_min_significance=0.9,
                                        g2_max_cost_per_unit=1.0))
        result = gate.evaluate(val, val, cost_delta=0.1,
                               parent_test_scores=test_parent,
                               candidate_test_scores=test_candidate)
        assert result.passed is False
        assert result.test_report is not None
        assert result.test_report["mean_delta"] == pytest.approx(0.4)
        assert "no deciden" in result.test_report["note"]

    def test_split_discipline_test_cannot_rescue(self):
        # val pasa con claridad; test mediocre tampoco puede hundirlo.
        val_parent = [0.5] * 20
        val_candidate = [0.6] * 20
        gate = EmpiricalGate(GateConfig(g1_min_significance=0.9,
                                        g2_max_cost_per_unit=1.0))
        result = gate.evaluate(
            val_parent, val_candidate, cost_delta=0.05,
            parent_test_scores=[0.5] * 5,
            candidate_test_scores=[0.5] * 5,
        )
        assert result.passed is True
        assert result.test_report["mean_delta"] == pytest.approx(0.0)

    def test_mismatched_lengths_raise(self):
        gate = EmpiricalGate()
        with pytest.raises(ValueError):
            gate.evaluate([0.5, 0.4], [0.6], cost_delta=0.1)

    def test_empty_samples_raise(self):
        gate = EmpiricalGate()
        with pytest.raises(ValueError):
            gate.evaluate([], [], cost_delta=0.1)

    def test_test_scores_mismatch_raise(self):
        gate = EmpiricalGate()
        with pytest.raises(ValueError):
            gate.evaluate([0.5] * 4, [0.6] * 4, cost_delta=0.1,
                          parent_test_scores=[0.5] * 3,
                          candidate_test_scores=[0.6] * 4)

    def test_result_type_and_fields(self):
        gate = EmpiricalGate()
        result = gate.evaluate([0.5] * 8, [0.6] * 8, cost_delta=1.0)
        assert isinstance(result, GateResult)
        assert isinstance(result.passed, bool)
        assert isinstance(result.g1_significance, float)
        assert isinstance(result.reason, str)
        assert result.ci_low <= result.ci_high
