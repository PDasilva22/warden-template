"""Tests for executable contracts: lifecycle, fingerprint, amendments, budget."""

import pytest

from warden.core.contracts import (
    Amendment,
    BudgetExceededError,
    Contract,
    ContractError,
    ContractState,
    InvalidTransitionError,
)


def make_contract(**overrides):
    defaults = dict(
        purpose="Summarize the quarterly report",
        scope="reports/q3.pdf",
        allowed_effects=["read_file", "write_summary"],
        forbidden_effects=["delete_file", "network_access"],
        budget_usd=5.0,
        budget_steps=50,
        timeout_seconds=600,
        tools=["read_file", "write_summary"],
        success_criteria=["summary_exists", "word_count>100"],
    )
    defaults.update(overrides)
    return Contract(**defaults)


class TestConstruction:
    def test_valid_contract(self):
        c = make_contract()
        assert c.state == ContractState.DRAFTING
        assert c.version == 1

    def test_requires_purpose(self):
        with pytest.raises(ContractError, match="purpose"):
            make_contract(purpose="")

    def test_requires_scope(self):
        with pytest.raises(ContractError, match="scope"):
            make_contract(scope="")

    def test_requires_positive_budget(self):
        with pytest.raises(ContractError, match="budget_usd"):
            make_contract(budget_usd=0)
        with pytest.raises(ContractError, match="budget_steps"):
            make_contract(budget_steps=-1)

    def test_requires_success_criteria(self):
        with pytest.raises(ContractError, match="success_criteria"):
            make_contract(success_criteria=[])

    def test_contradictory_effects_rejected(self):
        with pytest.raises(ContractError, match="Contradictory"):
            make_contract(
                allowed_effects=["delete_file"],
                forbidden_effects=["delete_file"],
            )


class TestFingerprint:
    def test_fingerprint_is_stable(self):
        c = make_contract()
        assert c.fingerprint == c.fingerprint

    def test_fingerprint_changes_with_commitment(self):
        c1 = make_contract(budget_usd=5.0)
        c2 = make_contract(budget_usd=10.0)
        assert c1.fingerprint != c2.fingerprint

    def test_fingerprint_ignores_runtime_state(self):
        c = make_contract()
        fp_before = c.fingerprint
        c.activate()
        c.pause()
        c.resume()
        assert c.fingerprint == fp_before

    def test_fingerprint_is_sha256_hex(self):
        c = make_contract()
        assert len(c.fingerprint) == 64
        int(c.fingerprint, 16)  # must be valid hex


class TestLifecycle:
    def test_happy_path(self):
        c = make_contract()
        c.activate()
        assert c.state == ContractState.ACTIVE
        c.pause()
        assert c.state == ContractState.PAUSED
        c.resume()
        assert c.state == ContractState.ACTIVE
        c.complete()
        assert c.state == ContractState.COMPLETED

    def test_fail_path(self):
        c = make_contract()
        c.activate()
        c.fail()
        assert c.state == ContractState.FAILED

    def test_invalid_transition_raises(self):
        c = make_contract()
        with pytest.raises(InvalidTransitionError):
            c.complete()  # DRAFTING -> COMPLETED is invalid

    def test_completed_is_terminal(self):
        c = make_contract()
        c.activate()
        c.complete()
        with pytest.raises(InvalidTransitionError):
            c.pause()

    def test_failed_is_terminal(self):
        c = make_contract()
        c.activate()
        c.fail()
        with pytest.raises(InvalidTransitionError):
            c.resume()


class TestAmendments:
    def test_amend_creates_new_version(self):
        c = make_contract()
        c2 = c.amend({"budget_usd": 10.0}, approver="alice", reason="scope grew")
        assert c2.version == 2
        assert c.version == 1  # original unchanged
        assert c.budget_usd == 5.0
        assert c2.budget_usd == 10.0

    def test_amend_requires_approver(self):
        c = make_contract()
        with pytest.raises(ContractError, match="approver"):
            c.amend({"budget_usd": 10.0}, approver="", reason="x")

    def test_amend_requires_reason(self):
        c = make_contract()
        with pytest.raises(ContractError, match="reason"):
            c.amend({"budget_usd": 10.0}, approver="alice", reason="")

    def test_amendment_recorded(self):
        c = make_contract()
        c2 = c.amend({"budget_usd": 10.0}, approver="alice", reason="scope grew")
        assert len(c2.amendments) == 1
        assert isinstance(c2.amendments[0], Amendment)
        assert c2.amendments[0].approver == "alice"
        assert c2.amendments[0].changes == {"budget_usd": 10.0}

    def test_amend_changes_fingerprint(self):
        c = make_contract()
        c2 = c.amend({"budget_usd": 10.0}, approver="alice", reason="x")
        assert c2.fingerprint != c.fingerprint

    def test_cannot_amend_runtime_state(self):
        c = make_contract()
        c.activate()
        c2 = c.amend({"state": "COMPLETED"}, approver="alice", reason="sneaky")
        # state is not amendable; it stays ACTIVE
        assert c2.state == ContractState.ACTIVE


class TestBudget:
    def test_within_budget(self):
        c = make_contract(budget_usd=5.0, budget_steps=50)
        assert c.check_budget(consumed_usd=3.0, consumed_steps=20) is True

    def test_usd_exceeded_fail_closed(self):
        c = make_contract(budget_usd=5.0, budget_steps=50)
        assert c.check_budget(consumed_usd=5.01, consumed_steps=10) is False

    def test_steps_exceeded_fail_closed(self):
        c = make_contract(budget_usd=5.0, budget_steps=50)
        assert c.check_budget(consumed_usd=1.0, consumed_steps=51) is False

    def test_remaining(self):
        c = make_contract(budget_usd=5.0, budget_steps=50)
        assert c.remaining_usd(2.0) == 3.0
        assert c.remaining_steps(20) == 30
        assert c.remaining_usd(10.0) == 0.0  # never negative
        assert c.remaining_steps(100) == 0


class TestEffectPermissions:
    def test_allowed_effect(self):
        c = make_contract()
        assert c.allows_effect("read_file") is True

    def test_forbidden_effect_denied(self):
        c = make_contract()
        assert c.allows_effect("delete_file") is False

    def test_unknown_effect_denied_fail_closed(self):
        c = make_contract()
        assert c.allows_effect("rm_rf") is False

    def test_allows_tool(self):
        c = make_contract()
        assert c.allows_tool("read_file") is True
        assert c.allows_tool("bash") is False  # not in tools list