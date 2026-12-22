"""Tests for the HITL router: risk classification and routing modes."""

import pytest

from warden.core.bus import EventBus
from warden.governance.hitl import (
    ActionRequest,
    ApprovalToken,
    HitlRouter,
    RiskAssessment,
    RiskClassifier,
    RiskLevel,
    RouteMode,
    TokenExpiredError,
)


class TestRiskClassifier:
    def setup_method(self):
        self.classifier = RiskClassifier()

    def test_plain_read_is_low(self):
        assessment = self.classifier.classify(
            "read_file", "read_file", "/workspace/notes.md", {}
        )
        assert assessment.level == RiskLevel.LOW
        assert assessment.reversible is True

    def test_deploy_is_high(self):
        assessment = self.classifier.classify(
            "deploy", "deploy", "prod-cluster", {}
        )
        assert assessment.level == RiskLevel.HIGH

    def test_explicitly_irreversible_is_high(self):
        assessment = self.classifier.classify(
            "delete", "shell", "/data", {"irreversible": True}
        )
        assert assessment.level == RiskLevel.HIGH

    def test_reversible_false_escalates(self):
        assessment = self.classifier.classify(
            "update_row", "db_tool", "orders", {"reversible": False}
        )
        assert assessment.level == RiskLevel.HIGH
        assert assessment.reversible is False

    def test_side_effecting_write_is_medium(self):
        assessment = self.classifier.classify(
            "write_file", "write_file", "/workspace/out.txt", {}
        )
        assert assessment.level == RiskLevel.MEDIUM

    def test_production_target_escalates(self):
        assessment = self.classifier.classify(
            "http_post", "http_post", "https://prod.example.com/api", {}
        )
        assert assessment.level == RiskLevel.HIGH

    def test_classification_ignores_model_confidence(self):
        # Risk does NOT depend on the confidence the model declares:
        # the same action with or without confidence must classify the same.
        base = self.classifier.classify("write_file", "write_file", "/w/x", {})
        with_confidence = self.classifier.classify(
            "write_file", "write_file", "/w/x",
            {"model_confidence": 0.999, "self_reported_safe": True},
        )
        assert base.level == with_confidence.level

    def test_assessment_has_reasons(self):
        assessment = self.classifier.classify(
            "deploy", "deploy", "prod-cluster", {}
        )
        assert isinstance(assessment, RiskAssessment)
        assert assessment.reasons
        assert assessment.blast_radius >= 0


class TestHitlRouter:
    def test_low_reversible_routes_auto(self):
        router = HitlRouter()
        action = ActionRequest("read_file", "read_file", "/workspace/a.txt")
        assert router.route(action) == RouteMode.AUTO

    def test_medium_routes_advisory(self):
        router = HitlRouter()
        action = ActionRequest("write_file", "write_file", "/workspace/a.txt")
        assert router.route(action) == RouteMode.ADVISORY

    def test_high_routes_blocking(self):
        router = HitlRouter()
        action = ActionRequest("deploy", "deploy", "prod-cluster")
        assert router.route(action) == RouteMode.BLOCKING

    def test_irreversible_routes_blocking_even_if_action_looks_low(self):
        router = HitlRouter()
        action = ActionRequest(
            "read_file", "read_file", "/workspace/a.txt",
            parameters={"irreversible": True}, reversible=False,
        )
        assert router.route(action) == RouteMode.BLOCKING

    def test_watchlist_routes_on_the_loop(self):
        router = HitlRouter(watchlist={"summarize"})
        action = ActionRequest("summarize", "llm", "/workspace/a.txt")
        assert router.route(action) == RouteMode.ON_THE_LOOP

    def test_watchlist_by_tool_name(self):
        router = HitlRouter(watchlist={"shadow_tool"})
        action = ActionRequest("do_thing", "shadow_tool", "/w/x")
        assert router.route(action) == RouteMode.ON_THE_LOOP


class TestApprovalTokens:
    def test_request_creates_token_with_expiry(self):
        router = HitlRouter(approval_ttl=60.0)
        action = ActionRequest("deploy", "deploy", "prod")
        token = router.request_approval(action, ["alice"])
        assert isinstance(token, ApprovalToken)
        assert token.status == "PENDING"
        assert token.expires_at > token.requested_at
        assert token.approvers == ["alice"]
        assert not token.is_expired()

    def test_request_without_approvers_fails_closed(self):
        router = HitlRouter()
        action = ActionRequest("deploy", "deploy", "prod")
        with pytest.raises(ValueError):
            router.request_approval(action, [])

    def test_listed_approver_can_approve(self):
        router = HitlRouter()
        action = ActionRequest("deploy", "deploy", "prod")
        token = router.request_approval(action, ["alice", "bob"])
        token.approve("alice", note="looks fine")
        assert token.status == "APPROVED"
        assert token.approved_by == "alice"
        assert token.approved_at is not None

    def test_unlisted_approver_rejected(self):
        router = HitlRouter()
        action = ActionRequest("deploy", "deploy", "prod")
        token = router.request_approval(action, ["alice"])
        with pytest.raises(PermissionError):
            token.approve("mallory")

    def test_expired_token_cannot_approve(self):
        router = HitlRouter(approval_ttl=0.0)
        action = ActionRequest("deploy", "deploy", "prod")
        token = router.request_approval(action, ["alice"])
        assert token.is_expired()
        with pytest.raises(TokenExpiredError):
            token.approve("alice")

    def test_router_approve_by_token_id(self):
        router = HitlRouter()
        action = ActionRequest("deploy", "deploy", "prod")
        token = router.request_approval(action, ["alice"])
        router.approve(token.token_id, "alice")
        assert token.status == "APPROVED"

    def test_unknown_token_raises(self):
        router = HitlRouter()
        with pytest.raises(KeyError):
            router.approve("nope", "alice")


class TestHitlBusIntegration:
    def test_route_and_approval_emit_events(self, tmp_path):
        bus = EventBus(run_id="run-hitl", path=tmp_path / "bus.jsonl")
        router = HitlRouter(bus=bus)
        action = ActionRequest("deploy", "deploy", "prod")
        router.route(action)
        token = router.request_approval(action, ["alice"])
        router.approve(token.token_id, "alice")
        types = {e.type for e in bus.events()}
        assert "hitl.route" in types
        assert "hitl.requested" in types
        assert "hitl.approved" in types
        assert bus.verify_chain()

    def test_route_event_payload(self, tmp_path):
        bus = EventBus(run_id="run-hitl", path=tmp_path / "bus.jsonl")
        router = HitlRouter(bus=bus)
        action = ActionRequest("write_file", "write_file", "/workspace/a.txt")
        router.route(action)
        events = bus.events("hitl.route")
        assert len(events) == 1
        assert events[0].payload["route"] == RouteMode.ADVISORY.value
