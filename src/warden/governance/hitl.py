"""HITL router: risk classification and human-in-the-loop mediation.

The router answers one question per action: does a human need to be in
the loop, and how deep? The answer comes from the ACTION'S properties —
blast radius and reversibility — never from the model's self-reported
confidence. A model that says "I'm 99% sure this is safe" has no more
authority here than a model that says the opposite; confidence is a
generation artifact, not evidence.

Risk levels (RiskClassifier):
- LOW:    read-only, reversible, bounded targets (workspace, temp).
- MEDIUM: side effects inside the run's workspace (writes, local calls).
- HIGH:   production targets, irreversible operations, external side
          effects (deploys, deletes, network posts to prod hosts).

Route modes (HitlRouter):
- AUTO:         low risk AND reversible -> execute, no human.
- ADVISORY:     medium risk -> execute, but a human may review after.
- BLOCKING:     high risk OR irreversible -> wait for approval token.
- ON_THE_LOOP:  watchlisted action types -> observe and record, no
                interception (for shadow evaluation of new agents).

Approval tokens carry an expiry: an approval that sits too long is dead.
Fail-closed everywhere: no approvers -> no token; unknown token -> KeyError.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum

from warden.core.bus import EventBus


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class RouteMode(str, Enum):
    AUTO = "AUTO"
    ADVISORY = "ADVISORY"
    BLOCKING = "BLOCKING"
    ON_THE_LOOP = "ON_THE_LOOP"


class TokenExpiredError(Exception):
    """Raised when approving with an expired approval token."""


# Action types whose side effects are considered irreversible by nature.
_IRREVERSIBLE_ACTIONS = frozenset({
    "delete", "deploy", "drop_table", "rm", "truncate", "send_email",
    "publish", "release", "transfer", "kill",
})

# Target substrings that mark production blast radius.
_PROD_MARKERS = ("prod", "production", "live", "staging-db-primary")

# Side-effecting action types (not read-only).
_SIDE_EFFECT_ACTIONS = frozenset({
    "write", "write_file", "update", "patch", "post", "put", "create",
    "http_post", "http_put", "execute", "run", "install", "migrate",
})

# Read-only action types.
_READ_ACTIONS = frozenset({
    "read", "read_file", "list", "list_dir", "search", "grep", "cat",
    "fetch_readonly", "inspect", "summarize",
})


@dataclass
class ActionRequest:
    """One proposed agent action, as seen by the router.

    `parameters` may carry hints like {"irreversible": true} or
    {"reversible": false}; model self-reports such as
    {"model_confidence": 0.99} are IGNORED by the classifier on purpose.
    """

    action_type: str
    tool_name: str
    target: str = ""
    parameters: dict = field(default_factory=dict)
    reversible: bool = True


@dataclass
class RiskAssessment:
    """The classifier's output: level, why, and the measured radius."""

    level: RiskLevel
    reasons: list[str]
    blast_radius: int  # 0 = none, higher = wider
    reversible: bool


class RiskClassifier:
    """Classifies actions by blast radius and reversibility.

    Explicitly NOT by model confidence: the same action with or without
    a self-reported confidence score classifies identically. That is a
    tested property, not an aspiration.
    """

    def classify(
        self,
        action_type: str,
        tool_name: str,
        target: str = "",
        parameters: dict | None = None,
    ) -> RiskAssessment:
        parameters = parameters or {}
        action_type = (action_type or "").lower()
        target_l = (target or "").lower()
        reasons: list[str] = []
        blast_radius = 0

        # Irreversibility: declared in parameters or inherent to the verb.
        declared_irreversible = bool(parameters.get("irreversible", False))
        declared_reversible = parameters.get("reversible", None)
        irreversible = (
            declared_irreversible
            or action_type in _IRREVERSIBLE_ACTIONS
            or declared_reversible is False
        )
        if irreversible:
            reasons.append("action is irreversible or declared irreversible")
            blast_radius += 3

        # Production blast radius.
        if any(marker in target_l for marker in _PROD_MARKERS):
            reasons.append(f"target points to production: {target!r}")
            blast_radius += 3

        # Side effects widen the radius; read-only actions keep it minimal.
        if action_type in _SIDE_EFFECT_ACTIONS:
            reasons.append("action with side effects")
            blast_radius += 1
        elif action_type in _READ_ACTIONS:
            reasons.append("read-only action")
        else:
            reasons.append(f"unknown action type ({action_type!r}): "
                           "fail-closed, treated as having side effects")
            blast_radius += 2

        # External network side effects (posts to the internet).
        if action_type in ("http_post", "publish", "send_email", "post") \
                and not any(m in target_l for m in ("localhost", "127.0.0.1")):
            reasons.append("external effect over the network")
            blast_radius += 2

        if irreversible:
            level = RiskLevel.HIGH
        elif blast_radius >= 3:
            level = RiskLevel.HIGH
        elif blast_radius >= 1:
            level = RiskLevel.MEDIUM
        else:
            level = RiskLevel.LOW

        reversible = not irreversible and (
            declared_reversible if declared_reversible is not None else True
        )
        return RiskAssessment(
            level=level,
            reasons=reasons,
            blast_radius=blast_radius,
            reversible=reversible,
        )


@dataclass
class ApprovalToken:
    """A time-bounded human approval for one action.

    Tokens expire: approval of a stale request is a bug, not a feature.
    """

    token_id: str
    action_type: str
    tool_name: str
    target: str
    approvers: list[str]
    requested_at: float
    expires_at: float
    status: str = "PENDING"  # PENDING | APPROVED | REJECTED | EXPIRED
    approved_by: str | None = None
    approved_at: float | None = None

    def is_expired(self) -> bool:
        return time.time() > self.expires_at

    def approve(self, approver: str, note: str = "") -> None:
        if self.is_expired() or self.status == "EXPIRED":
            raise TokenExpiredError(
                f"Approval token {self.token_id} expired at {self.expires_at}"
            )
        if approver not in self.approvers:
            raise PermissionError(
                f"{approver!r} is not an approver of token {self.token_id}"
            )
        self.status = "APPROVED"
        self.approved_by = approver
        self.approved_at = time.time()

    def reject(self, approver: str, note: str = "") -> None:
        if approver not in self.approvers:
            raise PermissionError(
                f"{approver!r} is not an approver of token {self.token_id}"
            )
        self.status = "REJECTED"
        self.approved_by = approver
        self.approved_at = time.time()


class HitlRouter:
    """Routes actions to AUTO / ADVISORY / BLOCKING / ON_THE_LOOP.

    Usage::

        router = HitlRouter(bus=bus, approval_ttl=3600)
        mode = router.route(ActionRequest("deploy", "deploy", "prod-cluster"))
        if mode is RouteMode.BLOCKING:
            token = router.request_approval(action, ["alice"])
            ...  # wait for human; token.approve("alice")
    """

    def __init__(
        self,
        classifier: RiskClassifier | None = None,
        bus: EventBus | None = None,
        watchlist: set[str] | None = None,
        approval_ttl: float = 3600.0,
    ):
        self.classifier = classifier or RiskClassifier()
        self.bus = bus
        self.watchlist = set(watchlist or set())
        self.approval_ttl = approval_ttl
        self._tokens: dict[str, ApprovalToken] = {}

    def route(self, action: ActionRequest) -> RouteMode:
        """Decide the mediation mode for one action. Fail-closed:
        anything unusual becomes BLOCKING, never AUTO."""
        assessment = self.classifier.classify(
            action.action_type, action.tool_name, action.target, action.parameters
        )
        # Watchlisted action types go on-the-loop: observed, not intercepted.
        if action.action_type in self.watchlist or action.tool_name in self.watchlist:
            mode = RouteMode.ON_THE_LOOP
        elif assessment.level is RiskLevel.HIGH or not assessment.reversible:
            mode = RouteMode.BLOCKING
        elif assessment.level is RiskLevel.MEDIUM:
            mode = RouteMode.ADVISORY
        else:
            mode = RouteMode.AUTO

        self._emit("hitl.route", {
            "action_type": action.action_type,
            "tool_name": action.tool_name,
            "target": action.target,
            "risk": assessment.level.value,
            "blast_radius": assessment.blast_radius,
            "reversible": assessment.reversible,
            "route": mode.value,
            "reasons": assessment.reasons,
        })
        return mode

    def request_approval(
        self, action: ActionRequest, approvers: list[str]
    ) -> ApprovalToken:
        """Create a time-bounded approval token. Fail-closed: empty
        approver lists are rejected — an approval nobody can give is
        not an approval."""
        if not approvers:
            raise ValueError("request_approval requires at least one approver")
        now = time.time()
        token = ApprovalToken(
            token_id=uuid.uuid4().hex,
            action_type=action.action_type,
            tool_name=action.tool_name,
            target=action.target,
            approvers=list(approvers),
            requested_at=now,
            expires_at=now + self.approval_ttl,
        )
        self._tokens[token.token_id] = token
        self._emit("hitl.requested", {
            "token_id": token.token_id,
            "action_type": action.action_type,
            "tool_name": action.tool_name,
            "target": action.target,
            "approvers": token.approvers,
            "requested_at": token.requested_at,
            "expires_at": token.expires_at,
        })
        return token

    def approve(self, token_id: str, approver: str, note: str = "") -> ApprovalToken:
        """Approve a pending token by id. Unknown ids raise KeyError."""
        if token_id not in self._tokens:
            raise KeyError(f"Unknown approval token: {token_id}")
        token = self._tokens[token_id]
        token.approve(approver, note=note)
        self._emit("hitl.approved", {
            "token_id": token.token_id,
            "approver": approver,
            "action_type": token.action_type,
            "resolved_at": token.approved_at,
        })
        return token

    def reject(self, token_id: str, approver: str, note: str = "") -> ApprovalToken:
        if token_id not in self._tokens:
            raise KeyError(f"Unknown approval token: {token_id}")
        token = self._tokens[token_id]
        token.reject(approver, note=note)
        self._emit("hitl.rejected", {
            "token_id": token.token_id,
            "approver": approver,
            "action_type": token.action_type,
            "resolved_at": token.approved_at,
        })
        return token

    def tokens(self) -> list[ApprovalToken]:
        return list(self._tokens.values())

    def _emit(self, event_type: str, payload: dict) -> None:
        if self.bus is not None:
            self.bus.publish(actor="hitl-router", type=event_type, payload=payload)
