"""Tests for the default-deny sandbox: three axes, typed violations, audit."""

import pytest

from warden.governance.audit import AuditTrail
from warden.governance.sandbox import (
    SandboxGuard,
    SandboxPolicy,
    SandboxResult,
    SandboxViolation,
    SandboxedRunner,
    ViolationAxis,
    ViolationReason,
)


def make_policy(**kw):
    base = dict(network=False, filesystem=set(), processes=0)
    base.update(kw)
    return SandboxPolicy(**base)


class TestSandboxPolicy:
    def test_default_is_deny_all(self):
        p = SandboxPolicy()
        assert p.network is False
        assert p.filesystem == set()
        assert p.processes == 0

    def test_policy_fields(self):
        p = SandboxPolicy(network=True, filesystem={"/tmp"}, processes=2)
        assert p.network is True
        assert p.filesystem == {"/tmp"}
        assert p.processes == 2


class TestFilesystemAxis:
    def test_read_outside_allowlist_violates_not_allowed(self, tmp_path):
        runner = SandboxedRunner()
        result = runner.run(
            lambda g: g.read(str(tmp_path / "secret.txt")),
            make_policy(filesystem={"/allowed"}),
        )
        assert result.ok is False
        assert len(result.violations) == 1
        v = result.violations[0]
        assert v.axis == ViolationAxis.READ
        assert v.reason == ViolationReason.NOT_ALLOWED

    def test_write_outside_allowlist_violates(self, tmp_path):
        runner = SandboxedRunner()
        result = runner.run(
            lambda g: g.write(str(tmp_path / "x.txt"), "data"),
            make_policy(filesystem={"/allowed"}),
        )
        assert result.ok is False
        assert result.violations[0].axis == ViolationAxis.WRITE
        assert result.violations[0].reason == ViolationReason.NOT_ALLOWED

    def test_read_inside_allowlist_succeeds(self, tmp_path):
        target = tmp_path / "ok.txt"
        target.write_text("hello")
        runner = SandboxedRunner()
        result = runner.run(
            lambda g: g.read(str(target)),
            make_policy(filesystem={str(tmp_path)}),
        )
        assert result.ok is True
        assert result.violations == []
        assert result.output == "hello"

    def test_subpath_of_allowed_dir_is_allowed(self, tmp_path):
        subdir = tmp_path / "sub"
        subdir.mkdir()
        (subdir / "f.txt").write_text("nested")
        runner = SandboxedRunner()
        result = runner.run(
            lambda g: g.read(str(subdir / "f.txt")),
            make_policy(filesystem={str(tmp_path)}),
        )
        assert result.ok is True

    def test_deny_path_overrides_allow(self, tmp_path):
        secret = tmp_path / "secret.txt"
        secret.write_text("top")
        runner = SandboxedRunner()
        result = runner.run(
            lambda g: g.read(str(secret)),
            SandboxPolicy(
                network=False,
                filesystem={str(tmp_path)},
                processes=0,
                deny_paths={str(secret)},
            ),
        )
        assert result.ok is False
        assert result.violations[0].reason == ViolationReason.DENY_LIST
        assert result.violations[0].axis == ViolationAxis.READ

    def test_write_creates_file_when_allowed(self, tmp_path):
        target = tmp_path / "new.txt"
        runner = SandboxedRunner()
        result = runner.run(
            lambda g: g.write(str(target), "payload"),
            make_policy(filesystem={str(tmp_path)}),
        )
        assert result.ok is True
        assert target.read_text() == "payload"


class TestNetworkAxis:
    def test_network_denied_by_default(self):
        runner = SandboxedRunner()
        result = runner.run(lambda g: g.network("example.com"), make_policy())
        assert result.ok is False
        v = result.violations[0]
        assert v.axis == ViolationAxis.NETWORK
        assert v.reason == ViolationReason.DENY_LIST

    def test_network_allowed_when_policy_enables(self):
        runner = SandboxedRunner()
        result = runner.run(
            lambda g: g.network("example.com"),
            make_policy(network=True),
        )
        assert result.ok is True
        assert result.output is True


class TestToolProcessAxis:
    def test_process_cap_enforced(self):
        runner = SandboxedRunner()

        def cmd(g):
            a = g.tool("lint")
            b = g.tool("lint")
            c = g.tool("lint")  # cap=2 -> violation
            return [a, b, c]

        result = runner.run(cmd, make_policy(processes=2))
        assert result.ok is False
        assert result.output == [True, True, False]
        v = result.violations[0]
        assert v.axis == ViolationAxis.TOOL
        assert v.reason == ViolationReason.DENY_LIST

    def test_tool_not_in_allowlist_violates_not_allowed(self):
        runner = SandboxedRunner()
        result = runner.run(
            lambda g: g.tool("rm_rf"),
            SandboxPolicy(network=False, filesystem=set(), processes=5,
                          allowed_tools={"lint"}),
        )
        assert result.ok is False
        v = result.violations[0]
        assert v.axis == ViolationAxis.TOOL
        assert v.reason == ViolationReason.NOT_ALLOWED

    def test_tool_allowed_when_listed(self):
        runner = SandboxedRunner()
        result = runner.run(
            lambda g: g.tool("lint"),
            SandboxPolicy(network=False, filesystem=set(), processes=5,
                          allowed_tools={"lint"}),
        )
        assert result.ok is True


class TestRunnerBehavior:
    def test_result_type(self):
        runner = SandboxedRunner()
        result = runner.run(lambda g: True, make_policy())
        assert isinstance(result, SandboxResult)
        assert result.ok is True

    def test_multiple_violations_collected(self, tmp_path):
        runner = SandboxedRunner()

        def cmd(g):
            g.read(str(tmp_path / "a"))
            g.write(str(tmp_path / "b"), "x")
            g.network("evil.example")
            return "done"

        result = runner.run(cmd, make_policy())
        assert result.ok is False
        assert len(result.violations) == 3
        axes = {v.axis for v in result.violations}
        assert axes == {ViolationAxis.READ, ViolationAxis.WRITE,
                        ViolationAxis.NETWORK}

    def test_violations_logged_to_audit_trail(self, tmp_path):
        audit = AuditTrail(run_id="run-sb", path=tmp_path / "audit.jsonl")
        runner = SandboxedRunner(audit=audit)
        runner.run(lambda g: g.network("x"), make_policy())
        violations = audit.events(action="SANDBOX_VIOLATION")
        assert len(violations) == 1
        ev = violations[0]
        assert ev.params["reason"] == ViolationReason.DENY_LIST.value
        assert ev.params["axis"] == ViolationAxis.NETWORK.value
        assert ev.verdict == "DENY"
        assert audit.verify()

    def test_no_violation_no_audit_event(self, tmp_path):
        audit = AuditTrail(run_id="run-sb", path=tmp_path / "audit.jsonl")
        runner = SandboxedRunner(audit=audit)
        runner.run(lambda g: True, make_policy())
        assert audit.events(action="SANDBOX_VIOLATION") == []

    def test_honest_declaration_present(self):
        # La declaración honesta debe vivir en el docstring del módulo:
        # esto NO es una frontera de seguridad contra código hostil.
        import warden.governance.sandbox as mod
        assert "NO es una frontera de seguridad" in (mod.__doc__ or "")


class TestViolationData:
    def test_violation_fields(self):
        v = SandboxViolation(
            reason=ViolationReason.NOT_ALLOWED,
            axis=ViolationAxis.READ,
            detail="path not in allowlist",
        )
        assert isinstance(v, SandboxViolation)
        assert v.timestamp > 0

    def test_guard_exposed_in_context(self):
        # run() pasa un SandboxGuard al comando.
        runner = SandboxedRunner()
        seen = {}

        def cmd(g):
            seen["guard"] = isinstance(g, SandboxGuard)
            return None

        runner.run(cmd, make_policy())
        assert seen["guard"] is True
