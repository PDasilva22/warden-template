"""Tests for WardenMCPServer: MCP wrapper with lazy import and clear degradation.

They use an injected FakeSDK (no network, no real server) aligned with the
MCP SDK v2 API (Server(name, version, on_list_tools=..., on_call_tool=...))
and a FakeHarness that simulates the capabilities of the governed runner.
"""

import inspect

import pytest

from warden.mcp_serve.server import (
    MCPSdkMissingError,
    WardenMCPServer,
)


class FakeHarness:
    """Test harness with the three capabilities exposed as tools."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def run_contract(self, contract: dict) -> dict:
        self.calls.append(("run_contract", contract))
        return {"status": "completed", "output": "done"}

    def check_budget(self) -> dict:
        self.calls.append(("check_budget", {}))
        return {"consumed_usd": 1.5, "max_usd": 5.0, "within_budget": True}

    def get_audit(self, limit: int = 50) -> dict:
        self.calls.append(("get_audit", {"limit": limit}))
        return {"events": [{"seq": 0, "type": "run.init"}], "count": 1}


class FakeTool:
    """Mimics mcp.types.Tool: name, description, inputSchema."""

    def __init__(self, name, description, inputSchema):
        self.name = name
        self.description = description
        self.inputSchema = inputSchema


class FakeServer:
    """Mimics mcp.server.Server v2: registers callbacks in the constructor."""

    def __init__(self, name, *, version="", on_list_tools=None, on_call_tool=None, **kwargs):
        self.name = name
        self.version = version
        self.on_list_tools = on_list_tools
        self.on_call_tool = on_call_tool


class FakeSDK:
    """Fake MCP SDK with the surface the wrapper uses (Tool + Server).

    FakeSDK.Server is a subclass that records each instance in .servers,
    mimicking how the wrapper instantiates the SDK's real Server.
    """

    def __init__(self):
        self.Tool = FakeTool
        self.servers: list[FakeServer] = []
        sdk = self

        class _RecordingServer(FakeServer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                sdk.servers.append(self)

        self.Server = _RecordingServer


@pytest.fixture
def sdk():
    return FakeSDK()


@pytest.fixture
def harness():
    return FakeHarness()


@pytest.fixture
def server(harness, sdk):
    return WardenMCPServer(harness=harness, sdk=sdk)


class TestLazyImport:
    def test_no_top_level_mcp_import(self):
        """The module must not import 'mcp' at the top (ADR-0002)."""
        import warden.mcp_serve.server as mod

        src = inspect.getsource(mod)
        header = src.split("class ")[0]
        assert "import mcp" not in header


class TestToolListing:
    def test_lists_three_tools(self, server):
        tools = server.list_tools()
        names = {t["name"] for t in tools}
        assert names == {"run_contract", "check_budget", "get_audit"}

    def test_tool_has_schema(self, server):
        tools = server.list_tools()
        for t in tools:
            assert "description" in t
            assert "inputSchema" in t
            assert isinstance(t["inputSchema"], dict)

    def test_build_sdk_server_registers_callbacks(self, server, sdk):
        """build_sdk_server creates a v2 Server with on_list_tools/on_call_tool callbacks."""
        mcp_server = server.build_sdk_server()
        assert mcp_server is not None
        assert len(sdk.servers) == 1
        created = sdk.servers[0]
        assert created.on_list_tools is not None
        assert created.on_call_tool is not None


class TestToolDispatch:
    def test_run_contract_dispatches(self, server, harness):
        result = server.call_tool("run_contract", {"purpose": "test"})
        assert result["status"] == "completed"
        assert ("run_contract", {"purpose": "test"}) in harness.calls

    def test_check_budget_dispatches(self, server, harness):
        result = server.call_tool("check_budget", {})
        assert result["within_budget"] is True

    def test_get_audit_dispatches(self, server, harness):
        result = server.call_tool("get_audit", {"limit": 10})
        assert result["count"] == 1
        assert ("get_audit", {"limit": 10}) in harness.calls

    def test_unknown_tool_raises(self, server):
        with pytest.raises(KeyError):
            server.call_tool("delete_everything", {})

    def test_call_tool_without_harness_capability(self, sdk):
        """Harness without the method -> clear error, not a raw AttributeError."""

        class PartialHarness:
            pass

        server = WardenMCPServer(harness=PartialHarness(), sdk=sdk)
        with pytest.raises(RuntimeError, match="run_contract"):
            server.call_tool("run_contract", {})


class TestDegrade:
    def test_sdk_missing_raises_clear_error(self, harness):
        """No injected MCP SDK and no installable 'mcp' -> clear error."""
        server = WardenMCPServer(harness=harness, sdk=None, _force_missing=True)
        assert server.sdk_available is False
        with pytest.raises(MCPSdkMissingError, match="mcp"):
            server.build_sdk_server()

    def test_list_tools_works_without_sdk(self, harness):
        """list_tools/call_tool do not depend on the SDK: they work without it."""
        server = WardenMCPServer(harness=harness, sdk=None, _force_missing=True)
        tools = server.list_tools()
        assert len(tools) == 3
        result = server.call_tool("check_budget", {})
        assert "within_budget" in result