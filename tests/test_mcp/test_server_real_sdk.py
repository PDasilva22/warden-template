"""End-to-end check against the real MCP SDK (skipped when it is not installed).

The other MCP tests inject a fake SDK, so they cannot notice when the wrapper and
the real API drift apart. This one starts the server as a client would: a
subprocess speaking JSON-RPC over stdio.
"""

import json
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("mcp")

SERVER = textwrap.dedent(
    """
    from warden.mcp_serve.server import WardenMCPServer

    class Harness:
        def check_budget(self, consumed_usd=0.0, consumed_steps=0):
            return {"within_budget": consumed_usd <= 1.0}

    WardenMCPServer(Harness()).serve()
    """
)


def test_real_sdk_lists_and_calls_tools():
    proc = subprocess.Popen(
        [sys.executable, "-c", SERVER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    def send(message):
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        proc.stdin.flush()

    def request(id_, method, params):
        send({"id": id_, "method": method, "params": params})
        for line in proc.stdout:
            reply = json.loads(line)
            if reply.get("id") == id_:
                return reply["result"]
        raise AssertionError(f"server closed: {proc.stderr.read()}")

    try:
        info = request(1, "initialize", {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        })
        assert info["serverInfo"]["name"] == "warden"
        send({"method": "notifications/initialized"})

        tools = request(2, "tools/list", {})["tools"]
        assert {t["name"] for t in tools} == {"run_contract", "check_budget", "get_audit"}

        ok = request(3, "tools/call", {
            "name": "check_budget", "arguments": {"consumed_usd": 2.0},
        })
        assert not ok.get("isError")
        assert "'within_budget': False" in ok["content"][0]["text"]

        # The harness above does not implement get_audit: an error, not a crash.
        missing = request(4, "tools/call", {"name": "get_audit", "arguments": {}})
        assert missing["isError"] is True
    finally:
        proc.kill()
        proc.communicate()
