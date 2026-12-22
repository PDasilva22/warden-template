"""MCP server wrapper: exposes harness tools through the MCP SDK v2.

The MCP SDK is imported lazily: if it is not installed, this degrades with a
clear message naming the `mcp` extra (`pip install -e '.[mcp]'` from your fork).

Exposed tools:
  - run_contract: creates and activates a governable contract.
  - check_budget: checks the contract's remaining budget.
  - get_audit: reads audit trail events.

WardenMCPServer does not import the MCP SDK at module level
(ADR-0002: zero-dependency core). The import happens in build_sdk_server.
"""

from __future__ import annotations

from typing import Any

from warden import __version__


class MCPSdkMissingError(RuntimeError):
    """Clear error for when the MCP SDK is not available."""

    def __init__(self, reason: str = "MCP SDK not installed") -> None:
        self.reason = reason
        super().__init__(
            f"{reason}. Install the extra from your checkout: pip install -e '.[mcp]'"
        )


class WardenMCPServer:
    """MCP wrapper for the harness tools.

    Args:
        harness: object with the methods run_contract, check_budget, get_audit.
        sdk: MCP SDK module (for tests). If None, it is imported lazily.
        _force_missing: for tests only (simulates a missing SDK).
    """

    # Tool definitions (plain JSON Schema, without importing the SDK)
    _TOOLS: list[dict[str, Any]] = [
        {
            "name": "run_contract",
            "description": "Create and activate a governable contract for an agent.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "purpose": {"type": "string", "description": "Purpose of the contract (why)"},
                    "scope": {"type": "string", "description": "Scope (where)"},
                    "allowed_effects": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Allowed effects",
                    },
                    "forbidden_effects": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Forbidden effects",
                    },
                    "budget_usd": {"type": "number", "description": "Budget in USD"},
                    "budget_steps": {"type": "integer", "description": "Budget in steps"},
                    "success_criteria": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Success criteria",
                    },
                    "tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Allowed tools",
                    },
                    "timeout_seconds": {
                        "type": "integer",
                        "description": "Timeout in seconds",
                    },
                },
                "required": [
                    "purpose", "scope", "budget_usd", "budget_steps",
                    "success_criteria", "allowed_effects", "forbidden_effects",
                ],
            },
        },
        {
            "name": "check_budget",
            "description": "Check whether the contract's budget is within its limits.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "consumed_usd": {
                        "type": "number",
                        "description": "USD consumed so far",
                    },
                    "consumed_steps": {
                        "type": "integer",
                        "description": "Steps consumed",
                    },
                },
            },
        },
        {
            "name": "get_audit",
            "description": "Read audit trail events to verify governance.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of events to return",
                        "default": 50,
                    },
                },
            },
        },
    ]

    def __init__(
        self,
        harness: Any,
        sdk: Any | None = None,
        _force_missing: bool = False,
    ) -> None:
        self.harness = harness
        self._sdk = sdk
        self._force_missing = _force_missing
        self._mcp_module: Any | None = None

    @property
    def sdk_available(self) -> bool:
        """True if the MCP SDK is available (injected or importable)."""
        if self._sdk is not None:
            return True
        if self._force_missing:
            return False
        if self._mcp_module is not None:
            return True
        # Lazy check: try the import without letting the error out
        try:
            import mcp as mod  # noqa: F401
            self._mcp_module = mod
            return True
        except ImportError:
            return False

    def list_tools(self) -> list[dict[str, Any]]:
        """Return the tool definitions (JSON Schema, no SDK needed)."""
        return list(self._TOOLS)

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run a harness tool (pure dispatch, no SDK needed).

        Args:
            name: tool name (run_contract, check_budget, get_audit).
            arguments: tool parameters.

        Returns:
            Dict with the tool's result.

        Raises:
            KeyError: if the name is not in the tool registry.
            RuntimeError: if the harness does not expose the method.
        """
        registered = {t["name"] for t in self._TOOLS}
        if name not in registered:
            raise KeyError(f"Unknown MCP tool: {name!r}")
        handler = getattr(self.harness, name, None)
        if handler is None:
            raise RuntimeError(
                f"The harness does not expose the tool '{name}'. "
                "Check that the harness object has this method."
            )
        return self._dispatch(handler, arguments)

    @staticmethod
    def _dispatch(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
        """Adapt the call to the harness to the method's signature.

        - No parameters: handler().
        - Argument keys matching named parameters: handler(**arguments).
        - A single positional parameter: receives the whole arguments dict.
        """
        import inspect as _inspect

        sig = _inspect.signature(handler)
        params = list(sig.parameters.values())
        if not params:
            return handler()
        has_var_keyword = any(p.kind == p.VAR_KEYWORD for p in params)
        named = [
            p for p in params
            if p.kind in (_inspect.Parameter.POSITIONAL_ONLY, _inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if has_var_keyword:
            return handler(**arguments)
        if arguments and set(arguments) <= {p.name for p in named}:
            return handler(**arguments)
        if not arguments and all(p.default is not _inspect.Parameter.empty for p in named):
            return handler()
        return handler(arguments)

    def build_sdk_server(self) -> Any:
        """Build the real MCP server (v2) with the registered tools.

        If the MCP SDK is not available, raises MCPSdkMissingError with a
        clear message naming the extra to install.
        """
        if not self.sdk_available:
            raise MCPSdkMissingError("MCP SDK not available")

        # Lazy import of the MCP SDK
        if self._sdk is not None:
            sdk_mod = self._sdk
        else:
            from mcp import server as sdk_mod  # lazy: Server lives in mcp.server

        # Prepare the callbacks for the MCP v2 server
        on_list_tools = self._make_on_list_tools(sdk_mod)
        on_call_tool = self._make_on_call_tool()

        # SDK v2 takes the on_list_tools/on_call_tool callbacks in the constructor
        server = sdk_mod.Server(
            name="warden",
            version=__version__,
            on_list_tools=on_list_tools,
            on_call_tool=on_call_tool,
        )
        return server

    def _make_on_list_tools(self, sdk_mod: Any) -> Any:
        """Create the on_list_tools callback (types are imported lazily: they are
        only resolved when the callback is invoked in a real MCP context)."""

        async def on_list_tools_impl(*args, **kwargs):
            try:
                from mcp.types import ListToolsResult
                ToolCls = None
                try:
                    from mcp.types import Tool as ToolCls
                except ImportError:
                    ToolCls = None
            except ImportError:
                ListToolsResult = None
                ToolCls = None
            ToolCls = ToolCls or getattr(sdk_mod, "Tool", None) or self._FallbackTool
            tools = [
                ToolCls(
                    name=t["name"],
                    description=t["description"],
                    inputSchema=t["inputSchema"],
                )
                for t in self._TOOLS
            ]
            if ListToolsResult is not None:
                return ListToolsResult(tools=tools, nextCursor=None)
            from types import SimpleNamespace
            return SimpleNamespace(tools=tools, nextCursor=None)

        return on_list_tools_impl

    def _make_on_call_tool(self) -> Any:
        """Create the on_call_tool callback, which dispatches to the harness.

        The SDK types are imported inside the impl (lazy): in tests with a
        fake SDK the callback is never invoked and the real one is not needed.
        """

        async def on_call_tool_impl(_ctx, request):
            from mcp.types import CallToolResult, TextContent

            name = request.name
            arguments = request.arguments or {}
            try:
                result = self.call_tool(name, arguments)
                return CallToolResult(
                    content=[TextContent(type="text", text=str(result))],
                    is_error=False,
                )
            except (KeyError, RuntimeError) as exc:
                return CallToolResult(
                    content=[TextContent(type="text", text=str(exc))],
                    is_error=True,
                )

        return on_call_tool_impl

    # -- fallback for tests with a fake SDK (when it is not injected) -------

    class _FallbackTool:
        """Fake tool for when the MCP SDK is not installed."""

        def __init__(
            self, name: str, description: str, inputSchema: dict[str, Any]
        ) -> None:
            self.name = name
            self.description = description
            self.inputSchema = inputSchema

    # -- serve (entry point) -----------------------------------------------

    def serve(self, transport: str = "stdio") -> None:
        """Run the MCP server over stdio (the only supported transport).

        Any other transport raises ValueError.
        If the SDK is not available, raises MCPSdkMissingError.
        """
        if transport != "stdio":
            raise ValueError(f"Unsupported MCP transport: {transport!r} (only 'stdio')")
        if not self.sdk_available:
            raise MCPSdkMissingError("MCP SDK not available for serve")

        server = self.build_sdk_server()
        # Server.run in SDK v2 needs low-level streams; in production you would
        # use runner.run() or streamable_http_app(). To keep it simple:
        if hasattr(server, "run"):
            from mcp.server.stdio import stdio_server
            import asyncio

            async def _run() -> None:
                async with stdio_server() as (read_stream, write_stream):
                    await server.run(
                        read_stream, write_stream, server.create_initialization_options()
                    )

            asyncio.run(_run())