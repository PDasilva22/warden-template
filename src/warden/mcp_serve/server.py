"""MCP server wrapper: expone herramientas del harness vía MCP SDK v2.

Import lazy del SDK MCP: si no está instalado, degrade con mensaje claro
mencionando el extra `mcp` (`pip install -e '.[mcp]'` desde tu fork).

Tools expuestos:
  - run_contract: crea y activa un contrato gobernable.
  - check_budget: verifica presupuesto restante del contrato.
  - get_audit: lee eventos del audit trail.

La clase WardenMCPServer no importa el SDK MCP en la cabecera del módulo
(ADR-0002: zero-dependency core). El import se realiza dentro de build_sdk_server.
"""

from __future__ import annotations

from typing import Any

from warden import __version__


class MCPSdkMissingError(RuntimeError):
    """Error claro cuando el SDK MCP no está disponible."""

    def __init__(self, reason: str = "MCP SDK no instalado") -> None:
        self.reason = reason
        super().__init__(
            f"{reason}. Install the extra from your checkout: pip install -e '.[mcp]'"
        )


class WardenMCPServer:
    """Wrapper MCP para las herramientas del harness.

    Args:
        harness: objeto con los métodos run_contract, check_budget, get_audit.
        sdk: módulo SDK MCP (para tests). Si None, se importa lazy.
        _force_missing: parámetro solo para tests (simula ausencia del SDK).
    """

    # Definición de tools (JSON Schema puro, sin importar el SDK)
    _TOOLS: list[dict[str, Any]] = [
        {
            "name": "run_contract",
            "description": "Crea y activa un contrato gobernable para un agente.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "purpose": {"type": "string", "description": "Propósito del contrato (por qué)"},
                    "scope": {"type": "string", "description": "Ámbito (dónde)"},
                    "allowed_effects": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Efectos permitidos",
                    },
                    "forbidden_effects": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Efectos prohibidos",
                    },
                    "budget_usd": {"type": "number", "description": "Presupuesto USD"},
                    "budget_steps": {"type": "integer", "description": "Presupuesto de pasos"},
                    "success_criteria": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Criterios de éxito",
                    },
                    "tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Herramientas permitidas",
                    },
                    "timeout_seconds": {
                        "type": "integer",
                        "description": "Timeout en segundos",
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
            "description": "Verifica si el presupuesto del contrato está dentro de los límites.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "consumed_usd": {
                        "type": "number",
                        "description": "USD consumidos hasta ahora",
                    },
                    "consumed_steps": {
                        "type": "integer",
                        "description": "Pasos consumidos",
                    },
                },
            },
        },
        {
            "name": "get_audit",
            "description": "Lee eventos del audit trail para verificación de gobernanza.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Máximo de eventos a devolver",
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
        """True si el SDK MCP está disponible (inyectado o importable)."""
        if self._sdk is not None:
            return True
        if self._force_missing:
            return False
        if self._mcp_module is not None:
            return True
        # Lazy check: intentar import sin que se lance error
        try:
            import mcp as mod  # noqa: F401
            self._mcp_module = mod
            return True
        except ImportError:
            return False

    def list_tools(self) -> list[dict[str, Any]]:
        """Devuelve las definiciones de tools (JSON Schema, no requiere SDK)."""
        return list(self._TOOLS)

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Ejecuta una herramienta del harness (dispatch puro, no requiere SDK).

        Args:
            name: nombre de la herramienta (run_contract, check_budget, get_audit).
            arguments: parámetros de la herramienta.

        Returns:
            Dict con el resultado de la herramienta.

        Raises:
            KeyError: si el nombre no está en el registro de herramientas.
            RuntimeError: si el harness no expone el método.
        """
        registered = {t["name"] for t in self._TOOLS}
        if name not in registered:
            raise KeyError(f"Herramienta MCP desconocida: {name!r}")
        handler = getattr(self.harness, name, None)
        if handler is None:
            raise RuntimeError(
                f"El harness no expone la herramienta '{name}'. "
                "Verifique que el objeto harness tenga este método."
            )
        return self._dispatch(handler, arguments)

    @staticmethod
    def _dispatch(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
        """Adapta la llamada al harness según la firma del método.

        - Sin parámetros: handler().
        - Claves de arguments que coinciden con parámetros nombrados: handler(**arguments).
        - Un único parámetro posicional: recibe el dict completo de arguments.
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
        """Construye el servidor MCP real (v2) con las herramientas registradas.

        Si el SDK MCP no está disponible, raises MCPSdkMissingError con
        mensaje claro que menciona el extra pip install.
        """
        if not self.sdk_available:
            raise MCPSdkMissingError("MCP SDK no disponible")

        # Lazy import del SDK MCP
        if self._sdk is not None:
            sdk_mod = self._sdk
        else:
            from mcp import server as sdk_mod  # lazy: Server vive en mcp.server

        # Preparar callbacks para el servidor MCP v2
        on_list_tools = self._make_on_list_tools(sdk_mod)
        on_call_tool = self._make_on_call_tool()

        # El SDK v2 acepta callbacks on_list_tools/on_call_tool en el constructor
        server = sdk_mod.Server(
            name="warden",
            version=__version__,
            on_list_tools=on_list_tools,
            on_call_tool=on_call_tool,
        )
        return server

    def _make_on_list_tools(self, sdk_mod: Any) -> Any:
        """Crea el callback on_list_tools (el import de tipos es lazy:
        solo se resuelve cuando el callback se invoca en un contexto MCP real)."""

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
        """Crea el callback on_call_tool que dispatcha al harness.

        Los tipos del SDK se importan dentro del impl (lazy): en pruebas
        con SDK falso el callback nunca se invoca y no se necesita el real.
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

    # -- fallback para tests con SDK falso (cuando no se inyecta) -----------

    class _FallbackTool:
        """Tool fake para cuando el SDK MCP no está instalado."""

        def __init__(
            self, name: str, description: str, inputSchema: dict[str, Any]
        ) -> None:
            self.name = name
            self.description = description
            self.inputSchema = inputSchema

    # -- serve (punto de entrada) ------------------------------------------

    def serve(self, transport: str = "stdio") -> None:
        """Ejecuta el servidor MCP por stdio (el único transporte soportado).

        Cualquier otro transporte raises ValueError.
        Si el SDK no está disponible, raises MCPSdkMissingError.
        """
        if transport != "stdio":
            raise ValueError(f"Unsupported MCP transport: {transport!r} (only 'stdio')")
        if not self.sdk_available:
            raise MCPSdkMissingError("MCP SDK no disponible para serve")

        server = self.build_sdk_server()
        # El SDK v2 Server.run requiere streams de bajo nivel; en producción
        # usaría runner.run() o streamable_http_app(). Para simplificar:
        if hasattr(server, "run"):
            from mcp.server.stdio import stdio_server
            import asyncio

            async def _run() -> None:
                async with stdio_server() as (read_stream, write_stream):
                    await server.run(
                        read_stream, write_stream, server.create_initialization_options()
                    )

            asyncio.run(_run())