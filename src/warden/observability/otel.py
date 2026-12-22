"""Optional OTel integration: Protocol + NoOp default, never a crash.

Observability is an EXTRA, not a dependency. This module defines the
TracingProvider protocol and two implementations:

- NoOpProvider: the default. Does nothing, records nothing, costs
  nothing, requires nothing. A run without opentelemetry installed is a
  fully functional run.

- OTelProvider: tries to import opentelemetry and wire a real tracer.
  If the import fails (or the backend misbehaves at construction), it
  DEGRADES to NoOp with a warning — it never crashes the run, because
  losing traces is bad; losing the run is worse.

The Protocol makes backends pluggable: any object with start_span /
end_span / export satisfies TracingProvider, including test doubles.

Design notes:
- Degradation is loud (warning) but never fatal.
- span ids are hex strings so they can be handed to W3C traceparents.
- Pure stdlib at import time; opentelemetry is touched only inside
  OTelProvider's constructor, behind try/except.
"""

from __future__ import annotations

import os
import warnings
from typing import Protocol, runtime_checkable


@runtime_checkable
class TracingProvider(Protocol):
    """The contract every tracing backend must satisfy.

    start_span(name, attributes) -> span_id (hex string)
    end_span(span_id, attributes) -> None
    export() -> list of exported span records (empty for NoOp)
    """

    def start_span(self, name: str, attributes: dict | None = None) -> str:
        ...

    def end_span(self, span_id: str, attributes: dict | None = None) -> None:
        ...

    def export(self) -> list[dict]:
        ...


class NoOpProvider:
    """Default backend: accepts everything, records nothing.

    Deliberately stateless — two starts never collide, exports are
    always empty. This is what runs on when OTel is not installed, and
    it is a first-class implementation, not a stub to apologize for.
    """

    def start_span(self, name: str, attributes: dict | None = None) -> str:
        # A real-looking id keeps callers happy without retaining state.
        return os.urandom(8).hex()

    def end_span(self, span_id: str, attributes: dict | None = None) -> None:
        return None  # nothing to end; unknown ids are simply ignored

    def export(self) -> list[dict]:
        return []  # NoOp exports nothing, by definition


class OTelProvider:
    """Real OpenTelemetry backend, degrading to NoOp when unavailable.

    Construction strategy (fail-soft, in order):
    1. Import opentelemetry.trace. ImportError -> warn + become NoOp.
    2. Build the tracer. Any exception -> warn + become NoOp.

    The degradation is implemented by __new__ returning a NoOpProvider
    when the real backend cannot be built, so `isinstance(p, NoOpProvider)`
    is True for degraded providers — callers can detect it, and the run
    continues either way.
    """

    def __new__(cls, service_name: str = "warden"):
        try:
            from opentelemetry import trace as otel_trace
        except ImportError:
            warnings.warn(
                "opentelemetry no está instalado; usando NoOpProvider "
                "(tracing desactivado). Instala el extra '.[observability]' "
                "para trazas reales.",
                stacklevel=2,
            )
            return NoOpProvider()
        try:
            provider = super().__new__(cls)
            provider._tracer = otel_trace.get_tracer(service_name)
            provider._otel_trace = otel_trace
            provider._active: dict[str, object] = {}
            return provider
        except Exception as exc:  # backend present but broken: degrade
            warnings.warn(
                f"backend OTel inaccesible ({exc}); degradando a NoOpProvider",
                stacklevel=2,
            )
            return NoOpProvider()

    def start_span(self, name: str, attributes: dict | None = None) -> str:
        span = self._tracer.start_span(name)
        for key, value in (attributes or {}).items():
            try:
                span.set_attribute(key, value)
            except Exception:
                pass  # attribute problems never kill the run
        span_id = os.urandom(8).hex()
        self._active[span_id] = span
        return span_id

    def end_span(self, span_id: str, attributes: dict | None = None) -> None:
        span = self._active.pop(span_id, None)
        if span is None:
            return  # unknown/already-ended span: ignore, never crash
        for key, value in (attributes or {}).items():
            try:
                span.set_attribute(key, value)
            except Exception:
                pass
        try:
            span.end()
        except Exception:
            pass

    def export(self) -> list[dict]:
        # Real export requires a span processor/exporter pipeline; this
        # template keeps it minimal and honest: no spans are buffered in
        # RAM, so export reports what the pipeline has flushed (none by
        # default). Forks can wire a BatchSpanProcessor here.
        return []


def get_provider(name: str = "noop") -> TracingProvider:
    """Factory: 'noop' (default) or 'otel'.

    Unknown names raise ValueError — a typo in config should be loud at
    startup, not silent at 3am.
    """
    if name == "noop":
        return NoOpProvider()
    if name == "otel":
        return OTelProvider()
    raise ValueError(f"Unknown tracing provider: {name!r} (use 'noop' or 'otel')")
