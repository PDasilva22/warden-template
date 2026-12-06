"""Tests for the OTel layer: Protocol, NoOp default, graceful degradation."""

import warnings

import pytest

from warden.observability.otel import (
    NoOpProvider,
    OTelProvider,
    TracingProvider,
    get_provider,
)


class TestNoOpProvider:
    def test_satisfies_protocol(self):
        assert isinstance(NoOpProvider(), TracingProvider)

    def test_start_end_span_without_deps(self):
        provider = NoOpProvider()
        span_id = provider.start_span("op.name", {"key": "value"})
        assert isinstance(span_id, str)
        assert span_id  # non-empty
        provider.end_span(span_id, attributes={"result": "ok"})  # no raises

    def test_export_returns_empty(self):
        provider = NoOpProvider()
        span_id = provider.start_span("op")
        provider.end_span(span_id)
        assert provider.export() == []

    def test_noop_is_stateless_across_spans(self):
        provider = NoOpProvider()
        a = provider.start_span("a")
        b = provider.start_span("b")
        assert a != b
        provider.end_span(a)
        provider.end_span(b)
        assert provider.export() == []

    def test_end_unknown_span_does_not_crash(self):
        provider = NoOpProvider()
        provider.end_span("deadbeefdeadbeef")  # never raised


class TestOTelProviderDegradation:
    def test_degrades_to_noop_when_otel_missing(self, monkeypatch):
        # opentelemetry puede estar instalado en el entorno (site-packages);
        # la prueba bloquea la importación (sys.modules[...]=None provoca
        # ImportError) para verificar el camino de degradación.
        import sys
        monkeypatch.setitem(sys.modules, "opentelemetry", None)
        monkeypatch.setitem(sys.modules, "opentelemetry.trace", None)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            provider = OTelProvider()
        assert isinstance(provider, NoOpProvider)
        assert any("opentelemetry" in str(w.message).lower()
                   for w in caught)

    def test_degraded_provider_still_usable(self, monkeypatch):
        import sys
        monkeypatch.setitem(sys.modules, "opentelemetry", None)
        monkeypatch.setitem(sys.modules, "opentelemetry.trace", None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            provider = OTelProvider()
        span_id = provider.start_span("op")
        provider.end_span(span_id)
        assert provider.export() == []

    def test_factory_returns_working_provider_without_otel(self, monkeypatch):
        import sys
        monkeypatch.setitem(sys.modules, "opentelemetry", None)
        monkeypatch.setitem(sys.modules, "opentelemetry.trace", None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            provider = get_provider("otel")
        assert isinstance(provider, TracingProvider)
        span_id = provider.start_span("op")
        assert isinstance(span_id, str)


class TestGetProvider:
    def test_factory_noop(self):
        provider = get_provider("noop")
        assert isinstance(provider, NoOpProvider)

    def test_factory_unknown_name_raises(self):
        with pytest.raises(ValueError):
            get_provider("zipkin")

    def test_factory_default_is_noop(self):
        assert isinstance(get_provider(), NoOpProvider)

    def test_factory_otel_without_package_degrades(self, monkeypatch):
        # Bloquear opentelemetry para forzar la degradación en este test,
        # independientemente de si el paquete está en el entorno.
        import sys
        monkeypatch.setitem(sys.modules, "opentelemetry", None)
        monkeypatch.setitem(sys.modules, "opentelemetry.trace", None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            provider = get_provider("otel")
        assert isinstance(provider, NoOpProvider)
        span_id = provider.start_span("op")
        assert isinstance(span_id, str)


class TestFakeOTelBackend:
    """Simula opentelemetry instalado para ejercitar el camino feliz
    sin dependencias reales: el provider debe usarlo en vez de degradar."""

    def _install_fake_otel(self, monkeypatch):
        import sys
        import types

        calls = {"started": [], "ended": []}

        class FakeSpan:
            def __init__(self, name):
                self.name = name
                self.attributes = {}

            def set_attribute(self, key, value):
                self.attributes[key] = value

            def end(self, attributes=None):
                calls["ended"].append((self.name, dict(self.attributes)))

        class FakeTracer:
            def start_span(self, name, attributes=None):
                span = FakeSpan(name)
                for k, v in (attributes or {}).items():
                    span.set_attribute(k, v)
                calls["started"].append(name)
                return span

        fake_trace = types.ModuleType("opentelemetry.trace")
        fake_trace.get_tracer = lambda name: FakeTracer()
        fake_pkg = types.ModuleType("opentelemetry")
        fake_pkg.trace = fake_trace
        monkeypatch.setitem(sys.modules, "opentelemetry", fake_pkg)
        monkeypatch.setitem(sys.modules, "opentelemetry.trace", fake_trace)
        return calls

    def test_uses_real_backend_when_importable(self, monkeypatch):
        calls = self._install_fake_otel(monkeypatch)
        provider = OTelProvider(service_name="warden-test")
        assert not isinstance(provider, NoOpProvider)
        span_id = provider.start_span("agent.step", {"step": 1})
        provider.end_span(span_id, attributes={"ok": True})
        assert calls["started"] == ["agent.step"]
        # OTel real acumula atributos vía set_attribute antes de end():
        # el span lleva tanto los de inicio como los de cierre.
        assert calls["ended"] == [("agent.step", {"step": 1, "ok": True})]

    def test_backend_failure_falls_back_to_noop(self, monkeypatch):
        import sys
        import types
        # Backend presente pero que explode al importar: degradeo limpia.
        fake = types.ModuleType("opentelemetry")

        def boom(name):
            raise RuntimeError("broken backend")

        fake.trace = types.SimpleNamespace(get_tracer=boom)
        monkeypatch.setitem(sys.modules, "opentelemetry", fake)
        monkeypatch.setitem(sys.modules, "opentelemetry.trace",
                            types.SimpleNamespace(get_tracer=boom))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            provider = OTelProvider()
        assert isinstance(provider, NoOpProvider)
        assert caught  # un warning informa la degradación
