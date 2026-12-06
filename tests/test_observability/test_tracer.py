"""Tests for the native JSONL tracer: spans, W3C trace context, nesting."""

import json
import re

import pytest

from warden.observability.tracer import Tracer

TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
SPAN_ID_RE = re.compile(r"^[0-9a-f]{16}$")


@pytest.fixture
def tracer(tmp_path):
    return Tracer(run_id="run-001", path=tmp_path / "traces.jsonl")


class TestSpanLifecycle:
    def test_span_records_start_end_duration(self, tracer):
        with tracer.span("llm.call", model="gpt-4o") as span:
            assert span.span_id
            assert span.name == "llm.call"
            assert span.start > 0
        assert span.end >= span.start
        assert span.duration >= 0
        assert span.attributes == {"model": "gpt-4o"}

    def test_span_written_as_jsonl(self, tracer):
        with tracer.span("tool.exec", tool="read_file"):
            pass
        lines = tracer.path.read_text().strip().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["name"] == "tool.exec"
        assert record["run_id"] == "run-001"
        assert record["attributes"] == {"tool": "read_file"}

    def test_span_on_exception_still_recorded(self, tracer):
        with pytest.raises(ValueError):
            with tracer.span("failing.op") as span:
                raise ValueError("boom")
        assert span.end is not None
        assert span.error == "ValueError: boom"
        lines = tracer.path.read_text().strip().splitlines()
        record = json.loads(lines[0])
        assert record["error"] == "ValueError: boom"

    def test_unique_span_ids(self, tracer):
        ids = set()
        for _ in range(20):
            with tracer.span("op") as span:
                ids.add(span.span_id)
        assert len(ids) == 20


class TestW3CTraceContext:
    def test_trace_id_is_32_hex(self, tracer):
        with tracer.span("op") as span:
            assert TRACE_ID_RE.match(span.trace_id)

    def test_span_id_is_16_hex(self, tracer):
        with tracer.span("op") as span:
            assert SPAN_ID_RE.match(span.span_id)

    def test_traceparent_header_format(self, tracer):
        with tracer.span("op") as span:
            header = span.traceparent()
        # W3C traceparent: version-traceid-spanid-flags
        assert header.startswith("00-")
        parts = header.split("-")
        assert len(parts) == 4
        assert TRACE_ID_RE.match(parts[1])
        assert SPAN_ID_RE.match(parts[2])
        assert parts[0] == "00" and parts[3] == "01"

    def test_same_trace_id_across_spans(self, tracer):
        with tracer.span("outer") as outer:
            with tracer.span("inner") as inner:
                pass
        assert outer.trace_id == inner.trace_id == tracer.trace_id

    def test_traceparent_matches_records(self, tracer):
        with tracer.span("op") as span:
            header = span.traceparent()
        _, trace_id, span_id, flags = header.split("-")
        record = json.loads(tracer.path.read_text().strip())
        assert record["trace_id"] == trace_id
        assert record["span_id"] == span_id


class TestNesting:
    def test_child_links_to_parent(self, tracer):
        with tracer.span("root") as root:
            with tracer.span("child") as child:
                pass
        assert child.parent_span_id == root.span_id
        assert root.parent_span_id is None

    def test_explicit_parent_id(self, tracer):
        with tracer.span("root") as root:
            with tracer.span("orphan", parent_id=root.span_id) as child:
                pass
        assert child.parent_span_id == root.span_id

    def test_deep_nesting_chain(self, tracer):
        with tracer.span("a") as a:
            with tracer.span("b") as b:
                with tracer.span("c") as c:
                    pass
        assert b.parent_span_id == a.span_id
        assert c.parent_span_id == b.span_id

    def test_spans_file_order_and_parents(self, tracer):
        with tracer.span("root") as root:
            with tracer.span("child1") as c1:
                pass
            with tracer.span("child2") as c2:
                pass
        records = [json.loads(l) for l in
                   tracer.path.read_text().strip().splitlines()]
        by_name = {r["name"]: r for r in records}
        assert by_name["child1"]["parent_span_id"] == root.span_id
        assert by_name["child2"]["parent_span_id"] == root.span_id


class TestSpanContextPropagation:
    def test_current_span_active_inside_context(self, tracer):
        with tracer.span("outer") as outer:
            assert tracer.current_span() is outer
            with tracer.span("inner") as inner:
                assert tracer.current_span() is inner
            assert tracer.current_span() is outer
        assert tracer.current_span() is None

    def test_auto_parent_from_current_span(self, tracer):
        with tracer.span("outer") as outer:
            with tracer.span("auto-child") as child:
                pass
        assert child.parent_span_id == outer.span_id


class TestTraceReadback:
    def test_spans_returns_records(self, tracer):
        with tracer.span("a"):
            pass
        with tracer.span("b"):
            pass
        spans = tracer.spans()
        assert len(spans) == 2
        assert {s["name"] for s in spans} == {"a", "b"}

    def test_root_spans_only(self, tracer):
        with tracer.span("root"):
            with tracer.span("child"):
                pass
        roots = tracer.spans(root_only=True)
        assert len(roots) == 1
        assert roots[0]["name"] == "root"
