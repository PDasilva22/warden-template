"""Native JSONL tracer: spans with W3C Trace Context identifiers.

Zero dependencies, zero exporters: the trace IS a JSONL file appended
line by line, same philosophy as the event bus — the disk is the truth.

W3C Trace Context compatibility:
- trace_id: 32 lowercase hex chars (128 bits)
- span_id:  16 lowercase hex chars (64 bits)
- traceparent(): "00-{trace_id}-{span_id}-01" — the exact header format,
  so spans can be correlated with any OTel-compatible collector later
  without changing a single identifier.

Span lifecycle (context manager):
    with tracer.span("llm.call", model="gpt-4o") as span:
        ...
    # start/end/duration recorded on exit; errors captured, not swallowed.

Nesting: if no parent_id is given, the currently active span (tracked
with a simple stack) becomes the parent — automatic context propagation.

Design notes:
- Span IDs come from os.urandom: traces must not collide across runs.
- JSONL is append-only; a crashed run keeps the spans it wrote.
- Pure stdlib.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


def new_trace_id() -> str:
    """128-bit trace id as 32 hex chars (W3C trace-id format)."""
    return uuid.uuid4().hex


def new_span_id() -> str:
    """64-bit span id as 16 hex chars (W3C span-id format)."""
    return os.urandom(8).hex()


@dataclass
class Span:
    """One unit of traced work: name, timing, attributes, error state."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    start: float = field(default_factory=time.time)
    end: float | None = None
    duration: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    run_id: str = ""

    def traceparent(self) -> str:
        """W3C traceparent header: version-traceid-spanid-flags.

        Flags 01 = sampled. The header is what propagates across
        service boundaries; keeping the format native means traces
        interoperate with the OTel ecosystem for free.
        """
        return f"00-{self.trace_id}-{self.span_id}-01"

    def to_dict(self) -> dict:
        record: dict[str, Any] = {
            "run_id": self.run_id,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
            "attributes": self.attributes,
        }
        if self.error is not None:
            record["error"] = self.error
        return record


class Tracer:
    """Append-only JSONL tracer for one run.

    Usage::

        tracer = Tracer(run_id="run-001", path=Path("runs/traces.jsonl"))
        with tracer.span("agent.step") as step:
            with tracer.span("llm.call", model="m") as call:
                ...
        tracer.spans()  # read back every recorded span

    Spans are written on context exit (including on exception, with the
    error recorded), so a crashed run still leaves a truthful trace.
    """

    def __init__(self, run_id: str, path: Path | str):
        self.run_id = run_id
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_id = new_trace_id()
        self._stack: list[Span] = []

    # -- span lifecycle --------------------------------------------------

    @contextmanager
    def span(
        self,
        name: str,
        parent_id: str | None = None,
        **attributes: Any,
    ) -> Iterator[Span]:
        """Context manager producing one Span record.

        Parent resolution: explicit parent_id wins; otherwise the
        currently active span (innermost) becomes the parent.
        """
        if parent_id is None and self._stack:
            parent_id = self._stack[-1].span_id
        span = Span(
            trace_id=self.trace_id,
            span_id=new_span_id(),
            parent_span_id=parent_id,
            name=name,
            attributes=dict(attributes),
            run_id=self.run_id,
        )
        self._stack.append(span)
        try:
            yield span
        except BaseException as exc:
            # Capture the error, re-raise: the tracer never swallows.
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            span.end = time.time()
            span.duration = span.end - span.start
            self._stack.pop()
            self._write(span)

    def _write(self, span: Span) -> None:
        """Append one span as a JSONL line (flushed; crash-safe)."""
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(span.to_dict(), sort_keys=True,
                                ensure_ascii=False) + "\n")
            fh.flush()

    # -- context propagation ----------------------------------------------

    def current_span(self) -> Span | None:
        """The innermost active span, or None outside any span."""
        return self._stack[-1] if self._stack else None

    # -- readback -----------------------------------------------------------

    def spans(self, root_only: bool = False) -> list[dict]:
        """Read back recorded spans from disk (optionally roots only).

        Reading from disk rather than RAM keeps the tracer honest: what
        you see is what survived, including from crashed processes.
        """
        if not self.path.exists():
            return []
        records = []
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if root_only and record.get("parent_span_id") is not None:
                    continue
                records.append(record)
        return records
