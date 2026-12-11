"""OTel Agent Span Correlator: GenAI, subagent, MCP, and streaming span tree analyzer."""
from .core import (
    AnomalyType,
    CorrelatedTrace,
    CorrelatorError,
    OtelSpanCorrelator,
    RawSpan,
    SpanKind,
    SpanNode,
    TraceAnomaly,
    render_span_tree,
)

__version__ = "0.1.0"
__all__ = [
    "AnomalyType",
    "CorrelatedTrace",
    "CorrelatorError",
    "OtelSpanCorrelator",
    "RawSpan",
    "SpanKind",
    "SpanNode",
    "TraceAnomaly",
    "render_span_tree",
]
