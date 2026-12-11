"""Core OpenTelemetry GenAI span tree correlator, interval-merged self-time, and anomaly detector."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


class CorrelatorError(ValueError):
    """Raised when span input batches are empty or mix incompatible trace IDs."""


class SpanKind(str, Enum):
    AGENT_ROOT = "agent_root"
    SUBAGENT = "subagent"
    LLM_CALL = "llm_call"
    MCP_TOOL = "mcp_tool"
    STREAM_CHUNK = "stream_chunk"
    INTERNAL = "internal"


class AnomalyType(str, Enum):
    ORPHAN_SPAN = "orphan_span"
    UNCLOSED_SPAN = "unclosed_span"
    CYCLE_DETECTED = "cycle_detected"
    NEGATIVE_DURATION = "negative_duration"
    CHILD_OUTLIVES_PARENT = "child_outlives_parent"
    MISSING_GENAI_ATTR = "missing_genai_attr"
    DUPLICATE_SPAN_ID = "duplicate_span_id"


@dataclass
class RawSpan:
    """Flat OpenTelemetry span record emitted by an agent runtime or MCP server."""

    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str
    start_time_ns: int
    end_time_ns: Optional[int] = None
    status_code: str = "OK"
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceAnomaly:
    """Structural, timing, or semantic convention anomaly flagged during correlation."""

    trace_id: str
    span_id: str
    anomaly_type: AnomalyType
    detail: str


@dataclass
class SpanNode:
    """Reconstructed hierarchical span node with exclusive self-time and children."""

    span: RawSpan
    kind: SpanKind
    depth: int
    duration_ms: Optional[float]
    self_time_ms: Optional[float]
    children: List["SpanNode"] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "span_id": self.span.span_id,
            "parent_span_id": self.span.parent_span_id,
            "name": self.span.name,
            "kind": self.kind.value,
            "depth": self.depth,
            "status_code": self.span.status_code,
            "duration_ms": round(self.duration_ms, 3) if self.duration_ms is not None else None,
            "self_time_ms": round(self.self_time_ms, 3) if self.self_time_ms is not None else None,
            "children": [c.to_dict() for c in self.children],
        }


@dataclass
class CorrelatedTrace:
    """Reconstructed trace tree, timing metrics, token totals, and health diagnostics."""

    trace_id: str
    healthy: bool
    total_spans: int
    max_depth: int
    total_duration_ms: Optional[float]
    roots: List[SpanNode]
    orphans: List[SpanNode]
    unclosed_span_ids: List[str]
    critical_path_span_ids: List[str]
    kind_breakdown: Dict[str, int]
    token_totals: Dict[str, int]
    anomalies: List[TraceAnomaly]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "healthy": self.healthy,
            "total_spans": self.total_spans,
            "max_depth": self.max_depth,
            "total_duration_ms": (
                round(self.total_duration_ms, 3) if self.total_duration_ms is not None else None
            ),
            "unclosed_span_ids": self.unclosed_span_ids,
            "critical_path_span_ids": self.critical_path_span_ids,
            "kind_breakdown": self.kind_breakdown,
            "token_totals": self.token_totals,
            "anomalies": [
                {
                    "span_id": a.span_id,
                    "anomaly_type": a.anomaly_type.value,
                    "detail": a.detail,
                }
                for a in self.anomalies
            ],
            "roots": [r.to_dict() for r in self.roots],
            "orphans": [o.to_dict() for o in self.orphans],
        }


def _classify_span(span: RawSpan) -> SpanKind:
    attrs = span.attributes
    op = str(attrs.get("gen_ai.operation.name", "")).lower()
    low_name = span.name.lower()

    if attrs.get("gen_ai.chunk") is True or "stream" in low_name or op == "stream_chunk":
        return SpanKind.STREAM_CHUNK
    if "mcp.method.name" in attrs or "mcp." in low_name or op == "execute_tool":
        return SpanKind.MCP_TOOL
    if "gen_ai.request.model" in attrs or op in ("chat", "generate_content", "text_completion"):
        return SpanKind.LLM_CALL
    if "gen_ai.subagent.id" in attrs or "subagent" in low_name or (
        span.parent_span_id is not None and op == "invoke_agent"
    ):
        return SpanKind.SUBAGENT
    if span.parent_span_id is None and (op == "invoke_agent" or "agent" in low_name):
        return SpanKind.AGENT_ROOT
    return SpanKind.INTERNAL


def _merged_interval_ns(intervals: List[Tuple[int, int]]) -> int:
    if not intervals:
        return 0
    sorted_iv = sorted(intervals, key=lambda x: (x[0], x[1]))
    total = 0
    cur_s, cur_e = sorted_iv[0]
    for s, e in sorted_iv[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += max(0, cur_e - cur_s)
            cur_s, cur_e = s, e
    total += max(0, cur_e - cur_s)
    return total


def render_span_tree(trace: CorrelatedTrace) -> str:
    """Render a deterministic ASCII hierarchy of correlated and orphan spans."""
    lines: List[str] = [f"Trace {trace.trace_id} (healthy={trace.healthy}, spans={trace.total_spans})"]

    def walk(node: SpanNode, prefix: str, is_last: bool) -> None:
        branch = "`-- " if is_last else "|-- "
        dur = f"{node.duration_ms:.2f}ms" if node.duration_ms is not None else "UNCLOSED"
        self_t = f"self={node.self_time_ms:.2f}ms" if node.self_time_ms is not None else "self=n/a"
        lines.append(f"{prefix}{branch}[{node.kind.value}] {node.span.name} ({dur}, {self_t})")
        child_prefix = prefix + ("    " if is_last else "|   ")
        for idx, ch in enumerate(node.children):
            walk(ch, child_prefix, idx == len(node.children) - 1)

    for idx, root in enumerate(trace.roots):
        walk(root, "", idx == len(trace.roots) - 1 and not trace.orphans)
    for idx, orph in enumerate(trace.orphans):
        walk(orph, "[ORPHAN] ", idx == len(trace.orphans) - 1)
    return "\n".join(lines)


class OtelSpanCorrelator:
    """Reconstructs OTel GenAI span trees across async subagents, MCP calls, and streams."""

    def correlate_all(self, spans: Sequence[RawSpan]) -> Dict[str, CorrelatedTrace]:
        if not spans:
            raise CorrelatorError("Cannot correlate an empty span batch")
        grouped: Dict[str, List[RawSpan]] = {}
        for sp in spans:
            grouped.setdefault(sp.trace_id, []).append(sp)
        return {tid: self.correlate_trace(batch) for tid, batch in grouped.items()}

    def correlate_trace(self, spans: Sequence[RawSpan]) -> CorrelatedTrace:
        if not spans:
            raise CorrelatorError("Cannot correlate an empty trace")
        trace_ids = {s.trace_id for s in spans}
        if len(trace_ids) > 1:
            raise CorrelatorError(f"Expected single trace_id, found {sorted(trace_ids)}")
        trace_id = spans[0].trace_id

        anomalies: List[TraceAnomaly] = []
        by_id: Dict[str, RawSpan] = {}
        kinds: Dict[str, SpanKind] = {}
        unclosed_ids: List[str] = []
        kind_counts: Dict[str, int] = {k.value: 0 for k in SpanKind}
        input_tokens = 0
        output_tokens = 0

        for sp in sorted(spans, key=lambda x: (x.start_time_ns, x.span_id)):
            if sp.span_id in by_id:
                anomalies.append(TraceAnomaly(
                    trace_id,
                    sp.span_id,
                    AnomalyType.DUPLICATE_SPAN_ID,
                    f"Duplicate span_id '{sp.span_id}' ignored",
                ))
                continue
            by_id[sp.span_id] = sp
            kind = _classify_span(sp)
            kinds[sp.span_id] = kind
            kind_counts[kind.value] += 1

            input_tokens += int(sp.attributes.get("gen_ai.usage.input_tokens", 0) or 0)
            output_tokens += int(sp.attributes.get("gen_ai.usage.output_tokens", 0) or 0)

            if kind == SpanKind.LLM_CALL and "gen_ai.request.model" not in sp.attributes:
                anomalies.append(TraceAnomaly(
                    trace_id,
                    sp.span_id,
                    AnomalyType.MISSING_GENAI_ATTR,
                    "LLM span missing 'gen_ai.request.model'",
                ))

            if sp.end_time_ns is None:
                unclosed_ids.append(sp.span_id)
                anomalies.append(TraceAnomaly(
                    trace_id,
                    sp.span_id,
                    AnomalyType.UNCLOSED_SPAN,
                    f"Span '{sp.name}' has no end_time_ns",
                ))
            elif sp.end_time_ns < sp.start_time_ns:
                anomalies.append(TraceAnomaly(
                    trace_id,
                    sp.span_id,
                    AnomalyType.NEGATIVE_DURATION,
                    f"end_time_ns ({sp.end_time_ns}) < start_time_ns ({sp.start_time_ns})",
                ))

        children_map: Dict[Optional[str], List[RawSpan]] = {}
        orphan_spans: List[RawSpan] = []

        for sp in by_id.values():
            pid = sp.parent_span_id
            if pid is None:
                children_map.setdefault(None, []).append(sp)
            elif pid not in by_id:
                orphan_spans.append(sp)
                anomalies.append(TraceAnomaly(
                    trace_id,
                    sp.span_id,
                    AnomalyType.ORPHAN_SPAN,
                    f"Parent span_id '{pid}' not found in trace",
                ))
            else:
                children_map.setdefault(pid, []).append(sp)

        for child_list in children_map.values():
            child_list.sort(key=lambda s: (s.start_time_ns, s.span_id))

        visited: Set[str] = set()
        max_depth = 0

        def build_node(sp: RawSpan, depth: int, ancestry: Set[str]) -> SpanNode:
            nonlocal max_depth
            max_depth = max(max_depth, depth)
            visited.add(sp.span_id)
            next_ancestry = ancestry | {sp.span_id}

            child_nodes: List[SpanNode] = []
            for ch in children_map.get(sp.span_id, []):
                if ch.span_id in next_ancestry:
                    anomalies.append(TraceAnomaly(
                        trace_id,
                        ch.span_id,
                        AnomalyType.CYCLE_DETECTED,
                        f"Cycle detected between '{sp.span_id}' and '{ch.span_id}'",
                    ))
                    continue
                if (
                    sp.end_time_ns is not None
                    and ch.end_time_ns is not None
                    and ch.end_time_ns > sp.end_time_ns
                ):
                    anomalies.append(TraceAnomaly(
                        trace_id,
                        ch.span_id,
                        AnomalyType.CHILD_OUTLIVES_PARENT,
                        f"Child '{ch.name}' ended after parent '{sp.name}'",
                    ))
                child_nodes.append(build_node(ch, depth + 1, next_ancestry))

            dur_ms: Optional[float] = None
            self_ms: Optional[float] = None
            if sp.end_time_ns is not None and sp.end_time_ns >= sp.start_time_ns:
                dur_ns = sp.end_time_ns - sp.start_time_ns
                dur_ms = dur_ns / 1_000_000.0
                child_ivs: List[Tuple[int, int]] = []
                for cnode in child_nodes:
                    cs = cnode.span
                    if cs.end_time_ns is not None and cs.end_time_ns >= cs.start_time_ns:
                        clipped_s = max(sp.start_time_ns, cs.start_time_ns)
                        clipped_e = min(sp.end_time_ns, cs.end_time_ns)
                        if clipped_e > clipped_s:
                            child_ivs.append((clipped_s, clipped_e))
                covered_ns = _merged_interval_ns(child_ivs)
                self_ms = max(0, dur_ns - covered_ns) / 1_000_000.0

            return SpanNode(
                span=sp,
                kind=kinds[sp.span_id],
                depth=depth,
                duration_ms=dur_ms,
                self_time_ms=self_ms,
                children=child_nodes,
            )

        roots = [build_node(r, 0, set()) for r in children_map.get(None, [])]
        orphans = [build_node(o, 0, set()) for o in sorted(orphan_spans, key=lambda s: (s.start_time_ns, s.span_id))]

        # Catch disconnected cycles where no node has parent_span_id=None or missing parent.
        for sid, sp in sorted(by_id.items()):
            if sid not in visited:
                anomalies.append(TraceAnomaly(
                    trace_id,
                    sid,
                    AnomalyType.CYCLE_DETECTED,
                    f"Span '{sid}' belongs to a disconnected parent cycle",
                ))
                orphans.append(build_node(sp, 0, set()))

        def longest_path(node: SpanNode) -> Tuple[float, List[str]]:
            own = node.duration_ms if node.duration_ms is not None else 0.0
            if not node.children:
                return own, [node.span.span_id]
            best_child_dur = -1.0
            best_child_ids: List[str] = []
            for ch in node.children:
                cd, cids = longest_path(ch)
                if cd > best_child_dur:
                    best_child_dur = cd
                    best_child_ids = cids
            # Critical path prioritizes deepest/longest child chain under root.
            return own + max(0.0, best_child_dur), [node.span.span_id] + best_child_ids

        critical_ids: List[str] = []
        if roots:
            _, critical_ids = max((longest_path(r) for r in roots), key=lambda x: x[0])

        closed_spans = [s for s in by_id.values() if s.end_time_ns is not None and s.end_time_ns >= s.start_time_ns]
        total_duration_ms: Optional[float] = None
        if closed_spans and not unclosed_ids:
            min_s = min(s.start_time_ns for s in closed_spans)
            max_e = max(s.end_time_ns for s in closed_spans if s.end_time_ns is not None)
            total_duration_ms = (max_e - min_s) / 1_000_000.0

        healthy = len(anomalies) == 0
        return CorrelatedTrace(
            trace_id=trace_id,
            healthy=healthy,
            total_spans=len(by_id),
            max_depth=max_depth,
            total_duration_ms=total_duration_ms,
            roots=roots,
            orphans=orphans,
            unclosed_span_ids=unclosed_ids,
            critical_path_span_ids=critical_ids,
            kind_breakdown=kind_counts,
            token_totals={
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
            anomalies=anomalies,
        )
