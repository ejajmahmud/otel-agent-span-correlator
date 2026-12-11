"""CLI for OTel Agent Span Correlator."""
import argparse
import json
from typing import Any, Dict, List, Optional
from .core import OtelSpanCorrelator, RawSpan, render_span_tree

_DEMO_SPANS: List[Dict[str, Any]] = [
    {
        "trace_id": "trace-agent-901",
        "span_id": "root-1",
        "parent_span_id": None,
        "name": "agent.solve_issue",
        "start_time_ns": 1_000_000,
        "end_time_ns": 15_000_000,
        "attributes": {"gen_ai.operation.name": "invoke_agent"},
    },
    {
        "trace_id": "trace-agent-901",
        "span_id": "llm-2",
        "parent_span_id": "root-1",
        "name": "llm.plan_patch",
        "start_time_ns": 2_000_000,
        "end_time_ns": 6_000_000,
        "attributes": {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": "gemini-2.5-pro",
            "gen_ai.usage.input_tokens": 1200,
            "gen_ai.usage.output_tokens": 350,
        },
    },
    {
        "trace_id": "trace-agent-901",
        "span_id": "sub-3",
        "parent_span_id": "root-1",
        "name": "subagent.test_runner",
        "start_time_ns": 6_000_000,
        "end_time_ns": 13_000_000,
        "attributes": {"gen_ai.operation.name": "invoke_agent", "gen_ai.subagent.id": "pytest-worker"},
    },
    {
        "trace_id": "trace-agent-901",
        "span_id": "mcp-4",
        "parent_span_id": "sub-3",
        "name": "mcp.tools.call",
        "start_time_ns": 7_000_000,
        "end_time_ns": 11_000_000,
        "attributes": {"mcp.method.name": "tools/call"},
    },
]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Correlate OpenTelemetry GenAI agent and MCP span trees")
    parser.add_argument("--file", help="Path to JSON file containing a list of RawSpan dicts")
    parser.add_argument("--ascii", action="store_true", help="Include rendered ASCII span tree in JSON output")
    parser.add_argument("--strict-healthy", action="store_true", help="Exit 1 if any trace anomaly is detected")
    args = parser.parse_args(argv)

    if args.file:
        with open(args.file, "r", encoding="utf-8") as fh:
            raw_list = json.load(fh)
    else:
        raw_list = _DEMO_SPANS

    spans = [
        RawSpan(
            trace_id=str(item["trace_id"]),
            span_id=str(item["span_id"]),
            parent_span_id=item.get("parent_span_id"),
            name=str(item["name"]),
            start_time_ns=int(item["start_time_ns"]),
            end_time_ns=item.get("end_time_ns"),
            status_code=str(item.get("status_code", "OK")),
            attributes=dict(item.get("attributes", {})),
        )
        for item in raw_list
    ]
    trace = OtelSpanCorrelator().correlate_trace(spans)
    payload = trace.to_dict()
    if args.ascii:
        payload["ascii_tree"] = render_span_tree(trace)
    print(json.dumps(payload, indent=2))
    if args.strict_healthy and not trace.healthy:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
