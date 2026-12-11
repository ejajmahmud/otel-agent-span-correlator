import contextlib
import io
import json
import os
import tempfile
import unittest
from otel_agent_span_correlator import (
    AnomalyType,
    CorrelatorError,
    OtelSpanCorrelator,
    RawSpan,
    SpanKind,
    render_span_tree,
)
from otel_agent_span_correlator.cli import main


class TestOtelAgentSpanCorrelator(unittest.TestCase):
    def test_reconstructs_unordered_tree_and_interval_merged_self_time(self):
        # Parent [0..10ms] has two overlapping concurrent subagents [2..6ms] and [4..8ms].
        # Merged child union is [2..8ms] = 6ms, so parent self_time_ms must be 4.0ms.
        spans = [
            RawSpan("t1", "c2", "root", "subagent.b", 4_000_000, 8_000_000, attributes={"gen_ai.subagent.id": "b"}),
            RawSpan("t1", "root", None, "agent.main", 0, 10_000_000, attributes={"gen_ai.operation.name": "invoke_agent"}),
            RawSpan("t1", "c1", "root", "subagent.a", 2_000_000, 6_000_000, attributes={"gen_ai.subagent.id": "a"}),
        ]
        trace = OtelSpanCorrelator().correlate_trace(spans)
        self.assertTrue(trace.healthy)
        self.assertEqual(trace.max_depth, 1)
        root = trace.roots[0]
        self.assertAlmostEqual(root.duration_ms, 10.0, places=3)
        self.assertAlmostEqual(root.self_time_ms, 4.0, places=3)
        self.assertIn("agent.main", render_span_tree(trace))

    def test_detects_orphan_unclosed_and_child_outlives_parent(self):
        spans = [
            RawSpan("t2", "r", None, "agent.root", 0, 5_000_000, attributes={"gen_ai.operation.name": "invoke_agent"}),
            RawSpan("t2", "late", "r", "mcp.call", 2_000_000, 9_000_000, attributes={"mcp.method.name": "tools/call"}),
            RawSpan("t2", "open_stream", "r", "stream.tokens", 3_000_000, None, attributes={"gen_ai.chunk": True}),
            RawSpan("t2", "lost", "missing-parent", "llm.orphan", 1_000_000, 2_000_000, attributes={"gen_ai.request.model": "gpt"}),
        ]
        trace = OtelSpanCorrelator().correlate_trace(spans)
        self.assertFalse(trace.healthy)
        types = {a.anomaly_type for a in trace.anomalies}
        self.assertIn(AnomalyType.CHILD_OUTLIVES_PARENT, types)
        self.assertIn(AnomalyType.UNCLOSED_SPAN, types)
        self.assertIn(AnomalyType.ORPHAN_SPAN, types)
        self.assertEqual(trace.unclosed_span_ids, ["open_stream"])
        self.assertEqual(len(trace.orphans), 1)

    def test_detects_cycles_and_duplicate_span_ids(self):
        spans = [
            RawSpan("t3", "a", "b", "span.a", 0, 1_000_000),
            RawSpan("t3", "b", "a", "span.b", 100_000, 900_000),
            RawSpan("t3", "a", "b", "span.a.dup", 0, 1_000_000),
        ]
        trace = OtelSpanCorrelator().correlate_trace(spans)
        types = {a.anomaly_type for a in trace.anomalies}
        self.assertIn(AnomalyType.CYCLE_DETECTED, types)
        self.assertIn(AnomalyType.DUPLICATE_SPAN_ID, types)

    def test_aggregates_tokens_kinds_and_critical_path(self):
        spans = [
            RawSpan("t4", "r", None, "agent", 0, 10_000_000, attributes={"gen_ai.operation.name": "invoke_agent"}),
            RawSpan("t4", "fast", "r", "mcp.ping", 1_000_000, 2_000_000, attributes={"mcp.method.name": "ping"}),
            RawSpan(
                "t4",
                "slow_llm",
                "r",
                "llm.reason",
                2_000_000,
                9_000_000,
                attributes={"gen_ai.request.model": "gemini-2.5-pro", "gen_ai.usage.input_tokens": 300, "gen_ai.usage.output_tokens": 100},
            ),
        ]
        trace = OtelSpanCorrelator().correlate_trace(spans)
        self.assertEqual(trace.critical_path_span_ids, ["r", "slow_llm"])
        self.assertEqual(trace.token_totals["total_tokens"], 400)
        self.assertEqual(trace.kind_breakdown[SpanKind.MCP_TOOL.value], 1)
        self.assertEqual(trace.kind_breakdown[SpanKind.LLM_CALL.value], 1)

    def test_correlate_all_and_validation_errors(self):
        corr = OtelSpanCorrelator()
        multi = corr.correlate_all([
            RawSpan("ta", "s1", None, "agent.a", 0, 1_000_000),
            RawSpan("tb", "s2", None, "agent.b", 0, 2_000_000),
        ])
        self.assertEqual(set(multi.keys()), {"ta", "tb"})
        with self.assertRaises(CorrelatorError):
            corr.correlate_all([])
        with self.assertRaises(CorrelatorError):
            corr.correlate_trace([RawSpan("ta", "1", None, "a", 0, 1), RawSpan("tb", "2", None, "b", 0, 1)])

    def test_cli_demo_and_strict_healthy_file_mode(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--ascii"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["healthy"])
        self.assertIn("ascii_tree", data)

        bad_spans = [{"trace_id": "t9", "span_id": "s1", "parent_span_id": "missing", "name": "x", "start_time_ns": 10, "end_time_ns": 20}]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
            json.dump(bad_spans, fh)
            path = fh.name
        try:
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = main(["--file", path, "--strict-healthy"])
            self.assertEqual(rc2, 1)
            self.assertFalse(json.loads(buf2.getvalue())["healthy"])
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
