"""
Milestone E, part 1 — TRACING & COST TRACKING.

You cannot improve what you don't measure. Every query records:

  * per-stage latency  -> WHERE is time going? (retrieval vs rerank vs LLM)
  * token counts       -> what did it cost?
  * quality signals    -> confidence, citations verified, refusals

All of it lands in the `query_logs` table, which becomes the data source for
dashboards, alerts and regression gates.

This is a lightweight stand-in for Langfuse/LangSmith. Same concepts (spans,
traces, cost attribution), no extra service to run.
"""
import json
import time
from contextlib import contextmanager

# USD per 1,000,000 tokens.
# ⚠️ VERIFY current pricing at https://www.anthropic.com/pricing and update these.
# Cost tracking is only as accurate as the numbers you put here.
PRICING = {
    "claude-opus-4-8":            {"input": 15.00, "output": 75.00},
    "claude-sonnet-5":            {"input":  3.00, "output": 15.00},
    "claude-haiku-4-5-20251001":  {"input":  1.00, "output":  5.00},
}
_DEFAULT_PRICE = {"input": 3.00, "output": 15.00}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Convert token counts into dollars using the table above."""
    price = PRICING.get(model, _DEFAULT_PRICE)
    return (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000


class Trace:
    """
    Collects timings and token usage for one query.

    Usage:
        trace = Trace()
        with trace.span("retrieval"):
            ...
        trace.add_tokens(model, in_tok, out_tok)
        trace.finish()
    """

    def __init__(self):
        self.started = time.perf_counter()
        self.stages: dict[str, int] = {}
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        self.total_ms = 0

    @contextmanager
    def span(self, name: str):
        """Time one stage of the pipeline."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = int((time.perf_counter() - t0) * 1000)

    def add_tokens(self, model: str, input_tokens: int, output_tokens: int):
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost_usd += estimate_cost(model, input_tokens, output_tokens)

    def finish(self) -> "Trace":
        self.total_ms = int((time.perf_counter() - self.started) * 1000)
        return self


def log_query(conn, query: str, answer, trace: Trace,
              ticker: str | None = None, route: str | None = None,
              refused: bool = False):
    """Persist one query's trace to query_logs. Never let logging break a request."""
    try:
        verified = sum(1 for c in answer.citations if c.verified)
        conn.execute(
            """
            INSERT INTO query_logs (
                query_text, ticker_filter, route,
                generated_answer, confidence, refused,
                chunks_retrieved, chunks_used, citations_total, citations_verified,
                input_tokens, output_tokens, cost_usd,
                latency_ms, stage_latencies
            ) VALUES (%s,%s,%s, %s,%s,%s, %s,%s,%s,%s, %s,%s,%s, %s,%s)
            """,
            (
                query, ticker, route,
                answer.answer, answer.confidence, refused,
                answer.chunks_retrieved, answer.chunks_used,
                len(answer.citations), verified,
                trace.input_tokens, trace.output_tokens, trace.cost_usd,
                trace.total_ms, json.dumps(trace.stages),
            ),
        )
    except Exception as e:  # observability must never take down the app
        print(f"[tracing] failed to log query: {e}")
