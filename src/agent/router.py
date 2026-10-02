"""
Milestone D, Pattern 4 — ADAPTIVE ROUTING.

Not every question needs the full agent. A single-company lookup should take the
fast path; a cross-company comparison needs decomposition. So the FIRST thing we
do is classify the query and route accordingly.

Why route at all? Running decomposition + multi-retrieval on "What was Apple's
revenue?" wastes 2+ seconds and extra tokens for no benefit. Routing keeps simple
queries fast and reserves the heavy machinery for queries that actually need it.

    direct       -> one company, one fact         -> single retrieval + answer
    comparative  -> multiple companies/metrics    -> decompose, then answer
    aggregation  -> sector-wide / screening       -> decompose across many tickers

We use a small, cheap model (Haiku) for routing — it adds ~50ms and pennies, far
less than the work it saves.
"""
from anthropic import Anthropic

from ..config import ANTHROPIC_API_KEY

# A fast, cheap model is the right tool for a tiny classification task.
ROUTER_MODEL = "claude-haiku-4-5-20251001"

ROUTE_TOOL = {
    "name": "route_query",
    "description": "Classify an analyst query to pick the right processing pipeline.",
    "input_schema": {
        "type": "object",
        "properties": {
            "route": {
                "type": "string",
                "enum": ["direct", "comparative", "aggregation"],
                "description": (
                    "direct = one company + one fact; "
                    "comparative = compares companies/metrics/periods (AND, vs, but); "
                    "aggregation = sector-wide screen across many companies"
                ),
            },
            "reason": {"type": "string"},
        },
        "required": ["route", "reason"],
    },
}


def classify(query: str) -> tuple[str, str]:
    """Return (route, reason). Falls back to 'direct' if anything goes wrong."""
    if not ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is not set — add it to your .env file")
    try:
        resp = Anthropic(api_key=ANTHROPIC_API_KEY).messages.create(
            model=ROUTER_MODEL,
            max_tokens=200,
            tools=[ROUTE_TOOL],
            tool_choice={"type": "tool", "name": "route_query"},
            messages=[{"role": "user", "content": f"Classify this query: {query}"}],
        )
        data = next(b.input for b in resp.content if b.type == "tool_use")
        return data["route"], data.get("reason", "")
    except Exception as e:
        # Fail SAFE: if the router breaks, treat it as a simple query.
        return "direct", f"router error, defaulted to direct: {e}"
