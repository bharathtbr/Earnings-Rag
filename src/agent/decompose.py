"""
Milestone D, Pattern 2 — QUERY DECOMPOSITION.

A single vector search cannot answer a compound question. Consider:

    "Which semis beat revenue estimates but guided margins lower?"

Embedding that whole sentence AVERAGES two separate intents (revenue beats +
margin guidance) into one blurry query vector that retrieves weakly for both. The
fix: split it into atomic sub-queries, retrieve each cleanly, then answer over the
combined evidence.

    compound query -> [sub-query 1, sub-query 2, ...] -> retrieve each -> merge
"""
from anthropic import Anthropic

from ..config import ANTHROPIC_API_KEY

DECOMPOSE_MODEL = "claude-haiku-4-5-20251001"

DECOMPOSE_TOOL = {
    "name": "decompose_query",
    "description": "Break a compound analyst question into atomic sub-queries.",
    "input_schema": {
        "type": "object",
        "properties": {
            "sub_queries": {
                "type": "array",
                "description": "2-4 focused sub-queries, each answerable by one search.",
                "items": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "the atomic sub-question"},
                        "ticker": {
                            "type": "string",
                            "description": "ticker if this sub-query targets one company, else omit",
                        },
                    },
                    "required": ["query"],
                },
            }
        },
        "required": ["sub_queries"],
    },
}


def decompose(query: str) -> list[dict]:
    """Return a list of {query, ticker?} sub-queries. Falls back to the original."""
    if not ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is not set — add it to your .env file")
    try:
        resp = Anthropic(api_key=ANTHROPIC_API_KEY).messages.create(
            model=DECOMPOSE_MODEL,
            max_tokens=500,
            tools=[DECOMPOSE_TOOL],
            tool_choice={"type": "tool", "name": "decompose_query"},
            messages=[{"role": "user", "content": f"Decompose this query: {query}"}],
        )
        data = next(b.input for b in resp.content if b.type == "tool_use")
        subs = data.get("sub_queries", [])
        return subs or [{"query": query}]
    except Exception:
        # Fail SAFE: if decomposition breaks, just search the original query.
        return [{"query": query}]
