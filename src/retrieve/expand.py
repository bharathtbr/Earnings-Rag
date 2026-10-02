"""
QUERY EXPANSION — cross-vocabulary retrieval.

Different companies name the same concept differently:
  Apple   -> "gross margin"
  Netflix -> "operating margin", "cost of revenues"
  a bank  -> "net interest margin"

So a query for "margin" should reach all of them. We expand the query with
related financial terms BEFORE searching, which widens recall without changing
what the user typed.

Two layers, cheapest first:
  1. a static dictionary  (instant, free, auditable)  <- default
  2. an optional LLM call  (handles phrasings we didn't anticipate)

We deliberately do NOT fine-tune a model to do this — a lookup table is exact,
instant, and you can SEE why "margin" expanded to those terms (which matters in
finance). Fine-tuning instead teaches the *embeddings* these relations so
expansion becomes less necessary — that's Milestone F, a different layer.
"""
from ..config import ANTHROPIC_API_KEY

# Canonical concept -> the specific line items companies actually use.
# Keys are matched as substrings of the (lowercased) query.
METRIC_SYNONYMS = {
    "margin": ["gross margin", "operating margin", "gross profit",
               "cost of revenues", "net margin", "profit margin"],
    "profitability": ["operating margin", "gross margin", "net income",
                      "operating income", "profit"],
    "revenue": ["net sales", "total revenue", "net revenues", "total net sales"],
    "profit": ["net income", "operating income", "gross profit", "earnings"],
    "earnings": ["net income", "eps", "earnings per share", "diluted earnings"],
    "eps": ["earnings per share", "diluted eps", "basic eps"],
    "guidance": ["outlook", "forecast", "expectations", "we expect"],
    "cash": ["cash and cash equivalents", "free cash flow", "operating cash flow"],
    "debt": ["long-term debt", "total debt", "borrowings", "notes payable"],
    "capex": ["capital expenditures", "purchases of property and equipment"],
    "growth": ["increase", "year over year", "compared to"],
    "headcount": ["employees", "full-time equivalent", "workforce"],
}

# Cap how many extra terms we add — too many dilute the query embedding.
MAX_ADDED_TERMS = 6


def expand_query(query: str, use_llm: bool = False) -> dict:
    """
    Return the pieces the retriever needs:
      vector_text : query enriched with synonyms (for dense/embedding search)
      fts_query   : websearch-style OR query      (for keyword search)
      added       : the extra terms we injected   (for transparency / logging)
    """
    q_lower = query.lower()
    added: list[str] = []

    for key, syns in METRIC_SYNONYMS.items():
        if key in q_lower:
            for s in syns:
                if s not in q_lower and s not in added:
                    added.append(s)

    if use_llm and not added:
        added = _llm_expand(query)

    added = added[:MAX_ADDED_TERMS]

    # Dense side: append synonyms so the embedding captures the broader concept.
    vector_text = query if not added else f"{query} {' '.join(added)}"

    # Sparse side: websearch_to_tsquery understands OR + quoted phrases, so we
    # OR the original words with each added phrase.
    fts_query = " OR ".join([query] + [f'"{s}"' for s in added])

    return {"original": query, "added": added,
            "vector_text": vector_text, "fts_query": fts_query}


def _llm_expand(query: str) -> list[str]:
    """Ask Haiku for related financial line items. Fails safe to no expansion."""
    if not ANTHROPIC_API_KEY:
        return []
    try:
        from anthropic import Anthropic

        tool = {
            "name": "expand",
            "description": "List financial line-item names related to the query.",
            "input_schema": {
                "type": "object",
                "properties": {"terms": {"type": "array", "items": {"type": "string"}}},
                "required": ["terms"],
            },
        }
        resp = Anthropic(api_key=ANTHROPIC_API_KEY).messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=200,
            tools=[tool],
            tool_choice={"type": "tool", "name": "expand"},
            messages=[{"role": "user", "content":
                       f"Financial-filing search query: {query!r}. "
                       f"List up to 5 specific line-item names it should also match."}],
        )
        return next(b.input for b in resp.content if b.type == "tool_use")["terms"]
    except Exception:
        return []
