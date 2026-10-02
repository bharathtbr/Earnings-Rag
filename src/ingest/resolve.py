"""
Company NAME -> ticker resolution.

Analysts think in company names ("Apple", "Nvidia"), but EDGAR works in tickers
and CIKs. SEC publishes company_tickers.json which maps all three, so the common
case needs no LLM at all -- just a good local search.

For genuinely ambiguous input we can optionally ask Claude to pick (agent_pick).
"""
import difflib

import requests

from ..config import SEC_USER_AGENT

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_index = None


def load_index() -> list[dict]:
    """Fetch and cache SEC's full ticker/company list (~10k entries)."""
    global _index
    if _index is None:
        resp = requests.get(TICKERS_URL, headers={"User-Agent": SEC_USER_AGENT}, timeout=30)
        resp.raise_for_status()
        _index = [
            {"ticker": v["ticker"], "title": v["title"], "cik": str(v["cik_str"]).zfill(10)}
            for v in resp.json().values()
        ]
    return _index


def search(query: str, limit: int = 8) -> list[dict]:
    """
    Rank companies against a name or ticker.

    Scoring is layered: exact ticker beats exact name beats prefix beats
    substring beats fuzzy similarity. That ordering is what makes "apple" return
    Apple Inc. rather than "Applied Materials".
    """
    q = query.strip().lower()
    if not q:
        return []

    scored = []
    for c in load_index():
        ticker, title = c["ticker"].lower(), c["title"].lower()
        if ticker == q:
            score = 1.0
        elif title == q:
            score = 0.99
        elif title.startswith(q):
            score = 0.90
        elif q in title:
            score = 0.80
        else:
            score = difflib.SequenceMatcher(None, q, title).ratio()
            if score < 0.6:          # too weak to be worth showing
                continue
        scored.append((score, c))

    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:limit]]


def agent_pick(query: str, candidates: list[dict]) -> dict | None:
    """
    Optional LLM disambiguation for colloquial input ("the iPhone company").

    Only worth calling when plain search is ambiguous -- it costs a round trip.
    Fails safe: returns the top search hit if anything goes wrong.
    """
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    try:
        from anthropic import Anthropic

        from ..config import ANTHROPIC_API_KEY

        options = "\n".join(f"- {c['ticker']}: {c['title']}" for c in candidates)
        tool = {
            "name": "pick_company",
            "description": "Choose the company the user meant.",
            "input_schema": {
                "type": "object",
                "properties": {"ticker": {"type": "string"}},
                "required": ["ticker"],
            },
        }
        resp = Anthropic(api_key=ANTHROPIC_API_KEY).messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=100,
            tools=[tool],
            tool_choice={"type": "tool", "name": "pick_company"},
            messages=[{"role": "user",
                       "content": f'User asked for: "{query}"\n\nCandidates:\n{options}'}],
        )
        chosen = next(b.input for b in resp.content if b.type == "tool_use")["ticker"]
        return next((c for c in candidates if c["ticker"] == chosen), candidates[0])
    except Exception:
        return candidates[0]
