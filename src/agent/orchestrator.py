"""
Milestone D — THE ORCHESTRATOR.

Ties the agentic patterns together into one entry point:

    route (Pattern 4)  ->  decompose if needed (Pattern 2)  ->  retrieve each
        ->  merge & dedup chunks  ->  generate one cited answer  ->  verify (Self-RAG)

    direct       : one retrieval, straight to the answer (fast path)
    comparative  : decompose -> retrieve per sub-query -> merge -> answer
    aggregation  : same as comparative, but sub-queries fan across many companies
                   (in production this becomes an async batch job — see the spec)

Citation verification from Milestone C already gives us the core of Self-RAG
(Pattern 3): the system checks its own output and flags unsupported claims.
"""
from ..db import get_conn
from ..generate.answer import generate_cited, retrieve_and_rank
from ..observability.tracing import Trace
from . import decompose as decomposer
from . import router


def run_agent(conn, query: str, ticker: str | None = None, top_k: int = 5,
              log: bool = True, verbose: bool = False):
    """Route, (optionally) decompose, retrieve, and answer."""
    route, reason = router.classify(query)
    if verbose:
        print(f"[router] route={route} — {reason}")

    # FAST PATH: simple lookups skip decomposition entirely.
    if route == "direct":
        from ..generate.answer import answer_question
        return answer_question(conn, query, ticker=ticker, top_k=top_k,
                               route="direct", log=log)

    # HEAVY PATH: decompose into sub-queries, retrieve each, merge the evidence.
    sub_queries = decomposer.decompose(query)
    if verbose:
        print(f"[decompose] {len(sub_queries)} sub-queries:")
        for s in sub_queries:
            print(f"   - {s['query']}  (ticker={s.get('ticker') or ticker})")

    trace = Trace()
    merged: dict[int, dict] = {}
    total_candidates = 0
    for sq in sub_queries:
        n, good = retrieve_and_rank(conn, sq["query"], sq.get("ticker") or ticker, top_k, trace)
        total_candidates += n
        for h in good:
            merged.setdefault(h["chunk_id"], h)   # dedup: same chunk from two sub-queries

    if verbose:
        print(f"[merge] {len(merged)} unique chunks from {total_candidates} candidates")

    # Generate ONE answer over the merged evidence, using the ORIGINAL question.
    return generate_cited(conn, query, list(merged.values()), total_candidates, trace,
                          ticker=ticker, route=route, log=log)


def ask(query: str, ticker: str | None = None, **kw):
    """Convenience wrapper that opens its own connection."""
    with get_conn() as conn:
        return run_agent(conn, query, ticker=ticker, **kw)
