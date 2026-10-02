"""
Ask a question through the full agent (routing + decomposition + Self-RAG).

    python -m src.agent.run "Compare Apple and Microsoft gross margins" --verbose

Use --verbose to watch the agent's decisions: which route it picked and how it
split a compound query.
"""
import argparse

from ..db import get_conn
from .orchestrator import run_agent


def main():
    ap = argparse.ArgumentParser(description="Ask the earnings agent a question.")
    ap.add_argument("query")
    ap.add_argument("--ticker", default=None, help="hint a company, e.g. AAPL")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--verbose", action="store_true", help="show routing + decomposition")
    args = ap.parse_args()

    with get_conn() as conn:
        result = run_agent(conn, args.query, ticker=args.ticker,
                           top_k=args.top_k, verbose=args.verbose)

    print("\n" + "=" * 70)
    print(result.answer)
    print("=" * 70)
    print(f"confidence: {result.confidence}   "
          f"chunks used: {result.chunks_used}   latency: {result.latency_ms} ms")
    if result.citations:
        print("\nCitations:")
        for i, c in enumerate(result.citations, start=1):
            mark = "OK " if c.verified else "!! "
            print(f"  {mark}[{i}] chunk {c.chunk_id} ({c.ticker} {c.filing_type} {c.filing_date})")


if __name__ == "__main__":
    main()
