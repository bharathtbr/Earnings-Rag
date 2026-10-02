"""
Ask a question end to end (retrieve -> rerank -> Claude -> verified citations).

    python -m src.generate.run "What was Apple's gross margin?" --ticker AAPL
"""
import argparse

from ..db import get_conn
from .answer import answer_question


def main():
    ap = argparse.ArgumentParser(description="Ask a question about indexed filings.")
    ap.add_argument("query")
    ap.add_argument("--ticker", default=None, help="restrict to one company, e.g. AAPL")
    ap.add_argument("--top-k", type=int, default=5, help="passages sent to the model")
    args = ap.parse_args()

    with get_conn() as conn:
        result = answer_question(conn, args.query, ticker=args.ticker, top_k=args.top_k)

    print("\n" + "=" * 70)
    print(result.answer)
    print("=" * 70)
    print(f"confidence: {result.confidence}   "
          f"chunks: {result.chunks_used}/{result.chunks_retrieved} used   "
          f"latency: {result.latency_ms} ms")

    if result.citations:
        print("\nCitations:")
        for i, c in enumerate(result.citations, start=1):
            mark = "OK " if c.verified else "!! "
            src = f"{c.ticker} {c.filing_type} {c.filing_date}"
            quote = " ".join(c.quote.split())[:180]
            print(f"  {mark}[{i}] chunk {c.chunk_id} ({src})")
            print(f'      "{quote}..."')

        bad = result.unverified_citations()
        if bad:
            print(f"\n  !! {len(bad)} citation(s) FAILED verification — "
                  f"the quoted text was not found in the cited chunk.")
    else:
        print("\n(no citations returned)")


if __name__ == "__main__":
    main()
