"""
Try out Milestone B from the command line.

    python -m src.retrieve.run "What was Apple's gross margin?" --ticker AAPL

Use --compare to see WHY hybrid + reranking beats plain vector search:
it prints the top results from each stage side by side.
"""
import argparse

from ..db import get_conn
from . import hybrid, rerank


def _show(title, rows, score_key):
    print(f"\n=== {title} ===")
    if not rows:
        print("  (no results)")
        return
    for i, r in enumerate(rows, start=1):
        preview = " ".join(r["chunk_text"].split())[:160]
        print(f"{i:2}. [{r['ticker']} {r['filing_type']}] {score_key}={r.get(score_key, 0):.4f}")
        print(f"    {preview}...")


def main():
    ap = argparse.ArgumentParser(description="Search the filings index.")
    ap.add_argument("query")
    ap.add_argument("--ticker", default=None, help="restrict to one company, e.g. AAPL")
    ap.add_argument("--top-k", type=int, default=5, help="final results after reranking")
    ap.add_argument("--compare", action="store_true", help="show each retrieval stage")
    args = ap.parse_args()

    with get_conn() as conn:
        if args.compare:
            qv = hybrid.embed_query(args.query)
            _show("1. VECTOR ONLY (semantic)",
                  hybrid.vector_search(conn, qv, k=5, ticker=args.ticker), "score")
            _show("2. FULL-TEXT ONLY (keyword)",
                  hybrid.fts_search(conn, args.query, k=5, ticker=args.ticker), "score")

        candidates = hybrid.hybrid_search(conn, args.query, ticker=args.ticker)
        if args.compare:
            _show("3. HYBRID (RRF fused)", candidates[:5], "rrf_score")

        final = rerank.rerank(args.query, candidates, top_k=args.top_k)
        _show(f"FINAL — reranked top {args.top_k}", final, "rerank_score")


if __name__ == "__main__":
    main()
