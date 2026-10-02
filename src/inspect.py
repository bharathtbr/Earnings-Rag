"""
Corpus diagnostic — "is the data even in our chunks?"

When the system says "not found," there are two very different causes:
  A. the data IS in the chunks, but RETRIEVAL didn't surface it   (fix: retrieval)
  B. the data never made it into the chunks (parsing/table loss)   (fix: ingestion)

This tool tells you which, for one company.

    python -m src.inspect NFLX
"""
import argparse

from .db import get_conn

# Concepts to probe, with the vocabulary companies actually use.
TERMS = [
    "operating margin", "gross margin", "cost of revenue", "net income",
    "operating income", "revenue", "earnings per share", "cash",
]


def inspect(ticker: str):
    with get_conn() as conn:
        (total,) = conn.execute(
            "SELECT count(*) FROM document_chunks WHERE ticker = %s", (ticker,)
        ).fetchone()
        if total == 0:
            print(f"No chunks for {ticker}. Ingest it first.")
            return

        print(f"\n{ticker}: {total} chunks indexed\n")
        print("Term coverage (does the concept appear in ANY chunk?):")
        print("-" * 50)
        for term in TERMS:
            (n,) = conn.execute(
                "SELECT count(*) FROM document_chunks "
                "WHERE ticker = %s AND chunk_text ILIKE %s",
                (ticker, f"%{term}%"),
            ).fetchone()
            flag = "  <- MISSING" if n == 0 else ""
            print(f"  {term:<22} {n:>4} chunks{flag}")

        # Show a couple of chunks that DO discuss profitability, if any.
        print("\nSample chunks mentioning 'operating margin' or 'net income':")
        print("-" * 50)
        rows = conn.execute(
            """
            SELECT chunk_id, left(regexp_replace(chunk_text, '\\s+', ' ', 'g'), 220)
            FROM document_chunks
            WHERE ticker = %s
              AND (chunk_text ILIKE '%%operating margin%%'
                   OR chunk_text ILIKE '%%net income%%')
            ORDER BY chunk_id LIMIT 3
            """,
            (ticker,),
        ).fetchall()
        if not rows:
            print("  (none — the profitability data is NOT in any chunk)")
        else:
            for cid, text in rows:
                print(f"  [chunk {cid}] {text}...\n")

        # Table-loss signal: chunks that are mostly digits = flattened tables.
        (numeric,) = conn.execute(
            r"""
            SELECT count(*) FROM document_chunks
            WHERE ticker = %s
              AND length(regexp_replace(chunk_text, '[^0-9]', '', 'g'))
                  > length(chunk_text) * 0.30
            """,
            (ticker,),
        ).fetchone()
        print(f"Chunks that are >30% digits (likely flattened tables): {numeric}")

        print("\nHow to read this:")
        print("  - term present + readable sample  -> data is here; it's a RETRIEVAL issue")
        print("  - term MISSING but in raw file    -> parsing/table loss; it's an INGEST issue")
        print("  - many >30%-digit chunks          -> the income statement became number-soup")


def main():
    ap = argparse.ArgumentParser(description="Inspect a company's indexed chunks.")
    ap.add_argument("ticker")
    args = ap.parse_args()
    inspect(args.ticker.upper())


if __name__ == "__main__":
    main()
