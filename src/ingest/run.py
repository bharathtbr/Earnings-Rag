"""
Run the full ingestion pipeline for one or more tickers:

    fetch -> parse -> chunk -> embed -> store

Usage (from the project1-earnings-rag folder):
    python -m src.ingest.run AAPL MSFT --form 10-K --limit 1
"""
import argparse

from . import fetch_edgar, parse, chunk, embed_store
from ..db import get_conn


def ingest_ticker(ticker: str, form: str, limit: int, on_progress=None) -> dict:
    """
    Run the full pipeline for one ticker.

    on_progress(fraction, message) is called as work proceeds so a UI can show a
    live progress bar. When omitted we just print, so the CLI behaves as before.

    Returns a summary dict: {ticker, filings, chunks}.
    """
    def report(frac: float, msg: str):
        if on_progress:
            on_progress(frac, msg)
        else:
            print(f"  {msg}")

    report(0.05, f"Looking up {ticker} filings on SEC EDGAR...")
    filings = fetch_edgar.fetch(ticker, form, limit)
    if not filings:
        report(1.0, f"No {form} filings found for {ticker}")
        return {"ticker": ticker, "filings": 0, "chunks": 0}

    total_chunks = 0
    with get_conn() as conn:
        for n, f in enumerate(filings):
            base = 0.1 + (n / len(filings)) * 0.85      # progress slice for this filing

            embed_store.upsert_company(conn, f["ticker"], f["cik"])
            embed_store.upsert_filing(conn, f)

            report(base, f"Parsing {ticker} {f['form']} ({f['filing_date']})...")
            text = parse.html_to_text(f["path"])
            chunks = chunk.chunk_text(text)
            report(base + 0.05, f"Split into {len(chunks)} chunks — embedding...")

            # Embed in batches so we can report progress as we go.
            vectors = []
            batch_size = 32
            for i in range(0, len(chunks), batch_size):
                vectors.extend(embed_store.embed(chunks[i:i + batch_size]))
                pct = (i + batch_size) / max(1, len(chunks))
                report(min(base + 0.05 + 0.7 * pct, 0.94),
                       f"Embedded {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")

            report(0.95, "Storing in the database...")
            embed_store.store_chunks(conn, f, chunks, vectors)
            total_chunks += len(chunks)

    report(1.0, f"Done — {ticker}: {len(filings)} filing(s), {total_chunks} chunks")
    return {"ticker": ticker, "filings": len(filings), "chunks": total_chunks}


def main():
    ap = argparse.ArgumentParser(description="Ingest SEC filings into pgvector.")
    ap.add_argument("tickers", nargs="+", help="e.g. AAPL MSFT NVDA")
    ap.add_argument("--form", default="10-K", help="10-K, 10-Q, or 8-K")
    ap.add_argument("--limit", type=int, default=1, help="filings per ticker")
    args = ap.parse_args()
    for t in args.tickers:
        ingest_ticker(t, args.form, args.limit)


if __name__ == "__main__":
    main()
