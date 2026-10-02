"""
Ingestion steps 4 + 5: embed each chunk, then store it in pgvector.

Embedding model: BAAI/bge-base-en-v1.5 (off-the-shelf for Phase 1). It turns
each chunk into a 768-dim vector that captures meaning, so semantically similar
text lands near each other. The spec fine-tunes this model in Phase 4 for a
precision boost — the stock model is our baseline until then.

We store the vector (for semantic search) AND the raw text (Postgres builds the
full-text `fts` column automatically). One row = one searchable chunk.
"""
from sentence_transformers import SentenceTransformer

from ..config import EMBEDDING_MODEL

_model = None


def get_model():
    """Load the embedding model once (lazily; first call downloads it)."""
    global _model
    if _model is None:
        print(f"Loading embedding model {EMBEDDING_MODEL} (first run downloads ~400MB)...")
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed(texts):
    """Return a normalized embedding per text. Normalizing lets us use cosine distance."""
    return get_model().encode(texts, normalize_embeddings=True, show_progress_bar=True)


def upsert_company(conn, ticker, cik):
    conn.execute(
        "INSERT INTO companies (ticker, cik) VALUES (%s, %s) "
        "ON CONFLICT (ticker) DO NOTHING",
        (ticker, cik),
    )


def upsert_filing(conn, filing):
    conn.execute(
        "INSERT INTO filings (filing_id, ticker, filing_type, filing_date, raw_file_path) "
        "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (filing_id) DO NOTHING",
        (filing["accession"], filing["ticker"], filing["form"],
         filing["filing_date"], filing["path"]),
    )


def store_chunks(conn, filing, chunks, vectors):
    """Insert chunks for a filing. Idempotent: re-ingesting replaces, never duplicates."""
    # Clear any prior chunks for this filing so a re-run refreshes instead of duplicating.
    conn.execute("DELETE FROM document_chunks WHERE filing_id = %s", (filing["accession"],))

    for i, (text, vec) in enumerate(zip(chunks, vectors)):
        conn.execute(
            "INSERT INTO document_chunks "
            "(filing_id, ticker, filing_type, filing_date, chunk_index, chunk_text, token_count, embedding) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (filing_id, chunk_index) DO NOTHING",
            (filing["accession"], filing["ticker"], filing["form"], filing["filing_date"],
             i, text, len(text.split()), vec),
        )
