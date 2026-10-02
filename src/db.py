"""Postgres connection helper. Registers pgvector so we can pass vectors directly."""
import psycopg
from pgvector.psycopg import register_vector

from .config import DATABASE_URL


def get_conn():
    """Open a connection with autocommit + pgvector type support."""
    conn = psycopg.connect(DATABASE_URL, autocommit=True)
    register_vector(conn)  # lets us send numpy arrays straight into vector columns
    return conn


def check():
    """Quick sanity check: connect and count chunks."""
    with get_conn() as conn:
        (count,) = conn.execute("SELECT count(*) FROM document_chunks").fetchone()
        (ext,) = conn.execute("SELECT extname FROM pg_extension WHERE extname='vector'").fetchone()
        print(f"Connected. pgvector extension: {ext}. document_chunks rows: {count}")


if __name__ == "__main__":
    # Run with:  python -m src.db
    check()
