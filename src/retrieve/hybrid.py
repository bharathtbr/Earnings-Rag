"""
Milestone B, step 1 — HYBRID RETRIEVAL.

We run two independent searches over the SAME table and fuse the results:

  1. VECTOR search  — finds chunks by MEANING.
     "margin compression" can match "gross profit declined" with no shared words.
     Uses the `embedding` column + pgvector's `<=>` cosine-distance operator.

  2. FULL-TEXT search — finds chunks by EXACT TERMS.
     Catches tickers, acronyms and metric names ("EPS", "capex", "NVDA")
     that embeddings blur together.
     Uses the `fts` tsvector column + a GIN index.

Neither alone is enough, so we merge them with RECIPROCAL RANK FUSION (RRF).
"""
from ..ingest.embed_store import get_model
from .expand import expand_query

# BGE models expect an instruction prefix on QUERIES but NOT on stored passages.
# Getting this wrong quietly degrades retrieval, so it lives in exactly one place.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Columns every search returns, so both sides produce identical row shapes.
_COLS = "chunk_id, filing_id, ticker, filing_type, filing_date, chunk_index, chunk_text"


def embed_query(query: str):
    """Embed a user query (with the BGE query prefix)."""
    return get_model().encode(QUERY_PREFIX + query, normalize_embeddings=True)


def vector_search(conn, query_vector, k: int = 50, ticker: str | None = None):
    """Semantic search. `<=>` is cosine DISTANCE, so smaller = more similar."""
    rows = conn.execute(
        f"""
        SELECT {_COLS}, 1 - (embedding <=> %(qv)s) AS score
        FROM document_chunks
        -- ::text is required: Postgres cannot infer a parameter's type when it
        -- only appears as "$n IS NULL". Without the cast you get
        -- "could not determine data type of parameter".
        WHERE (%(ticker)s::text IS NULL OR ticker = %(ticker)s::text)
        ORDER BY embedding <=> %(qv)s
        LIMIT %(k)s
        """,
        {"qv": query_vector, "ticker": ticker, "k": k},
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def fts_search(conn, web_query: str, k: int = 50, ticker: str | None = None):
    """Keyword search. Uses websearch_to_tsquery so it understands OR + "quoted
    phrases" produced by query expansion (and plain text works fine too)."""
    rows = conn.execute(
        f"""
        SELECT {_COLS}, ts_rank(fts, websearch_to_tsquery('english', %(q)s)) AS score
        FROM document_chunks
        WHERE fts @@ websearch_to_tsquery('english', %(q)s)
          -- ::text cast needed for the same reason as in vector_search above.
          AND (%(ticker)s::text IS NULL OR ticker = %(ticker)s::text)
        ORDER BY score DESC
        LIMIT %(k)s
        """,
        {"q": web_query, "ticker": ticker, "k": k},
    ).fetchall()
    return [_row_to_dict(r) for r in rows]


def reciprocal_rank_fusion(result_lists, k: int = 60, top_n: int = 20):
    """
    Merge several ranked lists into one.

    RRF score for a chunk = sum over lists of  1 / (k + rank_in_that_list)

    Why RRF instead of adding the raw scores? Cosine similarity (0-1) and
    ts_rank (unbounded, usually tiny) are on totally different scales -- adding
    them would let one silently dominate. RRF throws away the scores and uses
    only RANK POSITION, which is scale-free. k=60 is the standard damping
    constant: it stops rank-1 from overwhelming everything else.
    """
    scores, seen = {}, {}
    for results in result_lists:
        for rank, row in enumerate(results, start=1):
            cid = row["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            seen.setdefault(cid, row)

    merged = []
    for cid, score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]:
        row = dict(seen[cid])
        row["rrf_score"] = score
        merged.append(row)
    return merged


def hybrid_search(conn, query: str, k: int = 50, top_n: int = 20,
                  ticker: str | None = None, expand: bool = True):
    """Expand the query, run both searches, and fuse them.

    Expansion widens RECALL (so "margin" also finds "operating margin"). The
    reranker later restores PRECISION on the original question — so we expand
    here but always rerank against what the user actually typed.
    """
    exp = expand_query(query) if expand else {"vector_text": query, "fts_query": query}
    qv = embed_query(exp["vector_text"])
    dense = vector_search(conn, qv, k=k, ticker=ticker)
    sparse = fts_search(conn, exp["fts_query"], k=k, ticker=ticker)
    return reciprocal_rank_fusion([dense, sparse], top_n=top_n)


def _row_to_dict(r):
    return {
        "chunk_id": r[0], "filing_id": r[1], "ticker": r[2], "filing_type": r[3],
        "filing_date": r[4], "chunk_index": r[5], "chunk_text": r[6], "score": r[7],
    }
