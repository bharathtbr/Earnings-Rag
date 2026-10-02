"""
Milestone B, step 2 — CROSS-ENCODER RERANKING.

The retrieval in hybrid.py used a BI-ENCODER: query and chunk were embedded
SEPARATELY, then compared. That's fast (vectors are precomputed) but only
approximate -- the model never saw the query and the chunk together.

A CROSS-ENCODER reads (query, chunk) as ONE input and outputs a relevance
score. Much more accurate, but far too slow to run over 200k chunks. So:

    bi-encoder  -> narrows 200,000 chunks down to 20   (fast, approximate)
    cross-encoder -> picks the best 5 of those 20      (slow, accurate)

This two-stage pattern is how essentially every production search system works.
"""
from sentence_transformers import CrossEncoder

from ..config import RERANK_MODEL

_reranker = None


def get_reranker():
    """Lazy singleton -- the model is expensive to load, so load it once."""
    global _reranker
    if _reranker is None:
        print(f"Loading reranker {RERANK_MODEL} (first run downloads it)...")
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def rerank(query: str, hits: list, top_k: int = 5):
    """Re-score candidate chunks against the query, return the best top_k."""
    if not hits:
        return []

    # The cross-encoder scores each (query, passage) pair directly.
    pairs = [(query, h["chunk_text"]) for h in hits]
    scores = get_reranker().predict(pairs)

    for hit, score in zip(hits, scores):
        hit["rerank_score"] = float(score)

    hits.sort(key=lambda h: h["rerank_score"], reverse=True)
    return hits[:top_k]
