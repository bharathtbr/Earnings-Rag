"""
Ingestion step 3: split text into overlapping chunks.

WHY CHUNK? Embedding models have an input size limit, and retrieval is sharpest
when each stored piece is one coherent idea. Too big = imprecise matches;
too small = lost context. The spec targets 400-600 tokens with ~100 overlap.

We approximate tokens with words here (~1.3 tokens per word) to avoid an extra
tokenizer dependency. OVERLAP means consecutive chunks share some words, so a
sentence that straddles a boundary is still findable in both chunks.
"""


def chunk_text(text: str, chunk_words: int = 350, overlap_words: int = 75):
    words = text.split()
    chunks = []
    start = 0
    step = chunk_words - overlap_words  # how far we advance each iteration
    while start < len(words):
        piece = " ".join(words[start:start + chunk_words])
        if piece.strip():
            chunks.append(piece)
        start += step
    return chunks
