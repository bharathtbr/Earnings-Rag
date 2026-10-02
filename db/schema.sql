-- Database schema for the Earnings Intelligence RAG system.
-- This is a simplified version of Section 3.3 of project1-rag-spec.md,
-- scoped to what Milestone A needs. We add columns in later milestones.

-- pgvector adds the `vector` data type + similarity search operators.

-- One row per company we track.
CREATE TABLE IF NOT EXISTS companies (
    ticker  TEXT PRIMARY KEY,
    name    TEXT,
    sector  TEXT,
    cik     TEXT              -- SEC's internal company id
);

-- One row per filing (a specific 10-K / 10-Q / 8-K document).
CREATE TABLE IF NOT EXISTS filings (
    filing_id      TEXT PRIMARY KEY,   -- EDGAR accession number, e.g. 0000320193-24-000123
    ticker         TEXT REFERENCES companies(ticker),
    filing_type    TEXT,               -- '10-K', '10-Q', '8-K'
    filing_date    DATE,
    fiscal_quarter TEXT,
    raw_file_path  TEXT
);

-- The heart of the system: one row per retrievable text chunk.
CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id     BIGSERIAL PRIMARY KEY,
    filing_id    TEXT REFERENCES filings(filing_id),
    ticker       TEXT,
    filing_type  TEXT,
    filing_date  DATE,
    section_name TEXT,
    chunk_index  INT,
    chunk_text   TEXT NOT NULL,
    token_count  INT,

    -- DENSE retrieval: the embedding vector. 768 dims = BAAI/bge-base-en-v1.5.
    -- IMPORTANT: this number MUST match your embedding model's output size
    -- (and config.py VECTOR_DIM). Change the model -> change this -> rebuild.
    embedding    vector(768),

    -- SPARSE retrieval: Postgres builds a full-text search vector from the
    -- chunk text automatically (GENERATED = computed at insert, always in sync).
    fts          tsvector GENERATED ALWAYS AS (to_tsvector('english', chunk_text)) STORED
);

-- HNSW index = fast approximate nearest-neighbor search for the vectors.
CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN index = fast full-text (keyword) search over the fts column.
CREATE INDEX IF NOT EXISTS idx_chunks_fts
    ON document_chunks USING gin (fts);

-- B-tree index = fast metadata filtering (by ticker / date / type).
CREATE INDEX IF NOT EXISTS idx_chunks_meta
    ON document_chunks (ticker, filing_date, filing_type);

-- Idempotency guard: one row per (filing, chunk position). Without this,
-- re-running ingestion on the same filing silently duplicates every chunk,
-- which corrupts retrieval (the same passage gets returned twice).
CREATE UNIQUE INDEX IF NOT EXISTS uq_chunks_filing_index
    ON document_chunks (filing_id, chunk_index);

-- Every query gets logged here. This table IS the observability layer:
-- latency, cost, quality and volume all come from queries against it.
CREATE TABLE IF NOT EXISTS query_logs (
    query_id           BIGSERIAL PRIMARY KEY,
    query_text         TEXT,
    ticker_filter      TEXT,
    route              TEXT,          -- which agent route handled it (Milestone D)

    generated_answer   TEXT,
    confidence         TEXT,          -- high | medium | low
    refused            BOOLEAN DEFAULT FALSE,

    chunks_retrieved   INT,
    chunks_used        INT,
    citations_total    INT,
    citations_verified INT,

    input_tokens       INT,
    output_tokens      INT,
    cost_usd           NUMERIC,

    latency_ms         INT,
    stage_latencies    JSONB,         -- {"retrieval": 120, "rerank": 80, "generation": 1400}

    created_at         TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_query_logs_created ON query_logs (created_at DESC);
