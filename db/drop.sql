-- Reset script — drops all project tables so schema.sql can be re-applied cleanly.
--
-- Usage:
--   psql "$DATABASE_URL" -f db/drop.sql
--   psql "$DATABASE_URL" -f db/schema.sql
--
-- WARNING: this deletes all ingested filings and chunks. You will need to
-- re-run ingestion afterwards.
--
-- Order matters because of foreign keys (document_chunks -> filings -> companies).
-- CASCADE handles dependent indexes/constraints automatically.

DROP TABLE IF EXISTS document_chunks CASCADE;
DROP TABLE IF EXISTS filings         CASCADE;
DROP TABLE IF EXISTS companies       CASCADE;
DROP TABLE IF EXISTS query_logs      CASCADE;

-- NOTE: we deliberately do NOT drop the pgvector extension.
-- Re-creating it requires superuser, and there's no reason to remove it.
--   (if you ever truly need to:  DROP EXTENSION IF EXISTS vector CASCADE;)
