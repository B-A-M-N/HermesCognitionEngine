-- 0002_event_embeddings.sql
-- Embeddings table for semantic routing (Tier 2) and theory generation.
-- Uses DOUBLE[] (untyped array) to support any embedding dimension:
--   FastEmbed bge-small-en-v1.5 = 384, OpenAI text-embedding-3-small = 1536
-- Previously created at runtime by EventIngestor._ensure_schema(); moved here
-- so all schema lives in migrations (single source of truth).

CREATE TABLE IF NOT EXISTS event_embeddings (
    event_id UUID PRIMARY KEY,
    embedding DOUBLE[],
    model_version VARCHAR(50),
    created_at TIMESTAMPTZ DEFAULT NOW()
);
