-- 0004_event_features.sql
-- Append-only perception feature store for replayability.
-- Every event's extracted features are persisted here BEFORE the VM applies
-- belief deltas, so replay can reconstruct theory state without re-calling
-- the LLM. The VM is the only component that discretizes evidence; this table
-- stores only continuous, theory-agnostic features.
--
-- feature_hash: sha256 of the canonical feature JSON, for integrity checks
-- during replay (detect tampering or drift).

CREATE TABLE IF NOT EXISTS event_features (
    event_id UUID PRIMARY KEY,
    perception_version INTEGER NOT NULL,
    perception_source VARCHAR(100) NOT NULL,
    alignment_score FLOAT NOT NULL,
    confidence FLOAT NOT NULL,
    semantic_implication TEXT NOT NULL,
    feature_hash VARCHAR(64) NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
