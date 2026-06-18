-- 0001_initial_schema.sql
-- Initial database schema for Hermes Cognition Engine

CREATE TABLE IF NOT EXISTS events (
    event_id UUID PRIMARY KEY,
    timestamp TIMESTAMPTZ DEFAULT NOW(),
    actor VARCHAR(100),
    action VARCHAR(50) NOT NULL,
    context JSON,
    outcome VARCHAR(50),
    scope VARCHAR(100),
    semantic_implication TEXT,
    provenance_depth INTEGER DEFAULT 0,
    derivation_version INTEGER DEFAULT 1,
    received_at TIMESTAMPTZ DEFAULT NOW(),
    ingested_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS working_theories (
    theory_id UUID PRIMARY KEY,
    statement TEXT NOT NULL,
    belief_scope VARCHAR(100),
    support_log_odds FLOAT DEFAULT 0.0,
    counter_log_odds FLOAT DEFAULT 0.0,
    sample_size INTEGER DEFAULT 0,
    derivation_version INTEGER NOT NULL,
    temporal_stability FLOAT DEFAULT 0.5,
    version INTEGER DEFAULT 1,
    parent_theory_id UUID,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    last_updated TIMESTAMPTZ DEFAULT NOW(),
    prediction_accuracy FLOAT DEFAULT 0.5,
    prediction_count INTEGER DEFAULT 0,
    last_prediction_at TIMESTAMPTZ,
    retired_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS evidence_links (
    event_id UUID NOT NULL,
    theory_id UUID NOT NULL,
    evidence_type VARCHAR(50) NOT NULL,
    evidence_source VARCHAR(100),
    effective_delta FLOAT NOT NULL,
    derivation_version INTEGER NOT NULL,
    timestamp TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (event_id, theory_id)
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id UUID PRIMARY KEY,
    theory_id UUID NOT NULL,
    event_context TEXT,
    predicted_probability FLOAT NOT NULL,
    predicted_outcome VARCHAR(50) NOT NULL,
    actual_outcome VARCHAR(50),
    is_correct BOOLEAN,
    accuracy FLOAT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    validated_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS competitions (
    competition_id UUID PRIMARY KEY,
    phenomenon VARCHAR(200) NOT NULL,
    theory_ids TEXT NOT NULL,
    status VARCHAR(20) DEFAULT 'active',
    winner_id UUID,
    insights JSON,
    started_at TIMESTAMPTZ DEFAULT NOW(),
    ended_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS theory_forks (
    fork_id UUID PRIMARY KEY,
    parent_id UUID NOT NULL,
    child_id UUID NOT NULL,
    modification TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS theory_retirements (
    id INTEGER PRIMARY KEY,
    theory_id UUID NOT NULL,
    action VARCHAR(50) NOT NULL,
    reason TEXT,
    timestamp TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS _migrations (
    id INTEGER PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    applied_at TIMESTAMPTZ DEFAULT NOW()
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_events_action ON events(action);
CREATE INDEX IF NOT EXISTS idx_events_outcome ON events(outcome);
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_evidence_links_theory ON evidence_links(theory_id);
CREATE INDEX IF NOT EXISTS idx_working_theories_scope ON working_theories(belief_scope);
CREATE INDEX IF NOT EXISTS idx_working_theories_retired ON working_theories(retired_at);
CREATE INDEX IF NOT EXISTS idx_predictions_theory ON predictions(theory_id);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at DESC);
