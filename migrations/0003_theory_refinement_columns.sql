-- 0003_theory_refinement_columns.sql
-- Tracking columns for LLM-driven theory refinement (Phase 5C).
-- Previously added at runtime by TheoryRefiner._ensure_columns(); moved here
-- so all schema mutations live in migrations (single source of truth).
-- IF NOT EXISTS keeps this idempotent for DBs that already have the columns.

ALTER TABLE working_theories ADD COLUMN IF NOT EXISTS last_refined_at TIMESTAMPTZ;
ALTER TABLE working_theories ADD COLUMN IF NOT EXISTS refinement_count INTEGER DEFAULT 0;
