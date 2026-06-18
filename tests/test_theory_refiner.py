"""Tests for LLM-driven theory refinement."""

import math
import os
import tempfile
import uuid

import duckdb
import pytest

from src.meta.theory_refiner import TheoryRefiner


@pytest.fixture
def db():
    """Create a temporary DuckDB database with the required tables."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    os.unlink(path)
    conn = duckdb.connect(path)
    conn.execute("""
        CREATE TABLE events (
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
        )
    """)
    conn.execute("""
        CREATE TABLE working_theories (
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
            last_refined_at TIMESTAMPTZ,
            refinement_count INTEGER DEFAULT 0,
            retired_at TIMESTAMPTZ
        )
    """)
    conn.execute("""
        CREATE TABLE evidence_links (
            event_id UUID NOT NULL,
            theory_id UUID NOT NULL,
            evidence_type VARCHAR(50) NOT NULL,
            evidence_source VARCHAR(100),
            effective_delta FLOAT NOT NULL,
            derivation_version INTEGER NOT NULL,
            timestamp TIMESTAMPTZ DEFAULT NOW(),
            PRIMARY KEY (event_id, theory_id)
        )
    """)
    yield conn
    conn.close()
    os.unlink(path)


def _insert_theory(db, theory_id, statement, sample_size=15):
    """Helper to insert a theory with evidence."""
    db.execute(
        """INSERT INTO working_theories
           (theory_id, statement, belief_scope, support_log_odds,
            counter_log_odds, sample_size, derivation_version)
           VALUES (?, ?, 'general', 2.0, 1.0, ?, 1)""",
        [theory_id, statement, sample_size],
    )


def _insert_event_with_evidence(db, theory_id, action, outcome):
    """Helper to insert an event and link it to a theory."""
    event_id = str(uuid.uuid4())
    db.execute(
        "INSERT INTO events (event_id, action, outcome, derivation_version) VALUES (?, ?, ?, 1)",
        [event_id, action, outcome],
    )
    db.execute(
        """INSERT INTO evidence_links
           (event_id, theory_id, evidence_type, evidence_source, effective_delta, derivation_version)
           VALUES (?, ?, 'supporting', 'vm_v1', 0.5, 1)""",
        [event_id, theory_id],
    )


class TestTheoryRefiner:
    """Test theory refinement behavior."""

    def test_no_llm_is_noop(self, db):
        """Without LLM perceiver, refinement is a no-op."""
        refiner = TheoryRefiner(db, llm_perceiver=None)
        theory_id = str(uuid.uuid4())
        _insert_theory(db, theory_id, "Test theory", sample_size=15)

        result = refiner.refine_all()
        assert result == []

    def test_no_eligible_theories(self, db):
        """With LLM but no eligible theories, nothing happens."""
        refiner = TheoryRefiner(db, llm_perceiver="fake", min_sample_size=10)

        # Theory with too few samples
        theory_id = str(uuid.uuid4())
        _insert_theory(db, theory_id, "Test theory", sample_size=3)

        result = refiner.refine_all()
        assert result == []

    def test_auto_generated_theories_skipped(self, db):
        """[auto] theories are skipped (need to accumulate evidence first)."""
        refiner = TheoryRefiner(db, llm_perceiver="fake", min_sample_size=5)

        theory_id = str(uuid.uuid4())
        _insert_theory(db, theory_id, "[auto] user_action with success", sample_size=20)

        result = refiner.refine_all()
        assert result == []

    def test_retired_theories_skipped(self, db):
        """Retired theories are not refined."""
        refiner = TheoryRefiner(db, llm_perceiver="fake", min_sample_size=5)

        theory_id = str(uuid.uuid4())
        db.execute(
            """INSERT INTO working_theories
               (theory_id, statement, belief_scope, sample_size,
                derivation_version, retired_at)
               VALUES (?, 'Test', 'general', 20, 1, NOW())""",
            [theory_id],
        )

        result = refiner.refine_all()
        assert result == []

    def test_gathers_evidence(self, db):
        """Evidence is correctly gathered for a theory."""
        refiner = TheoryRefiner(db, llm_perceiver=None)

        theory_id = str(uuid.uuid4())
        _insert_theory(db, theory_id, "Test theory", sample_size=15)

        # Insert events with evidence
        for _ in range(5):
            _insert_event_with_evidence(db, theory_id, "user_action", "success")

        evidence = refiner._gather_evidence(theory_id)
        assert len(evidence) == 5
        assert all(ev["action"] == "user_action" for ev in evidence)
        assert all(ev["outcome"] == "success" for ev in evidence)

    def test_builds_refinement_prompt(self, db):
        """The refinement prompt includes statement, scope, and evidence."""
        refiner = TheoryRefiner(db, llm_perceiver=None)

        theory = {
            "theory_id": str(uuid.uuid4()),
            "statement": "User actions are generally successful",
            "belief_scope": "user_behavior",
            "support_log_odds": 2.5,
            "counter_log_odds": 0.8,
            "sample_size": 20,
        }

        evidence = [
            {
                "event_id": str(uuid.uuid4()),
                "action": "user_action",
                "outcome": "success",
                "context": None,
                "semantic_implication": "user performed user_action with outcome success",
                "evidence_type": "supporting",
                "effective_delta": 0.5,
            },
        ]

        prompt = refiner._build_refinement_prompt(
            theory["statement"], evidence, theory
        )

        assert "User actions are generally successful" in prompt
        assert "user_behavior" in prompt
        assert "20 events" in prompt
        assert "supporting" in prompt
        assert "user_action" in prompt

    def test_refinement_columns_via_migration(self, tmp_path):
        """Refinement tracking columns are added by migration 0003."""
        import duckdb
        from src.migrations import MigrationManager

        conn = duckdb.connect(str(tmp_path / "test.db"))
        MigrationManager(conn).migrate()
        col_names = [c[0] for c in conn.execute("DESCRIBE working_theories").fetchall()]
        conn.close()
        assert "last_refined_at" in col_names
        assert "refinement_count" in col_names


class TestTheoryRefinerPrompt:
    """Test prompt construction in isolation."""

    def test_prompt_structure(self):
        """Prompt contains all required sections."""
        import os, tempfile
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            path = f.name
        os.unlink(path)
        conn = duckdb.connect(path)
        try:
            refiner = TheoryRefiner(conn, llm_perceiver=None)

            theory = {
                "theory_id": str(uuid.uuid4()),
                "statement": "Authentication failures indicate security issues",
                "belief_scope": "security",
                "support_log_odds": 1.5,
                "counter_log_odds": 0.3,
                "sample_size": 15,
            }

            evidence = [
                {
                    "event_id": str(uuid.uuid4()),
                    "action": "user_action",
                    "outcome": "failure",
                    "context": None,
                    "semantic_implication": "user login failed",
                    "evidence_type": "counter",
                    "effective_delta": -0.3,
                },
                {
                    "event_id": str(uuid.uuid4()),
                    "action": "system_event",
                    "outcome": "failure",
                    "context": None,
                    "semantic_implication": "auth service timeout",
                    "evidence_type": "counter",
                    "effective_delta": -0.4,
                },
            ]

            prompt = refiner._build_refinement_prompt(
                theory["statement"], evidence, theory
            )

            # Verify prompt structure
            assert "Authentication failures indicate security issues" in prompt
            assert "security" in prompt
            assert "counter evidence" in prompt
            assert "user login failed" in prompt
            assert "auth service timeout" in prompt
            assert "refine" in prompt.lower()
        finally:
            conn.close()
            os.unlink(path)
