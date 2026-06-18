"""Tests for autonomous theory generation from event clusters."""

import math
import os
import tempfile
import uuid

import duckdb
import pytest

from src.meta.theory_generator import TheoryGenerator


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
    conn.execute("""
        CREATE TABLE event_embeddings (
            event_id UUID PRIMARY KEY,
            embedding DOUBLE[1536],
            model_version VARCHAR(50),
            created_at TIMESTAMPTZ DEFAULT NOW()
        )
    """)
    yield conn
    conn.close()
    os.unlink(path)


def _make_embedding(seed: str, dim: int = 1536) -> list[float]:
    """Create a deterministic pseudo-embedding from a seed string."""
    import hashlib
    vec = []
    for i in range(dim):
        h = hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()
        val = int(h[:8], 16) / 0xFFFFFFFF
        val = val * 2 - 1
        vec.append(round(val, 6))
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [round(v / norm, 6) for v in vec]
    return vec


def _insert_event(db, event_id, action, outcome, scope, embedding):
    """Helper to insert an event with its embedding."""
    db.execute(
        "INSERT INTO events (event_id, action, outcome, scope, derivation_version) VALUES (?, ?, ?, ?, 1)",
        [event_id, action, outcome, scope],
    )
    db.execute(
        "INSERT INTO event_embeddings (event_id, embedding, model_version) VALUES (?, ?, ?)",
        [event_id, embedding, "test"],
    )


class TestTheoryGenerator:
    """Test autonomous theory generation."""

    def test_no_events_returns_empty(self, db):
        """No events → no theories generated."""
        gen = TheoryGenerator(db, cluster_threshold=3)
        result = gen.generate()
        assert result == []

    def test_too_few_events_returns_empty(self, db):
        """Fewer events than threshold → no theories."""
        gen = TheoryGenerator(db, cluster_threshold=5)
        for i in range(3):
            eid = str(uuid.uuid4())
            _insert_event(db, eid, "user_action", "success", "general", _make_embedding(f"event_{i}"))
        result = gen.generate()
        assert result == []

    def test_creates_theory_from_cluster(self, db):
        """A cluster of similar events generates a new theory."""
        gen = TheoryGenerator(db, cluster_threshold=3, similarity_threshold=0.5)

        # Insert 5 similar events (same embedding → similarity = 1.0)
        base_embedding = _make_embedding("cluster_a")
        for i in range(5):
            eid = str(uuid.uuid4())
            _insert_event(db, eid, "user_action", "success", "authentication", base_embedding)

        result = gen.generate()
        assert len(result) == 1

        # Verify the theory was created
        theory = db.execute(
            "SELECT statement, belief_scope FROM working_theories WHERE theory_id = ?",
            [result[0]],
        ).fetchone()
        assert theory is not None
        assert theory[0].startswith("[auto]")
        assert "user_action" in theory[0]
        assert "success" in theory[0]

    def test_different_clusters_create_different_theories(self, db):
        """Two distinct clusters generate two theories."""
        gen = TheoryGenerator(db, cluster_threshold=3, similarity_threshold=0.5)

        # Cluster A: user_action + success
        embedding_a = _make_embedding("cluster_alpha")
        for i in range(4):
            eid = str(uuid.uuid4())
            _insert_event(db, eid, "user_action", "success", "auth", embedding_a)

        # Cluster B: system_event + failure (orthogonal embedding)
        embedding_b = _make_embedding("cluster_beta_completely_different")
        for i in range(4):
            eid = str(uuid.uuid4())
            _insert_event(db, eid, "system_event", "failure", "infra", embedding_b)

        result = gen.generate()
        assert len(result) == 2

        # Verify both theories exist
        theories = db.execute("SELECT statement FROM working_theories WHERE statement LIKE '[auto]%'").fetchall()
        assert len(theories) == 2
        statements = [t[0] for t in theories]
        assert any("user_action" in s for s in statements)
        assert any("system_event" in s for s in statements)

    def test_does_not_create_duplicate_theories(self, db):
        """Running generation twice doesn't create duplicates."""
        gen = TheoryGenerator(db, cluster_threshold=3, similarity_threshold=0.5)

        embedding = _make_embedding("no_dup")
        for i in range(5):
            eid = str(uuid.uuid4())
            _insert_event(db, eid, "user_action", "success", "general", embedding)

        result1 = gen.generate()
        assert len(result1) == 1

        result2 = gen.generate()
        assert len(result2) == 0  # No new theories (duplicate detected)

    def test_scope_inferred_from_cluster(self, db):
        """Theory scope is inferred from the dominant scope in the cluster."""
        gen = TheoryGenerator(db, cluster_threshold=3, similarity_threshold=0.5)

        embedding = _make_embedding("scope_test")
        for i in range(4):
            eid = str(uuid.uuid4())
            _insert_event(db, eid, "observation", "partial", "database", embedding)

        result = gen.generate()
        assert len(result) == 1

        theory = db.execute(
            "SELECT belief_scope FROM working_theories WHERE theory_id = ?",
            [result[0]],
        ).fetchone()
        assert theory[0] == "database"

    def test_cluster_threshold_respected(self, db):
        """Clusters below threshold don't generate theories."""
        gen = TheoryGenerator(db, cluster_threshold=10, similarity_threshold=0.5)

        embedding = _make_embedding("below_threshold")
        for i in range(5):
            eid = str(uuid.uuid4())
            _insert_event(db, eid, "user_action", "success", "general", embedding)

        result = gen.generate()
        assert len(result) == 0  # 5 < 10 threshold

    def test_max_clusters_limit(self, db):
        """Only max_clusters theories are created per cycle."""
        gen = TheoryGenerator(db, cluster_threshold=3, similarity_threshold=0.5, max_clusters=2)

        # Create 3 distinct clusters
        for seed in ["cluster_x", "cluster_y", "cluster_z"]:
            embedding = _make_embedding(seed)
            for i in range(4):
                eid = str(uuid.uuid4())
                _insert_event(db, eid, "user_action", "success", "general", embedding)

        result = gen.generate()
        assert len(result) <= 2  # Capped at max_clusters


class TestTheoryGeneratorPatternExtraction:
    """Test pattern extraction from event clusters."""

    def test_dominant_pattern_extracted(self, db):
        """The most common action+outcome becomes the theory statement."""
        gen = TheoryGenerator(db, cluster_threshold=3, similarity_threshold=0.5)

        embedding = _make_embedding("pattern_test")
        # 4 success events, 1 failure → success dominates
        for i in range(4):
            eid = str(uuid.uuid4())
            _insert_event(db, eid, "user_action", "success", "general", embedding)
        eid = str(uuid.uuid4())
        _insert_event(db, eid, "user_action", "failure", "general", embedding)

        result = gen.generate()
        assert len(result) == 1

        theory = db.execute(
            "SELECT statement FROM working_theories WHERE theory_id = ?",
            [result[0]],
        ).fetchone()
        assert "success" in theory[0]
        assert "80%" in theory[0] or "4/5" in theory[0]  # 4 out of 5
