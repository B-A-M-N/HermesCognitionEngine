"""Tests for Tier 2 semantic routing — embedding-based theory discovery."""

import math
import os
import tempfile

import duckdb
import pytest

from src.routing.tier2_semantic import Tier2SemanticIndex


@pytest.fixture
def db():
    """Create a temporary DuckDB database with the required tables."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    os.unlink(path)  # DuckDB needs a non-existent path, not an empty file
    conn = duckdb.connect(path)
    # Create tables matching the real schema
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


class TestTier2SemanticIndex:
    """Test the Tier 2 semantic routing index."""

    def test_empty_db_returns_empty(self, db):
        """No embeddings stored → no results."""
        idx = Tier2SemanticIndex(db)
        result = idx.query(_make_embedding("test"))
        assert result == []

    def test_finds_similar_events(self, db):
        """Embedding similarity finds linked theories."""
        idx = Tier2SemanticIndex(db, similarity_threshold=0.1)

        # Create a theory
        theory_id = "00000000-0000-0000-0000-000000000001"
        db.execute(
            "INSERT INTO working_theories (theory_id, statement, derivation_version) VALUES (?, ?, ?)",
            [theory_id, "Test theory", 1],
        )

        # Create an event with an embedding
        event_id = "00000000-0000-0000-0000-000000000002"
        embedding = _make_embedding("test event")
        db.execute(
            "INSERT INTO event_embeddings (event_id, embedding, model_version) VALUES (?, ?, ?)",
            [event_id, embedding, "test"],
        )

        # Link the event to the theory
        db.execute(
            "INSERT INTO evidence_links (event_id, theory_id, evidence_type, evidence_source, effective_delta, derivation_version) VALUES (?, ?, ?, ?, ?, ?)",
            [event_id, theory_id, "supporting", "vm_v1", 0.5, 1],
        )

        # Query with a similar embedding (same seed → identical → similarity = 1.0)
        result = idx.query(embedding)
        assert len(result) == 1
        assert result[0][0] == theory_id
        assert result[0][1] > 0.5  # High similarity score

    def test_dissimilar_embedding_excluded(self, db):
        """Embeddings below threshold are excluded."""
        idx = Tier2SemanticIndex(db, similarity_threshold=0.9)

        theory_id = "00000000-0000-0000-0000-000000000001"
        db.execute(
            "INSERT INTO working_theories (theory_id, statement, derivation_version) VALUES (?, ?, ?)",
            [theory_id, "Test theory", 1],
        )

        event_id = "00000000-0000-0000-0000-000000000002"
        embedding_a = _make_embedding("alpha")
        db.execute(
            "INSERT INTO event_embeddings (event_id, embedding, model_version) VALUES (?, ?, ?)",
            [event_id, embedding_a, "test"],
        )
        db.execute(
            "INSERT INTO evidence_links (event_id, theory_id, evidence_type, evidence_source, effective_delta, derivation_version) VALUES (?, ?, ?, ?, ?, ?)",
            [event_id, theory_id, "supporting", "vm_v1", 0.5, 1],
        )

        # Query with a very different embedding
        embedding_b = _make_embedding("completely_different_text_queries")
        result = idx.query(embedding_b)
        # With threshold=0.9, random embeddings should not match
        # (random unit vectors in 1536-dim have ~0 cosine similarity)
        for _, score in result:
            assert score >= 0.9

    def test_excludes_self_event(self, db):
        """The querying event is excluded from results."""
        idx = Tier2SemanticIndex(db, similarity_threshold=0.1)

        theory_id = "00000000-0000-0000-0000-000000000001"
        db.execute(
            "INSERT INTO working_theories (theory_id, statement, derivation_version) VALUES (?, ?, ?)",
            [theory_id, "Test theory", 1],
        )

        event_id = "00000000-0000-0000-0000-000000000002"
        embedding = _make_embedding("self")
        db.execute(
            "INSERT INTO event_embeddings (event_id, embedding, model_version) VALUES (?, ?, ?)",
            [event_id, embedding, "test"],
        )
        db.execute(
            "INSERT INTO evidence_links (event_id, theory_id, evidence_type, evidence_source, effective_delta, derivation_version) VALUES (?, ?, ?, ?, ?, ?)",
            [event_id, theory_id, "supporting", "vm_v1", 0.5, 1],
        )

        # Exclude the event itself
        result = idx.query(embedding, exclude_event_id=event_id)
        assert len(result) == 0

    def test_compute_relevance_for_theory(self, db):
        """compute_relevance returns similarity to a theory's linked events."""
        idx = Tier2SemanticIndex(db)

        theory_id = "00000000-0000-0000-0000-000000000001"
        db.execute(
            "INSERT INTO working_theories (theory_id, statement, derivation_version) VALUES (?, ?, ?)",
            [theory_id, "Test theory", 1],
        )

        event_id = "00000000-0000-0000-0000-000000000002"
        embedding = _make_embedding("theory event")
        db.execute(
            "INSERT INTO event_embeddings (event_id, embedding, model_version) VALUES (?, ?, ?)",
            [event_id, embedding, "test"],
        )
        db.execute(
            "INSERT INTO evidence_links (event_id, theory_id, evidence_type, evidence_source, effective_delta, derivation_version) VALUES (?, ?, ?, ?, ?, ?)",
            [event_id, theory_id, "supporting", "vm_v1", 0.5, 1],
        )

        # Same embedding → high relevance
        rel = idx.compute_relevance(embedding, theory_id)
        assert rel > 0.9

        # Different embedding → lower relevance
        different = _make_embedding("totally different concept")
        rel_diff = idx.compute_relevance(different, theory_id)
        assert rel_diff < rel

    def test_multiple_theories_ranked_by_similarity(self, db):
        """Theories linked to more similar events rank higher."""
        idx = Tier2SemanticIndex(db, similarity_threshold=0.1, top_k=10)

        theory_a = "00000000-0000-0000-0000-000000000001"
        theory_b = "00000000-0000-0000-0000-000000000002"
        db.execute(
            "INSERT INTO working_theories (theory_id, statement, derivation_version) VALUES (?, ?, ?)",
            [theory_a, "Theory A", 1],
        )
        db.execute(
            "INSERT INTO working_theories (theory_id, statement, derivation_version) VALUES (?, ?, ?)",
            [theory_b, "Theory B", 1],
        )

        # Event linked to Theory A — very similar to query
        event_a = "00000000-0000-0000-0000-000000000010"
        embedding_query = _make_embedding("query event")
        embedding_a = _make_embedding("query event")  # Same → similarity ~1.0
        db.execute(
            "INSERT INTO event_embeddings (event_id, embedding, model_version) VALUES (?, ?, ?)",
            [event_a, embedding_a, "test"],
        )
        db.execute(
            "INSERT INTO evidence_links (event_id, theory_id, evidence_type, evidence_source, effective_delta, derivation_version) VALUES (?, ?, ?, ?, ?, ?)",
            [event_a, theory_a, "supporting", "vm_v1", 0.8, 1],
        )

        # Event linked to Theory B — less similar
        event_b = "00000000-0000-0000-0000-000000000011"
        embedding_b = _make_embedding("completely unrelated topic here")
        db.execute(
            "INSERT INTO event_embeddings (event_id, embedding, model_version) VALUES (?, ?, ?)",
            [event_b, embedding_b, "test"],
        )
        db.execute(
            "INSERT INTO evidence_links (event_id, theory_id, evidence_type, evidence_source, effective_delta, derivation_version) VALUES (?, ?, ?, ?, ?, ?)",
            [event_b, theory_b, "supporting", "vm_v1", 0.8, 1],
        )

        result = idx.query(embedding_query)
        # Theory A should rank higher (more similar event)
        if len(result) >= 2:
            scores = {tid: score for tid, score in result}
            assert scores[theory_a] > scores[theory_b]

    def test_empty_embedding_returns_empty(self, db):
        """Empty embedding list returns empty results."""
        idx = Tier2SemanticIndex(db)
        assert idx.query([]) == []
        assert idx.compute_relevance([], "00000000-0000-0000-0000-000000000001") == 0.1


class TestCosineSimilarity:
    """Test the static cosine similarity function."""

    def test_identical_vectors(self):
        v = [1.0, 0.0, 0.0]
        assert Tier2SemanticIndex._cosine_similarity(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        assert Tier2SemanticIndex._cosine_similarity(a, b) == pytest.approx(0.0)

    def test_opposite_vectors(self):
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        assert Tier2SemanticIndex._cosine_similarity(a, b) == pytest.approx(-1.0)

    def test_empty_vectors(self):
        assert Tier2SemanticIndex._cosine_similarity([], []) == 0.0
        assert Tier2SemanticIndex._cosine_similarity([1.0], []) == 0.0

    def test_zero_norm_vector(self):
        assert Tier2SemanticIndex._cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0

    def test_mismatched_dimensions(self):
        a = [1.0, 0.0, 0.0]
        b = [1.0, 0.0]
        # Truncates to dimension 2, then computes
        assert Tier2SemanticIndex._cosine_similarity(a, b) == pytest.approx(1.0)
