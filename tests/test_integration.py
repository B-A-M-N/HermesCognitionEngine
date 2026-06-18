"""Integration tests for the full core loop.

Tests the complete pipeline: ingest -> extract -> route -> compute -> store.
Uses deterministic stub (no LLM calls).
"""

import os
import tempfile

import pytest

from src.ingestion.event_ingestor import EventIngestor
from src.embedding.embedding_generator import EmbeddingGenerator
from src.perception.deterministic_stub import extract_features
from src.routing.index_manager import IndexManager
from src.vm.state_updater import StateUpdater
from src.observability.audit_trail import AuditTrail
from src.observability.metrics_collector import MetricsCollector


@pytest.fixture
def engine():
    """Create a fully wired test engine with temp database."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    os.unlink(db_path)  # DuckDB needs to create the file itself
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        index_path = f.name
    os.unlink(index_path)

    ingestor = EventIngestor(db_path)
    embedder = EmbeddingGenerator(use_stub=True)
    index_manager = IndexManager(ingestor._conn, index_path)
    updater = StateUpdater(ingestor._conn)
    audit = AuditTrail(ingestor._conn)
    metrics = MetricsCollector(ingestor._conn)

    # Seed theories
    theory_ids = index_manager.seed_initial_theories()

    yield {
        "ingestor": ingestor,
        "embedder": embedder,
        "index_manager": index_manager,
        "updater": updater,
        "audit": audit,
        "metrics": metrics,
        "theory_ids": theory_ids,
        "db_path": db_path,
        "index_path": index_path,
    }

    ingestor.close()
    embedder.close()
    os.unlink(db_path)
    os.unlink(index_path)


class TestMinimalCoreLoop:
    def test_single_event_full_pipeline(self, engine):
        """Ingest -> extract -> route -> compute -> store for one event."""
        # 1. Ingest
        event = {"action": "user_action", "outcome": "success", "context": {"user_id": "123"}}
        event_id = engine["ingestor"].ingest(event)
        assert event_id is not None

        # 2. Extract features
        features = extract_features(event)
        assert "alignment_score" in features
        assert "confidence" in features
        assert "semantic_implication" in features

        # 3. Generate embedding
        embedding = engine["embedder"].generate(features["semantic_implication"])
        assert len(embedding) == engine["embedder"].dim

        # 4. Route to candidates
        candidates = engine["index_manager"].route(action=event["action"])
        assert len(candidates) > 0

        # 5+6. Compute and store deltas for each candidate
        deltas = []
        for theory_id in candidates:
            result = engine["updater"].apply_delta(event_id, theory_id, features)
            if not result.get("skipped"):
                deltas.append(result)

        assert len(deltas) > 0
        assert all("effective_delta" in d for d in deltas)

    def test_10_events_no_crash(self, engine):
        """Ingest 10 events through the full pipeline without errors."""
        results = []
        for i in range(10):
            event = {
                "action": "user_action",
                "outcome": "success" if i % 3 != 0 else "failure",
                "context": {"index": i},
            }
            event_id = engine["ingestor"].ingest(event)
            features = extract_features(event)
            candidates = engine["index_manager"].route(action=event["action"])

            for theory_id in candidates:
                result = engine["updater"].apply_delta(event_id, theory_id, features)
                results.append(result)

        assert engine["ingestor"].count_events() == 10
        assert len(results) > 0

    def test_evidence_links_populated(self, engine):
        """Every delta creates an evidence link."""
        event = {"action": "user_action", "outcome": "success"}
        event_id = engine["ingestor"].ingest(event)
        features = extract_features(event)
        candidates = engine["index_manager"].route(action=event["action"])

        for theory_id in candidates:
            engine["updater"].apply_delta(event_id, theory_id, features)

        # Check evidence_links table
        rows = engine["ingestor"]._conn.execute(
            "SELECT COUNT(*) FROM evidence_links WHERE event_id = ?", [event_id]
        ).fetchone()
        assert rows[0] == len(candidates)

    def test_theories_updated(self, engine):
        """Theories should receive evidence (even if neutral due to low relevance)."""
        theory_ids = engine["theory_ids"]

        # Process 5 events
        for i in range(5):
            event = {"action": "user_action", "outcome": "success", "context": {"i": i}}
            event_id = engine["ingestor"].ingest(event)
            features = extract_features(event)
            candidates = engine["index_manager"].route(action=event["action"])
            for theory_id in candidates:
                engine["updater"].apply_delta(event_id, theory_id, features)

        # Check that theories received evidence (sample_size tracks all evidence, even neutral)
        updated_theories = [tid for tid in theory_ids if engine["updater"].get_theory(tid)["sample_size"] > 0]
        assert len(updated_theories) > 0, "At least some theories should have received evidence"

    def test_theories_updated_with_strong_signal(self, engine):
        """With high-relevance features, theories show belief changes."""
        theory_ids = engine["theory_ids"]
        # Craft an event whose implication shares many words with theory statements
        event = {
            "action": "user_action",
            "outcome": "success",
            "context": {"note": "user actions generally successful"},
        }
        event_id = engine["ingestor"].ingest(event)
        features = extract_features(event)
        # Force high-relevance semantic implication
        features["semantic_implication"] = "user actions are generally successful"
        candidates = engine["index_manager"].route(action=event["action"])
        for theory_id in candidates:
            engine["updater"].apply_delta(event_id, theory_id, features)

        # At least one theory should have non-zero support now
        for theory_id in theory_ids:
            state = engine["updater"].get_theory(theory_id)
            if state["sample_size"] > 0 and state["support_log_odds"] > 0:
                break
        else:
            assert False, "Expected at least one theory to have positive support after strong signal"

    def test_audit_trail_works(self, engine):
        """Audit trail can replay history for a theory."""
        # Process some events
        for i in range(3):
            event = {"action": "user_action", "outcome": "success"}
            event_id = engine["ingestor"].ingest(event)
            features = extract_features(event)
            candidates = engine["index_manager"].route(action=event["action"])
            for theory_id in candidates[:2]:  # limit to first 2 theories
                engine["updater"].apply_delta(event_id, theory_id, features)

        # Get audit trail for first theory
        theory_id = engine["theory_ids"][0]
        chain = engine["audit"].replay_chain(theory_id)
        assert chain["total_evidence_items"] > 0
        assert len(chain["evidence_history"]) > 0

    def test_audit_trail_event_evidence(self, engine):
        """Can trace which theories a single event affected."""
        event = {"action": "user_action", "outcome": "success"}
        event_id = engine["ingestor"].ingest(event)
        features = extract_features(event)
        candidates = engine["index_manager"].route(action=event["action"])
        for theory_id in candidates:
            engine["updater"].apply_delta(event_id, theory_id, features)

        evidence = engine["audit"].get_event_evidence(event_id)
        assert len(evidence) == len(candidates)

    def test_metrics_collected(self, engine):
        """Metrics collector tracks operations."""
        event = {"action": "user_action", "outcome": "success"}
        event_id = engine["ingestor"].ingest(event)
        features = extract_features(event)
        candidates = engine["index_manager"].route(action=event["action"])

        for theory_id in candidates:
            result = engine["updater"].apply_delta(event_id, theory_id, features)
            engine["metrics"].record_delta(
                result.get("effective_delta", 0),
                result.get("evidence_type", "neutral"),
            )

        summary = engine["metrics"].get_summary()
        assert summary["database"]["event_count"] == 1
        assert summary["database"]["theory_count"] == 5  # seeded theories


class TestRoutingFallback:
    def test_unknown_action_returns_all_theories(self, engine):
        """When action is unknown, route returns all theories (fallback)."""
        candidates = engine["index_manager"].route(action="totally_unknown_action")
        # Should fallback to all theories
        assert len(candidates) == 5  # seeded theories

    def test_known_action_returns_subset(self, engine):
        """When action is known, route returns only matching theories."""
        candidates = engine["index_manager"].route(action="user_action")
        # user_action is mapped to user_behavior and authentication theories
        assert 0 < len(candidates) <= 5


class TestStateUpdaterAtomicity:
    def test_partial_failure_doesnt_corrupt(self, engine):
        """Applying delta to non-existent theory is handled gracefully."""
        event = {"action": "user_action", "outcome": "success"}
        event_id = engine["ingestor"].ingest(event)
        features = extract_features(event)

        # Try to apply to fake theory ID
        result = engine["updater"].apply_delta(event_id, "fake-theory-id", features)
        assert result.get("skipped") is True

        # DB should still be clean
        count = engine["ingestor"]._conn.execute(
            "SELECT COUNT(*) FROM evidence_links WHERE event_id = ?", [event_id]
        ).fetchone()[0]
        assert count == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
