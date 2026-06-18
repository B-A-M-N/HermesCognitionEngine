"""Integration tests verifying Phase 4 components are wired into CognitionEngine."""

import os
import sys
import tempfile
import uuid

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cognition_engine import CognitionEngine


@pytest.fixture
def engine():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    os.unlink(db_path)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        index_path = f.name
    os.unlink(index_path)

    eng = CognitionEngine(
        db_path, index_path,
        use_stub_perception=True,
        max_queue_size=100,
        worker_poll_interval=0.01,
    )
    eng.seed_theories()
    yield eng
    eng.close()
    if os.path.exists(db_path):
        os.unlink(db_path)
    if os.path.exists(index_path):
        os.unlink(index_path)


class TestPhase4WiredIntoEngine:
    """Verify Phase 4 components are actually called during process_event()."""

    def test_prediction_made_per_event(self, engine):
        """Predictor should make predictions for each candidate theory."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        engine.process_event({"action": "user_action", "outcome": "success"})

        # Check predictions table has entries
        rows = engine.predictor.db.execute(
            "SELECT COUNT(*) FROM predictions"
        ).fetchone()
        assert rows[0] > 0, "Predictions should be made during process_event"

    def test_prediction_validated(self, engine):
        """Predictions should be validated against actual outcomes."""
        engine.process_event({"action": "user_action", "outcome": "success"})

        rows = engine.predictor.db.execute(
            "SELECT COUNT(*) FROM predictions WHERE validated_at IS NOT NULL"
        ).fetchone()
        assert rows[0] > 0, "Predictions should be validated"

    def test_quality_ranking_works(self, engine):
        """Quality ranker should calculate scores for all theories."""
        for i in range(10):
            engine.process_event({"action": "user_action", "outcome": "success"})

        rankings = engine.get_quality_rankings()
        assert len(rankings) > 0, "Quality rankings should have entries"
        for r in rankings:
            assert "quality_score" in r
            assert 0.0 <= r["quality_score"] <= 1.0

    def test_theory_quality_score(self, engine):
        """Individual theory quality should be calculable."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        engine.process_event({"action": "user_action", "outcome": "success"})

        q = engine.get_theory_quality(theory_ids[0])
        assert 0.0 <= q <= 1.0

    def test_fork_creates_child(self, engine):
        """Forking a theory should create a new version."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        parent_id = theory_ids[0]

        child_id = engine.fork_theory(parent_id, "test modification")
        assert child_id != parent_id

        # Verify child exists in DB
        row = engine.updater.db.execute(
            "SELECT theory_id, parent_theory_id FROM working_theories WHERE theory_id = ?",
            [child_id]
        ).fetchone()
        assert row is not None
        assert str(row[1]) == parent_id

    def test_compare_theories(self, engine):
        """Comparing two theories should return a diff."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        result = engine.compare_theories(theory_ids[0], theory_ids[1])
        assert "theory_a" in result
        assert "theory_b" in result

    def test_competition_lifecycle(self, engine):
        """Full competition lifecycle: start → process events → end."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()][:2]
        assert len(theory_ids) >= 2

        comp_id = engine.start_competition("test_phenomenon", theory_ids)
        assert comp_id is not None

        # Process some events
        for i in range(10):
            engine.process_event({"action": "user_action", "outcome": "success"})

        results = engine.end_competition(comp_id)
        assert results["status"] == "ended"
        assert results["winner_id"] is not None

    def test_mutation_creates_child(self, engine):
        """Mutation should create a new theory variant."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        parent_id = theory_ids[0]

        child_id = engine.mutate_theory(parent_id, "scope_expansion")
        assert child_id != parent_id

    def test_meta_insights(self, engine):
        """Meta-learner should analyze theory population."""
        for i in range(10):
            engine.process_event({"action": "user_action", "outcome": "success"})

        insights = engine.get_meta_insights("user")
        assert "total_theories" in insights

    def test_maintenance_includes_quality(self, engine):
        """Maintenance cycle should include quality ranking and mutation."""
        # Process enough events to trigger maintenance
        engine._events_since_maintenance = engine._maintenance_interval
        result = engine._run_maintenance()

        assert "quality_scores" in result
        assert result["quality_scores"] > 0

    def test_control_status_includes_phase4(self, engine):
        """get_control_status should include Phase 4 metrics."""
        status = engine.get_control_status()
        assert "quality_rankings_count" in status
        assert "index_size" in status
        assert "routing_efficiency" in status

    def test_prediction_accuracy_updated(self, engine):
        """Prediction accuracy should be updated in working_theories."""
        for i in range(5):
            engine.process_event({"action": "user_action", "outcome": "success"})

        # Force maintenance to update accuracy
        engine._events_since_maintenance = engine._maintenance_interval
        engine._run_maintenance()

        # Check that prediction_accuracy was updated
        rows = engine.updater.db.execute(
            "SELECT prediction_accuracy, prediction_count FROM working_theories WHERE prediction_count > 0"
        ).fetchall()
        assert len(rows) > 0, "At least one theory should have prediction data"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
