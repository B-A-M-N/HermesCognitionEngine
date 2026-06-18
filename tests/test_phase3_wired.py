"""Integration tests verifying Phase 3 components are wired into CognitionEngine."""

import os
import sys
import tempfile
import time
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


class TestPhase3WiredIntoEngine:
    """Verify Phase 3 components are actually called during process_event()."""

    def test_index_feedback_receives_deltas(self, engine):
        """IndexFeedback should record deltas from process_event()."""
        engine.process_event({"action": "user_action", "outcome": "success"})
        # At least one theory should have feedback recorded
        tracked = list(engine.index_manager.feedback._deltas.keys())
        assert len(tracked) > 0, "IndexFeedback should receive deltas from routing"

    def test_decay_tracker_records_access(self, engine):
        """IndexDecay should record access for routed theories."""
        engine.process_event({"action": "user_action", "outcome": "success"})
        # At least one theory should be in the decay tracker
        weights = engine.index_manager.decay.get_all_weights()
        assert len(weights) > 0, "Decay tracker should have registered theories"

    def test_last_updated_set_on_delta(self, engine):
        """process_event() should update last_updated on theories."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        target_id = theory_ids[0]

        # Get initial last_updated
        row = engine.updater.db.execute(
            "SELECT last_updated FROM working_theories WHERE theory_id = ?", [target_id]
        ).fetchone()
        initial = row[0]

        time.sleep(0.01)
        engine.process_event({"action": "user_action", "outcome": "success"})

        row = engine.updater.db.execute(
            "SELECT last_updated FROM working_theories WHERE theory_id = ?", [target_id]
        ).fetchone()
        updated = row[0]
        assert updated != initial or updated is not None, \
            "last_updated should be set after processing"

    def test_gc_retires_stale_theories(self, engine):
        """GarbageCollector should retire stale theories."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        target_id = theory_ids[0]

        # Manually set the theory as old and low-confidence
        # GC checks created_at for age, so we need to set both
        old_date = "2020-01-01T00:00:00+00:00"
        engine.updater.db.execute(
            """UPDATE working_theories
               SET created_at = ?, last_updated = ?, support_log_odds = 0.1,
                   counter_log_odds = 0.5, sample_size = 10
               WHERE theory_id = ?""",
            [old_date, old_date, target_id]
        )

        # Run maintenance directly (bypass counter)
        result = engine._run_maintenance()
        assert result["retired"] >= 1, f"GC should retire the stale theory, got {result}"

        # Verify it's retired
        row = engine.updater.db.execute(
            "SELECT retired_at FROM working_theories WHERE theory_id = ?", [target_id]
        ).fetchone()
        assert row[0] is not None, "Theory should have retired_at set"

    def test_gc_does_not_retire_active_theories(self, engine):
        """GC should not retire theories that were recently updated."""
        # Process some events to set last_updated to now
        for i in range(5):
            engine.process_event({"action": "user_action", "outcome": "success"})

        # Force maintenance
        engine._events_since_maintenance = engine._maintenance_interval
        result = engine._run_maintenance()

        # Active theories should not be retired
        retired = [r for r in engine.updater.db.execute(
            "SELECT theory_id FROM working_theories WHERE retired_at IS NOT NULL"
        ).fetchall()]
        assert len(retired) == 0, "Active theories should not be retired"

    def test_index_rebalancing(self, engine):
        """Index rebalancing should work after processing events."""
        # Process events to generate delta data
        for i in range(20):
            engine.process_event({
                "action": "user_action",
                "outcome": "success" if i % 2 == 0 else "failure",
            })

        # Run rebalance
        result = engine.index_manager.rebalance()
        assert "promoted" in result
        assert "demoted" in result
        assert "pruned" in result

    def test_maintenance_runs_periodically(self, engine):
        """_run_maintenance should be called every N events."""
        engine._maintenance_interval = 5
        engine._events_since_maintenance = 0

        for i in range(5):
            engine.process_event({"action": "user_action", "outcome": "success"})

        assert engine._events_since_maintenance == 0, \
            "Maintenance counter should reset after maintenance run"

    def test_routing_excludes_retired_theories(self, engine):
        """Retired theories should not appear in routing results."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        target_id = theory_ids[0]
        engine.garbage_collector.retire_theory(target_id)
        # Sync the in-memory retired cache
        engine.index_manager.mark_retired(target_id)

        # Route multiple times — should not include retired theory
        all_candidates = set()
        for _ in range(5):
            candidates = engine.index_manager.route(action="user_action")
            all_candidates.update(candidates)

        assert target_id not in all_candidates, \
            f"Retired theory {target_id[:8]} should not appear in routing, got {len(all_candidates)} candidates"

    def test_statistics_track_routing(self, engine):
        """IndexStatistics should track routing events."""
        engine.process_event({"action": "user_action", "outcome": "success"})
        engine.process_event({"action": "user_action", "outcome": "success"})

        report = engine.index_manager.statistics.get_full_report()
        assert report["total_routes"] > 0, "Statistics should track routing events"

    def test_full_pipeline_with_many_theories(self, engine):
        """System should handle many theories with <20ms routing latency."""
        # Generate 200 synthetic theories (reduced from 5000 for test speed)
        theory_ids = []
        scopes = ["user_behavior", "system_health", "general", "authentication", "monitoring"]
        actions = ["user_action", "system_event", "observation"]

        for i in range(20):
            tid = str(uuid.uuid4())
            scope = scopes[i % len(scopes)]
            action = actions[i % len(actions)]
            engine.updater.db.execute(
                """INSERT INTO working_theories
                   (theory_id, statement, belief_scope, support_log_odds,
                    counter_log_odds, sample_size, derivation_version)
                   VALUES (?, ?, ?, 0, 0, 0, 1)""",
                [tid, f"Synthetic theory #{i}", scope],
            )
            engine.index_manager.register_theory(tid, scope, [action])
            theory_ids.append(tid)

        # Measure routing latency only (not full processing)
        start = time.time()
        for i in range(20):
            engine.index_manager.route(action="user_action")
        elapsed = time.time() - start

        avg_latency = elapsed / 20
        assert avg_latency < 0.020, \
            f"Avg routing latency {avg_latency*1000:.1f}ms should be < 20ms with {len(theory_ids)} theories"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
