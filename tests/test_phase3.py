"""Tests for Phase 3: Adaptive Routing & Compression."""

import os
import sys
import tempfile
import time
import uuid

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.index.decay import IndexDecay
from src.index.feedback import IndexFeedback
from src.index.statistics import IndexStatistics
from src.lifecycle.garbage_collector import GarbageCollector
from src.lifecycle.retirement import TheoryRetirement
from src.performance.load_test import LoadTest


@pytest.fixture
def db_conn():
    """Create a fresh in-memory DuckDB connection with schema."""
    import duckdb
    conn = duckdb.connect(":memory:")
    conn.execute("""
        CREATE TABLE working_theories (
            theory_id UUID PRIMARY KEY,
            statement TEXT NOT NULL,
            belief_scope VARCHAR(100),
            temporal_stability FLOAT,
            support_log_odds FLOAT DEFAULT 0,
            counter_log_odds FLOAT DEFAULT 0,
            sample_size INTEGER DEFAULT 0,
            derivation_version INTEGER NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW(),
            retired_at TIMESTAMPTZ
        )
    """)
    conn.execute("""
        CREATE TABLE evidence_links (
            event_id UUID,
            theory_id UUID,
            evidence_type VARCHAR(50) NOT NULL,
            evidence_source VARCHAR(100),
            effective_delta FLOAT NOT NULL,
            derivation_version INTEGER NOT NULL,
            PRIMARY KEY (event_id, theory_id)
        )
    """)
    return conn


class TestIndexDecay:
    def test_register_and_get_weight(self, db_conn):
        decay = IndexDecay(db_conn)
        tid = str(uuid.uuid4())
        decay.register(tid, initial_weight=1.0)
        assert decay.get_weight(tid) == 1.0

    def test_decay_reduces_weight(self, db_conn):
        decay = IndexDecay(db_conn)
        tid = str(uuid.uuid4())
        decay.register(tid, initial_weight=1.0)
        # Apply decay with high rate to see immediate effect
        results = decay.apply_index_decay(decay_rate=10.0)
        assert results[tid] < 1.0

    def test_record_access_resets_timer(self, db_conn):
        decay = IndexDecay(db_conn)
        tid = str(uuid.uuid4())
        decay.register(tid, initial_weight=1.0)
        time.sleep(0.01)
        decay.record_access(tid)
        # After access, decay should be minimal
        results = decay.apply_index_decay(decay_rate=1.0)
        assert results[tid] > 0.9  # barely decayed

    def test_prune_stale_entries(self, db_conn):
        decay = IndexDecay(db_conn)
        tid = str(uuid.uuid4())
        decay.register(tid, initial_weight=0.05)  # below default threshold
        pruned = decay.prune_stale_entries(threshold=0.1)
        assert tid in pruned
        assert decay.get_weight(tid) == 0.0

    def test_get_all_weights(self, db_conn):
        decay = IndexDecay(db_conn)
        t1 = str(uuid.uuid4())
        t2 = str(uuid.uuid4())
        decay.register(t1, 1.0)
        decay.register(t2, 0.8)
        weights = decay.get_all_weights()
        assert len(weights) == 2
        assert weights[t1] == 1.0
        assert weights[t2] == 0.8


class TestIndexFeedback:
    def test_record_delta_updates_stats(self, db_conn):
        feedback = IndexFeedback(db_conn)
        tid = str(uuid.uuid4())
        db_conn.execute(
            "INSERT INTO working_theories (theory_id, statement, belief_scope, derivation_version) VALUES (?, ?, ?, 1)",
            [tid, "test", "general"]
        )
        feedback.update_index_feedback(tid, 0.15)
        assert feedback.get_access_count(tid) == 1
        assert abs(feedback.get_avg_delta(tid) - 0.15) < 0.001

    def test_promotion_criteria(self, db_conn):
        feedback = IndexFeedback(db_conn)
        tid = str(uuid.uuid4())
        db_conn.execute(
            "INSERT INTO working_theories (theory_id, statement, belief_scope, derivation_version) VALUES (?, ?, ?, 1)",
            [tid, "test", "general"]
        )
        # Record 15 deltas above threshold
        for _ in range(15):
            feedback.update_index_feedback(tid, 0.15)
        # avg_delta=0.15 > 0.1 and access_count=15 > 10 => should promote
        result = feedback.rebalance_index()
        assert tid in result["promoted"]

    def test_no_promotion_with_few_accesses(self, db_conn):
        feedback = IndexFeedback(db_conn)
        tid = str(uuid.uuid4())
        db_conn.execute(
            "INSERT INTO working_theories (theory_id, statement, belief_scope, derivation_version) VALUES (?, ?, ?, 1)",
            [tid, "test", "general"]
        )
        feedback.update_index_feedback(tid, 0.5)
        result = feedback.rebalance_index()
        assert tid not in result["promoted"]  # only 1 access

    def test_demotion_criteria(self, db_conn):
        feedback = IndexFeedback(db_conn)
        tid = str(uuid.uuid4())
        db_conn.execute(
            "INSERT INTO working_theories (theory_id, statement, belief_scope, derivation_version) VALUES (?, ?, ?, 1)",
            [tid, "test", "general"]
        )
        # Record 60 tiny deltas
        for _ in range(60):
            feedback.update_index_feedback(tid, 0.001)
        result = feedback.rebalance_index()
        assert tid in result["demoted"]

    def test_rebalance_index(self, db_conn):
        feedback = IndexFeedback(db_conn)
        # Create theories
        promoted = str(uuid.uuid4())
        demoted = str(uuid.uuid4())
        for tid in [promoted, demoted]:
            db_conn.execute(
                "INSERT INTO working_theories (theory_id, statement, belief_scope, derivation_version) VALUES (?, ?, ?, 1)",
                [tid, "test", "general"]
            )
        # Promote one
        for _ in range(15):
            feedback.update_index_feedback(promoted, 0.15)
        # Demote other
        for _ in range(60):
            feedback.update_index_feedback(demoted, 0.001)

        result = feedback.rebalance_index()
        assert promoted in result["promoted"]
        assert demoted in result["demoted"]


class TestIndexStatistics:
    def test_routing_efficiency(self, db_conn):
        stats = IndexStatistics(db_conn)
        # With no data, efficiency should be 0
        assert stats.get_routing_efficiency() == 0.0

    def test_index_size(self, db_conn):
        stats = IndexStatistics(db_conn)
        assert stats.get_index_size() == 0
        db_conn.execute(
            "INSERT INTO working_theories (theory_id, statement, belief_scope, derivation_version) VALUES (?, ?, ?, 1)",
            [str(uuid.uuid4()), "test", "general"]
        )
        assert stats.get_index_size() == 1


class TestGarbageCollector:
    def test_identify_stale_theories(self, db_conn):
        gc = GarbageCollector(db_conn)
        # Create a stale theory (old, low confidence)
        tid = str(uuid.uuid4())
        old_date = "2020-01-01T00:00:00+00:00"
        db_conn.execute(
            """INSERT INTO working_theories
               (theory_id, statement, belief_scope, support_log_odds, counter_log_odds,
                sample_size, derivation_version, created_at)
               VALUES (?, ?, ?, 0.1, 0.5, 10, 1, ?)""",
            [tid, "stale theory", "general", old_date]
        )
        stale = gc.identify_stale_theories(min_sample_size=5, max_age_days=30, max_confidence=0.3)
        assert tid in stale

    def test_retire_theory(self, db_conn):
        gc = GarbageCollector(db_conn)
        tid = str(uuid.uuid4())
        db_conn.execute(
            "INSERT INTO working_theories (theory_id, statement, belief_scope, derivation_version) VALUES (?, ?, ?, 1)",
            [tid, "to retire", "general"]
        )
        assert gc.retire_theory(tid) is True
        # Verify retired
        row = db_conn.execute("SELECT retired_at FROM working_theories WHERE theory_id = ?", [tid]).fetchone()
        assert row[0] is not None

    def test_retire_invalid_id(self, db_conn):
        gc = GarbageCollector(db_conn)
        assert gc.retire_theory("not-a-uuid") is False

    def test_retire_nonexistent(self, db_conn):
        gc = GarbageCollector(db_conn)
        assert gc.retire_theory(str(uuid.uuid4())) is False

    def test_run_garbage_collector(self, db_conn):
        gc = GarbageCollector(db_conn)
        # Create stale theory
        tid = str(uuid.uuid4())
        old_date = "2020-01-01T00:00:00+00:00"
        db_conn.execute(
            """INSERT INTO working_theories
               (theory_id, statement, belief_scope, support_log_odds, counter_log_odds,
                sample_size, derivation_version, created_at)
               VALUES (?, ?, ?, 0.1, 0.5, 10, 1, ?)""",
            [tid, "stale theory", "general", old_date]
        )
        count = gc.run_garbage_collector(min_sample_size=5, max_age_days=30, max_confidence=0.3)
        assert count >= 1


class TestTheoryRetirement:
    def test_retire_and_restore(self, db_conn):
        retirement = TheoryRetirement(db_conn)
        tid = str(uuid.uuid4())
        db_conn.execute(
            "INSERT INTO working_theories (theory_id, statement, belief_scope, derivation_version) VALUES (?, ?, ?, 1)",
            [tid, "test", "general"]
        )
        assert retirement.retire(tid, "test_reason") is True
        assert retirement.restore(tid) is True
        # Verify restored
        row = db_conn.execute("SELECT retired_at FROM working_theories WHERE theory_id = ?", [tid]).fetchone()
        assert row[0] is None

    def test_retirement_log(self, db_conn):
        retirement = TheoryRetirement(db_conn)
        tid = str(uuid.uuid4())
        db_conn.execute(
            "INSERT INTO working_theories (theory_id, statement, belief_scope, derivation_version) VALUES (?, ?, ?, 1)",
            [tid, "test", "general"]
        )
        retirement.retire(tid, "testing")
        log = retirement.get_retirement_log()
        assert len(log) >= 1
        assert log[-1]["theory_id"] == tid
        assert log[-1]["reason"] == "testing"


class TestLoadTest:
    def test_generate_synthetic_theories(self):
        lt = LoadTest()
        ids = lt.generate_synthetic_theories(10)
        assert len(ids) == 10
        lt.cleanup()

    def test_generate_synthetic_events(self):
        lt = LoadTest()
        ids = lt.generate_synthetic_events(20)
        assert len(ids) == 20
        lt.cleanup()

    def test_run_load_test_small(self):
        lt = LoadTest()
        results = lt.run_load_test(num_events=10, num_theories=5)
        assert results["num_events"] == 10
        assert results["num_theories"] == 5
        assert results["throughput_eps"] > 0
        lt.cleanup()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
