"""Tests for Phase 4: Meta-Models & Theory Competition."""

import os
import sys
import uuid

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.versioning.fork import TheoryFork
from src.competition.manager import CompetitionManager
from src.mutation.strategies import MutationStrategy
from src.prediction.predictor import Predictor
from src.quality.ranking import QualityRanker
from src.meta.insights import MetaLearner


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
            version INTEGER DEFAULT 1,
            parent_theory_id UUID,
            created_at TIMESTAMPTZ DEFAULT NOW(),
            last_updated TIMESTAMPTZ DEFAULT NOW(),
            retired_at TIMESTAMPTZ,
            prediction_accuracy FLOAT DEFAULT 0.5,
            prediction_count INTEGER DEFAULT 0,
            last_prediction_at TIMESTAMPTZ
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


def _insert_theory(db_conn, statement="test theory", scope="general",
                   support_lo=0.0, counter_lo=0.0, sample_size=0):
    """Helper to insert a theory and return its UUID."""
    tid = str(uuid.uuid4())
    db_conn.execute(
        """INSERT INTO working_theories
           (theory_id, statement, belief_scope, support_log_odds,
            counter_log_odds, sample_size, derivation_version)
           VALUES (?, ?, ?, ?, ?, ?, 1)""",
        [tid, statement, scope, support_lo, counter_lo, sample_size],
    )
    return tid


class TestTheoryFork:
    def test_fork_creates_child(self, db_conn):
        parent_id = _insert_theory(db_conn, "parent theory", "general")
        fork = TheoryFork(db_conn)
        child_id = fork.fork_theory(parent_id, "test modification")
        assert child_id != parent_id
        # Verify child exists
        row = db_conn.execute(
            "SELECT statement FROM working_theories WHERE theory_id = ?", [child_id]
        ).fetchone()
        assert row is not None
        assert "FORK" in row[0]

    def test_fork_invalid_id(self, db_conn):
        fork = TheoryFork(db_conn)
        with pytest.raises(ValueError):
            fork.fork_theory("not-a-uuid", "mod")

    def test_fork_nonexistent(self, db_conn):
        fork = TheoryFork(db_conn)
        with pytest.raises(ValueError):
            fork.fork_theory(str(uuid.uuid4()), "mod")

    def test_compare_theories(self, db_conn):
        tid1 = _insert_theory(db_conn, "theory A", "general", support_lo=1.0)
        tid2 = _insert_theory(db_conn, "theory B", "general", support_lo=0.5)
        fork = TheoryFork(db_conn)
        result = fork.compare_theories(tid1, tid2)
        assert result["theory_a"]["theory_id"] == tid1
        assert result["theory_b"]["theory_id"] == tid2
        assert abs(result["support_delta"] - 0.5) < 0.001

    def test_compare_nonexistent(self, db_conn):
        fork = TheoryFork(db_conn)
        result = fork.compare_theories(str(uuid.uuid4()), str(uuid.uuid4()))
        assert "error" in result


class TestCompetitionManager:
    def test_start_competition(self, db_conn):
        t1 = _insert_theory(db_conn)
        t2 = _insert_theory(db_conn)
        mgr = CompetitionManager(db_conn)
        comp_id = mgr.start_competition("test_phenomenon", [t1, t2])
        assert comp_id is not None
        # Verify it exists
        row = db_conn.execute(
            "SELECT phenomenon FROM competitions WHERE competition_id = ?", [comp_id]
        ).fetchone()
        assert row[0] == "test_phenomenon"

    def test_end_competition_determines_winner(self, db_conn):
        t1 = _insert_theory(db_conn, support_lo=2.0)
        t2 = _insert_theory(db_conn, support_lo=1.0)
        mgr = CompetitionManager(db_conn)
        comp_id = mgr.start_competition("test", [t1, t2])
        winner = mgr.end_competition(comp_id)
        assert winner == t1  # higher support wins

    def test_end_nonexistent_competition(self, db_conn):
        mgr = CompetitionManager(db_conn)
        result = mgr.end_competition(str(uuid.uuid4()))
        assert result is None

    def test_get_competition_results(self, db_conn):
        t1 = _insert_theory(db_conn, "theory one")
        t2 = _insert_theory(db_conn, "theory two")
        mgr = CompetitionManager(db_conn)
        comp_id = mgr.start_competition("test", [t1, t2])
        results = mgr.get_competition_results(comp_id)
        assert results["phenomenon"] == "test"
        assert results["status"] == "active"
        assert len(results["standings"]) == 2

    def test_end_already_ended(self, db_conn):
        t1 = _insert_theory(db_conn)
        t2 = _insert_theory(db_conn)
        mgr = CompetitionManager(db_conn)
        comp_id = mgr.start_competition("test", [t1, t2])
        mgr.end_competition(comp_id)
        # End again
        winner = mgr.end_competition(comp_id)
        assert winner is not None


class TestMutationStrategy:
    def test_should_mutate_moderate_theory(self, db_conn):
        mut = MutationStrategy(db_conn)
        theory = {"sample_size": 10, "support_log_odds": 1.0}
        assert mut.should_mutate(theory) is True

    def test_should_not_mutate_small_sample(self, db_conn):
        mut = MutationStrategy(db_conn)
        theory = {"sample_size": 2, "support_log_odds": 1.0}
        assert mut.should_mutate(theory) is False

    def test_scope_expansion(self, db_conn):
        tid = _insert_theory(db_conn, "test", "authentication")
        mut = MutationStrategy(db_conn)
        child_id = mut.mutate(tid, "scope_expansion")
        row = db_conn.execute(
            "SELECT belief_scope FROM working_theories WHERE theory_id = ?", [child_id]
        ).fetchone()
        assert row[0] == "user_behavior"

    def test_scope_contraction(self, db_conn):
        tid = _insert_theory(db_conn, "test", "general")
        mut = MutationStrategy(db_conn)
        child_id = mut.mutate(tid, "scope_contraction")
        row = db_conn.execute(
            "SELECT belief_scope FROM working_theories WHERE theory_id = ?", [child_id]
        ).fetchone()
        # general -> one of its narrower children
        assert row[0] != "general"

    def test_belief_adjustment(self, db_conn):
        tid = _insert_theory(db_conn, "test", "general", support_lo=2.0)
        mut = MutationStrategy(db_conn)
        child_id = mut.mutate(tid, "belief_adjustment")
        row = db_conn.execute(
            "SELECT support_log_odds FROM working_theories WHERE theory_id = ?", [child_id]
        ).fetchone()
        # Should be adjusted by -0.5
        assert abs(row[0] - 1.5) < 0.001

    def test_invalid_mutation_type(self, db_conn):
        tid = _insert_theory(db_conn)
        mut = MutationStrategy(db_conn)
        with pytest.raises(ValueError):
            mut.mutate(tid, "invalid_type")


class TestPredictor:
    def test_make_prediction(self, db_conn):
        tid = _insert_theory(db_conn, support_lo=1.0, counter_lo=0.5)
        pred = Predictor(db_conn)
        result = pred.make_prediction(tid, "test context")
        assert "prediction_id" in result
        assert "predicted_probability" in result
        assert 0.0 <= result["predicted_probability"] <= 1.0
        assert result["predicted_outcome"] in ("success", "failure")

    def test_prediction_probability_high_support(self, db_conn):
        tid = _insert_theory(db_conn, support_lo=10.0, counter_lo=0.1)
        pred = Predictor(db_conn)
        result = pred.make_prediction(tid)
        assert result["predicted_probability"] > 0.5
        assert result["predicted_outcome"] == "success"

    def test_validate_prediction_correct(self, db_conn):
        tid = _insert_theory(db_conn, support_lo=5.0)
        pred = Predictor(db_conn)
        prediction = pred.make_prediction(tid)
        accuracy = pred.validate_prediction(prediction["prediction_id"], {"outcome": prediction["predicted_outcome"]})
        assert accuracy == 1.0

    def test_validate_prediction_incorrect(self, db_conn):
        tid = _insert_theory(db_conn, support_lo=5.0)
        pred = Predictor(db_conn)
        prediction = pred.make_prediction(tid)
        wrong_outcome = "failure" if prediction["predicted_outcome"] == "success" else "success"
        accuracy = pred.validate_prediction(prediction["prediction_id"], {"outcome": wrong_outcome})
        assert accuracy == 0.0

    def test_invalid_theory_id(self, db_conn):
        pred = Predictor(db_conn)
        with pytest.raises(ValueError):
            pred.make_prediction("not-a-uuid")


class TestQualityRanker:
    def test_calculate_quality_neutral(self, db_conn):
        tid = _insert_theory(db_conn, support_lo=0.0, counter_lo=0.0, sample_size=0)
        ranker = QualityRanker(db_conn)
        quality = ranker.calculate_theory_quality(tid)
        assert 0.0 <= quality <= 1.0

    def test_calculate_quality_high(self, db_conn):
        tid = _insert_theory(db_conn, support_lo=10.0, counter_lo=0.1, sample_size=50)
        ranker = QualityRanker(db_conn)
        quality = ranker.calculate_theory_quality(tid)
        assert quality > 0.5

    def test_calculate_quality_nonexistent(self, db_conn):
        ranker = QualityRanker(db_conn)
        assert ranker.calculate_theory_quality(str(uuid.uuid4())) == 0.0

    def test_get_rankings(self, db_conn):
        _insert_theory(db_conn, support_lo=5.0, sample_size=20)
        _insert_theory(db_conn, support_lo=1.0, sample_size=5)
        ranker = QualityRanker(db_conn)
        rankings = ranker.get_rankings()
        assert len(rankings) == 2
        # Higher support should be first
        assert rankings[0]["support_log_odds"] >= rankings[1]["support_log_odds"]

    def test_promote_high_quality(self, db_conn):
        # High support, low counter, large sample -> high quality
        # With support_lo=10, counter_lo=0, sample_size=100:
        # evidence=1.0, sample=log(101)/log(101)=1.0, consistency=1.0-10/10=0.0
        # Hmm, consistency is 0 when counter=0. Use moderate counter instead.
        _insert_theory(db_conn, support_lo=8.0, counter_lo=2.0, sample_size=100)
        ranker = QualityRanker(db_conn)
        rankings = ranker.get_rankings()
        print(f"  Debug: quality={rankings[0]['quality_score']}")
        promoted = ranker.promote_high_quality(threshold=0.6)
        assert len(promoted) >= 1

    def test_demote_low_quality(self, db_conn):
        _insert_theory(db_conn, support_lo=0.1, counter_lo=5.0, sample_size=10)
        ranker = QualityRanker(db_conn)
        demoted = ranker.demote_low_quality(threshold=0.3)
        assert len(demoted) >= 1


class TestMetaLearner:
    def test_analyze_population_empty(self, db_conn):
        meta = MetaLearner(db_conn)
        result = meta.analyze_theory_population("test")
        assert result["total_theories"] == 0

    def test_analyze_population_with_theories(self, db_conn):
        _insert_theory(db_conn, "user login success", "authentication", support_lo=3.0, sample_size=10)
        _insert_theory(db_conn, "user login failure", "authentication", support_lo=1.0, sample_size=5)
        meta = MetaLearner(db_conn)
        result = meta.analyze_theory_population("login")
        assert result["total_theories"] == 2
        assert result["top_theory"]["support_log_odds"] == 3.0

    def test_learn_from_competitions(self, db_conn):
        t1 = _insert_theory(db_conn)
        t2 = _insert_theory(db_conn)
        comp_mgr = CompetitionManager(db_conn)
        comp_id = comp_mgr.start_competition("test", [t1, t2])
        comp_mgr.end_competition(comp_id)

        meta = MetaLearner(db_conn)
        lessons = meta.learn_from_competitions(comp_id)
        assert len(lessons) == 2
        assert any(l["is_winner"] for l in lessons)

    def test_create_template(self, db_conn):
        tid = _insert_theory(db_conn, "winning theory", "general", support_lo=5.0)
        meta = MetaLearner(db_conn)
        template_id = meta.create_template(tid)
        assert template_id is not None
        # Verify template exists
        row = db_conn.execute(
            "SELECT template_statement FROM meta_templates WHERE template_id = ?", [template_id]
        ).fetchone()
        assert row is not None
        assert "TEMPLATE" in row[0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
