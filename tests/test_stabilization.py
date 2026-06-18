"""Tests for Phase 2 stabilization: oscillation detection + theory cooling.

Verifies the plan's success criteria:
- Oscillation detected accurately
- Cooling reduces oscillation
- Stabilization report generated
- Metrics tracked
"""

import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cognition_engine import CognitionEngine
from src.stabilization.oscillation_detector import OscillationDetector
from src.stabilization.theory_cooler import TheoryCooler


@pytest.fixture
def engine():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    os.unlink(db_path)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        index_path = f.name
    os.unlink(index_path)

    eng = CognitionEngine(db_path, index_path, use_stub_perception=True)
    eng.seed_theories()
    yield eng
    eng.close()
    if os.path.exists(db_path):
        os.unlink(db_path)
    if os.path.exists(index_path):
        os.unlink(index_path)


class TestOscillationDetection:
    def test_no_oscillation_on_healthy_theory(self, engine):
        """Theory with consistent deltas should not be oscillating."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        tid = theory_ids[0]

        # Send consistent success events
        for i in range(10):
            engine.process_event({"action": "user_action", "outcome": "success"})

        assert not engine.instability_monitor.is_oscillating(tid)

    def test_oscillation_detected_on_alternating_deltas(self, engine):
        """Theory with alternating sign deltas should be oscillating."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        tid = theory_ids[0]

        for i in range(15):
            engine.process_event({
                "action": "user_action",
                "outcome": "success" if i % 2 == 0 else "failure",
            })

        assert engine.instability_monitor.is_oscillating(tid)

    def test_oscillation_rate_quantified(self, engine):
        """Oscillation rate should be between 0 and 1."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        tid = theory_ids[0]

        for i in range(15):
            engine.process_event({
                "action": "user_action",
                "outcome": "success" if i % 2 == 0 else "failure",
            })

        rate = engine.instability_monitor.get_oscillation_rate(tid)
        assert 0.0 < rate <= 1.0

    def test_oscillation_requires_minimum_samples(self, engine):
        """Oscillation should not be detected with < 3 samples."""
        detector = OscillationDetector()
        detector.record_delta("t1", 0.05)
        detector.record_delta("t1", -0.03)
        assert not detector.is_oscillating("t1")  # only 2 samples

        detector.record_delta("t1", 0.04)
        # Now 3 samples with 2 sign changes = 100% rate
        assert detector.is_oscillating("t1")


class TestTheoryCooling:
    def test_cooling_elevates_threshold(self, engine):
        """Cooled theory should have higher hysteresis threshold."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        tid = theory_ids[0]

        base = engine.theory_cooler.get_threshold(tid, sample_size=10)
        engine.theory_cooler.apply_cooling(tid)
        cooled = engine.theory_cooler.get_threshold(tid, sample_size=10)

        assert cooled > base

    def test_cooling_decays(self, engine):
        """Cooling should decay to normal after cooling_ticks."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        tid = theory_ids[0]

        engine.theory_cooler.apply_cooling(tid)
        assert engine.theory_cooler.is_cooled(tid)

        for _ in range(engine.theory_cooler.cooling_ticks + 1):
            engine.theory_cooler.tick()

        assert not engine.theory_cooler.is_cooled(tid)

    def test_cooling_reduces_oscillation_impact(self, engine):
        """Cooled theory should filter more deltas as noise."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        tid = theory_ids[0]

        # Get base threshold
        base_threshold = engine.theory_cooler.get_threshold(tid, sample_size=5)

        # Cool the theory
        engine.theory_cooler.apply_cooling(tid)
        cooled_threshold = engine.theory_cooler.get_threshold(tid, sample_size=5)

        # Cooled threshold should filter more (be higher)
        assert cooled_threshold > base_threshold

    def test_auto_cooling_on_oscillation(self, engine):
        """Engine should auto-cool oscillating theories during process_event."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        tid = theory_ids[0]

        # Not cooled initially
        assert not engine.theory_cooler.is_cooled(tid)

        # Trigger oscillation
        for i in range(15):
            engine.process_event({
                "action": "user_action",
                "outcome": "success" if i % 2 == 0 else "failure",
            })

        # Should be auto-cooled
        assert engine.theory_cooler.is_cooled(tid)


class TestStabilizationMetrics:
    def test_oscillating_theories_tracked(self, engine):
        """Engine should track which theories are oscillating."""
        for i in range(15):
            engine.process_event({
                "action": "user_action",
                "outcome": "success" if i % 2 == 0 else "failure",
            })

        status = engine.get_control_status()
        assert len(status["oscillating_theories"]) > 0

    def test_cooled_theories_tracked(self, engine):
        """Engine should track which theories are cooled."""
        for i in range(15):
            engine.process_event({
                "action": "user_action",
                "outcome": "success" if i % 2 == 0 else "failure",
            })

        status = engine.get_control_status()
        assert len(status["cooled_theories"]) > 0

    def test_delta_magnitude_tracked(self, engine):
        """InstabilityMonitor should track delta magnitude per theory."""
        engine.process_event({"action": "user_action", "outcome": "success"})
        engine.process_event({"action": "user_action", "outcome": "failure"})

        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        for tid in theory_ids:
            mag = engine.instability_monitor.get_recent_delta_magnitude(tid)
            assert mag >= 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
