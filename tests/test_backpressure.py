"""Tests for Phase 2 backpressure and degradation.

Verifies the plan's success criteria:
- Backpressure levels detected correctly
- Degradation modes applied appropriately
- Metrics tracked for all modes
"""

import os
import sys
import tempfile
import uuid

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cognition_engine import CognitionEngine
from src.control.event_queue import BackpressureLevel


@pytest.fixture
def engine():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    os.unlink(db_path)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        index_path = f.name
    os.unlink(index_path)

    eng = CognitionEngine(db_path, index_path, use_stub_perception=True, max_queue_size=100)
    eng.seed_theories()
    yield eng
    eng.close()
    if os.path.exists(db_path):
        os.unlink(db_path)
    if os.path.exists(index_path):
        os.unlink(index_path)


class TestBackpressureLevels:
    def test_normal_level(self, engine):
        """Queue < 70% should be normal."""
        assert engine.backpressure_manager.level() == BackpressureLevel.NORMAL

    def test_warning_level(self, engine):
        """Queue 70-90% should be warning."""
        # Fill to 75%
        for i in range(75):
            engine.event_queue.put({"action": "user_action", "i": i})
        assert engine.backpressure_manager.level() == BackpressureLevel.WARNING

    def test_critical_level(self, engine):
        """Queue >= 90% should be critical."""
        for i in range(95):
            engine.event_queue.put({"action": "user_action", "i": i})
        assert engine.backpressure_manager.level() == BackpressureLevel.CRITICAL

    def test_throttle_factors(self, engine):
        """Throttle factors should match backpressure levels."""
        # Normal: 1.0
        assert engine.backpressure_manager.throttle_factor() == 1.0

        # Fill to warning
        for i in range(75):
            engine.event_queue.put({"action": "user_action", "i": i})
        assert engine.backpressure_manager.throttle_factor() == 0.5

        # Fill to critical
        for i in range(20):
            engine.event_queue.put({"action": "user_action", "i": i})
        assert engine.backpressure_manager.throttle_factor() == 0.1

    def test_shed_fraction(self, engine):
        """Shed fraction should be 0 for normal/warning, 0.5 for critical."""
        assert engine.backpressure_manager.should_shed_fraction() == 0.0

        for i in range(95):
            engine.event_queue.put({"action": "user_action", "i": i})
        assert engine.backpressure_manager.should_shed_fraction() == 0.5


class TestDegradationModes:
    def test_normal_pressure_keeps_full(self, engine):
        """Normal backpressure should keep FULL mode."""
        engine.degradation_manager.update(BackpressureLevel.NORMAL)
        assert engine.degradation_manager.current_mode().value == "full"
        assert engine.degradation_manager.is_tier2_enabled() is True
        assert engine.degradation_manager.is_model_competition_enabled() is True
        assert engine.degradation_manager.is_metrics_enabled() is True

    def test_warning_reduces_to_minimal(self, engine):
        """Warning backpressure should reduce to MINIMAL mode."""
        engine.degradation_manager.update(BackpressureLevel.WARNING)
        assert engine.degradation_manager.current_mode().value == "minimal"
        assert engine.degradation_manager.is_tier2_enabled() is False
        assert engine.degradation_manager.is_model_competition_enabled() is False

    def test_critical_reduces_to_survival(self, engine):
        """Critical backpressure should reduce to SURVIVAL mode."""
        engine.degradation_manager.update(BackpressureLevel.CRITICAL)
        assert engine.degradation_manager.current_mode().value == "survival"
        assert engine.degradation_manager.is_tier2_enabled() is False
        assert engine.degradation_manager.is_model_competition_enabled() is False
        assert engine.degradation_manager.is_metrics_enabled() is False
        assert engine.degradation_manager.is_core_only() is True

    def test_degradation_recovery(self, engine):
        """Degradation should recover when pressure drops."""
        engine.degradation_manager.update(BackpressureLevel.CRITICAL)
        assert engine.degradation_manager.current_mode().value == "survival"

        engine.degradation_manager.update(BackpressureLevel.NORMAL)
        assert engine.degradation_manager.current_mode().value == "full"

    def test_status_dict(self, engine):
        """Status dict should include all fields."""
        status = engine.degradation_manager.status()
        assert "mode" in status
        assert "tier2_enabled" in status
        assert "model_competition_enabled" in status
        assert "metrics_enabled" in status
        assert "core_only" in status


class TestBackpressureIntegration:
    def test_control_state_updates_on_event(self, engine):
        """_update_control_state should run after each process_event."""
        engine.process_event({"action": "user_action", "outcome": "success"})
        # EUP should be computed
        eup = engine.get_eup()
        assert 0.0 <= eup <= 1.0

    def test_high_backpressure_affects_routing(self, engine):
        """Under critical pressure, routing should use Tier 1 only."""
        # Fill queue to critical
        for i in range(95):
            engine.event_queue.put({"action": "user_action", "i": i})

        # Update degradation
        engine.degradation_manager.update(BackpressureLevel.CRITICAL)

        # Process an event — should still work but with degraded routing
        result = engine.process_event({"action": "user_action", "outcome": "success"})
        assert result["degradation_mode"] == "survival"
        assert result["event_id"] is not None

    def test_backpressure_status_in_control_status(self, engine):
        """get_control_status should include backpressure info."""
        status = engine.get_control_status()
        assert "backpressure" in status
        assert "level" in status["backpressure"]
        assert "fill_ratio" in status["backpressure"]
        assert "throttle_factor" in status["backpressure"]
        assert "shed_fraction" in status["backpressure"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
