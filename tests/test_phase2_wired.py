"""Integration tests verifying Phase 2 components are wired into CognitionEngine.

These tests exercise the full pipeline: process_event() -> control loop ->
backpressure -> degradation -> oscillation detection -> cooling.
"""

import os
import sys
import tempfile
import uuid

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cognition_engine import CognitionEngine


@pytest.fixture
def engine():
    """Create a CognitionEngine with temp database."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    os.unlink(db_path)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        index_path = f.name
    os.unlink(index_path)

    eng = CognitionEngine(
        db_path=db_path,
        index_path=index_path,
        use_stub_perception=True,
        max_queue_size=100,
    )
    eng.seed_theories()
    yield eng
    eng.close()
    if os.path.exists(db_path):
        os.unlink(db_path)
    if os.path.exists(index_path):
        os.unlink(index_path)


class TestPhase2WiredIntoEngine:
    """Verify Phase 2 components are actually called during process_event()."""

    def test_volatility_tracker_receives_features(self, engine):
        """VolatilityTracker should record features from each event."""
        assert engine.volatility_tracker.sample_count == 0
        engine.process_event({"action": "user_action", "outcome": "success"})
        assert engine.volatility_tracker.sample_count == 1
        engine.process_event({"action": "user_action", "outcome": "failure"})
        assert engine.volatility_tracker.sample_count == 2

    def test_instability_monitor_receives_deltas(self, engine):
        """InstabilityMonitor should record deltas from apply_delta()."""
        engine.process_event({"action": "user_action", "outcome": "success"})
        # At least one theory should have received a delta
        tracked = engine.instability_monitor.tracked_theories
        assert len(tracked) > 0, "InstabilityMonitor should track theories that received deltas"

    def test_eup_computed_after_events(self, engine):
        """EUP should be computable and non-zero after processing events."""
        for i in range(5):
            engine.process_event({
                "action": "user_action",
                "outcome": "success" if i % 2 == 0 else "failure",
            })
        eup = engine.get_eup()
        assert 0.0 <= eup <= 1.0
        # With alternating outcomes, there should be some volatility
        assert engine.volatility_tracker.get_feature_variance() > 0.0

    def test_control_status_reports_all_components(self, engine):
        """get_control_status() should report all Phase 2 components."""
        engine.process_event({"action": "user_action", "outcome": "success"})
        status = engine.get_control_status()
        assert "eup" in status
        assert "eup_level" in status
        assert "backpressure" in status
        assert "degradation" in status
        assert "volatility" in status
        assert "oscillating_theories" in status
        assert "cooled_theories" in status
        assert "batch_config" in status
        assert status["backpressure"]["level"] == "normal"
        assert status["degradation"]["mode"] == "full"

    def test_oscillation_triggers_cooling(self, engine):
        """Oscillating theories should be automatically cooled."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        target_id = theory_ids[0]

        # Send alternating success/failure to create sign changes
        for i in range(15):
            engine.process_event({
                "action": "user_action",
                "outcome": "success" if i % 2 == 0 else "failure",
            })

        # The target theory should be oscillating and cooled
        assert engine.instability_monitor.is_oscillating(target_id), \
            "Theory with alternating deltas should be oscillating"
        assert engine.theory_cooler.is_cooled(target_id), \
            "Oscillating theory should be automatically cooled"

    def test_cooling_elevates_hysteresis_threshold(self, engine):
        """Cooled theories should have elevated hysteresis thresholds."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        target_id = theory_ids[0]

        # Get base threshold
        base_threshold = engine.theory_cooler.get_threshold(target_id, sample_size=10)

        # Trigger cooling
        for i in range(15):
            engine.process_event({
                "action": "user_action",
                "outcome": "success" if i % 2 == 0 else "failure",
            })

        # Cooled threshold should be higher
        cooled_threshold = engine.theory_cooler.get_threshold(target_id, sample_size=10)
        assert cooled_threshold > base_threshold, \
            f"Cooled threshold ({cooled_threshold}) should be > base ({base_threshold})"

    def test_cooling_decays_over_time(self, engine):
        """Cooling should decay after cooling_ticks."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        target_id = theory_ids[0]

        # Trigger cooling
        for i in range(15):
            engine.process_event({
                "action": "user_action",
                "outcome": "success" if i % 2 == 0 else "failure",
            })
        assert engine.theory_cooler.is_cooled(target_id)

        # Tick past the cooling period
        for _ in range(engine.theory_cooler.cooling_ticks + 1):
            engine.theory_cooler.tick()

        assert not engine.theory_cooler.is_cooled(target_id), \
            "Cooling should expire after cooling_ticks"

    def test_degradation_manager_responds_to_backpressure(self, engine):
        """DegradationManager should change mode based on backpressure."""
        # Initially full
        assert engine.degradation_manager.current_mode().value == "full"

        # Simulate critical backpressure
        engine.degradation_manager.update(
            engine.event_queue.backpressure_level()
        )
        # Queue is empty so it should stay full
        assert engine.degradation_manager.current_mode().value == "full"

        # Manually set critical
        from src.control.event_queue import BackpressureLevel
        engine.degradation_manager.update(BackpressureLevel.CRITICAL)
        assert engine.degradation_manager.current_mode().value == "survival"
        assert engine.degradation_manager.is_core_only() is True
        assert engine.degradation_manager.is_tier2_enabled() is False

    def test_process_event_returns_control_info(self, engine):
        """process_event() should return degradation and backpressure info."""
        result = engine.process_event({"action": "user_action", "outcome": "success"})
        assert "degradation_mode" in result
        assert "backpressure" in result
        assert result["degradation_mode"] == "full"
        assert result["backpressure"] == "normal"

    def test_batch_scheduler_config_adapts_to_eup(self, engine):
        """BatchScheduler should produce different configs for different EUP levels."""
        low_config = engine.batch_scheduler.get_config(0.0)
        high_config = engine.batch_scheduler.get_config(1.0)
        assert low_config.batch_size < high_config.batch_size
        assert low_config.interval_seconds < high_config.interval_seconds

    def test_state_updater_uses_cooler_threshold(self, engine):
        """StateUpdater should consult TheoryCooler for hysteresis threshold."""
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        target_id = theory_ids[0]

        # Cool the theory
        for i in range(15):
            engine.process_event({
                "action": "user_action",
                "outcome": "success" if i % 2 == 0 else "failure",
            })

        # Verify the cooler is active
        assert engine.theory_cooler.is_cooled(target_id)

        # The StateUpdater should have used the elevated threshold
        # (we can't directly observe this, but we can verify the cooler is wired)
        assert engine.updater.theory_cooler is engine.theory_cooler
        assert engine.updater.instability_monitor is engine.instability_monitor


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
