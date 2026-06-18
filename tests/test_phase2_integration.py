"""Integration tests for Phase 2 control components.

Tests the full adaptive pipeline:
- EUP-driven adaptive batching
- Bounded elasticity under pressure
- Signal degradation under backpressure
- Event queue → backpressure manager → degradation manager pipeline
"""

import threading
import time

import pytest

from src.control.backpressure_manager import BackpressureManager
from src.control.batch_processor import BatchProcessor
from src.control.batch_scheduler import BatchScheduler
from src.control.degradation_manager import DegradationManager, DegradationMode
from src.control.eup_calculator import EUPCalculator
from src.control.event_queue import BackpressureLevel, EventQueue
from src.control.instability_monitor import InstabilityMonitor
from src.control.volatility_tracker import VolatilityTracker
from src.stabilization.oscillation_detector import OscillationDetector
from src.stabilization.theory_cooler import TheoryCooler


# ─── Adaptive Batching Integration ────────────────────────────────────────────

class TestAdaptiveBatching:
    def test_eup_to_batch_pipeline(self):
        """Full pipeline: volatility + instability → EUP → batch config."""
        calc = EUPCalculator()
        tracker = VolatilityTracker(window_size=20)
        monitor = InstabilityMonitor(window_size=20)
        scheduler = BatchScheduler(calculator=calc)

        # Simulate some samples
        tracker.add_sample(alignment_score=0.7, confidence=0.8)
        tracker.add_sample(alignment_score=-0.6, confidence=0.75)
        tracker.add_sample(alignment_score=0.3, confidence=0.5)

        monitor.record_delta("t1", 0.05)
        monitor.record_delta("t1", -0.03)

        # Calculate EUP
        feature_var = tracker.get_feature_variance()
        delta_mag = monitor.get_recent_delta_magnitude("t1")
        eup = calc.calculate_eup(
            queue_depth=5, max_queue_size=100,
            feature_variance=feature_var,
            recent_delta_magnitude=delta_mag,
        )
        assert 0.0 <= eup <= 1.0

        # Get batch config
        config = scheduler.get_config(eup)
        assert config.batch_size >= 1
        assert config.interval_seconds >= 1.0

    def test_increasing_pressure_increases_batch_size(self):
        """As system pressure grows, batch sizes should increase."""
        calc = EUPCalculator()
        scheduler = BatchScheduler(calculator=calc)

        prev_size = 0
        for pressure in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            eup = calc.calculate_eup(
                queue_depth=int(pressure * 100),
                max_queue_size=100,
                feature_variance=pressure * 0.5,
                recent_delta_magnitude=pressure * 0.3,
            )
            config = scheduler.get_config(eup)
            assert config.batch_size >= prev_size
            prev_size = config.batch_size

    def test_zero_pressure_minimal_batch(self):
        """Zero pressure should produce minimal batch configuration."""
        calc = EUPCalculator()
        scheduler = BatchScheduler(calculator=calc)
        eup = calc.calculate_eup(0, 100, 0.0, 0.0)
        config = scheduler.get_config(eup)
        assert config.batch_size == 1
        assert config.interval_seconds == 1.0

    def test_max_pressure_maximal_batch(self):
        """Maximum pressure should produce large batch configuration."""
        calc = EUPCalculator()
        scheduler = BatchScheduler(calculator=calc)
        eup = calc.calculate_eup(100, 100, 1.0, 1.0)
        config = scheduler.get_config(eup)
        assert config.batch_size == 100
        assert config.interval_seconds == 10.0

    def test_volatility_increases_eup(self):
        """Higher volatility should increase EUP."""
        calc = EUPCalculator()

        eup_low_vol = calc.calculate_eup(10, 100, 0.01, 0.01)
        eup_high_vol = calc.calculate_eup(10, 100, 0.9, 0.01)

        assert eup_high_vol > eup_low_vol

    def test_queue_depth_increases_eup(self):
        """Higher queue depth should increase EUP."""
        calc = EUPCalculator()

        eup_low_depth = calc.calculate_eup(5, 100, 0.1, 0.1)
        eup_high_depth = calc.calculate_eup(95, 100, 0.1, 0.1)

        assert eup_high_depth > eup_low_depth


# ─── Bounded Elasticity Integration ──────────────────────────────────────────

class TestBoundedElasticity:
    def test_hysteresis_increases_with_maturity(self):
        """More mature theories should have higher hysteresis thresholds."""
        from src.control.bounded_elasticity import calculate_hysteresis_threshold

        thresholds = []
        for sample_size in [0, 10, 50, 100, 500, 1000]:
            thresholds.append(calculate_hysteresis_threshold(sample_size))

        # Should be monotonically non-decreasing
        for i in range(1, len(thresholds)):
            assert thresholds[i] >= thresholds[i - 1]

    def test_new_theory_sensitive(self):
        """New theories should have a low threshold (high sensitivity)."""
        from src.control.bounded_elasticity import calculate_hysteresis_threshold

        threshold = calculate_hysteresis_threshold(0)
        assert threshold < 0.02

    def test_mature_theory_stable(self):
        """Mature theories should resist noise (higher threshold)."""
        from src.control.bounded_elasticity import calculate_hysteresis_threshold

        new_threshold = calculate_hysteresis_threshold(0)
        mature_threshold = calculate_hysteresis_threshold(1000)
        assert mature_threshold > new_threshold

    def test_cooler_elevates_hysteresis(self):
        """Cooling should elevate hysteresis for oscillating theories."""
        from src.control.bounded_elasticity import calculate_hysteresis_threshold

        cooler = TheoryCooler(cooling_multiplier=2.0)
        base = calculate_hysteresis_threshold(10)

        # Not cooled
        assert cooler.get_threshold("t1", sample_size=10) == base

        # Cooled
        cooler.apply_cooling("t1")
        assert cooler.get_threshold("t1", sample_size=10) > base

    def test_oscillation_triggers_cooling(self):
        """Detecting oscillation should lead to elevated hysteresis."""
        detector = OscillationDetector()
        cooler = TheoryCooler(cooling_multiplier=2.0)

        # Feed oscillating deltas
        for d in [0.05, -0.03, 0.04, -0.02, 0.06, -0.01, 0.03, -0.05, 0.02]:
            detector.record_delta("t1", d)

        assert detector.is_oscillating("t1")
        cooler.apply_cooling("t1")
        assert cooler.is_cooled("t1")

    def test_oscillation_recovery(self):
        """After cooling decays, theory returns to normal sensitivity."""
        from src.control.bounded_elasticity import calculate_hysteresis_threshold

        cooler = TheoryCooler(cooling_multiplier=3.0, cooling_ticks=5)
        base = calculate_hysteresis_threshold(10)

        cooler.apply_cooling("t1")
        assert cooler.get_threshold("t1", 10) > base

        # Decay all ticks
        for _ in range(5):
            cooler.tick("t1")

        assert cooler.get_threshold("t1", 10) == base
        assert not cooler.is_cooled("t1")


# ─── Backpressure Pipeline Integration ──────────────────────────────────────

class TestBackpressurePipeline:
    def test_queue_to_backpressure_manager(self):
        """BackpressureManager should reflect queue state."""
        q = EventQueue(max_size=100)
        mgr = BackpressureManager(q)

        # Normal
        for i in range(50):
            q.put({"id": i})
        assert mgr.level() == BackpressureLevel.NORMAL
        assert mgr.throttle_factor() == 1.0

        # Warning
        for i in range(20):
            q.put({"id": i + 50})
        assert mgr.level() == BackpressureLevel.WARNING
        assert mgr.throttle_factor() == 0.5

        # Critical
        for i in range(20):
            q.put({"id": i + 70})
        assert mgr.level() == BackpressureLevel.CRITICAL
        assert mgr.throttle_factor() == 0.1

    def test_backpressure_to_degradation(self):
        """DegradationManager should respond to backpressure signals."""
        q = EventQueue(max_size=100)
        bp_mgr = BackpressureManager(q)
        deg_mgr = DegradationManager()

        # Normal → FULL
        q.put({"id": 0})
        deg_mgr.update(bp_mgr.level())
        assert deg_mgr.current_mode() == DegradationMode.FULL
        assert deg_mgr.is_tier2_enabled()
        assert deg_mgr.is_model_competition_enabled()

        # Warning → MINIMAL
        while q.size() < 70:
            q.put({"id": q.size() + 1})
        deg_mgr.update(bp_mgr.level())
        assert deg_mgr.current_mode() == DegradationMode.MINIMAL
        assert not deg_mgr.is_model_competition_enabled()

        # Critical → SURVIVAL
        while q.size() < 90:
            q.put({"id": q.size() + 1})
        deg_mgr.update(bp_mgr.level())
        assert deg_mgr.current_mode() == DegradationMode.SURVIVAL
        assert not deg_mgr.is_tier2_enabled()
        assert deg_mgr.is_core_only()

    def test_degradation_recovery(self):
        """When pressure subsides, degradation should reduce."""
        deg_mgr = DegradationManager()

        # Go to critical
        deg_mgr.update(BackpressureLevel.CRITICAL)
        assert deg_mgr.current_mode() == DegradationMode.SURVIVAL

        # Pressure drops
        deg_mgr.update(BackpressureLevel.NORMAL)
        assert deg_mgr.current_mode() == DegradationMode.FULL
        assert deg_mgr.is_tier2_enabled()

    def test_full_pipeline_status(self):
        """All components should report consistent status."""
        q = EventQueue(max_size=100)
        mgr = BackpressureManager(q)
        deg_mgr = DegradationManager()

        for i in range(75):
            q.put({"id": i})

        bp_status = mgr.status()
        assert bp_status["level"] == "warning"

        deg_mgr.update(mgr.level())
        deg_status = deg_mgr.status()
        assert deg_status["mode"] == "minimal"

    def test_event_consumption_reduces_backpressure(self):
        """Consuming events should reduce backpressure."""
        q = EventQueue(max_size=100)
        mgr = BackpressureManager(q)

        # Fill to critical
        for i in range(95):
            q.put({"id": i})
        assert mgr.level() == BackpressureLevel.CRITICAL

        # Consume events
        for _ in range(50):
            q.get(timeout=0.1)

        assert mgr.level() == BackpressureLevel.NORMAL

    def test_concurrent_producer_consumer(self):
        """Concurrent producers and consumers should not crash."""
        q = EventQueue(max_size=50)
        producer_count = 50
        consumed = []
        lock = threading.Lock()

        def producer(start):
            for i in range(10):
                q.put({"producer": start, "item": i}, timeout=1.0)

        def consumer():
            for _ in range(10):
                event = q.get(timeout=2.0)
                if event:
                    with lock:
                        consumed.append(event)

        producers = [threading.Thread(target=producer, args=(i,)) for i in range(10)]
        consumers = [threading.Thread(target=consumer) for _ in range(5)]

        for t in producers:
            t.start()
        for t in consumers:
            t.start()

        for t in producers:
            t.join(timeout=5)
        for t in consumers:
            t.join(timeout=5)

        assert len(consumed) == 50


# ─── Volatility + Instability Integration ────────────────────────────────────

class TestVolatilityInstabilityIntegration:
    def test_volatility_tracker_detects_spikes(self):
        """VolatilityTracker should detect sudden changes in features."""
        tracker = VolatilityTracker(window_size=20, spike_threshold=0.1)

        # Stable period
        for _ in range(10):
            tracker.add_sample(0.5, 0.8)
        assert not tracker.detect_spike()

        # Sudden spike
        tracker.add_sample(-0.9, 0.1)
        tracker.add_sample(0.8, 0.2)
        assert tracker.detect_spike()

    def test_instability_monitor_tracks_multiple_theories(self):
        """Should independently track deltas for multiple theories."""
        monitor = InstabilityMonitor()

        for i in range(10):
            monitor.record_delta("t1", 0.05)
            monitor.record_delta("t2", -0.03)

        assert monitor.get_recent_delta_magnitude("t1") == 0.05
        assert monitor.get_recent_delta_magnitude("t2") == 0.03

    def test_oscillation_detector_with_cooler(self):
        """OscillationDetector + TheoryCooler should dampen oscillations."""
        detector = OscillationDetector()
        cooler = TheoryCooler(cooling_multiplier=2.0, cooling_ticks=5)

        # Feed oscillating deltas
        for d in [0.05, -0.03, 0.04, -0.02, 0.06, -0.01, 0.03, -0.05, 0.02]:
            detector.record_delta("t1", d)

        assert detector.is_oscillating("t1")
        cooler.apply_cooling("t1")

        # Cooled threshold should be higher
        from src.control.bounded_elasticity import calculate_hysteresis_threshold
        base = calculate_hysteresis_threshold(0)
        assert cooler.get_threshold("t1", 0) > base

    def test_eup_with_real_signals(self):
        """EUP should respond to real volatility and instability signals."""
        calc = EUPCalculator()
        tracker = VolatilityTracker(window_size=20)
        monitor = InstabilityMonitor(window_size=20)

        # Stable period
        for _ in range(10):
            tracker.add_sample(0.5, 0.8)
        monitor.record_delta("t1", 0.01)

        eup_stable = calc.calculate_eup(
            queue_depth=5, max_queue_size=100,
            feature_variance=tracker.get_feature_variance(),
            recent_delta_magnitude=monitor.get_recent_delta_magnitude("t1"),
        )

        # Volatile period
        for _ in range(10):
            tracker.add_sample(0.9, 0.1)
            tracker.add_sample(-0.9, 0.9)
        for d in [0.05, -0.03, 0.04, -0.02, 0.06]:
            monitor.record_delta("t1", d)

        eup_volatile = calc.calculate_eup(
            queue_depth=50, max_queue_size=100,
            feature_variance=tracker.get_feature_variance(),
            recent_delta_magnitude=monitor.get_recent_delta_magnitude("t1"),
        )

        assert eup_volatile > eup_stable
