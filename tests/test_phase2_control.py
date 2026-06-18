"""Unit tests for all Phase 2 control and stabilization components.

Tests cover:
- EUPCalculator
- VolatilityTracker
- InstabilityMonitor
- BatchScheduler
- EventQueue
- BatchProcessor
- BackpressureManager
- DegradationManager
- OscillationDetector
- TheoryCooler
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


# ─── EUPCalculator ───────────────────────────────────────────────────────────

class TestEUPCalculator:
    def test_zero_pressure(self):
        calc = EUPCalculator()
        eup = calc.calculate_eup(0, 100, 0.0, 0.0)
        assert eup == 0.0

    def test_max_pressure(self):
        calc = EUPCalculator()
        eup = calc.calculate_eup(100, 100, 1.0, 1.0)
        assert eup == 1.0

    def test_mid_pressure(self):
        calc = EUPCalculator()
        eup = calc.calculate_eup(50, 100, 0.5, 0.5)
        assert 0.0 < eup < 1.0

    def test_weights_sum_to_one(self):
        calc = EUPCalculator()
        total = calc.saturation_weight + calc.volatility_weight + calc.instability_weight
        assert abs(total - 1.0) < 1e-6

    def test_custom_weights_normalized(self):
        calc = EUPCalculator(saturation_weight=2.0, volatility_weight=2.0, instability_weight=2.0)
        total = calc.saturation_weight + calc.volatility_weight + calc.instability_weight
        assert abs(total - 1.0) < 1e-6

    def test_clamps_negative_inputs(self):
        calc = EUPCalculator()
        eup = calc.calculate_eup(-10, 100, -0.5, -0.3)
        assert eup >= 0.0

    def test_clamps_overflow_inputs(self):
        calc = EUPCalculator()
        eup = calc.calculate_eup(200, 100, 2.0, 2.0)
        assert eup == 1.0

    def test_zero_max_queue_size(self):
        calc = EUPCalculator()
        eup = calc.calculate_eup(10, 0, 0.5, 0.5)
        assert 0.0 <= eup <= 1.0

    def test_classify_low(self):
        assert EUPCalculator.classify_eup(0.0) == "low"
        assert EUPCalculator.classify_eup(0.32) == "low"

    def test_classify_medium(self):
        assert EUPCalculator.classify_eup(0.33) == "medium"
        assert EUPCalculator.classify_eup(0.5) == "medium"
        assert EUPCalculator.classify_eup(0.65) == "medium"

    def test_classify_high(self):
        assert EUPCalculator.classify_eup(0.66) == "high"
        assert EUPCalculator.classify_eup(1.0) == "high"

    def test_saturation_dominant(self):
        """With high saturation and low other signals, EUP should be moderate."""
        calc = EUPCalculator()
        eup = calc.calculate_eup(100, 100, 0.0, 0.0)
        # saturation=0.4, volatility=0, instability=0 => eup = 0.4
        assert abs(eup - 0.4) < 0.01


# ─── VolatilityTracker ───────────────────────────────────────────────────────

class TestVolatilityTracker:
    def test_empty_variance_is_zero(self):
        tracker = VolatilityTracker()
        assert tracker.get_feature_variance() == 0.0

    def test_single_sample_variance_is_zero(self):
        tracker = VolatilityTracker()
        tracker.add_sample(0.5, 0.8)
        assert tracker.get_feature_variance() == 0.0

    def test_identical_samples_variance_is_zero(self):
        tracker = VolatilityTracker()
        for _ in range(10):
            tracker.add_sample(0.5, 0.8)
        assert tracker.get_feature_variance() == 0.0

    def test_varying_samples_have_variance(self):
        tracker = VolatilityTracker()
        tracker.add_sample(0.7, 0.8)
        tracker.add_sample(-0.6, 0.75)
        assert tracker.get_feature_variance() > 0.0

    def test_variance_bounded(self):
        tracker = VolatilityTracker()
        for i in range(100):
            tracker.add_sample(1.0 if i % 2 == 0 else -1.0, 1.0 if i % 2 == 0 else 0.0)
        assert tracker.get_feature_variance() <= 1.0

    def test_no_spike_on_low_variance(self):
        tracker = VolatilityTracker(spike_threshold=0.25)
        for _ in range(10):
            tracker.add_sample(0.5, 0.8)
        assert not tracker.detect_spike()

    def test_spike_detected_on_high_variance(self):
        tracker = VolatilityTracker(spike_threshold=0.01)
        tracker.add_sample(1.0, 1.0)
        tracker.add_sample(-1.0, 0.0)
        assert tracker.detect_spike()

    def test_sliding_window_eviction(self):
        tracker = VolatilityTracker(window_size=5)
        for i in range(100):
            tracker.add_sample(0.5, 0.8)
        assert tracker.sample_count == 5

    def test_sample_count(self):
        tracker = VolatilityTracker()
        assert tracker.sample_count == 0
        tracker.add_sample(0.1, 0.2)
        assert tracker.sample_count == 1


# ─── InstabilityMonitor ──────────────────────────────────────────────────────

class TestInstabilityMonitor:
    def test_no_deltas_magnitude_is_zero(self):
        monitor = InstabilityMonitor()
        assert monitor.get_recent_delta_magnitude("t1") == 0.0

    def test_single_delta_magnitude(self):
        monitor = InstabilityMonitor()
        monitor.record_delta("t1", 0.05)
        assert monitor.get_recent_delta_magnitude("t1") == 0.05

    def test_multiple_deltas_average_magnitude(self):
        monitor = InstabilityMonitor()
        monitor.record_delta("t1", 0.1)
        monitor.record_delta("t1", -0.2)
        # avg abs = (0.1 + 0.2) / 2 = 0.15
        assert abs(monitor.get_recent_delta_magnitude("t1") - 0.15) < 1e-6

    def test_not_oscillating_with_few_samples(self):
        monitor = InstabilityMonitor()
        monitor.record_delta("t1", 0.05)
        monitor.record_delta("t1", -0.03)
        assert not monitor.is_oscillating("t1")

    def test_oscillating_detection(self):
        monitor = InstabilityMonitor()
        # Alternating signs: 4 sign changes out of 8 pairs = 50% -> need >50%
        deltas = [0.05, -0.03, 0.04, -0.02, 0.06, -0.01, 0.03, -0.05, 0.02]
        for d in deltas:
            monitor.record_delta("t1", d)
        assert monitor.is_oscillating("t1")

    def test_not_oscillating_same_sign(self):
        monitor = InstabilityMonitor()
        for _ in range(10):
            monitor.record_delta("t1", 0.05)
        assert not monitor.is_oscillating("t1")

    def test_oscillation_rate(self):
        monitor = InstabilityMonitor()
        monitor.record_delta("t1", 0.05)
        monitor.record_delta("t1", -0.03)
        monitor.record_delta("t1", 0.04)
        # 2 sign changes / 2 pairs = 1.0
        assert monitor.get_oscillation_rate("t1") == 1.0

    def test_window_size_parameter(self):
        monitor = InstabilityMonitor()
        for i in range(20):
            monitor.record_delta("t1", 0.05 if i % 2 == 0 else -0.03)
        # With small window, should still detect oscillation
        assert monitor.is_oscillating("t1", window_size=5)

    def test_tracked_theories(self):
        monitor = InstabilityMonitor()
        monitor.record_delta("t1", 0.05)
        monitor.record_delta("t2", -0.03)
        assert set(monitor.tracked_theories) == {"t1", "t2"}


# ─── BatchScheduler ──────────────────────────────────────────────────────────

class TestBatchScheduler:
    def test_low_eup_batch_size(self):
        scheduler = BatchScheduler()
        config = scheduler.get_config(0.0)
        assert config.batch_size == 1
        assert config.interval_seconds == 1.0

    def test_high_eup_batch_size(self):
        scheduler = BatchScheduler()
        config = scheduler.get_config(1.0)
        assert config.batch_size == 100
        assert config.interval_seconds == 10.0

    def test_medium_eup_intermediate(self):
        scheduler = BatchScheduler()
        config = scheduler.get_config(0.5)
        assert 5 <= config.batch_size <= 20
        assert 2.0 <= config.interval_seconds <= 5.0

    def test_monotonic_batch_size(self):
        """Batch size should increase with EUP."""
        scheduler = BatchScheduler()
        prev_size = 0
        for eup in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            config = scheduler.get_config(eup)
            assert config.batch_size >= prev_size
            prev_size = config.batch_size

    def test_monotonic_interval(self):
        """Interval should increase with EUP."""
        scheduler = BatchScheduler()
        prev_interval = 0.0
        for eup in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            config = scheduler.get_config(eup)
            assert config.interval_seconds >= prev_interval
            prev_interval = config.interval_seconds

    def test_clamps_negative_eup(self):
        scheduler = BatchScheduler()
        config = scheduler.get_config(-0.5)
        assert config.batch_size >= 1

    def test_clamps_overflow_eup(self):
        scheduler = BatchScheduler()
        config = scheduler.get_config(1.5)
        assert config.batch_size <= 100

    def test_batch_config_is_dataclass(self):
        scheduler = BatchScheduler()
        config = scheduler.get_config(0.5)
        assert hasattr(config, 'batch_size')
        assert hasattr(config, 'interval_seconds')


# ─── EventQueue ──────────────────────────────────────────────────────────────

class TestEventQueue:
    def test_empty_queue(self):
        q = EventQueue(max_size=10)
        assert q.is_empty()
        assert q.size() == 0

    def test_put_and_get(self):
        q = EventQueue(max_size=10)
        q.put({"action": "test"})
        assert q.size() == 1
        event = q.get(timeout=0.1)
        assert event["action"] == "test"

    def test_fifo_order(self):
        q = EventQueue(max_size=10)
        q.put({"id": 1})
        q.put({"id": 2})
        q.put({"id": 3})
        assert q.get(timeout=0.1)["id"] == 1
        assert q.get(timeout=0.1)["id"] == 2
        assert q.get(timeout=0.1)["id"] == 3

    def test_max_size(self):
        q = EventQueue(max_size=5)
        for i in range(5):
            q.put({"id": i})
        assert q.is_full()

    def test_put_blocks_when_full(self):
        q = EventQueue(max_size=2)
        q.put({"id": 1})
        q.put({"id": 2})
        result = q.put({"id": 3}, timeout=0.1)
        assert result is False

    def test_get_returns_none_on_timeout(self):
        q = EventQueue(max_size=10)
        assert q.get(timeout=0.01) is None

    def test_get_batch(self):
        q = EventQueue(max_size=10)
        for i in range(5):
            q.put({"id": i})
        batch = q.get_batch(batch_size=3, timeout=0.1)
        assert len(batch) == 3
        assert q.size() == 2

    def test_get_batch_empty(self):
        q = EventQueue(max_size=10)
        batch = q.get_batch(batch_size=3, timeout=0.01)
        assert len(batch) == 0

    def test_fill_ratio(self):
        q = EventQueue(max_size=10)
        for i in range(7):
            q.put({"id": i})
        assert abs(q.fill_ratio() - 0.7) < 0.01

    def test_backpressure_normal(self):
        q = EventQueue(max_size=10)
        for i in range(6):
            q.put({"id": i})
        assert q.backpressure_level() == BackpressureLevel.NORMAL

    def test_backpressure_warning(self):
        q = EventQueue(max_size=10)
        for i in range(7):
            q.put({"id": i})
        assert q.backpressure_level() == BackpressureLevel.WARNING

    def test_backpressure_critical(self):
        q = EventQueue(max_size=10)
        for i in range(9):
            q.put({"id": i})
        assert q.backpressure_level() == BackpressureLevel.CRITICAL

    def test_clear(self):
        q = EventQueue(max_size=10)
        for i in range(5):
            q.put({"id": i})
        count = q.clear()
        assert count == 5
        assert q.is_empty()

    def test_thread_safety(self):
        q = EventQueue(max_size=1000)
        results = []

        def producer():
            for i in range(100):
                q.put({"id": i})

        def consumer():
            for _ in range(100):
                event = q.get(timeout=2.0)
                if event:
                    results.append(event)

        t1 = threading.Thread(target=producer)
        t2 = threading.Thread(target=consumer)
        t1.start()
        time.sleep(0.05)  # Let producer fill some
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert len(results) == 100


# ─── BatchProcessor ──────────────────────────────────────────────────────────

class TestBatchProcessor:
    def test_process_single_event(self):
        q = EventQueue(max_size=10)
        q.put({"action": "user_action", "outcome": "success"})
        processor = BatchProcessor(q, batch_size=5)
        results = processor.process_batch(timeout=0.5)
        assert len(results) == 1
        assert results[0]["success"]
        assert "alignment_score" in results[0]["features"]

    def test_process_multiple_events(self):
        q = EventQueue(max_size=10)
        for i in range(5):
            q.put({"action": "user_action", "outcome": "success", "context": {"i": i}})
        processor = BatchProcessor(q, batch_size=10)
        results = processor.process_batch(timeout=0.5)
        assert len(results) == 5

    def test_process_empty_queue(self):
        q = EventQueue(max_size=10)
        processor = BatchProcessor(q, batch_size=5)
        results = processor.process_batch(timeout=0.01)
        assert len(results) == 0

    def test_total_processed_counter(self):
        q = EventQueue(max_size=10)
        for i in range(3):
            q.put({"action": "user_action", "outcome": "success"})
        processor = BatchProcessor(q, batch_size=2)
        processor.process_batch(timeout=0.5)
        assert processor.total_processed == 2
        processor.process_batch(timeout=0.5)
        assert processor.total_processed == 3

    def test_batch_size_override(self):
        q = EventQueue(max_size=10)
        for i in range(10):
            q.put({"action": "user_action", "outcome": "success"})
        processor = BatchProcessor(q, batch_size=2)
        results = processor.process_batch(batch_size=5, timeout=0.5)
        assert len(results) == 5


# ─── BackpressureManager ─────────────────────────────────────────────────────

class TestBackpressureManager:
    def test_normal_level(self):
        q = EventQueue(max_size=10)
        mgr = BackpressureManager(q)
        assert mgr.level() == BackpressureLevel.NORMAL

    def test_warning_level(self):
        q = EventQueue(max_size=10)
        for i in range(7):
            q.put({"id": i})
        mgr = BackpressureManager(q)
        assert mgr.level() == BackpressureLevel.WARNING

    def test_critical_level(self):
        q = EventQueue(max_size=10)
        for i in range(9):
            q.put({"id": i})
        mgr = BackpressureManager(q)
        assert mgr.level() == BackpressureLevel.CRITICAL

    def test_throttle_factor_normal(self):
        q = EventQueue(max_size=10)
        mgr = BackpressureManager(q)
        assert mgr.throttle_factor() == 1.0

    def test_throttle_factor_warning(self):
        q = EventQueue(max_size=10)
        for i in range(7):
            q.put({"id": i})
        mgr = BackpressureManager(q)
        assert mgr.throttle_factor() == 0.5

    def test_throttle_factor_critical(self):
        q = EventQueue(max_size=10)
        for i in range(9):
            q.put({"id": i})
        mgr = BackpressureManager(q)
        assert mgr.throttle_factor() == 0.1

    def test_fill_ratio(self):
        q = EventQueue(max_size=10)
        for i in range(5):
            q.put({"id": i})
        mgr = BackpressureManager(q)
        assert abs(mgr.fill_ratio() - 0.5) < 0.01

    def test_status_dict(self):
        q = EventQueue(max_size=10)
        mgr = BackpressureManager(q)
        status = mgr.status()
        assert "level" in status
        assert "fill_ratio" in status
        assert "throttle_factor" in status
        assert "shed_fraction" in status


# ─── DegradationManager ──────────────────────────────────────────────────────

class TestDegradationManager:
    def test_initial_mode_is_full(self):
        mgr = DegradationManager()
        assert mgr.current_mode() == DegradationMode.FULL

    def test_normal_pressure_keeps_full(self):
        mgr = DegradationManager()
        mgr.update(BackpressureLevel.NORMAL)
        assert mgr.current_mode() == DegradationMode.FULL

    def test_warning_reduces_to_minimal(self):
        mgr = DegradationManager()
        mgr.update(BackpressureLevel.WARNING)
        assert mgr.current_mode() == DegradationMode.MINIMAL

    def test_critical_reduces_to_survival(self):
        mgr = DegradationManager()
        mgr.update(BackpressureLevel.CRITICAL)
        assert mgr.current_mode() == DegradationMode.SURVIVAL

    def test_tier2_enabled_in_full(self):
        mgr = DegradationManager()
        assert mgr.is_tier2_enabled()

    def test_tier2_disabled_in_survival(self):
        mgr = DegradationManager()
        mgr.update(BackpressureLevel.CRITICAL)
        assert not mgr.is_tier2_enabled()

    def test_model_competition_only_in_full(self):
        mgr = DegradationManager()
        assert mgr.is_model_competition_enabled()
        mgr.update(BackpressureLevel.WARNING)
        assert not mgr.is_model_competition_enabled()

    def test_metrics_disabled_in_survival(self):
        mgr = DegradationManager()
        mgr.update(BackpressureLevel.CRITICAL)
        assert not mgr.is_metrics_enabled()

    def test_core_only_in_survival(self):
        mgr = DegradationManager()
        mgr.update(BackpressureLevel.CRITICAL)
        assert mgr.is_core_only()

    def test_manual_set_mode(self):
        mgr = DegradationManager()
        mgr.set_mode(DegradationMode.REDUCED)
        assert mgr.current_mode() == DegradationMode.REDUCED

    def test_reset(self):
        mgr = DegradationManager()
        mgr.update(BackpressureLevel.CRITICAL)
        mgr.reset()
        assert mgr.current_mode() == DegradationMode.FULL

    def test_status_dict(self):
        mgr = DegradationManager()
        status = mgr.status()
        assert "mode" in status
        assert "tier2_enabled" in status
        assert "model_competition_enabled" in status
        assert "metrics_enabled" in status
        assert "core_only" in status


# ─── OscillationDetector ─────────────────────────────────────────────────────

class TestOscillationDetector:
    def test_no_data_not_oscillating(self):
        detector = OscillationDetector()
        assert not detector.is_oscillating("t1")

    def test_few_samples_not_oscillating(self):
        detector = OscillationDetector()
        detector.record_delta("t1", 0.05)
        detector.record_delta("t1", -0.03)
        assert not detector.is_oscillating("t1")

    def test_oscillating_theory(self):
        detector = OscillationDetector()
        deltas = [0.05, -0.03, 0.04, -0.02, 0.06, -0.01, 0.03, -0.05, 0.02]
        for d in deltas:
            detector.record_delta("t1", d)
        assert detector.is_oscillating("t1")

    def test_stable_theory_not_oscillating(self):
        detector = OscillationDetector()
        for _ in range(10):
            detector.record_delta("t1", 0.05)
        assert not detector.is_oscillating("t1")

    def test_sign_change_rate(self):
        detector = OscillationDetector()
        detector.record_delta("t1", 0.05)
        detector.record_delta("t1", -0.03)
        detector.record_delta("t1", 0.04)
        # 2 sign changes / 2 pairs = 1.0
        assert detector.get_sign_change_rate("t1") == 1.0

    def test_get_oscillating_theories(self):
        detector = OscillationDetector()
        # t1: oscillating
        for d in [0.05, -0.03, 0.04, -0.02, 0.06]:
            detector.record_delta("t1", d)
        # t2: stable
        for _ in range(5):
            detector.record_delta("t2", 0.05)
        oscillating = detector.get_oscillating_theories()
        assert "t1" in oscillating
        assert "t2" not in oscillating

    def test_tracked_theories(self):
        detector = OscillationDetector()
        detector.record_delta("t1", 0.05)
        detector.record_delta("t2", -0.03)
        assert set(detector.tracked_theories) == {"t1", "t2"}

    def test_custom_threshold(self):
        detector = OscillationDetector(sign_change_threshold=0.9)
        # deltas: [0.05, -0.03, 0.04, -0.02, 0.06]
        # pairs: (0.05,-0.03)=change, (-0.03,0.04)=change, (0.04,-0.02)=change, (-0.02,0.06)=change
        # 4 sign changes / 4 pairs = 1.0 > 0.9 => oscillating
        deltas = [0.05, -0.03, 0.04, -0.02, 0.06]
        for d in deltas:
            detector.record_delta("t1", d)
        assert detector.is_oscillating("t1")

        # Now test below threshold: only 2 sign changes / 4 pairs = 0.5 < 0.9
        detector2 = OscillationDetector(sign_change_threshold=0.9)
        deltas2 = [0.05, 0.03, 0.04, -0.02, -0.01]
        # pairs: (0.05,0.03)=no, (0.03,0.04)=no, (0.04,-0.02)=yes, (-0.02,-0.01)=no
        # 1 sign change / 4 pairs = 0.25 < 0.9 => not oscillating
        for d in deltas2:
            detector2.record_delta("t1", d)
        assert not detector2.is_oscillating("t1")


# ─── TheoryCooler ────────────────────────────────────────────────────────────

class TestTheoryCooler:
    def test_base_threshold_unchanged(self):
        cooler = TheoryCooler()
        from src.control.bounded_elasticity import calculate_hysteresis_threshold
        base = calculate_hysteresis_threshold(0)
        assert cooler.get_threshold("t1", sample_size=0) == base

    def test_cooled_threshold_elevated(self):
        cooler = TheoryCooler(cooling_multiplier=2.0)
        from src.control.bounded_elasticity import calculate_hysteresis_threshold
        base = calculate_hysteresis_threshold(0)
        cooler.apply_cooling("t1")
        assert cooler.get_threshold("t1", sample_size=0) > base

    def test_cooling_multiplier_applied(self):
        cooler = TheoryCooler(cooling_multiplier=3.0, cooling_ticks=10)
        from src.control.bounded_elasticity import calculate_hysteresis_threshold
        base = calculate_hysteresis_threshold(0)
        cooler.apply_cooling("t1")
        threshold = cooler.get_threshold("t1", sample_size=0)
        # At full cooling: multiplier = 3.0
        assert abs(threshold - base * 3.0) < 0.001

    def test_cooling_decays_over_ticks(self):
        cooler = TheoryCooler(cooling_multiplier=3.0, cooling_ticks=10)
        cooler.apply_cooling("t1")
        for _ in range(10):
            cooler.tick("t1")
        from src.control.bounded_elasticity import calculate_hysteresis_threshold
        base = calculate_hysteresis_threshold(0)
        assert cooler.get_threshold("t1", sample_size=0) == base

    def test_is_cooled(self):
        cooler = TheoryCooler()
        assert not cooler.is_cooled("t1")
        cooler.apply_cooling("t1")
        assert cooler.is_cooled("t1")

    def test_release_cooling(self):
        cooler = TheoryCooler()
        cooler.apply_cooling("t1")
        cooler.release_cooling("t1")
        assert not cooler.is_cooled("t1")

    def test_cooled_theories_list(self):
        cooler = TheoryCooler()
        cooler.apply_cooling("t1")
        cooler.apply_cooling("t2")
        assert set(cooler.cooled_theories) == {"t1", "t2"}

    def test_tick_all(self):
        cooler = TheoryCooler(cooling_multiplier=2.0, cooling_ticks=1)
        cooler.apply_cooling("t1")
        cooler.apply_cooling("t2")
        cooler.tick()  # tick all
        assert not cooler.is_cooled("t1")
        assert not cooler.is_cooled("t2")

    def test_max_multiplier_cap(self):
        cooler = TheoryCooler(cooling_multiplier=10.0, max_multiplier=5.0)
        from src.control.bounded_elasticity import calculate_hysteresis_threshold
        base = calculate_hysteresis_threshold(0)
        cooler.apply_cooling("t1")
        threshold = cooler.get_threshold("t1", sample_size=0)
        assert threshold <= base * 5.0 + 0.001

    def test_partial_decay(self):
        cooler = TheoryCooler(cooling_multiplier=3.0, cooling_ticks=10)
        from src.control.bounded_elasticity import calculate_hysteresis_threshold
        base = calculate_hysteresis_threshold(0)
        cooler.apply_cooling("t1")
        for _ in range(5):
            cooler.tick("t1")
        threshold = cooler.get_threshold("t1", sample_size=0)
        # At 50% decay: multiplier = 1 + (3-1)*0.5 = 2.0
        assert abs(threshold - base * 2.0) < 0.001
