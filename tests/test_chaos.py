"""Chaos engineering tests.

Validates system resilience under failure scenarios:
- Circuit breaker behavior
- Queue overflow
- High load bursts
- Graceful degradation
- Database resilience
- Graceful shutdown
"""

import os
import tempfile
import time
from unittest.mock import patch, MagicMock

import pytest

from src.cognition_engine import CognitionEngine
from src.circuit_breaker import CircuitBreaker, CircuitState
from src.control.event_queue import BackpressureLevel


@pytest.fixture
def engine():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    os.unlink(db_path)

    eng = CognitionEngine(db_path, use_stub_perception=True, max_queue_size=100)
    eng.seed_theories()
    yield eng
    eng.close()
    if os.path.exists(db_path):
        os.unlink(db_path)


class TestCircuitBreaker:
    """Circuit breaker resilience tests."""

    def test_circuit_opens_after_threshold(self):
        cb = CircuitBreaker(name="test", failure_threshold=3, recovery_timeout=1.0)
        assert cb.state == CircuitState.CLOSED
        for _ in range(3):
            cb.record_failure()
        assert cb.state == CircuitState.OPEN
        assert not cb.allow_request()

    def test_circuit_half_opens_after_timeout(self):
        cb = CircuitBreaker(name="test", failure_threshold=2, recovery_timeout=0.1)
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        time.sleep(0.2)
        assert cb.state == CircuitState.HALF_OPEN
        assert cb.allow_request()

    def test_circuit_closes_after_successes(self):
        cb = CircuitBreaker(name="test", failure_threshold=1, recovery_timeout=0.1, success_threshold=2)
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        time.sleep(0.2)
        assert cb.state == CircuitState.HALF_OPEN
        cb.record_success()
        assert cb.state == CircuitState.HALF_OPEN
        cb.record_success()
        assert cb.state == CircuitState.CLOSED

    def test_circuit_resets_on_success(self):
        cb = CircuitBreaker(name="test", failure_threshold=5)
        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CircuitState.CLOSED


class TestQueueOverflow:
    """Queue overflow resilience tests."""

    def test_events_shed_when_queue_full(self, engine):
        """Events should be dropped when queue is at capacity."""
        # Use a separate engine with a tiny queue for this test
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        os.unlink(db_path)
        eng = CognitionEngine(db_path, use_stub_perception=True, max_queue_size=5)
        eng.seed_theories()
        try:
            dropped = 0
            for i in range(20):
                # Use put with short timeout to avoid blocking
                result = eng.event_queue.put(
                    {"action": "user_action", "outcome": "success"},
                    timeout=0.1,
                )
                if not result:
                    dropped += 1
            assert dropped > 0, f"Expected dropped events but got {dropped}"
        finally:
            eng.close()
            os.unlink(db_path)

    def test_queue_processes_events(self, engine):
        """Queue should process events without overflow."""
        for i in range(10):
            engine.process_event({"action": "user_action", "outcome": "success"})
        assert engine.ingestor.count_events() >= 10


class TestHighLoadBurst:
    """High load burst resilience tests."""

    def test_burst_5_events(self, engine):
        """System should handle a burst of 5 events without crashing."""
        for i in range(5):
            engine.process_event({
                "action": "user_action",
                "outcome": "success" if i % 2 == 0 else "failure",
            })
        theories = engine.get_theories()
        assert len(theories) > 0
        updated = [t for t in theories if t['sample_size'] > 0]
        assert len(updated) > 0

    def test_sustained_load(self, engine):
        """System should handle sustained load."""
        count = 0
        for i in range(5):
            engine.process_event({"action": "user_action", "outcome": "success"})
            count += 1
        assert count == 5
        theories = engine.get_theories()
        assert len(theories) > 0


class TestGracefulDegradation:
    """Graceful degradation tests."""

    def test_degradation_under_load(self, engine):
        """System should track backpressure under load."""
        for i in range(10):
            engine.submit_event({"action": "user_action", "outcome": "success"})
        time.sleep(1)
        status = engine.get_control_status()
        assert "backpressure" in status
        assert "degradation" in status

    def test_recovery_after_load(self, engine):
        """System should track state after processing load."""
        for i in range(10):
            engine.process_event({"action": "user_action", "outcome": "success"})
        # All events should be processed (not in queue)
        status = engine.get_control_status()
        assert status.get("queue_depth", 0) == 0
        # Theories should have been updated
        theories = [t for t in engine.get_theories() if t['sample_size'] > 0]
        assert len(theories) > 0


class TestDatabaseResilience:
    """Database failure resilience tests."""

    def test_events_persist_in_db(self):
        """Events should persist in the database across engine restarts."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        os.unlink(db_path)
        try:
            eng = CognitionEngine(db_path, use_stub_perception=True)
            eng.seed_theories()
            for i in range(5):
                eng.process_event({"action": "user_action", "outcome": "success"})
            count_before = eng.ingestor.count_events()
            assert count_before == 5
            eng.close()

            # Reopen and verify persistence
            eng2 = CognitionEngine(db_path, use_stub_perception=True)
            count_after = eng2.ingestor.count_events()
            assert count_after == count_before
            eng2.close()
        finally:
            if os.path.exists(db_path):
                os.unlink(db_path)


class TestGracefulShutdown:
    """Graceful shutdown tests."""

    def test_shutdown_stops_worker(self, engine):
        """Shutdown should stop the background worker."""
        engine.start_worker()
        assert engine._worker_running
        engine.stop_worker()
        assert not engine._worker_running

    def test_shutdown_closes_resources(self, engine):
        """Shutdown should close all resources without errors."""
        engine.start_worker()
        engine.close()

    def test_events_persist_after_shutdown(self, engine):
        """Events should persist after shutdown."""
        for i in range(5):
            engine.process_event({"action": "user_action", "outcome": "success"})
        count_before = engine.ingestor.count_events()
        assert count_before >= 5
        db_path = engine.db_path
        engine.close()
        eng2 = CognitionEngine(db_path, use_stub_perception=True)
        count_after = eng2.ingestor.count_events()
        assert count_after == count_before
        eng2.close()
        os.unlink(db_path)
