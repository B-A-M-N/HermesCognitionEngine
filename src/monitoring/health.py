"""Health check system for the Hermes Cognition Engine.

Provides liveness and readiness probes that verify connectivity to
the database and internal processing queues.  Designed to be used by
container orchestrators (Kubernetes) or load balancers.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)


class HealthChecker:
    """Verifies the health of core system components.

    Args:
        engine: An optional ``CognitionEngine`` instance.  If not provided
            the checker will report database connectivity as ``False``.
    """

    def __init__(self, engine: Optional[Any] = None) -> None:
        self._engine = engine
        self._start_time: float = time.time()

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def check_database(self) -> bool:
        """Verify that the database connection is alive and queryable.

        Returns:
            ``True`` if the database responds to a simple query.
        """
        if self._engine is None:
            return False

        try:
            conn = getattr(self._engine, "ingestor", None)
            if conn is None:
                return False
            conn = getattr(conn, "_conn", None)
            if conn is None:
                return False
            write_lock = getattr(self._engine, "_write_lock", None)
            if write_lock is not None:
                with write_lock:
                    conn.execute("SELECT 1").fetchone()
            else:
                conn.execute("SELECT 1").fetchone()
            return True
        except Exception as exc:
            logger.error("Database health check failed: %s", exc)
            return False

    def check_queue(self) -> bool:
        """Verify that the internal event processing queue is operational.

        Checks that the engine exists and the queue is not backed up
        beyond a safe threshold.  A queue that is near-full indicates
        the worker cannot keep up and events are being dropped.

        Returns:
            ``True`` if the queue is operational and not saturated.
        """
        if self._engine is None:
            return False

        queue = getattr(self._engine, "event_queue", None)
        if queue is None:
            return True

        fill_ratio = getattr(queue, "fill_ratio", None)
        if fill_ratio is not None:
            try:
                return fill_ratio() < 0.9
            except Exception:
                return True
        return True

    def check_worker(self) -> bool:
        """Verify that the background worker thread is running.

        Returns:
            ``True`` if the worker flag is set and the thread is alive.
        """
        if self._engine is None:
            return False

        running = getattr(self._engine, "_worker_running", False)
        thread = getattr(self._engine, "_worker_thread", None)
        if not running:
            return False
        if thread is not None and not thread.is_alive():
            return False
        return True

    # ------------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------------

    def check_all(self) -> dict[str, Any]:
        """Run all health checks and return a composite result.

        Returns:
            Dict with:
            - ``status``: ``"healthy"``, ``"degraded"``, or ``"unhealthy"``
            - ``database``: bool
            - ``queue``: bool
            - ``worker``: bool
            - ``degradation``: str (current degradation mode)
            - ``queue_depth``: int
            - ``uptime_seconds``: float
            - ``version``: str
        """
        db_ok = self.check_database()
        queue_ok = self.check_queue()
        worker_ok = self.check_worker()

        checks_passed = sum([db_ok, queue_ok, worker_ok])
        if checks_passed == 3:
            status = "healthy"
        elif checks_passed >= 1:
            status = "degraded"
        else:
            status = "unhealthy"

        queue_depth = 0
        if self._engine is not None:
            queue = getattr(self._engine, "event_queue", None)
            if queue is not None:
                size_fn = getattr(queue, "size", None)
                if size_fn is not None:
                    try:
                        queue_depth = size_fn()
                    except Exception:
                        pass

        degradation = "full"
        if self._engine is not None:
            mgr = getattr(self._engine, "degradation_manager", None)
            if mgr is not None:
                mode_fn = getattr(mgr, "current_mode", None)
                if mode_fn is not None:
                    try:
                        degradation = mode_fn().value
                    except Exception:
                        pass

        return {
            "status": status,
            "database": db_ok,
            "queue": queue_ok,
            "worker": worker_ok,
            "degradation": degradation,
            "queue_depth": queue_depth,
            "uptime_seconds": round(time.time() - self._start_time, 2),
            "version": "0.5.0",
        }
