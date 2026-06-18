"""Prometheus-style API metrics collector.

Tracks request-level metrics (count, latency, status codes) as well as
domain-specific counters (event ingestions, theory updates).  The
collected data can be exposed via a ``/metrics`` endpoint for scraping
by Prometheus or similar systems.

This is distinct from the ``src.observability.metrics_collector`` module
which focuses on *system* health metrics (belief stats, DB counts, …).
This module is focused on *API operation* metrics.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from typing import Any, Optional

logger = logging.getLogger(__name__)


class MetricsCollector:
    """Collects and exposes API-level metrics.

    All metrics are stored in memory and are reset when the process
    restarts.  For persistence, pair with an external metrics store.
    """

    def __init__(self, max_latencies_per_endpoint: int = 10000) -> None:
        # Per-endpoint counters
        self._request_counts: dict[str, int] = defaultdict(int)
        self._request_latencies: dict[str, list[float]] = defaultdict(list)
        self._status_counts: dict[str, dict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self._max_latencies = max_latencies_per_endpoint

        # Domain counters
        self._events_ingested: int = 0
        self._theory_updates: int = 0

        # Server start time for uptime calculation
        self._start_time: float = time.time()

    # ------------------------------------------------------------------
    # Recording methods
    # ------------------------------------------------------------------

    def record_request(
        self,
        endpoint: str,
        latency_ms: float,
        status_code: int,
    ) -> None:
        """Record an API request.

        Args:
            endpoint: Logical endpoint name (e.g. ``"POST /events"``).
            latency_ms: Request duration in milliseconds.
            status_code: HTTP status code returned.
        """
        self._request_counts[endpoint] += 1
        self._request_latencies[endpoint].append(latency_ms)
        # Trim to prevent unbounded growth
        if len(self._request_latencies[endpoint]) > self._max_latencies:
            self._request_latencies[endpoint] = self._request_latencies[endpoint][-self._max_latencies:]
        self._status_counts[endpoint][status_code] += 1

    def record_event_ingestion(self) -> None:
        """Increment the event ingestion counter."""
        self._events_ingested += 1

    def record_theory_update(self) -> None:
        """Increment the theory update counter."""
        self._theory_updates += 1

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def get_metrics(self) -> dict[str, Any]:
        """Return a full snapshot of collected metrics.

        Returns:
            Dict with ``uptime_seconds``, ``requests``, ``events_ingested``,
            and ``theory_updates``.
        """
        requests_summary: dict[str, Any] = {}
        for endpoint, count in self._request_counts.items():
            latencies = self._request_latencies.get(endpoint, [])
            requests_summary[endpoint] = {
                "count": count,
                "avg_latency_ms": round(
                    sum(latencies) / len(latencies), 2
                )
                if latencies
                else 0,
                "p95_latency_ms": round(
                    sorted(latencies)[int(len(latencies) * 0.95)]
                    if latencies
                    else 0,
                    2,
                ),
                "p99_latency_ms": round(
                    sorted(latencies)[int(len(latencies) * 0.99)]
                    if latencies
                    else 0,
                    2,
                ),
                "status_codes": dict(self._status_counts.get(endpoint, {})),
            }

        return {
            "uptime_seconds": round(time.time() - self._start_time, 2),
            "requests": requests_summary,
            "events_ingested": self._events_ingested,
            "theory_updates": self._theory_updates,
        }

    def reset(self) -> None:
        """Clear all collected metrics (useful for tests)."""
        self._request_counts.clear()
        self._request_latencies.clear()
        self._status_counts.clear()
        self._events_ingested = 0
        self._theory_updates = 0
        self._start_time = time.time()
