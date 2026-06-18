"""Metrics collector - tracks system health and belief dynamics."""

import logging
import time
from collections import defaultdict
from typing import Any

import duckdb

logger = logging.getLogger(__name__)


class MetricsCollector:
    """Collects and exposes system health metrics."""

    def __init__(self, db: duckdb.DuckDBPyConnection):
        self.db = db
        self._op_counts: dict[str, int] = defaultdict(int)
        self._op_latencies: dict[str, list[float]] = defaultdict(list)
        self._delta_distribution: list[float] = []

    def record_operation(self, operation: str, latency_ms: float) -> None:
        """Record an operation's latency."""
        self._op_counts[operation] += 1
        self._op_latencies[operation].append(latency_ms)

    def record_delta(self, delta: float, evidence_type: str) -> None:
        """Record a delta application."""
        self._delta_distribution.append(delta)

    def get_summary(self) -> dict[str, Any]:
        """Return a summary of all collected metrics."""
        op_summary = {}
        for op, count in self._op_counts.items():
            latencies = self._op_latencies[op]
            op_summary[op] = {
                "count": count,
                "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0,
                "max_latency_ms": round(max(latencies), 2) if latencies else 0,
                "min_latency_ms": round(min(latencies), 2) if latencies else 0,
            }

        # Query DB-level metrics
        event_count = self.db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        theory_count = self.db.execute("SELECT COUNT(*) FROM working_theories").fetchone()[0]
        evidence_count = self.db.execute("SELECT COUNT(*) FROM evidence_links").fetchone()[0]

        # Belief distribution
        belief_stats = self.db.execute(
            """
            SELECT
                AVG(support_log_odds) as avg_support,
                MIN(support_log_odds) as min_support,
                MAX(support_log_odds) as max_support,
                AVG(counter_log_odds) as avg_counter,
                AVG(sample_size) as avg_sample_size,
                SUM(sample_size) as total_evidence
            FROM working_theories
            """
        ).fetchone()

        return {
            "operations": op_summary,
            "database": {
                "event_count": event_count,
                "theory_count": theory_count,
                "evidence_count": evidence_count,
            },
            "belief_stats": {
                "avg_support_log_odds": round(belief_stats[0] or 0, 4),
                "min_support_log_odds": round(belief_stats[1] or 0, 4),
                "max_support_log_odds": round(belief_stats[2] or 0, 4),
                "avg_counter_log_odds": round(belief_stats[3] or 0, 4),
                "avg_sample_size": round(belief_stats[4] or 0, 2),
                "total_evidence": belief_stats[5] or 0,
            },
            "delta_distribution": {
                "count": len(self._delta_distribution),
                "avg": round(sum(self._delta_distribution) / len(self._delta_distribution), 4)
                    if self._delta_distribution else 0,
                "min": round(min(self._delta_distribution), 4)
                    if self._delta_distribution else 0,
                "max": round(max(self._delta_distribution), 4)
                    if self._delta_distribution else 0,
            },
        }
