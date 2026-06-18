"""Index statistics and observability.

Tracks routing efficiency, index size, average deltas, and
promotion/demotion counts for monitoring the health of the index.
"""

import logging
from typing import Any

import duckdb

logger = logging.getLogger(__name__)


class IndexStatistics:
    """Collects and computes statistics about the index and routing performance.

    Attributes:
        db: DuckDB connection for querying index and feedback tables.
        _total_routes: Total number of routing attempts.
        _cache_hits: Number of times routing returned a non-empty result
                      without falling back to full scan.
    """

    def __init__(self, db: duckdb.DuckDBPyConnection):
        self.db = db
        self._total_routes: int = 0
        self._cache_hits: int = 0

    def record_route(self, cache_hit: bool) -> None:
        """Record a routing event for statistics.

        Args:
            cache_hit: True if the index returned results without fallback.
        """
        self._total_routes += 1
        if cache_hit:
            self._cache_hits += 1

    def get_routing_efficiency(self) -> float:
        """Compute routing efficiency as the ratio of cache hits to total routes.

        Returns:
            Float between 0.0 and 1.0. Returns 0.0 if no routes recorded.
        """
        if self._total_routes == 0:
            return 0.0
        return round(self._cache_hits / self._total_routes, 4)

    def get_index_size(self) -> int:
        """Return the number of active theories in the working_theories table.

        Returns:
            Integer count of non-retired theories.
        """
        try:
            row = self.db.execute(
                "SELECT COUNT(*) FROM working_theories WHERE retired_at IS NULL"
            ).fetchone()
            return row[0] if row else 0
        except Exception:
            return 0

    def get_avg_delta(self) -> float:
        """Compute the average effective delta across all evidence links.

        Returns:
            Average delta as a float.
        """
        try:
            row = self.db.execute(
                "SELECT AVG(effective_delta) FROM evidence_links"
            ).fetchone()
            if row and row[0] is not None:
                return round(float(row[0]), 4)
            return 0.0
        except Exception:
            return 0.0

    def get_promotion_demotion_counts(self) -> dict[str, int]:
        """Return counts of promoted and demoted theories.

        Returns:
            Dictionary with keys 'promoted' and 'demoted'.
        """
        try:
            promoted = self.db.execute(
                "SELECT COUNT(*) FROM index_feedback WHERE promoted = TRUE"
            ).fetchone()
            demoted = self.db.execute(
                "SELECT COUNT(*) FROM index_feedback WHERE demoted = TRUE"
            ).fetchone()
            return {
                "promoted": promoted[0] if promoted else 0,
                "demoted": demoted[0] if demoted else 0,
            }
        except Exception:
            return {"promoted": 0, "demoted": 0}

    def get_full_report(self) -> dict[str, Any]:
        """Generate a comprehensive statistics report.

        Returns:
            Dictionary with all available statistics.
        """
        return {
            "routing_efficiency": self.get_routing_efficiency(),
            "total_routes": self._total_routes,
            "cache_hits": self._cache_hits,
            "index_size": self.get_index_size(),
            "avg_delta": self.get_avg_delta(),
            "promotion_demotion": self.get_promotion_demotion_counts(),
        }
