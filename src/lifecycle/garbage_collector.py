"""Nightly garbage collection job.

Identifies and retires stale theories that have low confidence,
insufficient evidence, and have exceeded their useful lifespan.
"""

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import duckdb

logger = logging.getLogger(__name__)


class GarbageCollector:
    """Identifies and retires stale theories from the working_theories table.

    A theory is considered stale if ALL of the following are true:
        - sample_size >= min_sample_size (has enough data to evaluate)
        - age >= max_age_days (has been around long enough)
        - confidence <= max_confidence (has low confidence)

    Stale theories are soft-deleted with a retired_at timestamp.

    When a theory is retired, the optional on_retire callback is invoked
    with the theory_id so that the caller (e.g., IndexManager) can update
    its in-memory retired set in lockstep.

    Attributes:
        db: DuckDB connection.
        _on_retire: Optional callback fired after each successful retire.
    """

    def __init__(self, db: duckdb.DuckDBPyConnection, on_retire: Callable[[str], None] | None = None):
        self.db = db
        self._on_retire = on_retire
        self._ensure_columns()

    def _ensure_columns(self) -> None:
        """Add retired_at column if it doesn't exist (DuckDB doesn't support
        ALTER TABLE ADD COLUMN IF NOT EXISTS, so we use try/except)."""
        try:
            self.db.execute(
                "ALTER TABLE working_theories ADD COLUMN retired_at TIMESTAMPTZ"
            )
        except Exception:
            pass  # Column already exists

    def _compute_confidence(self, support_log_odds: float, counter_log_odds: float) -> float:
        """Compute confidence from log-odds.

        Confidence is the normalized belief: support / (support + counter),
        converted from log-odds space.

        Args:
            support_log_odds: Accumulated supporting evidence in log-odds.
            counter_log_odds: Accumulating counter evidence in log-odds.

        Returns:
            Confidence value between 0.0 and 1.0.
        """
        # Convert log-odds to probability-like confidence
        support = max(0.0, support_log_odds)
        counter = max(0.0, counter_log_odds)
        total = support + counter
        if total == 0:
            return 0.0
        return support / total

    def identify_stale_theories(
        self,
        min_sample_size: int = 5,
        max_age_days: int = 30,
        max_confidence: float = 0.3,
    ) -> list[str]:
        """Identify theories that are candidates for retirement.

        Args:
            min_sample_size: Minimum evidence count to consider.
            max_age_days: Maximum age in days before a theory is stale.
            max_confidence: Maximum confidence threshold for staleness.

        Returns:
            List of theory_ids that are stale.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)

        try:
            rows = self.db.execute(
                """
                SELECT theory_id, support_log_odds, counter_log_odds,
                       sample_size, created_at
                FROM working_theories
                WHERE retired_at IS NULL
                  AND sample_size >= ?
                """,
                [min_sample_size],
            ).fetchall()
        except Exception:
            # Schema without retired_at column — query without filter
            try:
                rows = self.db.execute(
                    """
                    SELECT theory_id, support_log_odds, counter_log_odds,
                           sample_size, created_at
                    FROM working_theories
                    WHERE sample_size >= ?
                    """,
                    [min_sample_size],
                ).fetchall()
            except Exception:
                return []

        stale: list[str] = []
        for row in rows:
            theory_id = str(row[0])
            support_lo = row[1] or 0.0
            counter_lo = row[2] or 0.0
            sample_size = row[3]
            created_at = row[4]

            # Check age
            if isinstance(created_at, str):
                try:
                    created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                except ValueError:
                    continue

            if created_at > cutoff:
                continue

            # Check confidence
            confidence = self._compute_confidence(support_lo, counter_lo)
            if confidence <= max_confidence:
                stale.append(theory_id)

        logger.info(
            "Identified %d stale theories (min_samples=%d, max_age=%dd, max_conf=%.2f)",
            len(stale),
            min_sample_size,
            max_age_days,
            max_confidence,
        )
        return stale

    def retire_theory(self, theory_id: str) -> bool:
        """Soft-delete a theory by setting retired_at timestamp.

        Args:
            theory_id: The UUID of the theory to retire.

        Returns:
            True if the theory was retired, False if not found.
        """
        try:
            uuid.UUID(theory_id)
        except (ValueError, AttributeError):
            logger.warning("Invalid theory_id: %s", str(theory_id)[:40])
            return False

        row = self.db.execute(
            "SELECT theory_id FROM working_theories WHERE theory_id = ? AND retired_at IS NULL",
            [theory_id],
        ).fetchone()

        if row is None:
            logger.warning("Theory %s not found or already retired", theory_id[:8])
            return False

        now = datetime.now(timezone.utc)
        self.db.execute(
            "UPDATE working_theories SET retired_at = ? WHERE theory_id = ?",
            [now, theory_id],
        )
        logger.info("Retired theory: %s at %s", theory_id[:8], now.isoformat())
        if self._on_retire is not None:
            self._on_retire(theory_id)
        return True

    def run_garbage_collector(
        self,
        min_sample_size: int = 5,
        max_age_days: int = 30,
        max_confidence: float = 0.3,
    ) -> int:
        """Run the full garbage collection cycle.

        Identifies stale theories and retires them.

        Args:
            min_sample_size: Minimum evidence count to consider.
            max_age_days: Maximum age in days.
            max_confidence: Maximum confidence threshold.

        Returns:
            Number of theories retired.
        """
        stale = self.identify_stale_theories(
            min_sample_size=min_sample_size,
            max_age_days=max_age_days,
            max_confidence=max_confidence,
        )

        retired_count = 0
        for theory_id in stale:
            if self.retire_theory(theory_id):
                retired_count += 1

        logger.info(
            "Garbage collection complete: %d theories retired", retired_count
        )
        return retired_count
