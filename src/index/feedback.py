"""Index feedback loop.

Tracks the effectiveness of theories in the routing index and promotes
high-performing theories while demoting low-performing ones.
"""

import logging
from typing import Any

import duckdb

logger = logging.getLogger(__name__)


class IndexFeedback:
    """Manages feedback-driven promotion and demotion of theories in the index.

    Promotion criteria:
        - avg_delta > 0.1
        - access_count > 10

    Demotion criteria:
        - avg_delta < 0.01
        - access_count > 50

    Attributes:
        db: DuckDB connection for persisting feedback state.
        _deltas: In-memory accumulator of deltas per theory.
        _access_counts: In-memory counter of accesses per theory.
    """

    def __init__(self, db: duckdb.DuckDBPyConnection, max_deltas_per_theory: int = 1000):
        self.db = db
        self._max_deltas = max_deltas_per_theory
        self._deltas: dict[str, list[float]] = {}
        self._access_counts: dict[str, int] = {}
        self._ensure_table()
        self._load_state()

    def _add_delta(self, theory_id: str, delta: float) -> None:
        """Add a delta sample, trimming oldest if over limit."""
        if theory_id not in self._deltas:
            self._deltas[theory_id] = []
        self._deltas[theory_id].append(delta)
        # Trim to prevent unbounded growth
        if len(self._deltas[theory_id]) > self._max_deltas:
            self._deltas[theory_id] = self._deltas[theory_id][-self._max_deltas:]

    def _ensure_table(self) -> None:
        """Create the index_feedback table if it doesn't exist."""
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS index_feedback (
                theory_id UUID PRIMARY KEY,
                total_delta FLOAT DEFAULT 0,
                access_count INTEGER DEFAULT 0,
                promoted BOOLEAN DEFAULT FALSE,
                demoted BOOLEAN DEFAULT FALSE
            )
        """)

    def _load_state(self) -> None:
        """Load existing feedback state from the database."""
        rows = self.db.execute(
            "SELECT theory_id, total_delta, access_count, promoted, demoted "
            "FROM index_feedback"
        ).fetchall()
        for row in rows:
            tid = str(row[0])
            self._deltas[tid] = [row[1]] if row[1] else []
            self._access_counts[tid] = row[2]

    def update_index_feedback(self, theory_id: str, effective_delta: float) -> None:
        """Record a delta observation for a theory.

        Args:
            theory_id: The UUID of the theory.
            effective_delta: The delta that was applied.
        """
        self._add_delta(theory_id, effective_delta)
        self._access_counts[theory_id] = self._access_counts.get(theory_id, 0) + 1

        total = sum(self._deltas[theory_id])
        count = self._access_counts[theory_id]

        self.db.execute(
            """
            INSERT INTO index_feedback
                (theory_id, total_delta, access_count, promoted, demoted)
            VALUES (?, ?, ?, FALSE, FALSE)
            ON CONFLICT (theory_id) DO UPDATE SET
                total_delta = excluded.total_delta,
                access_count = excluded.access_count
            """,
            [theory_id, total, count],
        )

        logger.debug(
            "Feedback updated: theory=%s delta=%.4f count=%d",
            theory_id[:8],
            effective_delta,
            count,
        )

    def promote_theory(self, theory_id: str) -> bool:
        """Mark a theory as promoted in the index.

        Args:
            theory_id: The UUID of the theory.

        Returns:
            True if the theory was promoted, False if not found.
        """
        if theory_id not in self._deltas:
            return False

        self.db.execute(
            "UPDATE index_feedback SET promoted = TRUE WHERE theory_id = ?",
            [theory_id],
        )
        logger.info("Promoted theory: %s", theory_id[:8])
        return True

    def demote_theory(self, theory_id: str) -> bool:
        """Mark a theory as demoted in the index.

        Args:
            theory_id: The UUID of the theory.

        Returns:
            True if the theory was demoted, False if not found.
        """
        if theory_id not in self._deltas:
            return False

        self.db.execute(
            "UPDATE index_feedback SET demoted = TRUE WHERE theory_id = ?",
            [theory_id],
        )
        logger.info("Demoted theory: %s", theory_id[:8])
        return True

    def rebalance_index(self) -> dict[str, list[str]]:
        """Evaluate all theories and promote/demote based on performance.

        Promotion: avg_delta > 0.1 AND access_count > 10
        Demotion: avg_delta < 0.01 AND access_count > 50

        Returns:
            Dictionary with 'promoted' and 'demoted' lists of theory_ids.
        """
        promoted: list[str] = []
        demoted: list[str] = []

        for theory_id in list(self._deltas.keys()):
            deltas = self._deltas[theory_id]
            access_count = self._access_counts.get(theory_id, 0)

            if not deltas:
                continue

            avg_delta = sum(abs(d) for d in deltas) / len(deltas)

            if avg_delta > 0.1 and access_count > 10:
                if self.promote_theory(theory_id):
                    promoted.append(theory_id)
            elif avg_delta < 0.01 and access_count > 50:
                if self.demote_theory(theory_id):
                    demoted.append(theory_id)

        logger.info(
            "Rebalanced index: %d promoted, %d demoted",
            len(promoted),
            len(demoted),
        )
        return {"promoted": promoted, "demoted": demoted}

    def get_avg_delta(self, theory_id: str) -> float:
        """Get the average absolute delta for a theory.

        Args:
            theory_id: The UUID of the theory.

        Returns:
            Average absolute delta, or 0.0 if no data.
        """
        deltas = self._deltas.get(theory_id, [])
        if not deltas:
            return 0.0
        return sum(abs(d) for d in deltas) / len(deltas)

    def get_access_count(self, theory_id: str) -> int:
        """Get the access count for a theory.

        Args:
            theory_id: The UUID of the theory.

        Returns:
            Number of times the theory was accessed.
        """
        return self._access_counts.get(theory_id, 0)
