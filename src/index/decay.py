"""Tier 1 index decay mechanism.

Uses event-count-based decay: each call to apply_index_decay increments
a global event counter. The decay for each theory is:

    weight *= exp(-decay_rate * events_since_last_access)

where events_since_last_access = current_event_counter - last_access_counter.

This is more appropriate than wall-clock time for high-throughput scenarios
where theories may be accessed every event.
"""

import logging
import math
from typing import Any

import duckdb

logger = logging.getLogger(__name__)


class IndexDecay:
    """Manages decay and pruning of the Tier 1 routing index."""

    def __init__(
        self,
        db: duckdb.DuckDBPyConnection,
        index_path: str | None = None,
    ):
        self.db = db
        self.index_path = index_path
        self._weights: dict[str, float] = {}
        self._last_access_counter: dict[str, int] = {}
        self._event_counter: int = 0
        self._ensure_table()
        self._load_state()
        # Prime the counter so first apply_index_decay produces real decay
        self._event_counter = 1

    def _ensure_table(self) -> None:
        """Create the index_weights table if it doesn't exist."""
        try:
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS index_weights (
                    theory_id UUID PRIMARY KEY,
                    weight FLOAT DEFAULT 1.0,
                    last_access_counter INTEGER DEFAULT 0
                )
            """)
        except Exception:
            pass  # Table may already exist with different schema

        # Ensure the column exists (migration from old schema)
        try:
            self.db.execute(
                "ALTER TABLE index_weights ADD COLUMN last_access_counter INTEGER DEFAULT 0"
            )
        except Exception:
            pass  # Column already exists

    def _load_state(self) -> None:
        """Load existing weights from the database."""
        try:
            rows = self.db.execute(
                "SELECT theory_id, weight, last_access_counter FROM index_weights"
            ).fetchall()
            for row in rows:
                self._weights[str(row[0])] = row[1]
                self._last_access_counter[str(row[0])] = row[2]
        except Exception:
            # Old schema with 'last_access' as DOUBLE — migrate
            try:
                rows = self.db.execute(
                    "SELECT theory_id, weight, last_access FROM index_weights"
                ).fetchall()
                for row in rows:
                    self._weights[str(row[0])] = row[1]
                    # Convert old timestamp to counter (0)
                    self._last_access_counter[str(row[0])] = 0
                # Migrate schema
                try:
                    self.db.execute(
                        "ALTER TABLE index_weights ADD COLUMN last_access_counter INTEGER DEFAULT 0"
                    )
                except Exception:
                    pass  # Column already exists — idempotent migration
            except Exception:
                pass  # Table doesn't exist yet — first run

    def register(self, theory_id: str, initial_weight: float = 1.0) -> None:
        """Register a theory in the decay tracker."""
        if theory_id not in self._weights:
            self._weights[theory_id] = initial_weight
            # Set access counter to 0 so first apply_index_decay produces real decay
            self._last_access_counter[theory_id] = 0
            self._event_counter = max(self._event_counter, 1)
            self.db.execute(
                """
                INSERT INTO index_weights (theory_id, weight, last_access_counter)
                VALUES (?, ?, ?)
                ON CONFLICT (theory_id) DO UPDATE SET
                    weight = excluded.weight,
                    last_access_counter = excluded.last_access_counter
                """,
                [theory_id, initial_weight, 0],
            )

    def record_access(self, theory_id: str) -> None:
        """Record that a theory was accessed (resets decay counter)."""
        if theory_id in self._last_access_counter:
            self._last_access_counter[theory_id] = self._event_counter
            try:
                self.db.execute(
                    "UPDATE index_weights SET last_access_counter = ? WHERE theory_id = ?",
                    [self._event_counter, theory_id],
                )
            except Exception:
                pass

    def apply_index_decay(self, decay_rate: float = 0.01) -> dict[str, float]:
        """Apply exponential decay based on events since last access.

        The decay formula is:
            weight *= exp(-decay_rate * events_since_last_access)

        Args:
            decay_rate: Controls how fast weights decay per event of inactivity.

        Returns:
            Dictionary mapping theory_id -> new weight after decay.
        """
        results: dict[str, float] = {}

        for theory_id in list(self._weights.keys()):
            events_since = self._event_counter - self._last_access_counter.get(theory_id, self._event_counter)
            decay_factor = math.exp(-decay_rate * events_since)
            new_weight = self._weights[theory_id] * decay_factor
            self._weights[theory_id] = new_weight
            results[theory_id] = new_weight

        # Increment counter AFTER computing decay so that record_access()
        # at the current counter means events_since=0 on next decay
        self._event_counter += 1

        # Persist to DB
        for theory_id, weight in results.items():
            try:
                self.db.execute(
                    "UPDATE index_weights SET weight = ? WHERE theory_id = ?",
                    [weight, theory_id],
                )
            except Exception:
                pass

        logger.debug(
            "Applied index decay: counter=%d, decay_rate=%s, %d entries updated",
            self._event_counter, decay_rate, len(results),
        )
        return results

    def prune_stale_entries(self, threshold: float = 0.1) -> list[str]:
        """Remove entries whose weight has decayed below the threshold."""
        pruned: list[str] = []

        for theory_id in list(self._weights.keys()):
            if self._weights[theory_id] < threshold:
                pruned.append(theory_id)
                del self._weights[theory_id]
                self._last_access_counter.pop(theory_id, None)
                try:
                    self.db.execute(
                        "DELETE FROM index_weights WHERE theory_id = ?",
                        [theory_id],
                    )
                except Exception:
                    pass

        if pruned:
            logger.info("Pruned %d stale entries (threshold=%.4f)", len(pruned), threshold)

        return pruned

    def get_weight(self, theory_id: str) -> float:
        """Get the current weight of a theory in the index."""
        return self._weights.get(theory_id, 0.0)

    def get_all_weights(self) -> dict[str, float]:
        """Return a copy of all tracked weights."""
        return dict(self._weights)
