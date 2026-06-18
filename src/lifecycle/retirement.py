"""Theory retirement logic.

Provides retire/restore functionality for theories and maintains a retirement
log for audit purposes.
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import duckdb

logger = logging.getLogger(__name__)


class TheoryRetirement:
    """Manages theory retirement lifecycle and audit logging.

    Creates and maintains the theory_retirements table for tracking
    all retirement and restoration actions.

    Attributes:
        db: DuckDB connection.
    """

    def __init__(self, db: duckdb.DuckDBPyConnection):
        self.db = db
        self._ensure_columns()
        self._ensure_table()

    def _ensure_columns(self) -> None:
        """Add retired_at column to working_theories if it doesn't exist."""
        try:
            self.db.execute(
                "ALTER TABLE working_theories ADD COLUMN retired_at TIMESTAMPTZ"
            )
        except Exception:
            pass

    def _ensure_table(self) -> None:
        """Create the theory_retirements audit log table."""
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS theory_retirements (
                id INTEGER PRIMARY KEY,
                theory_id UUID NOT NULL,
                action VARCHAR(20) NOT NULL,
                reason TEXT,
                timestamp TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        # DuckDB doesn't auto-increment INTEGER PRIMARY KEY, so we use a sequence
        try:
            self.db.execute("CREATE SEQUENCE IF NOT EXISTS retirement_id_seq START 1")
        except Exception:
            pass

    def retire(self, theory_id: str, reason: str = "automated") -> bool:
        """Retire a theory and log the action.

        Args:
            theory_id: The UUID of the theory to retire.
            reason: Why the theory is being retired.

        Returns:
            True if the theory was retired successfully.
        """
        try:
            uuid.UUID(theory_id)
        except (ValueError, AttributeError):
            logger.warning("Invalid theory_id for retirement: %s", str(theory_id)[:40])
            return False

        # Check if theory exists and is not already retired
        row = self.db.execute(
            "SELECT theory_id FROM working_theories WHERE theory_id = ? AND retired_at IS NULL",
            [theory_id],
        ).fetchone()

        if row is None:
            logger.warning("Cannot retire: theory %s not found or already retired", theory_id[:8])
            return False

        now = datetime.now(timezone.utc)

        # Set retired_at
        self.db.execute(
            "UPDATE working_theories SET retired_at = ? WHERE theory_id = ?",
            [now, theory_id],
        )

        # Log the retirement
        self.db.execute(
            """
            INSERT INTO theory_retirements (id, theory_id, action, reason, timestamp)
            VALUES (nextval('retirement_id_seq'), ?, 'retire', ?, ?)
            """,
            [theory_id, reason, now],
        )

        logger.info("Retired theory %s: %s", theory_id[:8], reason)
        return True

    def restore(self, theory_id: str) -> bool:
        """Restore a retired theory to active status.

        Args:
            theory_id: The UUID of the theory to restore.

        Returns:
            True if the theory was restored successfully.
        """
        try:
            uuid.UUID(theory_id)
        except (ValueError, AttributeError):
            logger.warning("Invalid theory_id for restore: %s", str(theory_id)[:40])
            return False

        # Check if theory exists and is currently retired
        row = self.db.execute(
            "SELECT theory_id FROM working_theories WHERE theory_id = ? AND retired_at IS NOT NULL",
            [theory_id],
        ).fetchone()

        if row is None:
            logger.warning("Cannot restore: theory %s not found or not retired", theory_id[:8])
            return False

        now = datetime.now(timezone.utc)

        # Clear retired_at
        self.db.execute(
            "UPDATE working_theories SET retired_at = NULL WHERE theory_id = ?",
            [theory_id],
        )

        # Log the restoration
        self.db.execute(
            """
            INSERT INTO theory_retirements (id, theory_id, action, reason, timestamp)
            VALUES (nextval('retirement_id_seq'), ?, 'restore', 'manual restore', ?)
            """,
            [theory_id, now],
        )

        logger.info("Restored theory %s", theory_id[:8])
        return True

    def get_retirement_log(self) -> list[dict[str, Any]]:
        """Get the full retirement audit log.

        Returns:
            List of retirement log entries, most recent first.
        """
        rows = self.db.execute(
            """
            SELECT id, theory_id, action, reason, timestamp
            FROM theory_retirements
            ORDER BY timestamp DESC, id DESC
            """
        ).fetchall()

        return [
            {
                "id": row[0],
                "theory_id": str(row[1]),
                "action": row[2],
                "reason": row[3],
                "timestamp": str(row[4]),
            }
            for row in rows
        ]

    def is_retired(self, theory_id: str) -> bool:
        """Check if a theory is currently retired.

        Args:
            theory_id: The UUID of the theory.

        Returns:
            True if the theory is retired.
        """
        try:
            uuid.UUID(theory_id)
        except (ValueError, AttributeError):
            return False

        row = self.db.execute(
            "SELECT retired_at FROM working_theories WHERE theory_id = ?",
            [theory_id],
        ).fetchone()

        if row is None:
            return False
        return row[0] is not None
