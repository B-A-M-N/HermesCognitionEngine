"""Theory forking.

Supports creating modified copies of existing theories (forking) and
comparing two theories to understand their differences.
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import duckdb

logger = logging.getLogger(__name__)


class TheoryFork:
    """Manages theory forking and comparison operations.

    A fork creates a new theory that inherits from a parent but includes
    specified modifications. The fork history is recorded in the
    theory_forks table.

    Attributes:
        db: DuckDB connection.
    """

    def __init__(self, db: duckdb.DuckDBPyConnection):
        self.db = db
        self._ensure_table()

    def _ensure_table(self) -> None:
        """Create the theory_forks table if it doesn't exist."""
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS theory_forks (
                fork_id UUID PRIMARY KEY,
                parent_id UUID NOT NULL,
                child_id UUID NOT NULL,
                modification TEXT,
                created_at TIMESTAMPTZ DEFAULT NOW()
            )
        """)

    def fork_theory(self, parent_id: str, modification: str) -> str:
        """Create a fork (modified copy) of an existing theory.

        The new theory inherits the parent's scope, log-odds, and sample_size,
        but gets a new ID and a modified statement.

        Args:
            parent_id: The UUID of the theory to fork.
            modification: Description of the modification (also appended
                          to the statement).

        Returns:
            The UUID of the new forked theory.
        """
        try:
            uuid.UUID(parent_id)
        except (ValueError, AttributeError):
            raise ValueError(f"Invalid parent_id: {parent_id}")

        # Get the parent theory
        row = self.db.execute(
            """
            SELECT statement, belief_scope, support_log_odds,
                   counter_log_odds, sample_size, derivation_version
            FROM working_theories WHERE theory_id = ?
            """,
            [parent_id],
        ).fetchone()

        if row is None:
            raise ValueError(f"Theory not found: {parent_id}")

        statement, scope, support_lo, counter_lo, sample_size, deriv_version = row

        # Create the forked theory
        child_id = str(uuid.uuid4())
        forked_statement = f"{statement} [FORK: {modification}]"

        now = datetime.now(timezone.utc)
        self.db.execute(
            """
            INSERT INTO working_theories
                (theory_id, statement, belief_scope, support_log_odds,
                 counter_log_odds, sample_size, derivation_version,
                 parent_theory_id, version, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 2, ?)
            """,
            [child_id, forked_statement, scope, support_lo, counter_lo,
             sample_size, deriv_version, parent_id, now],
        )

        # Record the fork
        fork_id = str(uuid.uuid4())
        self.db.execute(
            """
            INSERT INTO theory_forks
                (fork_id, parent_id, child_id, modification, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            [fork_id, parent_id, child_id, modification, now],
        )

        logger.info(
            "Forked theory: parent=%s child=%s modification=%s",
            parent_id[:8],
            child_id[:8],
            modification[:60],
        )
        return child_id

    def compare_theories(
        self, theory_id_a: str, theory_id_b: str
    ) -> dict[str, Any]:
        """Compare two theories and return their differences.

        Args:
            theory_id_a: UUID of the first theory.
            theory_id_b: UUID of the second theory.

        Returns:
            Dictionary with comparison results including delta values
            for support, counter, and sample_size.
        """
        def fetch_theory(tid: str) -> dict[str, Any] | None:
            row = self.db.execute(
                """
                SELECT theory_id, statement, belief_scope, support_log_odds,
                       counter_log_odds, sample_size, derivation_version
                FROM working_theories WHERE theory_id = ?
                """,
                [tid],
            ).fetchone()
            if row is None:
                return None
            return {
                "theory_id": str(row[0]),
                "statement": row[1],
                "belief_scope": row[2],
                "support_log_odds": row[3],
                "counter_log_odds": row[4],
                "sample_size": row[5],
                "derivation_version": row[6],
            }

        theory_a = fetch_theory(theory_id_a)
        theory_b = fetch_theory(theory_id_b)

        if theory_a is None or theory_b is None:
            return {
                "error": "One or both theories not found",
                "theory_a_exists": theory_a is not None,
                "theory_b_exists": theory_b is not None,
            }

        same_scope = theory_a["belief_scope"] == theory_b["belief_scope"]

        return {
            "theory_a": theory_a,
            "theory_b": theory_b,
            "same_scope": same_scope,
            "support_delta": round(
                theory_a["support_log_odds"] - theory_b["support_log_odds"], 4
            ),
            "counter_delta": round(
                theory_a["counter_log_odds"] - theory_b["counter_log_odds"], 4
            ),
            "sample_size_delta": (
                theory_a["sample_size"] - theory_b["sample_size"]
            ),
            "version_delta": (
                theory_a["derivation_version"] - theory_b["derivation_version"]
            ),
        }
