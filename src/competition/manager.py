"""Competition lifecycle manager.

Manages competitions between theories for a given phenomenon.
Theories compete by accumulating evidence, and the theory with the
highest quality score wins.
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import duckdb

logger = logging.getLogger(__name__)


class CompetitionManager:
    """Manages the lifecycle of theory competitions.

    A competition is created for a specific phenomenon with a set of
    competing theories. The competition runs until ended, at which point
    results are computed based on accumulated evidence.

    Attributes:
        db: DuckDB connection.
    """

    def __init__(self, db: duckdb.DuckDBPyConnection):
        self.db = db
        self._ensure_table()

    def _ensure_table(self) -> None:
        """Create the competitions table if it doesn't exist."""
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS competitions (
                competition_id UUID PRIMARY KEY,
                phenomenon TEXT NOT NULL,
                theory_ids TEXT NOT NULL,
                status VARCHAR(20) DEFAULT 'active',
                started_at TIMESTAMPTZ DEFAULT NOW(),
                ended_at TIMESTAMPTZ,
                winner_id UUID
            )
        """)

    def start_competition(
        self, phenomenon: str, theory_ids: list[str]
    ) -> str:
        """Start a new competition between theories for a phenomenon.

        Args:
            phenomenon: The phenomenon being investigated.
            theory_ids: List of theory UUIDs competing.

        Returns:
            The UUID of the new competition.
        """
        competition_id = str(uuid.uuid4())
        theory_ids_str = ",".join(theory_ids)

        self.db.execute(
            """
            INSERT INTO competitions
                (competition_id, phenomenon, theory_ids, status, started_at)
            VALUES (?, ?, ?, 'active', ?)
            """,
            [competition_id, phenomenon, theory_ids_str, datetime.now(timezone.utc)],
        )

        logger.info(
            "Started competition %s for '%s' with %d theories",
            competition_id[:8],
            phenomenon,
            len(theory_ids),
        )
        return competition_id

    def end_competition(self, competition_id: str) -> str | None:
        """End a competition and determine the winner.

        The winner is the theory with the highest support_log_odds.

        Args:
            competition_id: The UUID of the competition to end.

        Returns:
            The UUID of the winning theory, or None if competition not found.
        """
        try:
            uuid.UUID(competition_id)
        except (ValueError, AttributeError):
            logger.warning("Invalid competition_id: %s", str(competition_id)[:40])
            return None

        row = self.db.execute(
            "SELECT theory_ids, status FROM competitions WHERE competition_id = ?",
            [competition_id],
        ).fetchone()

        if row is None:
            logger.warning("Competition not found: %s", competition_id[:8])
            return None

        theory_ids_str, status = row

        if status == "ended":
            logger.info("Competition %s already ended", competition_id[:8])
            winner_row = self.db.execute(
                "SELECT winner_id FROM competitions WHERE competition_id = ?",
                [competition_id],
            ).fetchone()
            return str(winner_row[0]) if winner_row and winner_row[0] else None

        theory_ids = [tid.strip() for tid in theory_ids_str.split(",") if tid.strip()]

        # Determine winner: theory with highest support_log_odds
        winner_id = None
        best_support = float("-inf")

        for tid in theory_ids:
            try:
                uuid.UUID(tid)
            except (ValueError, AttributeError):
                continue

            result = self.db.execute(
                "SELECT support_log_odds FROM working_theories WHERE theory_id = ?",
                [tid],
            ).fetchone()

            if result and result[0] is not None and result[0] > best_support:
                best_support = result[0]
                winner_id = tid

        now = datetime.now(timezone.utc)
        self.db.execute(
            """
            UPDATE competitions
            SET status = 'ended', ended_at = ?, winner_id = ?
            WHERE competition_id = ?
            """,
            [now, winner_id, competition_id],
        )

        logger.info(
            "Ended competition %s: winner=%s (support=%.4f)",
            competition_id[:8],
            winner_id[:8] if winner_id else "none",
            best_support if winner_id else 0,
        )
        return winner_id

    def get_competition_results(self, competition_id: str) -> dict[str, Any]:
        """Get the results of a competition.

        Args:
            competition_id: The UUID of the competition.

        Returns:
            Dictionary with competition details and theory standings.
        """
        try:
            uuid.UUID(competition_id)
        except (ValueError, AttributeError):
            return {"error": "Invalid competition_id"}

        row = self.db.execute(
            """
            SELECT competition_id, phenomenon, theory_ids, status,
                   started_at, ended_at, winner_id
            FROM competitions WHERE competition_id = ?
            """,
            [competition_id],
        ).fetchone()

        if row is None:
            return {"error": "Competition not found"}

        theory_ids = [tid.strip() for tid in row[2].split(",") if tid.strip()]

        # Get theory standings
        standings: list[dict[str, Any]] = []
        for tid in theory_ids:
            try:
                uuid.UUID(tid)
            except (ValueError, AttributeError):
                continue

            theory_row = self.db.execute(
                """
                SELECT theory_id, statement, support_log_odds,
                       counter_log_odds, sample_size
                FROM working_theories WHERE theory_id = ?
                """,
                [tid],
            ).fetchone()

            if theory_row:
                standings.append({
                    "theory_id": str(theory_row[0]),
                    "statement": theory_row[1],
                    "support_log_odds": theory_row[2],
                    "counter_log_odds": theory_row[3],
                    "sample_size": theory_row[4],
                })

        # Sort by support_log_odds descending
        standings.sort(key=lambda x: x["support_log_odds"], reverse=True)

        return {
            "competition_id": str(row[0]),
            "phenomenon": row[1],
            "status": row[3],
            "started_at": str(row[4]),
            "ended_at": str(row[5]) if row[5] else None,
            "winner_id": str(row[6]) if row[6] else None,
            "standings": standings,
            "num_theories": len(standings),
        }
