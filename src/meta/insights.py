"""Meta-learning and population analysis.

Analyzes the theory population, learns from competition outcomes,
and creates reusable templates from winning theories.
"""

import logging
import uuid
from typing import Any

import duckdb

logger = logging.getLogger(__name__)


class MetaLearner:
    """Performs meta-level analysis on the theory population.

    Capabilities:
        - Analyze the theory population for a phenomenon
        - Extract lessons from competition outcomes
        - Create reusable templates from winning theories

    Attributes:
        db: DuckDB connection.
    """

    def __init__(self, db: duckdb.DuckDBPyConnection):
        self.db = db
        self._ensure_table()

    def _ensure_table(self) -> None:
        """Create the meta_templates table if it doesn't exist."""
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS meta_templates (
                template_id UUID PRIMARY KEY,
                source_theory_id UUID,
                phenomenon TEXT,
                template_statement TEXT,
                avg_quality FLOAT,
                times_used INTEGER DEFAULT 0,
                created_at TIMESTAMPTZ DEFAULT NOW()
            )
        """)

    def analyze_theory_population(
        self, phenomenon: str
    ) -> dict[str, Any]:
        """Analyze all theories related to a given phenomenon.

        Args:
            phenomenon: The phenomenon to analyze.

        Returns:
            Dictionary with population statistics:
            - total_theories: Number of theories
            - avg_support, avg_counter, avg_sample_size
            - top_theory: Highest-support theory
            - bottom_theory: Lowest-support theory
        """
        rows = self.db.execute(
            """
            SELECT theory_id, statement, support_log_odds,
                   counter_log_odds, sample_size
            FROM working_theories
            WHERE retired_at IS NULL
            """
        ).fetchall()

        if not rows:
            return {
                "phenomenon": phenomenon,
                "total_theories": 0,
                "avg_support": 0.0,
                "avg_counter": 0.0,
                "avg_sample_size": 0.0,
                "top_theory": None,
                "bottom_theory": None,
            }

        theories: list[dict[str, Any]] = []
        for row in rows:
            theories.append({
                "theory_id": str(row[0]),
                "statement": row[1],
                "support_log_odds": row[2] or 0.0,
                "counter_log_odds": row[3] or 0.0,
                "sample_size": row[4] or 0,
            })

        # Filter to theories that mention the phenomenon
        relevant = [
            t for t in theories
            if phenomenon.lower() in t["statement"].lower()
        ]

        # If no direct matches, use all theories
        if not relevant:
            relevant = theories

        avg_support = round(
            sum(t["support_log_odds"] for t in relevant) / len(relevant), 4
        )
        avg_counter = round(
            sum(t["counter_log_odds"] for t in relevant) / len(relevant), 4
        )
        avg_sample_size = round(
            sum(t["sample_size"] for t in relevant) / len(relevant), 2
        )

        top_theory = max(relevant, key=lambda t: t["support_log_odds"])
        bottom_theory = min(relevant, key=lambda t: t["support_log_odds"])

        return {
            "phenomenon": phenomenon,
            "total_theories": len(relevant),
            "avg_support": avg_support,
            "avg_counter": avg_counter,
            "avg_sample_size": avg_sample_size,
            "top_theory": {
                "theory_id": top_theory["theory_id"],
                "statement": top_theory["statement"][:80],
                "support_log_odds": top_theory["support_log_odds"],
            },
            "bottom_theory": {
                "theory_id": bottom_theory["theory_id"],
                "statement": bottom_theory["statement"][:80],
                "support_log_odds": bottom_theory["support_log_odds"],
            },
        }

    def learn_from_competitions(self, competition_id: str) -> list[dict[str, Any]]:
        """Extract lessons from a completed competition.

        Args:
            competition_id: UUID of the competition.

        Returns:
            List of lesson dictionaries with theory_id, statement,
            and performance metrics.
        """
        try:
            uuid.UUID(competition_id)
        except (ValueError, AttributeError):
            return []

        comp_row = self.db.execute(
            """
            SELECT theory_ids, winner_id, phenomenon
            FROM competitions WHERE competition_id = ?
            """,
            [competition_id],
        ).fetchone()

        if comp_row is None:
            return []

        theory_ids_str, winner_id, phenomenon = comp_row
        theory_ids = [tid.strip() for tid in theory_ids_str.split(",") if tid.strip()]

        lessons: list[dict[str, Any]] = []
        for tid in theory_ids:
            try:
                uuid.UUID(tid)
            except (ValueError, AttributeError):
                continue

            row = self.db.execute(
                """
                SELECT theory_id, statement, support_log_odds,
                       counter_log_odds, sample_size
                FROM working_theories WHERE theory_id = ?
                """,
                [tid],
            ).fetchone()

            if row:
                is_winner = str(row[0]) == str(winner_id)
                lessons.append({
                    "theory_id": str(row[0]),
                    "statement": row[1],
                    "support_log_odds": row[2],
                    "counter_log_odds": row[3],
                    "sample_size": row[4],
                    "is_winner": is_winner,
                    "phenomenon": phenomenon,
                })

        logger.info(
            "Learned %d lessons from competition %s",
            len(lessons),
            competition_id[:8],
        )
        return lessons

    def create_template(self, winning_theory_id: str) -> str:
        """Create a reusable template from a winning theory.

        The template generalizes the theory statement for reuse
        in future competitions.

        Args:
            winning_theory_id: UUID of the winning theory.

        Returns:
            UUID of the created template.
        """
        try:
            uuid.UUID(winning_theory_id)
        except (ValueError, AttributeError):
            raise ValueError(f"Invalid theory_id: {winning_theory_id}")

        row = self.db.execute(
            """
            SELECT statement, belief_scope, support_log_odds,
                   counter_log_odds, sample_size
            FROM working_theories WHERE theory_id = ?
            """,
            [winning_theory_id],
        ).fetchone()

        if row is None:
            raise ValueError(f"Theory not found: {winning_theory_id}")

        statement, scope, support_lo, counter_lo, sample_size = row

        # Generalize the statement into a template
        template_statement = f"[TEMPLATE from {winning_theory_id[:8]}] {statement}"

        template_id = str(uuid.uuid4())
        self.db.execute(
            """
            INSERT INTO meta_templates
                (template_id, source_theory_id, phenomenon,
                 template_statement, avg_quality)
            VALUES (?, ?, ?, ?, ?)
            """,
            [template_id, winning_theory_id, scope,
             template_statement, support_lo or 0.0],
        )

        logger.info(
            "Created template %s from winning theory %s",
            template_id[:8],
            winning_theory_id[:8],
        )
        return template_id
