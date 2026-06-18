"""Theory quality ranking.

Ranks theories by a composite quality score based on their evidence
strength, sample size, and belief consistency.
"""

import logging
import math
import uuid
from typing import Any

import duckdb

logger = logging.getLogger(__name__)


class QualityRanker:
    """Ranks theories by quality and promotes/demotes based on thresholds.

    Quality score is a composite of:
        - Evidence strength: support_log_odds / (1 + counter_log_odds)
        - Sample size factor: log(1 + sample_size) / log(101)
        - Consistency: 1.0 - |support - counter| / (support + counter + 1)

    The final score is normalized to [0, 1].

    Attributes:
        db: DuckDB connection.
    """

    def __init__(self, db: duckdb.DuckDBPyConnection):
        self.db = db

    def calculate_theory_quality(self, theory_id: str) -> float:
        """Calculate the quality score for a theory.

        Args:
            theory_id: UUID of the theory.

        Returns:
            Quality score between 0.0 and 1.0.
        """
        try:
            uuid.UUID(theory_id)
        except (ValueError, AttributeError):
            return 0.0

        row = self.db.execute(
            """
            SELECT support_log_odds, counter_log_odds, sample_size
            FROM working_theories WHERE theory_id = ?
            """,
            [theory_id],
        ).fetchone()

        if row is None:
            return 0.0

        support_lo = max(0.0, row[0] or 0.0)
        counter_lo = max(0.0, row[1] or 0.0)
        sample_size = row[2] or 0

        # Evidence strength: how much support vs counter
        total_evidence = support_lo + counter_lo
        if total_evidence > 0:
            evidence_strength = support_lo / total_evidence
        else:
            evidence_strength = 0.5  # neutral

        # Sample size factor: more evidence = more reliable
        sample_factor = math.log(1 + sample_size) / math.log(101)  # max ~1.0 at 100 samples
        sample_factor = min(1.0, sample_factor)

        # Consistency: how consistent the evidence is
        if total_evidence > 0:
            consistency = 1.0 - abs(support_lo - counter_lo) / total_evidence
        else:
            consistency = 0.5

        # Weighted composite
        quality = (
            0.4 * evidence_strength
            + 0.3 * sample_factor
            + 0.3 * consistency
        )

        return round(min(1.0, max(0.0, quality)), 4)

    def get_rankings(self) -> list[dict[str, Any]]:
        """Get all theories ranked by quality score (highest first).

        Returns:
            List of dictionaries with theory_id, statement, and quality_score.
        """
        rows = self.db.execute(
            """
            SELECT theory_id, statement, support_log_odds,
                   counter_log_odds, sample_size
            FROM working_theories
            WHERE retired_at IS NULL
            """
        ).fetchall()

        rankings: list[dict[str, Any]] = []
        for row in rows:
            tid = str(row[0])
            support_lo = max(0.0, row[2] or 0.0)
            counter_lo = max(0.0, row[3] or 0.0)
            sample_size = row[4] or 0

            total_evidence = support_lo + counter_lo
            if total_evidence > 0:
                evidence_strength = support_lo / total_evidence
            else:
                evidence_strength = 0.5

            sample_factor = min(
                1.0, math.log(1 + sample_size) / math.log(101)
            )

            if total_evidence > 0:
                consistency = 1.0 - abs(support_lo - counter_lo) / total_evidence
            else:
                consistency = 0.5

            quality = round(
                0.4 * evidence_strength
                + 0.3 * sample_factor
                + 0.3 * consistency,
                4,
            )

            rankings.append({
                "theory_id": tid,
                "statement": row[1],
                "quality_score": quality,
                "support_log_odds": support_lo,
                "counter_log_odds": counter_lo,
                "sample_size": sample_size,
            })

        rankings.sort(key=lambda x: x["quality_score"], reverse=True)
        return rankings

    def promote_high_quality(self, threshold: float = 0.7) -> list[str]:
        """Identify and return theories with quality above the threshold.

        Args:
            threshold: Minimum quality score for promotion.

        Returns:
            List of theory_ids that qualify for promotion.
        """
        rankings = self.get_rankings()
        promoted = [
            r["theory_id"] for r in rankings
            if r["quality_score"] >= threshold
        ]
        logger.info(
            "Promoted %d high-quality theories (threshold=%.2f)",
            len(promoted),
            threshold,
        )
        return promoted

    def demote_low_quality(self, threshold: float = 0.3) -> list[str]:
        """Identify and return theories with quality below the threshold.

        Args:
            threshold: Maximum quality score for demotion.

        Returns:
            List of theory_ids that qualify for demotion.
        """
        rankings = self.get_rankings()
        demoted = [
            r["theory_id"] for r in rankings
            if r["quality_score"] <= threshold
        ]
        logger.info(
            "Demoted %d low-quality theories (threshold=%.2f)",
            len(demoted),
            threshold,
        )
        return demoted
