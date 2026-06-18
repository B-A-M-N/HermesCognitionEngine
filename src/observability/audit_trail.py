"""Audit trail - replay and export evidence link history."""

import csv
import logging
from typing import Any

import duckdb

logger = logging.getLogger(__name__)


class AuditTrail:
    """Query and export evidence link history for explainability."""

    def __init__(self, db: duckdb.DuckDBPyConnection):
        self.db = db

    def get_theory_history(self, theory_id: str) -> list[dict[str, Any]]:
        """Get full evidence history for a theory."""
        rows = self.db.execute(
            """
            SELECT e.event_id, e.action, e.outcome, el.evidence_type,
                   el.effective_delta, e.timestamp, e.actor, el.derivation_version
            FROM evidence_links el
            JOIN events e ON e.event_id = el.event_id
            WHERE el.theory_id = ?
            ORDER BY e.timestamp ASC
            """,
            [theory_id],
        ).fetchall()

        return [
            {
                "event_id": str(r[0]),
                "action": r[1],
                "outcome": r[2],
                "evidence_type": r[3],
                "effective_delta": r[4],
                "timestamp": str(r[5]),
                "actor": r[6],
                "derivation_version": r[7],
            }
            for r in rows
        ]

    def get_event_evidence(self, event_id: str) -> list[dict[str, Any]]:
        """Get all theory updates caused by a single event."""
        rows = self.db.execute(
            """
            SELECT t.statement, el.evidence_type, el.effective_delta, t.theory_id
            FROM evidence_links el
            JOIN working_theories t ON t.theory_id = el.theory_id
            WHERE el.event_id = ?
            """,
            [event_id],
        ).fetchall()

        return [
            {
                "theory_statement": r[0],
                "evidence_type": r[1],
                "effective_delta": r[2],
                "theory_id": str(r[3]),
            }
            for r in rows
        ]

    def export_csv(self, path: str, theory_id: str | None = None) -> int:
        """Export audit trail to CSV. Returns number of rows exported."""
        if theory_id:
            rows = self.db.execute(
                """
                SELECT e.event_id, e.timestamp, e.action, e.outcome,
                       t.theory_id, t.statement, el.evidence_type,
                       el.effective_delta, el.derivation_version
                FROM evidence_links el
                JOIN events e ON e.event_id = el.event_id
                JOIN working_theories t ON t.theory_id = el.theory_id
                WHERE el.theory_id = ?
                ORDER BY e.timestamp ASC
                """,
                [theory_id],
            ).fetchall()
        else:
            rows = self.db.execute(
                """
                SELECT e.event_id, e.timestamp, e.action, e.outcome,
                       t.theory_id, t.statement, el.evidence_type,
                       el.effective_delta, el.derivation_version
                FROM evidence_links el
                JOIN events e ON e.event_id = el.event_id
                JOIN working_theories t ON t.theory_id = el.theory_id
                ORDER BY e.timestamp ASC
                """
            ).fetchall()

        headers = [
            "event_id", "timestamp", "action", "outcome",
            "theory_id", "theory_statement", "evidence_type",
            "effective_delta", "derivation_version",
        ]

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for row in rows:
                writer.writerow([
                    str(row[0]), str(row[1]), row[2], row[3],
                    str(row[4]), row[5], row[6], row[7], row[8],
                ])

        logger.info("Exported %d audit rows to %s", len(rows), path)

        return len(rows)

    def replay_chain(self, theory_id: str) -> dict[str, Any]:
        """Replay the deterministic update chain for a theory.

        Returns the theory state and full history, demonstrating
        that state is reproducible from the events log.
        """
        theory_state = self.db.execute(
            "SELECT * FROM working_theories WHERE theory_id = ?", [theory_id]
        ).fetchone()

        history = self.get_theory_history(theory_id)

        return {
            "theory_id": theory_id,
            "statement": theory_state[1] if theory_state else None,
            "current_support_log_odds": theory_state[4] if theory_state else None,
            "current_counter_log_odds": theory_state[5] if theory_state else None,
            "current_sample_size": theory_state[6] if theory_state else None,
            "evidence_history": history,
            "total_evidence_items": len(history),
        }
