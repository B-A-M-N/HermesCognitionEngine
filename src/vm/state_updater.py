"""State updater - applies VM deltas to the working theories database.

All updates are atomic (single transaction per theory update).
Every update is traceable back to a specific event via evidence_links.
"""

import logging
from typing import Any

import duckdb

from src.vm.deterministic_vm import compute_effective_delta, compute_relevance

logger = logging.getLogger(__name__)


class StateUpdater:
    """Applies deterministic VM deltas to the working_theories table."""

    def __init__(self, db: duckdb.DuckDBPyConnection, derivation_version: int = 1,
                 instability_monitor=None, theory_cooler=None, tier2_index=None):
        self.db = db
        self.derivation_version = derivation_version
        self.instability_monitor = instability_monitor
        self.theory_cooler = theory_cooler
        self.tier2_index = tier2_index

    def apply_delta(
        self,
        event_id: str,
        theory_id: str,
        features: dict[str, Any],
        provenance_depth: int = 0,
        embedding: list[float] | None = None,
    ) -> dict[str, Any]:
        """Compute and apply a delta for a single event-theory pair.

        Returns a dict with the update details for audit trail.
        """
        # Validate theory_id is a valid UUID before querying
        try:
            import uuid as _uuid
            _uuid.UUID(theory_id)
        except (ValueError, AttributeError):
            logger.warning("Invalid theory_id format: %s, skipping", str(theory_id)[:40])
            return {"theory_id": theory_id, "skipped": True, "reason": "invalid_theory_id"}

        # Get current theory state
        row = self.db.execute(
            """
            SELECT statement, support_log_odds, counter_log_odds, sample_size
            FROM working_theories WHERE theory_id = ?
            """,
            [theory_id],
        ).fetchone()

        if row is None:
            logger.warning("Theory %s not found, skipping", theory_id[:8])
            return {"theory_id": theory_id, "skipped": True, "reason": "theory_not_found"}

        statement, support_lo, counter_lo, sample_size = row

        # Compute relevance (word-overlap + optional embedding similarity)
        embedding_relevance = None
        if embedding and self.tier2_index:
            try:
                embedding_relevance = self.tier2_index.compute_relevance(embedding, theory_id)
            except Exception:
                pass  # Fall back to word-overlap only

        relevance = compute_relevance(
            statement, features["semantic_implication"],
            embedding_relevance=embedding_relevance,
        )

        # Run deterministic VM
        effective_delta, evidence_type = compute_effective_delta(
            alignment_score=features["alignment_score"],
            confidence=features["confidence"],
            relevance=relevance,
            provenance_depth=provenance_depth,
            current_support_log_odds=support_lo,
            current_sample_size=sample_size,
            hysteresis_threshold=self._get_hysteresis_threshold(theory_id, sample_size),
        )

        # Update theory state
        if evidence_type == "supporting":
            new_support_lo = support_lo + effective_delta
            new_counter_lo = counter_lo
        elif evidence_type == "counter":
            new_support_lo = support_lo
            new_counter_lo = counter_lo + abs(effective_delta)
        else:
            new_support_lo = support_lo
            new_counter_lo = counter_lo

        new_sample_size = sample_size + 1

        # Atomic update: theory state + evidence link
        # The caller wraps writes in an outer transaction
        try:
            # Update theory state
            self.db.execute(
                """
                UPDATE working_theories
                SET support_log_odds = ?,
                    counter_log_odds = ?,
                    sample_size = ?,
                    derivation_version = ?,
                    last_updated = NOW()
                WHERE theory_id = ?
                """,
                [new_support_lo, new_counter_lo, new_sample_size, self.derivation_version, theory_id],
            )

            # Append to evidence_links (audit log) — INSERT OR REPLACE so
            # event replay is idempotent (composite PK event_id, theory_id).
            self.db.execute(
                """
                INSERT OR REPLACE INTO evidence_links
                    (event_id, theory_id, evidence_type, evidence_source, effective_delta, derivation_version)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    event_id,
                    theory_id,
                    evidence_type,
                    "vm_v1",
                    effective_delta,
                    self.derivation_version,
                ],
            )
        except Exception:
            raise  # Outer transaction in process_event handles rollback

        result = {
            "event_id": event_id,
            "theory_id": theory_id,
            "evidence_type": evidence_type,
            "effective_delta": effective_delta,
            "relevance": relevance,
            "previous_support_lo": support_lo,
            "new_support_lo": new_support_lo,
            "previous_counter_lo": counter_lo,
            "new_counter_lo": new_counter_lo,
            "previous_sample_size": sample_size,
            "new_sample_size": new_sample_size,
        }

        logger.info(
            "Applied delta: theory=%s type=%s delta=%.4f relevance=%.4f",
            theory_id[:8], evidence_type, effective_delta, relevance,
        )

        # Phase 2: feed delta to instability monitor
        if self.instability_monitor and effective_delta != 0.0:
            self.instability_monitor.record_delta(theory_id, effective_delta)

        return result

    def _get_hysteresis_threshold(self, theory_id: str, sample_size: int) -> float | None:
        """Get hysteresis threshold, respecting theory cooling if active."""
        if self.theory_cooler and self.theory_cooler.is_cooled(theory_id):
            return self.theory_cooler.get_threshold(theory_id, sample_size)
        return None  # use default from bounded_elasticity

    def get_theory(self, theory_id: str) -> dict[str, Any] | None:
        """Get current state of a theory."""
        try:
            import uuid as _uuid
            _uuid.UUID(theory_id)
        except (ValueError, AttributeError):
            return None
        row = self.db.execute(
            """SELECT theory_id, statement, belief_scope, temporal_stability,
                      support_log_odds, counter_log_odds, sample_size,
                      derivation_version, created_at
               FROM working_theories WHERE theory_id = ?""",
            [theory_id]
        ).fetchone()
        if row is None:
            return None
        return {
            "theory_id": str(row[0]),
            "statement": row[1],
            "belief_scope": row[2],
            "temporal_stability": row[3],
            "support_log_odds": row[4],
            "counter_log_odds": row[5],
            "sample_size": row[6],
            "derivation_version": row[7],
            "created_at": str(row[8]),
        }

    def get_all_theories(self) -> list[dict[str, Any]]:
        """Get all theories."""
        rows = self.db.execute(
            """SELECT theory_id, statement, belief_scope, temporal_stability,
                      support_log_odds, counter_log_odds, sample_size,
                      derivation_version, created_at
               FROM working_theories"""
        ).fetchall()
        return [
            {
                "theory_id": str(r[0]),
                "statement": r[1],
                "belief_scope": r[2],
                "temporal_stability": r[3],
                "support_log_odds": r[4],
                "counter_log_odds": r[5],
                "sample_size": r[6],
                "derivation_version": r[7],
                "created_at": str(r[8]),
            }
            for r in rows
        ]
