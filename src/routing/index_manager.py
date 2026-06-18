"""Index manager - coordinates Tier 1 index with database state and Phase 3 feedback.

Phase 3 additions:
- IndexFeedback: promotes/demotes theories based on VM performance
- IndexDecay: exponential decay of stale index weights
- IndexStatistics: routing efficiency metrics

The index self-corrects: high-delta theories get promoted (stay in Tier 1),
low-delta theories get demoted (decay out). Stale entries are pruned.
"""

import logging
import uuid
from typing import Any

import duckdb

from src.routing.tier1_index import Tier1Index
from src.routing.tier2_semantic import Tier2SemanticIndex
from src.index.decay import IndexDecay
from src.index.feedback import IndexFeedback
from src.index.statistics import IndexStatistics

logger = logging.getLogger(__name__)


class IndexManager:
    """Manages the Tier 1 routing index with self-correction (Phase 3)."""

    def __init__(self, db: duckdb.DuckDBPyConnection, index_path: str | None = None):
        self.db = db
        self.tier1 = Tier1Index(index_path)
        self.tier2 = Tier2SemanticIndex(db)

        # Phase 3: feedback + decay + statistics
        self.feedback = IndexFeedback(db)
        self.decay = IndexDecay(db)
        self.statistics = IndexStatistics(db)

        # In-memory cache of retired theory IDs (synced on maintenance)
        self._retired_ids: set[str] = set()
        self._sync_retired_ids()

        # Prune index entries for theories that no longer exist in working_theories
        # Prevents stale index files from bloating per-event routing
        self._prune_dead_entries()

    def _sync_retired_ids(self) -> None:
        """Sync the in-memory retired IDs set from DB."""
        try:
            rows = self.db.execute(
                "SELECT theory_id FROM working_theories WHERE retired_at IS NOT NULL"
            ).fetchall()
            self._retired_ids = {str(r[0]) for r in rows}
        except Exception as e:
            logger.warning("Failed to sync retired IDs: %s", e)

    def mark_retired(self, theory_id: str) -> None:
        """Mark a theory as retired in the in-memory cache (fast filter)."""
        self._retired_ids.add(theory_id)

    def _prune_dead_entries(self) -> None:
        """Remove index entries for theories that don't exist in working_theories."""
        try:
            rows = self.db.execute(
                "SELECT theory_id FROM working_theories"
            ).fetchall()
            valid_ids = {str(r[0]) for r in rows}
        except Exception as e:
            logger.warning("Failed to prune dead entries: %s", e)
            return

        # Check if pruning is needed (fast path for perfectly synced index)
        all_index_ids: set[str] = set()
        for entries in self.tier1._action_map.values():
            all_index_ids.update(entries)
        for entries in self.tier1._scope_map.values():
            all_index_ids.update(entries)

        if not all_index_ids:
            return

        stale_ids = all_index_ids - valid_ids
        if not stale_ids:
            return

        pruned_count = 0
        for action, entries in list(self.tier1._action_map.items()):
            filtered = [e for e in entries if e not in stale_ids]
            if len(filtered) != len(entries):
                self.tier1._action_map[action] = filtered
                pruned_count += len(entries) - len(filtered)
            if not filtered:
                del self.tier1._action_map[action]

        for scope, entries in list(self.tier1._scope_map.items()):
            filtered = [e for e in entries if e not in stale_ids]
            if len(filtered) != len(entries):
                self.tier1._scope_map[scope] = filtered
                pruned_count += len(entries) - len(filtered)
            if not filtered:
                del self.tier1._scope_map[scope]

        if pruned_count:
            logger.warning(
                "Pruned %d stale index entries (loaded file references theories not in working_theories). "
                "Consider deleting %s to avoid this.",
                pruned_count,
                self.tier1.index_path or "the index file",
            )

    def register_theory(self, theory_id: str, scope: str, actions: list[str] | None = None) -> None:
        """Register a theory in the index with its scope and related actions."""
        self.tier1.add_scope_mapping(scope, theory_id)
        if actions:
            for action in actions:
                self.tier1.add_action_mapping(action, theory_id)
        # Register in decay tracker
        self.decay.register(theory_id)

    def route(
        self,
        action: str | None = None,
        scope: str | None = None,
        embedding: list[float] | None = None,
    ) -> list[str]:
        """Route an event to candidate theory IDs.

        Routing cascade:
          Tier 1: Query the action/scope index (O(1) dict lookup).
          Tier 2: If embedding provided, find semantically similar past events
                   and return their linked theories (cosine similarity).
          Fallback: If both tiers return empty, query all non-retired theories.

        Args:
            action: Event action string (e.g. "user_action").
            scope: Event scope string (e.g. "authentication").
            embedding: Optional embedding vector for semantic routing.
        """
        # Tier 1: fast dict lookup
        candidates = self.tier1.query(action=action, scope=scope)

        # Tier 2: semantic similarity (if embedding provided)
        tier2_theories: dict[str, float] = {}
        if embedding:
            try:
                tier2_results = self.tier2.query(embedding)
                tier2_theories = {tid: score for tid, score in tier2_results}
                # Merge Tier 2 results into candidates
                for tid in tier2_theories:
                    if tid not in candidates:
                        candidates.append(tid)
            except Exception as e:
                logger.debug("Tier 2 semantic query failed: %s", e)

        if not candidates:
            logger.info("Tier 1+2 miss for action=%s scope=%s, falling back to all theories", action, scope)
            try:
                rows = self.db.execute(
                    "SELECT theory_id FROM working_theories WHERE retired_at IS NULL"
                ).fetchall()
            except Exception:
                rows = self.db.execute(
                    "SELECT theory_id FROM working_theories"
                ).fetchall()
            candidates = [str(row[0]) for row in rows]
        else:
            # Filter out retired theories using in-memory cache (O(1) per ID)
            if self._retired_ids:
                candidates = [c for c in candidates if c not in self._retired_ids]

        logger.info("Routing: action=%s scope=%s -> %d candidates (tier2_scored=%d)",
                     action, scope, len(candidates), len(tier2_theories))
        return candidates

    def record_delta(self, theory_id: str, effective_delta: float, cache_hit: bool = True) -> None:
        """Record a delta for feedback-driven index adjustment (Phase 3).

        Args:
            theory_id: Theory that received the delta.
            effective_delta: The delta value from the VM (0.0 for neutral).
            cache_hit: True if theory was found via Tier 1 index (not DB fallback).
        """
        self.feedback.update_index_feedback(theory_id, effective_delta)
        self.decay.record_access(theory_id)
        self.statistics.record_route(cache_hit=cache_hit)

    def rebalance(self) -> dict[str, list[str]]:
        """Run index rebalancing: feedback-based promotion/demotion + decay.

        Should be called periodically (e.g., after each batch or every N events).
        Returns dict with 'promoted' and 'demoted' theory IDs.
        """
        # Sync retired IDs before rebalancing
        self._sync_retired_ids()

        # Apply feedback-based rebalancing
        result = self.feedback.rebalance_index()

        # Apply decay to index weights
        self.decay.apply_index_decay()

        # Prune stale entries
        pruned = self.decay.prune_stale_entries()

        if pruned:
            logger.info("Pruned %d stale entries from index", len(pruned))

        result["pruned"] = pruned
        return result

    def run_maintenance(self) -> dict[str, Any]:
        """Full maintenance cycle: rebalance + decay + stats.

        Returns a summary dict for monitoring.
        """
        rebalance_result = self.rebalance()
        stats = self.statistics.get_full_report()

        return {
            "promoted": rebalance_result.get("promoted", []),
            "demoted": rebalance_result.get("demoted", []),
            "pruned": rebalance_result.get("pruned", []),
            "statistics": stats,
        }

    def save(self) -> None:
        """Persist the index."""
        self.tier1.save()

    def seed_initial_theories(self) -> list[str]:
        """Seed 5-10 placeholder theories. Returns list of theory_ids."""
        theories = [
            ("User actions are generally successful", "user_behavior", ["user_action"]),
            ("System events indicate stable operations", "system_health", ["system_event"]),
            ("Observations correlate with expected patterns", "general", ["observation"]),
            ("Authentication flows are reliable", "authentication", ["user_action"]),
            ("Error rates remain within acceptable bounds", "system_health", ["system_event", "observation"]),
        ]

        theory_ids = []
        for statement, scope, actions in theories:
            theory_id = str(uuid.uuid4())
            self.db.execute(
                """
                INSERT INTO working_theories
                    (theory_id, statement, belief_scope, support_log_odds, counter_log_odds, sample_size, derivation_version)
                VALUES (?, ?, ?, 0, 0, 0, 1)
                """,
                [theory_id, statement, scope],
            )
            self.register_theory(theory_id, scope, actions)
            theory_ids.append(theory_id)
            logger.info("Seeded theory: %s (%s)", statement[:50], theory_id[:8])

        self.save()
        return theory_ids
