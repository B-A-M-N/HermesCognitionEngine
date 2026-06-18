"""Autonomous theory generator — discovers new theories from event clusters.

During maintenance, clusters recent event embeddings by cosine similarity.
When a cluster exceeds a size threshold, extracts the common pattern and
creates a new theory. Theories start with sample_size=0 and accumulate
evidence through normal VM processing.

No LLM required for v0 — pattern extraction is deterministic (most common
action+outcome combination). LLM can be added later for richer statements.
"""

import logging
import uuid
from collections import Counter
from typing import Any

import duckdb

logger = logging.getLogger(__name__)


class TheoryGenerator:
    """Discovers new theories from event embedding clusters.

    Attributes:
        db: DuckDB connection.
        cluster_threshold: Minimum events in a cluster to propose a theory.
        max_clusters: Maximum clusters to evaluate per maintenance cycle.
        similarity_threshold: Minimum cosine similarity to group events.
        max_events_to_scan: How many recent embeddings to load.
    """

    def __init__(
        self,
        db: duckdb.DuckDBPyConnection,
        cluster_threshold: int = 5,
        max_clusters: int = 3,
        similarity_threshold: float = 0.6,
        max_events_to_scan: int = 200,
    ):
        self.db = db
        self.cluster_threshold = cluster_threshold
        self.max_clusters = max_clusters
        self.similarity_threshold = similarity_threshold
        self.max_events_to_scan = max_events_to_scan

    def generate(self) -> list[str]:
        """Run theory generation. Returns list of new theory_ids created.

        Call this during maintenance. It:
          1. Loads recent event embeddings
          2. Clusters them by similarity
          3. For qualifying clusters, creates a new theory
          4. Registers the theory in the index
        """
        # 1. Load recent embeddings with their event data
        events = self._load_recent_events()
        if len(events) < self.cluster_threshold:
            logger.debug("Not enough events (%d) for theory generation", len(events))
            return []

        # 2. Cluster events — use embeddings if available, else action+outcome grouping
        if events and any(e.get("embedding") for e in events):
            clusters = self._cluster_events(events)
        else:
            clusters = self._cluster_by_pattern(events)

        # 3. For each qualifying cluster, generate a theory
        new_theories: list[str] = []
        for cluster in clusters[: self.max_clusters]:
            if len(cluster) < self.cluster_threshold:
                continue

            theory_id = self._create_theory_from_cluster(cluster)
            if theory_id:
                new_theories.append(theory_id)

        if new_theories:
            logger.info("Generated %d new theories from event clusters", len(new_theories))

        return new_theories

    # ── Internal helpers ───────────────────────────────────────────────

    def _load_recent_events(self) -> list[dict[str, Any]]:
        """Load recent events with their embeddings and metadata."""
        try:
            rows = self.db.execute(
                """
                SELECT e.event_id, e.action, e.outcome, e.scope,
                       e.semantic_implication, em.embedding
                FROM events e
                JOIN event_embeddings em ON e.event_id = em.event_id
                ORDER BY e.timestamp DESC
                LIMIT ?
                """,
                [self.max_events_to_scan],
            ).fetchall()
        except Exception as e:
            logger.debug("Failed to load events for theory generation: %s", e)
            return []

        events = []
        for row in rows:
            embedding = list(row[5]) if row[5] is not None else []
            if embedding:
                events.append({
                    "event_id": str(row[0]),
                    "action": row[1],
                    "outcome": row[2],
                    "scope": row[3],
                    "semantic_implication": row[4] or "",
                    "embedding": embedding,
                })

        return events

    def _cluster_events(self, events: list[dict[str, Any]]) -> list[list[dict]]:
        """Greedy clustering by cosine similarity.

        For each unassigned event, start a new cluster and absorb all
        events similar enough. O(n²) but n is capped at max_events_to_scan.
        """
        assigned: set[int] = set()
        clusters: list[list[dict]] = []

        for i, event_i in enumerate(events):
            if i in assigned:
                continue

            cluster = [event_i]
            assigned.add(i)

            for j, event_j in enumerate(events):
                if j in assigned:
                    continue

                sim = self._cosine_similarity(
                    event_i["embedding"], event_j["embedding"]
                )
                if sim >= self.similarity_threshold:
                    cluster.append(event_j)
                    assigned.add(j)

            clusters.append(cluster)

        # Sort by cluster size descending (largest clusters first)
        clusters.sort(key=lambda c: len(c), reverse=True)
        return clusters

    def _cluster_by_pattern(self, events: list[dict[str, Any]]) -> list[list[dict]]:
        """Fallback clustering: group by (action, outcome) combination.

        Works without embeddings — groups events with the same action+outcome.
        """
        from collections import defaultdict
        groups: dict[tuple, list[dict]] = defaultdict(list)

        for event in events:
            key = (event.get("action", "unknown"), event.get("outcome", "unknown"))
            groups[key].append(event)

        # Sort by group size descending
        clusters = sorted(groups.values(), key=lambda c: len(c), reverse=True)
        return clusters

    def _create_theory_from_cluster(self, cluster: list[dict]) -> str | None:
        """Create a new theory from a cluster of similar events.

        Extracts the most common action+outcome pattern and creates
        a theory statement. Returns the new theory_id, or None on failure.
        """
        if not cluster:
            return None

        # Extract the dominant pattern
        pattern = self._extract_pattern(cluster)
        if not pattern:
            return None

        # Check if a similar theory already exists
        scope = self._infer_scope(cluster)
        if self._theory_exists(pattern, scope):
            return None

        # Create the theory
        theory_id = str(uuid.uuid4())
        statement = f"[auto] {pattern}"

        try:
            self.db.execute(
                """
                INSERT INTO working_theories
                    (theory_id, statement, belief_scope, support_log_odds,
                     counter_log_odds, sample_size, derivation_version)
                VALUES (?, ?, ?, 0.0, 0.0, 0, 1)
                """,
                [theory_id, statement, scope],
            )
            logger.info(
                "Created theory: %s (from %d events)",
                statement[:60],
                len(cluster),
            )
            return theory_id
        except Exception as e:
            logger.error("Failed to create theory: %s", e)
            return None

    def _extract_pattern(self, cluster: list[dict]) -> str | None:
        """Extract the dominant pattern from a cluster of events.

        Returns a human-readable pattern string like:
          "user_action with success (most common)"
        """
        if not cluster:
            return None

        # Count (action, outcome) combinations
        combos: Counter[tuple[str, str]] = Counter()
        for event in cluster:
            action = event.get("action", "unknown")
            outcome = event.get("outcome", "unknown")
            combos[(action, outcome)] += 1

        if not combos:
            return None

        # Most common combination
        (action, outcome), count = combos.most_common(1)[0]
        total = len(cluster)
        pct = count / total * 100

        # Count scopes
        scopes = Counter(e.get("scope", "general") for e in cluster)
        dominant_scope, scope_count = scopes.most_common(1)[0]
        scope_pct = scope_count / total * 100

        # Build pattern string
        parts = [f"{action} events with {outcome} outcome"]
        if scope_pct > 50:
            parts.append(f"predominantly in {dominant_scope} scope")
        parts.append(f"({count}/{total} events, {pct:.0f}%)")

        return " — ".join(parts)

    def _infer_scope(self, cluster: list[dict]) -> str:
        """Infer the belief scope from the cluster's dominant scope."""
        from collections import Counter
        scopes = Counter(e.get("scope", "general") for e in cluster)
        if scopes:
            return scopes.most_common(1)[0][0]
        return "general"

    def _theory_exists(self, pattern: str, scope: str) -> bool:
        """Check if a theory with a similar pattern already exists.

        Uses structured comparison instead of fragile LIKE matching.
        Checks if any existing theory in the same scope covers the same
        action+outcome combination.
        """
        # Extract action and outcome from pattern string
        # Pattern format: "user_action events with success outcome — ..."
        parts = pattern.split(" events with ")
        if len(parts) < 2:
            return False

        action = parts[0].strip()
        outcome_part = parts[1].split(" outcome")[0].strip()

        try:
            # Check for existing theories in the same scope that mention
            # both the action and outcome
            rows = self.db.execute(
                """SELECT statement FROM working_theories
                   WHERE belief_scope = ?
                   AND retired_at IS NULL""",
                [scope],
            ).fetchall()

            for row in rows:
                stmt = (row[0] or "").lower()
                # Check if this theory already covers the same pattern
                if action.lower() in stmt and outcome_part.lower() in stmt:
                    return True

            return False
        except Exception:
            return False

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        import math
        if not a or not b:
            return 0.0

        n = min(len(a), len(b))
        dot = 0.0
        norm_a = 0.0
        norm_b = 0.0
        for i in range(n):
            dot += a[i] * b[i]
            norm_a += a[i] * a[i]
            norm_b += b[i] * b[i]

        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
