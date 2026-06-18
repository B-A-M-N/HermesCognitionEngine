"""Tier 2 semantic routing index — embedding-based theory discovery.

Uses cosine similarity against stored event embeddings to find theories
associated with similar past events. This replaces the word-overlap
relevance heuristic with actual semantic similarity.

Flow:
  1. New event arrives with an embedding vector
  2. Query event_embeddings for recent events (last N)
  3. Compute cosine similarity between new embedding and each stored embedding
  4. For the top-K most similar events, look up their theory links via evidence_links
  5. Return those theory_ids as routing candidates, weighted by similarity

No LLM required. Pure vector math over stored data.
"""

import logging
import math
import time
from typing import Any

import duckdb

logger = logging.getLogger(__name__)


class Tier2SemanticIndex:
    """Embedding-based semantic routing over stored event embeddings."""

    def __init__(
        self,
        db: duckdb.DuckDBPyConnection,
        top_k: int = 10,
        similarity_threshold: float = 0.3,
        max_embeddings_to_scan: int = 500,
        cache_ttl: float = 5.0,
    ):
        """
        Args:
            db: DuckDB connection (shared with the rest of the engine).
            top_k: Number of most-similar events to consider.
            similarity_threshold: Minimum cosine similarity to include.
            max_embeddings_to_scan: Cap on how many stored embeddings to
                load for comparison (controls memory and latency).
            cache_ttl: Seconds to cache loaded embeddings before
                re-fetching from DB. Reduces DB load under high throughput.
        """
        self.db = db
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.max_embeddings_to_scan = max_embeddings_to_scan
        self._cache: list[tuple[str, list[float]]] | None = None
        self._cache_ts: float = 0.0
        self._cache_ttl = cache_ttl

    def query(
        self,
        embedding: list[float],
        exclude_event_id: str | None = None,
    ) -> list[tuple[str, float]]:
        """Find theory_ids most relevant to the given embedding.

        Args:
            embedding: The new event's embedding vector (1536-dim).
            exclude_event_id: Optional event_id to exclude from results
                (avoids self-matching when the event already has an embedding).

        Returns:
            List of (theory_id, similarity_score) tuples, sorted by
            descending similarity. Empty list if no matches found.
        """
        if not embedding:
            return []

        # 1. Load recent embeddings from DB
        stored = self._load_recent_embeddings()
        if not stored:
            return []

        # 2. Compute cosine similarities
        scored: list[tuple[str, float]] = []
        for event_id, stored_embedding in stored:
            if exclude_event_id and event_id == exclude_event_id:
                continue
            sim = self._cosine_similarity(embedding, stored_embedding)
            if sim >= self.similarity_threshold:
                scored.append((event_id, sim))

        if not scored:
            return []

        # 3. Take top-K most similar events
        scored.sort(key=lambda x: x[1], reverse=True)
        top_events = scored[: self.top_k]

        # 4. Look up theory links for these events
        event_ids = [eid for eid, _ in top_events]
        sim_map = {eid: sim for eid, sim in top_events}

        theory_scores = self._lookup_theory_links(event_ids, sim_map)

        return theory_scores

    def compute_relevance(
        self,
        embedding: list[float],
        theory_id: str,
    ) -> float:
        """Compute how relevant an embedding is to a specific theory.

        Looks at all events linked to this theory and returns the maximum
        cosine similarity between the given embedding and any of those
        events' embeddings.

        Returns:
            Float between 0.0 and 1.0. 0.1 minimum (floor).
        """
        if not embedding:
            return 0.1

        # Find events linked to this theory
        try:
            rows = self.db.execute(
                "SELECT DISTINCT event_id FROM evidence_links WHERE theory_id = ?",
                [theory_id],
            ).fetchall()
        except Exception:
            return 0.1

        if not rows:
            return 0.1

        event_ids = [str(r[0]) for r in rows]

        # Load embeddings for these events
        try:
            placeholders = ",".join(["?" for _ in event_ids])
            rows = self.db.execute(
                f"SELECT event_id, embedding FROM event_embeddings WHERE event_id IN ({placeholders})",
                event_ids,
            ).fetchall()
        except Exception:
            return 0.1

        if not rows:
            return 0.1

        # Return max similarity
        max_sim = 0.0
        for _, stored_embedding in rows:
            sim = self._cosine_similarity(embedding, stored_embedding)
            if sim > max_sim:
                max_sim = sim

        return max(0.1, max_sim)

    # ── Internal helpers ───────────────────────────────────────────────

    def invalidate_cache(self) -> None:
        """Invalidate the embedding cache. Call after new embeddings are stored."""
        self._cache = None

    def _load_recent_embeddings(self) -> list[tuple[str, list[float]]]:
        """Load recent embeddings from the database, capped by max_embeddings_to_scan."""
        if self._cache is not None and (time.time() - self._cache_ts) < self._cache_ttl:
            return self._cache

        try:
            rows = self.db.execute(
                """
                SELECT event_id, embedding
                FROM event_embeddings
                ORDER BY created_at DESC
                LIMIT ?
                """,
                [self.max_embeddings_to_scan],
            ).fetchall()
        except Exception as e:
            logger.debug("Failed to load embeddings: %s", e)
            return []

        result = []
        for row in rows:
            event_id = str(row[0])
            embedding = list(row[1]) if row[1] is not None else []
            if embedding:
                result.append((event_id, embedding))

        self._cache = result
        self._cache_ts = time.time()
        return result

    def _lookup_theory_links(
        self,
        event_ids: list[str],
        sim_map: dict[str, float],
    ) -> list[tuple[str, float]]:
        """Look up theory links for a set of events, weighted by similarity.

        Returns:
            List of (theory_id, weighted_score) tuples. The weighted_score
            is the sum of similarity scores from all events linked to that
            theory. Higher = more relevant.
        """
        if not event_ids:
            return []

        try:
            placeholders = ",".join(["?" for _ in event_ids])
            rows = self.db.execute(
                f"""
                SELECT theory_id, event_id, effective_delta
                FROM evidence_links
                WHERE event_id IN ({placeholders})
                """,
                event_ids,
            ).fetchall()
        except Exception as e:
            logger.debug("Failed to query evidence_links: %s", e)
            return []

        # Aggregate similarity scores per theory
        theory_scores: dict[str, float] = {}
        for row in rows:
            theory_id = str(row[0])
            event_id = str(row[1])
            delta = abs(float(row[2])) if row[2] else 0.0

            sim = sim_map.get(event_id, 0.0)
            # Weight by both similarity and delta magnitude
            # A highly similar event with a strong delta is more relevant
            weighted = sim * (1.0 + delta)
            theory_scores[theory_id] = theory_scores.get(theory_id, 0.0) + weighted

        if not theory_scores:
            return []

        # Sort by weighted score descending
        result = sorted(theory_scores.items(), key=lambda x: x[1], reverse=True)
        return result

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors.

        Handles mismatched dimensions by truncating to the shorter one.
        Returns 0.0 for empty or zero-norm vectors.
        """
        if not a or not b:
            return 0.0

        # Truncate to shorter dimension if mismatched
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
