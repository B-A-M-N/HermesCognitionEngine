"""Simple in-memory cache for LLM perception responses.

Caches by event hash to prevent redundant LLM calls for duplicate events.
Uses LRU eviction with a configurable max size.
"""

import hashlib
import json
import logging
from collections import OrderedDict
from typing import Any

logger = logging.getLogger(__name__)


class PerceptionCache:
    """Caches LLM perception results by event content hash (LRU eviction)."""

    def __init__(self, max_size: int = 10000):
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._max_size = max_size

    def _make_key(self, event: dict[str, Any]) -> str:
        """Create a deterministic cache key from an event."""
        canonical = json.dumps(event, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()

    def get(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """Return cached features for event, or None if not cached."""
        key = self._make_key(event)
        result = self._cache.get(key)
        if result is not None:
            # Move to end (most recently used)
            self._cache.move_to_end(key)
            logger.debug("Perception cache HIT for key %s...", key[:8])
        return result

    def put(self, event: dict[str, Any], features: dict[str, Any]) -> None:
        """Cache features for an event."""
        key = self._make_key(event)
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = features
        # Evict oldest if over capacity
        while len(self._cache) > self._max_size:
            evicted_key, _ = self._cache.popitem(last=False)
            logger.debug("Perception cache EVICT for key %s...", evicted_key[:8])
        logger.debug("Perception cache STORE for key %s...", key[:8])

    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()

    @property
    def size(self) -> int:
        return len(self._cache)
