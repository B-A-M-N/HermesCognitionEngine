"""Tier 1 routing index - simple action/scope -> theory_id lookup.

This is a lightweight O(1) index that maps event attributes to candidate
theory IDs. It's the first tier in the routing cascade.

Structure (persisted as JSON):
{
    "action": {
        "user_login": ["theory-uuid-1", "theory-uuid-2"],
        ...
    },
    "scope": {
        "authentication": ["theory-uuid-1"],
        ...
    }
}
"""

import json
import logging
import os
import tempfile
from typing import Any

logger = logging.getLogger(__name__)


class Tier1Index:
    """Simple dictionary-based routing index."""

    def __init__(self, index_path: str | None = None):
        self.index_path = index_path
        self._action_map: dict[str, list[str]] = {}
        self._scope_map: dict[str, list[str]] = {}

        if index_path and os.path.exists(index_path):
            self.load()

    def add_action_mapping(self, action: str, theory_id: str) -> None:
        """Register that events with this action may relate to this theory."""
        if action not in self._action_map:
            self._action_map[action] = []
        if theory_id not in self._action_map[action]:
            self._action_map[action].append(theory_id)

    def add_scope_mapping(self, scope: str, theory_id: str) -> None:
        """Register that theories in this scope may relate to events."""
        if scope not in self._scope_map:
            self._scope_map[scope] = []
        if theory_id not in self._scope_map[scope]:
            self._scope_map[scope].append(theory_id)

    def query(self, action: str | None = None, scope: str | None = None) -> list[str]:
        """Query the index for candidate theory IDs.

        Returns union of matches from action and scope lookups.
        Returns empty list on miss (no crash).
        """
        results: set[str] = set()

        if action and action in self._action_map:
            results.update(self._action_map[action])

        if scope and scope in self._scope_map:
            results.update(self._scope_map[scope])

        return list(results)

    def save(self) -> None:
        """Persist index to JSON file atomically (write-temp + rename)."""
        if not self.index_path:
            return
        data = {
            "action": self._action_map,
            "scope": self._scope_map,
        }
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        dir_path = os.path.dirname(self.index_path) or "."
        fd, tmp_path = tempfile.mkstemp(dir=dir_path, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_path, self.index_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        logger.info("Tier 1 index saved to %s", self.index_path)

    def load(self) -> None:
        """Load index from JSON file."""
        if not self.index_path or not os.path.exists(self.index_path):
            return
        with open(self.index_path) as f:
            data = json.load(f)
        self._action_map = data.get("action", {})
        self._scope_map = data.get("scope", {})
        logger.info(
            "Tier 1 index loaded: %d actions, %d scopes",
            len(self._action_map),
            len(self._scope_map),
        )

    @property
    def action_count(self) -> int:
        return len(self._action_map)

    @property
    def scope_count(self) -> int:
        return len(self._scope_map)
