"""API rate limiter using a fixed-window counter algorithm.

Each client is tracked by a unique ``client_id`` (typically an API key
or IP address).  Within each time *window* (in seconds) a client can
make at most ``limit`` requests before being throttled.

Thread-safety is handled via a per-instance lock. For production at scale
an external store such as Redis would be recommended.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict
from typing import Optional

logger = logging.getLogger(__name__)


class RateLimiter:
    """Fixed-window rate limiter (thread-safe)."""

    def __init__(
        self,
        default_limit: int = 100,
        default_window: int = 60,
        persist_path: str | None = None,
    ) -> None:
        self._default_limit = default_limit
        self._default_window = default_window
        # client_id -> [window_start_epoch, count]
        self._windows: dict[str, list] = {}
        self._lock = threading.Lock()
        self._persist_path = persist_path
        if persist_path:
            self._load_state()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def is_allowed(
        self,
        client_id: str,
        limit: Optional[int] = None,
        window: Optional[int] = None,
    ) -> bool:
        """Return ``True`` if the client is allowed to make a request."""
        max_requests = limit if limit is not None else self._default_limit
        window_size = window if window is not None else self._default_window
        now = time.time()

        with self._lock:
            if client_id not in self._windows:
                self._windows[client_id] = [now, 1]
                return True

            window_start, count = self._windows[client_id]

            if now - window_start >= window_size:
                self._windows[client_id] = [now, 1]
                return True

            if count >= max_requests:
                logger.warning(
                    "Rate limited client %s (%d/%d in window)",
                    client_id, count, max_requests,
                )
                return False

            self._windows[client_id][1] = count + 1
            return True

    def get_remaining(
        self,
        client_id: str,
        limit: Optional[int] = None,
        window: Optional[int] = None,
    ) -> int:
        """Return the number of remaining requests a client can make."""
        max_requests = limit if limit is not None else self._default_limit
        window_size = window if window is not None else self._default_window

        with self._lock:
            if client_id not in self._windows:
                return max_requests

            window_start, count = self._windows[client_id]

            if time.time() - window_start >= window_size:
                return max_requests

            return max(0, int(max_requests - count))

    def reset(self, client_id: str) -> None:
        """Reset the rate-limit window for a specific client."""
        with self._lock:
            self._windows.pop(client_id, None)

    def reset_all(self) -> None:
        """Clear all rate-limit state."""
        with self._lock:
            self._windows.clear()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load_state(self) -> None:
        """Load rate-limit state from disk on startup."""
        try:
            with open(self._persist_path) as f:
                data = json.load(f)
            now = time.time()
            with self._lock:
                for client_id, state in data.items():
                    window_start = state[0]
                    if now - window_start < self._default_window:
                        self._windows[client_id] = state
            logger.info("Rate limiter state loaded from %s", self._persist_path)
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            pass

    def save_state(self) -> None:
        """Persist rate-limit state to disk. Call on shutdown."""
        if not self._persist_path:
            return
        try:
            with self._lock:
                data = dict(self._windows)
            dir_path = os.path.dirname(self._persist_path)
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)
            with open(self._persist_path, "w") as f:
                json.dump(data, f)
        except Exception as e:
            logger.warning("Failed to persist rate limiter state: %s", e)
