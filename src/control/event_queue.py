"""Thread-safe event queue with backpressure signals.

Provides a bounded queue that emits backpressure signals based on
fill level:
- Normal:   < 70% full
- Warning:  70-90% full
- Critical: >= 90% full

All operations are thread-safe via a threading.Lock.
"""

from __future__ import annotations

import threading
from collections import deque
from enum import Enum
from typing import Any


class BackpressureLevel(Enum):
    """Backpressure signal levels based on queue fill percentage."""
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"


class EventQueue:
    """Thread-safe bounded event queue with backpressure signaling.

    Events are stored as arbitrary dicts. The queue has a maximum
    capacity. When the queue is full, put() blocks until space is
    available (or timeout expires).

    Backpressure thresholds:
        Warning:  70% of max_size
        Critical: 90% of max_size

    Example:
        >>> q = EventQueue(max_size=100)
        >>> q.put({"action": "test"})
        >>> q.size()
        1
        >>> q.get()
        {'action': 'test'}
        >>> q.backpressure_level()
        <BackpressureLevel.NORMAL: 'normal'>
    """

    WARNING_THRESHOLD = 0.70
    CRITICAL_THRESHOLD = 0.90

    def __init__(self, max_size: int = 1000) -> None:
        """Initialize the event queue.

        Args:
            max_size: Maximum number of events the queue can hold.
        """
        self.max_size = max_size
        self._queue: deque[dict[str, Any]] = deque()
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._not_full = threading.Condition(self._lock)

    def put(self, event: dict[str, Any], timeout: float | None = None) -> bool:
        """Add an event to the queue.

        Blocks if the queue is full until space is available or
        timeout expires.

        Args:
            event: Event dict to enqueue.
            timeout: Max seconds to wait for space. None = wait forever.

        Returns:
            True if event was enqueued, False if timed out.
        """
        with self._not_full:
            while len(self._queue) >= self.max_size:
                if not self._not_full.wait(timeout=timeout):
                    return False  # timed out
            self._queue.append(event)
            self._not_empty.notify()
            return True

    def get(self, timeout: float | None = None) -> dict[str, Any] | None:
        """Remove and return the next event from the queue.

        Blocks if the queue is empty until an event is available or
        timeout expires.

        Args:
            timeout: Max seconds to wait for an event. None = wait forever.

        Returns:
            Event dict, or None if timed out.
        """
        with self._not_empty:
            while not self._queue:
                if not self._not_empty.wait(timeout=timeout):
                    return None  # timed out
            event = self._queue.popleft()
            self._not_full.notify()
            return event

    def get_batch(self, batch_size: int, timeout: float | None = None) -> list[dict[str, Any]]:
        """Remove and return up to batch_size events.

        Blocks at least once if the queue is empty, then drains
        available events up to batch_size.

        Args:
            batch_size: Maximum number of events to dequeue.
            timeout: Max seconds to wait for the first event.

        Returns:
            List of event dicts (may be empty if timeout).
        """
        with self._not_empty:
            while not self._queue:
                if not self._not_empty.wait(timeout=timeout):
                    return []  # timed out
            batch = []
            while self._queue and len(batch) < batch_size:
                batch.append(self._queue.popleft())
            self._not_full.notify_all()
            return batch

    def size(self) -> int:
        """Return current number of events in the queue."""
        with self._lock:
            return len(self._queue)

    def is_empty(self) -> bool:
        """Return True if the queue is empty."""
        with self._lock:
            return len(self._queue) == 0

    def is_full(self) -> bool:
        """Return True if the queue is at max capacity."""
        with self._lock:
            return len(self._queue) >= self.max_size

    def fill_ratio(self) -> float:
        """Return the fill ratio (0.0 to 1.0)."""
        with self._lock:
            if self.max_size <= 0:
                return 1.0
            return len(self._queue) / self.max_size

    def backpressure_level(self) -> BackpressureLevel:
        """Return the current backpressure level.

        Returns:
            BackpressureLevel based on fill ratio thresholds.
        """
        ratio = self.fill_ratio()
        if ratio >= self.CRITICAL_THRESHOLD:
            return BackpressureLevel.CRITICAL
        elif ratio >= self.WARNING_THRESHOLD:
            return BackpressureLevel.WARNING
        else:
            return BackpressureLevel.NORMAL

    def clear(self) -> int:
        """Remove all events from the queue.

        Returns:
            Number of events that were cleared.
        """
        with self._lock:
            count = len(self._queue)
            self._queue.clear()
            self._not_full.notify_all()
            return count
