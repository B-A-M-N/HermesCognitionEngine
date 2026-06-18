"""Instability monitor - tracks magnitude of recent deltas per theory.

Monitors belief update deltas for each theory and detects oscillating
beliefs (where the sign of deltas flips frequently, indicating
unstable or contradictory evidence).
"""

from __future__ import annotations

from collections import defaultdict, deque


class InstabilityMonitor:
    """Tracks recent belief deltas per theory and detects oscillations.

    For each theory, maintains a sliding window of recent effective_delta
    values. Provides methods to query the recent delta magnitude and
    detect oscillating belief patterns.

    Example:
        >>> monitor = InstabilityMonitor(window_size=20)
        >>> monitor.record_delta("theory-1", 0.05)
        >>> monitor.record_delta("theory-1", -0.03)
        >>> monitor.get_recent_delta_magnitude("theory-1")
        0.04
    """

    def __init__(self, window_size: int = 20) -> None:
        """Initialize the instability monitor.

        Args:
            window_size: Number of recent deltas to retain per theory.
        """
        self.window_size = window_size
        self._deltas: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=window_size)
        )

    def record_delta(self, theory_id: str, effective_delta: float) -> None:
        """Record a new effective_delta for a theory.

        Args:
            theory_id: Unique identifier for the theory.
            effective_delta: The delta value that was applied.
        """
        self._deltas[theory_id].append(effective_delta)

    def get_recent_delta_magnitude(self, theory_id: str) -> float:
        """Get the average absolute delta for a theory over the window.

        Args:
            theory_id: Unique identifier for the theory.

        Returns:
            Average absolute delta (0.0 if no deltas recorded).
        """
        deltas = self._deltas.get(theory_id)
        if not deltas:
            return 0.0
        return round(sum(abs(d) for d in deltas) / len(deltas), 6)

    def is_oscillating(self, theory_id: str, window_size: int = 10) -> bool:
        """Check if a theory's deltas are oscillating (frequent sign changes).

        A theory is considered oscillating if more than 50% of consecutive
        delta pairs have opposite signs.

        Args:
            theory_id: Unique identifier for the theory.
            window_size: Number of recent deltas to check.

        Returns:
            True if the theory is oscillating.
        """
        deltas = self._deltas.get(theory_id)
        if not deltas or len(deltas) < 3:
            return False

        recent = list(deltas)[-window_size:]
        if len(recent) < 3:
            return False

        sign_changes = 0
        total_pairs = len(recent) - 1

        for i in range(total_pairs):
            if recent[i] == 0 or recent[i + 1] == 0:
                continue
            if (recent[i] > 0) != (recent[i + 1] > 0):
                sign_changes += 1

        if total_pairs == 0:
            return False

        return (sign_changes / total_pairs) > 0.5

    def get_oscillation_rate(self, theory_id: str, window_size: int = 10) -> float:
        """Get the fraction of sign changes in recent deltas.

        Args:
            theory_id: Unique identifier for the theory.
            window_size: Number of recent deltas to check.

        Returns:
            Fraction of sign changes in [0.0, 1.0].
        """
        deltas = self._deltas.get(theory_id)
        if not deltas or len(deltas) < 3:
            return 0.0

        recent = list(deltas)[-window_size:]
        if len(recent) < 3:
            return 0.0

        sign_changes = 0
        total_pairs = len(recent) - 1

        for i in range(total_pairs):
            if recent[i] == 0 or recent[i + 1] == 0:
                continue
            if (recent[i] > 0) != (recent[i + 1] > 0):
                sign_changes += 1

        if total_pairs == 0:
            return 0.0

        return round(sign_changes / total_pairs, 4)

    @property
    def tracked_theories(self) -> list[str]:
        """List of theory IDs being tracked."""
        return list(self._deltas.keys())
