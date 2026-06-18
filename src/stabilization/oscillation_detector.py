"""Oscillation detector - detects theories with oscillating beliefs.

A theory is oscillating if its belief deltas frequently change sign
(e.g., alternating between supporting and counter evidence). This
indicates unstable or contradictory evidence streams.

Detection: >50% sign changes in consecutive delta pairs within
a sliding window.
"""

from __future__ import annotations

from collections import defaultdict, deque


class OscillationDetector:
    """Detects oscillating theories based on delta sign changes.

    Tracks recent deltas per theory and flags theories where more
    than 50% of consecutive delta pairs have opposite signs.

    Example:
        >>> detector = OscillationDetector(window_size=10)
        >>> detector.record_delta("t1", 0.05)
        >>> detector.record_delta("t1", -0.03)
        >>> detector.record_delta("t1", 0.04)
        >>> detector.record_delta("t1", -0.02)
        >>> detector.record_delta("t1", 0.06)
        >>> detector.is_oscillating("t1")
        True
    """

    DEFAULT_SIGN_CHANGE_THRESHOLD = 0.5

    def __init__(
        self,
        window_size: int = 20,
        sign_change_threshold: float | None = None,
    ) -> None:
        """Initialize the oscillation detector.

        Args:
            window_size: Number of recent deltas to track per theory.
            sign_change_threshold: Fraction of sign changes above which
                a theory is considered oscillating (default 0.5).
        """
        self.window_size = window_size
        self.sign_change_threshold = (
            sign_change_threshold if sign_change_threshold is not None
            else self.DEFAULT_SIGN_CHANGE_THRESHOLD
        )
        self._deltas: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=window_size)
        )

    def record_delta(self, theory_id: str, effective_delta: float) -> None:
        """Record a delta for a theory.

        Args:
            theory_id: Theory identifier.
            effective_delta: The delta that was applied.
        """
        self._deltas[theory_id].append(effective_delta)

    def is_oscillating(self, theory_id: str) -> bool:
        """Check if a theory is oscillating.

        Args:
            theory_id: Theory identifier.

        Returns:
            True if the theory has >50% sign changes in recent deltas.
        """
        return self.get_sign_change_rate(theory_id) > self.sign_change_threshold

    def get_sign_change_rate(self, theory_id: str) -> float:
        """Get the fraction of sign changes in recent deltas.

        Args:
            theory_id: Theory identifier.

        Returns:
            Fraction of sign changes in [0.0, 1.0].
        """
        deltas = self._deltas.get(theory_id)
        if not deltas or len(deltas) < 3:
            return 0.0

        recent = list(deltas)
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

    def get_oscillating_theories(self) -> list[str]:
        """Get all currently oscillating theories.

        Returns:
            List of theory IDs that are oscillating.
        """
        return [
            tid for tid in self._deltas
            if self.is_oscillating(tid)
        ]

    @property
    def tracked_theories(self) -> list[str]:
        """List of all tracked theory IDs."""
        return list(self._deltas.keys())
