"""Theory cooler - temporarily increases hysteresis for oscillating theories.

When a theory is oscillating (frequent sign changes in deltas), the
cooler increases its hysteresis threshold to dampen oscillations and
allow the theory to stabilize.

The cooling multiplier decays over time (cooling_ticks), returning
the theory to normal sensitivity once it stabilizes.
"""

from __future__ import annotations

import math

from src.control.bounded_elasticity import calculate_hysteresis_threshold


class TheoryCooler:
    """Manages elevated hysteresis for oscillating theories.

    When a theory is detected as oscillating, its hysteresis threshold
    is multiplied by a cooling factor (default 2.0). This makes the
    theory less sensitive to small deltas, allowing it to stabilize.

    The cooling effect decays over configurable ticks (default 10),
    returning to normal once the oscillation subsides.

    Example:
        >>> cooler = TheoryCooler(cooling_multiplier=2.0, cooling_ticks=10)
        >>> base = calculate_hysteresis_threshold(0)
        >>> cooled = cooler.get_threshold("t1", sample_size=0)
        >>> cooled == base  # Not yet cooled
        True
        >>> cooler.apply_cooling("t1")
        >>> cooled = cooler.get_threshold("t1", sample_size=0)
        >>> cooled > base  # Now cooled
        True
    """

    def __init__(
        self,
        cooling_multiplier: float = 2.0,
        cooling_ticks: int = 10,
        max_multiplier: float = 5.0,
    ) -> None:
        """Initialize the theory cooler.

        Args:
            cooling_multiplier: Base multiplier for hysteresis (default 2.0).
            cooling_ticks: Number of ticks before cooling fully decays.
            max_multiplier: Maximum allowed multiplier (safety cap).
        """
        self.cooling_multiplier = cooling_multiplier
        self.cooling_ticks = cooling_ticks
        self.max_multiplier = max_multiplier
        # Track cooling state per theory: remaining ticks
        self._cooling_state: dict[str, int] = {}

    def apply_cooling(self, theory_id: str) -> None:
        """Apply or refresh cooling for a theory.

        Resets the cooling tick counter to maximum.

        Args:
            theory_id: Theory to cool.
        """
        self._cooling_state[theory_id] = self.cooling_ticks

    def release_cooling(self, theory_id: str) -> None:
        """Remove cooling from a theory.

        Args:
            theory_id: Theory to release.
        """
        self._cooling_state.pop(theory_id, None)

    def get_threshold(self, theory_id: str, sample_size: int) -> float:
        """Get the hysteresis threshold for a theory.

        If the theory is cooled, the threshold is elevated by a
        decayed cooling multiplier.

        Args:
            theory_id: Theory identifier.
            sample_size: Current sample size of the theory.

        Returns:
            Hysteresis threshold (possibly elevated).
        """
        base_threshold = calculate_hysteresis_threshold(sample_size)
        remaining = self._cooling_state.get(theory_id, 0)

        if remaining <= 0:
            return base_threshold

        # Linear decay of cooling effect
        decay = remaining / self.cooling_ticks
        effective_multiplier = 1.0 + (self.cooling_multiplier - 1.0) * decay
        effective_multiplier = min(effective_multiplier, self.max_multiplier)

        return round(base_threshold * effective_multiplier, 6)

    def tick(self, theory_id: str | None = None) -> None:
        """Advance cooling decay by one tick.

        If theory_id is given, only that theory is ticked.
        Otherwise, all cooled theories are ticked.

        Args:
            theory_id: Optional specific theory to tick.
        """
        if theory_id is not None:
            remaining = self._cooling_state.get(theory_id, 0)
            if remaining > 0:
                self._cooling_state[theory_id] = remaining - 1
                if self._cooling_state[theory_id] <= 0:
                    del self._cooling_state[theory_id]
        else:
            expired = []
            for tid in list(self._cooling_state.keys()):
                self._cooling_state[tid] -= 1
                if self._cooling_state[tid] <= 0:
                    expired.append(tid)
            for tid in expired:
                del self._cooling_state[tid]

    def is_cooled(self, theory_id: str) -> bool:
        """Check if a theory is currently cooled.

        Args:
            theory_id: Theory identifier.

        Returns:
            True if the theory has active cooling.
        """
        return self._cooling_state.get(theory_id, 0) > 0

    @property
    def cooled_theories(self) -> list[str]:
        """List of theories currently under cooling."""
        return [tid for tid, remaining in self._cooling_state.items() if remaining > 0]
