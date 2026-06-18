"""Adaptive batch scheduler using Epistemic Update Pressure (EUP).

Adjusts batch size and processing interval based on current EUP level:
- Low EUP (0.0-0.33):  batch 1-5,   interval 1-2s
- Medium EUP (0.33-0.66): batch 5-20,  interval 2-5s
- High EUP (0.66-1.0):  batch 20-100, interval 5-10s

Linear interpolation within each band ensures smooth transitions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.control.eup_calculator import EUPCalculator


@dataclass
class BatchConfig:
    """Configuration for a single batch processing cycle."""
    batch_size: int
    interval_seconds: float


class BatchScheduler:
    """Adaptive batch scheduler driven by EUP scores.

    Maps EUP scores to batch configurations using piecewise linear
    interpolation across three pressure bands.

    Example:
        >>> scheduler = BatchScheduler()
        >>> config = scheduler.get_config(eup=0.0)
        >>> config.batch_size
        1
        >>> config.interval_seconds
        1.0
        >>> config = scheduler.get_config(eup=1.0)
        >>> config.batch_size
        100
        >>> config.interval_seconds
        10.0
    """

    # Band boundaries
    LOW_EUP = 0.0
    MID_EUP = 0.33
    HIGH_EUP = 0.66
    MAX_EUP = 1.0

    # Batch size ranges
    LOW_BATCH_MIN, LOW_BATCH_MAX = 1, 5
    MID_BATCH_MIN, MID_BATCH_MAX = 5, 20
    HIGH_BATCH_MIN, HIGH_BATCH_MAX = 20, 100

    # Interval ranges (seconds)
    LOW_INTERVAL_MIN, LOW_INTERVAL_MAX = 1.0, 2.0
    MID_INTERVAL_MIN, MID_INTERVAL_MAX = 2.0, 5.0
    HIGH_INTERVAL_MIN, HIGH_INTERVAL_MAX = 5.0, 10.0

    def __init__(self, calculator: EUPCalculator | None = None) -> None:
        """Initialize the batch scheduler.

        Args:
            calculator: Optional EUPCalculator instance. Uses defaults if None.
        """
        self.calculator = calculator or EUPCalculator()

    def get_config(self, eup: float) -> BatchConfig:
        """Get batch configuration for a given EUP score.

        Args:
            eup: Epistemic Update Pressure score in [0.0, 1.0].

        Returns:
            BatchConfig with batch_size and interval_seconds.
        """
        eup = min(1.0, max(0.0, eup))

        if eup <= self.MID_EUP:
            # Low band: interpolate between LOW and MID
            t = eup / self.MID_EUP if self.MID_EUP > 0 else 0.0
            batch_size = self._lerp(
                self.LOW_BATCH_MIN, self.LOW_BATCH_MAX, t
            )
            interval = self._lerp(
                self.LOW_INTERVAL_MIN, self.LOW_INTERVAL_MAX, t
            )
        elif eup <= self.HIGH_EUP:
            # Medium band: interpolate between MID and HIGH
            t = (eup - self.MID_EUP) / (self.HIGH_EUP - self.MID_EUP)
            batch_size = self._lerp(
                self.MID_BATCH_MIN, self.MID_BATCH_MAX, t
            )
            interval = self._lerp(
                self.MID_INTERVAL_MIN, self.MID_INTERVAL_MAX, t
            )
        else:
            # High band: interpolate between HIGH and MAX
            t = (eup - self.HIGH_EUP) / (self.MAX_EUP - self.HIGH_EUP)
            batch_size = self._lerp(
                self.HIGH_BATCH_MIN, self.HIGH_BATCH_MAX, t
            )
            interval = self._lerp(
                self.HIGH_INTERVAL_MIN, self.HIGH_INTERVAL_MAX, t
            )

        return BatchConfig(
            batch_size=int(round(batch_size)),
            interval_seconds=round(interval, 2),
        )

    @staticmethod
    def _lerp(a: float, b: float, t: float) -> float:
        """Linear interpolation between a and b by factor t.

        Args:
            a: Start value.
            b: End value.
            t: Interpolation factor in [0.0, 1.0].

        Returns:
            Interpolated value.
        """
        t = min(1.0, max(0.0, t))
        return a + (b - a) * t
