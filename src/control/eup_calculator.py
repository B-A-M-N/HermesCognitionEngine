"""Epistemic Update Pressure (EUP) calculator.

EUP measures how much "pressure" the system is under to process updates.
It combines three signals:
- Saturation: how full the event queue is (0.0 to 1.0)
- Volatility: variance in recent alignment/confidence scores (0.0 to 1.0)
- Instability: magnitude of recent belief deltas (0.0 to 1.0)

The weighted combination produces a single EUP score from 0.0 (no pressure)
to 1.0 (maximum pressure). This score drives adaptive batch sizing.
"""

from __future__ import annotations


class EUPCalculator:
    """Calculates Epistemic Update Pressure from system signals.

    Weights:
        saturation:  0.4  (queue fullness)
        volatility:  0.3  (feature variance)
        instability: 0.3  (recent delta magnitude)

    Example:
        >>> calc = EUPCalculator()
        >>> eup = calc.calculate_eup(
        ...     queue_depth=50, max_queue_size=100,
        ...     feature_variance=0.5, recent_delta_magnitude=0.3)
        >>> 0.0 <= eup <= 1.0
        True
    """

    SATURATION_WEIGHT: float = 0.4
    VOLATILITY_WEIGHT: float = 0.3
    INSTABILITY_WEIGHT: float = 0.3

    def __init__(
        self,
        saturation_weight: float | None = None,
        volatility_weight: float | None = None,
        instability_weight: float | None = None,
    ) -> None:
        """Initialize EUP calculator with optional custom weights.

        Args:
            saturation_weight: Weight for queue saturation (default 0.4).
            volatility_weight: Weight for feature volatility (default 0.3).
            instability_weight: Weight for delta instability (default 0.3).
        """
        self.saturation_weight = saturation_weight if saturation_weight is not None else self.SATURATION_WEIGHT
        self.volatility_weight = volatility_weight if volatility_weight is not None else self.VOLATILITY_WEIGHT
        self.instability_weight = instability_weight if instability_weight is not None else self.INSTABILITY_WEIGHT

        # Normalize weights so they sum to 1.0
        total = self.saturation_weight + self.volatility_weight + self.instability_weight
        if total > 0:
            self.saturation_weight /= total
            self.volatility_weight /= total
            self.instability_weight /= total

    def calculate_eup(
        self,
        queue_depth: int,
        max_queue_size: int,
        feature_variance: float,
        recent_delta_magnitude: float,
    ) -> float:
        """Calculate the Epistemic Update Pressure score.

        All inputs are normalized to [0, 1] range before weighting.

        Args:
            queue_depth: Current number of events in the queue.
            max_queue_size: Maximum queue capacity.
            feature_variance: Variance in recent alignment/confidence
                features (0.0 = stable, 1.0 = highly variable).
            recent_delta_magnitude: Average absolute delta from recent
                belief updates (0.0 = no change, 1.0 = maximum change).

        Returns:
            EUP score in [0.0, 1.0]. Higher means more pressure.
        """
        # Normalize saturation
        if max_queue_size <= 0:
            saturation = 0.0
        else:
            saturation = min(1.0, max(0.0, queue_depth / max_queue_size))

        # Clamp inputs to [0, 1]
        volatility = min(1.0, max(0.0, feature_variance))
        instability = min(1.0, max(0.0, recent_delta_magnitude))

        # Weighted combination
        eup = (
            self.saturation_weight * saturation
            + self.volatility_weight * volatility
            + self.instability_weight * instability
        )

        return round(min(1.0, max(0.0, eup)), 6)

    @staticmethod
    def classify_eup(eup: float) -> str:
        """Classify EUP level for adaptive scheduling.

        Args:
            eup: EUP score in [0.0, 1.0].

        Returns:
            One of 'low', 'medium', 'high'.
        """
        if eup < 0.33:
            return "low"
        elif eup < 0.66:
            return "medium"
        else:
            return "high"
