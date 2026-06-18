"""Bounded elasticity - dynamic hysteresis that prevents early fossilization
but stabilizes mature theories.

Uses tanh to bound the elasticity:
- New theories (sample_size=0): threshold ≈ 0.01 (very sensitive)
- Mature theories (sample_size=100): threshold ≈ 0.02 (stable)
- Very mature (sample_size=1000): threshold ≈ 0.03 (resistant)

The tanh function ensures the threshold never grows beyond ~0.03,
preventing theories from becoming completely fossilized.
"""

import math

# Base hysteresis threshold for new theories
BASE_HYSTERESIS_THRESHOLD = 0.01

# Maximum multiplier (tanh asymptotically approaches 2.0)
MAX_ELASTICITY_MULTIPLIER = 2.0


def calculate_hysteresis_threshold(sample_size: int) -> float:
    """Calculate dynamic hysteresis threshold based on theory maturity.

    Uses tanh to bound the elasticity:
    - New theories (sample_size=0): threshold ≈ 0.01 (very sensitive)
    - Mature theories (sample_size=100): threshold ≈ 0.02 (stable)
    - Very mature (sample_size=1000): threshold ≈ 0.03 (resistant)

    Args:
        sample_size: Number of evidence items the theory has accumulated.

    Returns:
        Hysteresis threshold (float). Deltas with absolute value below
        this threshold are discarded as noise.
    """
    # Elasticity factor bounded by tanh: ranges from 1.0 to ~2.0
    elasticity = 1.0 + math.tanh(math.log(1 + sample_size))

    # Clamp to maximum multiplier
    elasticity = min(elasticity, MAX_ELASTICITY_MULTIPLIER)

    threshold = BASE_HYSTERESIS_THRESHOLD * elasticity

    return round(threshold, 6)
