"""Volatility tracker - monitors variance in alignment_score and confidence.

Tracks a sliding window of recent (alignment_score, confidence) samples
and computes feature variance. Detects sudden spikes that may indicate
noisy or adversarial input.
"""

from __future__ import annotations

import math
from collections import deque


class VolatilityTracker:
    """Tracks variance in perception features over a sliding window.

    Maintains a fixed-size window of recent (alignment_score, confidence)
    samples and computes a combined feature variance score. Also detects
    sudden spikes where variance exceeds a configurable threshold.

    Example:
        >>> tracker = VolatilityTracker(window_size=20)
        >>> tracker.add_sample(alignment_score=0.7, confidence=0.8)
        >>> tracker.add_sample(alignment_score=-0.6, confidence=0.75)
        >>> variance = tracker.get_feature_variance()
        >>> isinstance(variance, float)
        True
    """

    def __init__(self, window_size: int = 50, spike_threshold: float = 0.25) -> None:
        """Initialize the volatility tracker.

        Args:
            window_size: Number of recent samples to retain.
            spike_threshold: Variance level above which a spike is detected.
        """
        self.window_size = window_size
        self.spike_threshold = spike_threshold
        self._alignment_scores: deque[float] = deque(maxlen=window_size)
        self._confidences: deque[float] = deque(maxlen=window_size)

    def add_sample(self, alignment_score: float, confidence: float) -> None:
        """Add a new (alignment_score, confidence) sample.

        Args:
            alignment_score: Feature alignment score, typically [-1.0, 1.0].
            confidence: Feature confidence, typically [0.0, 1.0].
        """
        self._alignment_scores.append(alignment_score)
        self._confidences.append(confidence)

    def get_feature_variance(self) -> float:
        """Compute combined feature variance from the sliding window.

        Variance is computed as the average of alignment_score variance
        and confidence variance, normalized to [0, 1].

        Returns:
            Combined variance score in [0.0, 1.0]. Returns 0.0 if
            fewer than 2 samples have been recorded.
        """
        if len(self._alignment_scores) < 2:
            return 0.0

        align_var = self._compute_variance(list(self._alignment_scores))
        conf_var = self._compute_variance(list(self._confidences))

        # alignment_score ranges [-1, 1] => max variance ~1.0
        # confidence ranges [0, 1] => max variance ~0.25
        # Normalize confidence variance to same scale
        normalized_conf_var = min(1.0, conf_var * 4.0)

        combined = (align_var + normalized_conf_var) / 2.0
        return round(min(1.0, max(0.0, combined)), 6)

    def detect_spike(self) -> bool:
        """Detect if current variance exceeds the spike threshold.

        Returns:
            True if feature variance exceeds spike_threshold.
        """
        return self.get_feature_variance() > self.spike_threshold

    @property
    def sample_count(self) -> int:
        """Number of samples currently in the window."""
        return len(self._alignment_scores)

    @staticmethod
    def _compute_variance(values: list[float]) -> float:
        """Compute population variance of a list of values.

        Args:
            values: List of numeric values.

        Returns:
            Population variance (float).
        """
        n = len(values)
        if n < 2:
            return 0.0
        mean = sum(values) / n
        return sum((x - mean) ** 2 for x in values) / n
