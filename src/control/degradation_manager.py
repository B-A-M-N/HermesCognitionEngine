"""Degradation manager - manages system degradation modes under pressure.

Under high backpressure or resource constraints, the system can
selectively disable expensive features to maintain core functionality:
- Tier 2 routing (broader but slower index lookups)
- Model competition (running multiple LLMs for consensus)
- Non-essential metrics collection
"""

from __future__ import annotations

from enum import Enum

from src.control.event_queue import BackpressureLevel


class DegradationMode(Enum):
    """System degradation levels."""
    FULL = "full"           # All features enabled
    REDUCED = "reduced"     # Tier 2 disabled
    MINIMAL = "minimal"     # Tier 2 + model competition disabled
    SURVIVAL = "survival"   # Only core pipeline active


class DegradationManager:
    """Manages degradation modes based on system pressure.

    As backpressure increases, the system progressively disables
    expensive features to maintain responsiveness.

    Degradation tiers:
        FULL:     All features active (Tier 1+2, model competition, metrics)
        REDUCED:  Tier 2 routing disabled, fallback to Tier 1 only
        MINIMAL:  Tier 2 + model competition disabled
        SURVIVAL: Only core pipeline (Tier 1 routing, single model, no metrics)

    Example:
        >>> mgr = DegradationManager()
        >>> mgr.current_mode()
        <DegradationMode.FULL: 'full'>
        >>> mgr.update(BackpressureLevel.WARNING)
        >>> mgr.is_tier2_enabled()
        True
        >>> mgr.update(BackpressureLevel.CRITICAL)
        >>> mgr.is_tier2_enabled()
        False
    """

    def __init__(self, initial_mode: DegradationMode | None = None) -> None:
        """Initialize the degradation manager.

        Args:
            initial_mode: Starting degradation mode. Defaults to FULL.
        """
        self._mode = initial_mode or DegradationMode.FULL

    def update(self, backpressure: BackpressureLevel) -> DegradationMode:
        """Update degradation mode based on backpressure level.

        Args:
            backpressure: Current backpressure level from the event queue.

        Returns:
            New degradation mode.
        """
        if backpressure == BackpressureLevel.CRITICAL:
            self._mode = DegradationMode.SURVIVAL
        elif backpressure == BackpressureLevel.WARNING:
            self._mode = DegradationMode.MINIMAL
        else:
            self._mode = DegradationMode.FULL

        return self._mode

    def current_mode(self) -> DegradationMode:
        """Return the current degradation mode.

        Returns:
            Current DegradationMode.
        """
        return self._mode

    def is_tier2_enabled(self) -> bool:
        """Check if Tier 2 routing is enabled.

        Returns:
            True if Tier 2 routing should be used.
        """
        return self._mode in (DegradationMode.FULL, DegradationMode.REDUCED)

    def is_model_competition_enabled(self) -> bool:
        """Check if model competition is enabled.

        Returns:
            True if multiple models should be run for consensus.
        """
        return self._mode == DegradationMode.FULL

    def is_metrics_enabled(self) -> bool:
        """Check if detailed metrics collection is enabled.

        Returns:
            True if metrics should be collected.
        """
        return self._mode in (DegradationMode.FULL, DegradationMode.REDUCED)

    def is_core_only(self) -> bool:
        """Check if only the core pipeline is active.

        Returns:
            True if system is in survival mode.
        """
        return self._mode == DegradationMode.SURVIVAL

    def set_mode(self, mode: DegradationMode) -> None:
        """Manually set the degradation mode.

        Args:
            mode: Degradation mode to set.
        """
        self._mode = mode

    def reset(self) -> None:
        """Reset to FULL mode (all features enabled)."""
        self._mode = DegradationMode.FULL

    def status(self) -> dict[str, str | bool]:
        """Return full degradation status.

        Returns:
            Dict with current mode and feature flags.
        """
        return {
            "mode": self._mode.value,
            "tier2_enabled": self.is_tier2_enabled(),
            "model_competition_enabled": self.is_model_competition_enabled(),
            "metrics_enabled": self.is_metrics_enabled(),
            "core_only": self.is_core_only(),
        }
