"""Backpressure manager - manages saturation-based backpressure levels.

Monitors queue fill levels and emits backpressure signals that can
be used to throttle event producers or trigger degradation modes.
"""

from __future__ import annotations

from src.control.event_queue import BackpressureLevel, EventQueue


class BackpressureManager:
    """Manages backpressure based on queue saturation.

    Watches an EventQueue and provides backpressure signals that
    producers can use to throttle input. Three levels of backpressure:
    - Normal:   queue < 70% full  → no throttling
    - Warning:  queue 70-90% full → mild throttling
    - Critical: queue >= 90% full → aggressive throttling / shedding

    Example:
        >>> from src.control.event_queue import EventQueue
        >>> queue = EventQueue(max_size=100)
        >>> mgr = BackpressureManager(queue)
        >>> mgr.level()
        <BackpressureLevel.NORMAL: 'normal'>
    """

    # Throttle factors (multiplier for incoming rate: 1.0 = no throttle)
    NORMAL_THROTTLE = 1.0
    WARNING_THROTTLE = 0.5
    CRITICAL_THROTTLE = 0.1

    # Shed probabilities (fraction of events to drop)
    NORMAL_SHED = 0.0
    WARNING_SHED = 0.0
    CRITICAL_SHED = 0.5

    def __init__(self, event_queue: EventQueue) -> None:
        """Initialize the backpressure manager.

        Args:
            event_queue: The event queue to monitor.
        """
        self.event_queue = event_queue

    def level(self) -> BackpressureLevel:
        """Return current backpressure level.

        Returns:
            BackpressureLevel enum value.
        """
        return self.event_queue.backpressure_level()

    def fill_ratio(self) -> float:
        """Return current queue fill ratio.

        Returns:
            Float in [0.0, 1.0].
        """
        return self.event_queue.fill_ratio()

    def throttle_factor(self) -> float:
        """Return throttle factor for current backpressure level.

        Producers should multiply their input rate by this factor.

        Returns:
            Float in [0.0, 1.0] where 1.0 = no throttling.
        """
        level = self.level()
        if level == BackpressureLevel.CRITICAL:
            return self.CRITICAL_THROTTLE
        elif level == BackpressureLevel.WARNING:
            return self.WARNING_THROTTLE
        return self.NORMAL_THROTTLE

    def should_shed(self) -> bool:
        """Randomly decide whether to shed (drop) an event.

        Uses shed probability based on current backpressure level.
        Should be called once per incoming event during critical pressure.

        Returns:
            True if the event should be dropped.
        """
        import random
        level = self.level()
        if level == BackpressureLevel.CRITICAL:
            return random.random() < self.CRITICAL_SHED
        return False

    def should_shed_fraction(self) -> float:
        """Return the fraction of events to shed at current level.

        Returns:
            Float in [0.0, 1.0].
        """
        level = self.level()
        if level == BackpressureLevel.CRITICAL:
            return self.CRITICAL_SHED
        elif level == BackpressureLevel.WARNING:
            return self.WARNING_SHED
        return self.NORMAL_SHED

    def status(self) -> dict[str, str | float]:
        """Return full backpressure status.

        Returns:
            Dict with level, fill_ratio, throttle_factor, shed_fraction.
        """
        return {
            "level": self.level().value,
            "fill_ratio": round(self.fill_ratio(), 4),
            "throttle_factor": self.throttle_factor(),
            "shed_fraction": self.should_shed_fraction(),
        }
