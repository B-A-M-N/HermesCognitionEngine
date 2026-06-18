"""Batch processor - processes event batches through the perception layer.

Takes batches from the EventQueue, extracts features using the
perception layer (deterministic stub or LLM), and returns processed
results ready for routing and VM computation.
"""

from __future__ import annotations

import logging
from typing import Any

from src.control.event_queue import EventQueue
from src.perception.deterministic_stub import extract_features as stub_extract_features

logger = logging.getLogger(__name__)


class BatchProcessor:
    """Processes batches of events through the perception layer.

    Pulls events from an EventQueue in batches, extracts features
    from each event, and returns structured results.

    Example:
        >>> from src.control.event_queue import EventQueue
        >>> queue = EventQueue(max_size=100)
        >>> processor = BatchProcessor(queue, batch_size=5)
        >>> queue.put({"action": "user_action", "outcome": "success"})
        >>> results = processor.process_batch()
        >>> len(results)
        1
    """

    def __init__(
        self,
        event_queue: EventQueue,
        batch_size: int = 10,
        use_stub: bool = True,
    ) -> None:
        """Initialize the batch processor.

        Args:
            event_queue: Source EventQueue to pull events from.
            batch_size: Default number of events per batch.
            use_stub: If True, use deterministic stub for perception.
        """
        self.event_queue = event_queue
        self.batch_size = batch_size
        self.use_stub = use_stub
        self._total_processed: int = 0

    def process_batch(
        self, batch_size: int | None = None, timeout: float = 1.0
    ) -> list[dict[str, Any]]:
        """Pull a batch from the queue and process through perception.

        Args:
            batch_size: Override default batch size for this call.
            timeout: Max seconds to wait for the first event.

        Returns:
            List of dicts with 'event' and 'features' keys.
        """
        size = batch_size or self.batch_size
        events = self.event_queue.get_batch(batch_size=size, timeout=timeout)

        results = []
        for event in events:
            try:
                features = self._extract_features(event)
                results.append({
                    "event": event,
                    "features": features,
                    "success": True,
                })
            except Exception as e:
                logger.error("Failed to process event: %s", e)
                results.append({
                    "event": event,
                    "features": None,
                    "success": False,
                    "error": str(e),
                })

        self._total_processed += len(results)
        logger.info("Processed batch: %d events (%d total)", len(results), self._total_processed)
        return results

    def _extract_features(self, event: dict[str, Any]) -> dict[str, Any]:
        """Extract features from a single event.

        Args:
            event: Raw event dict.

        Returns:
            Feature dict with alignment_score, confidence, semantic_implication.
        """
        if self.use_stub:
            return stub_extract_features(event)
        else:
            # Future: LLM perception
            return stub_extract_features(event)

    @property
    def total_processed(self) -> int:
        """Total number of events processed so far."""
        return self._total_processed
