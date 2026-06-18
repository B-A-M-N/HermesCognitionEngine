"""Load testing framework for 5000+ theories.

Generates synthetic theories and events, then measures system throughput
and latency under load.
"""

import logging
import time
import uuid
from typing import Any

import duckdb

from src.embedding.embedding_generator import EmbeddingGenerator
from src.ingestion.event_ingestor import EventIngestor
from src.perception.deterministic_stub import extract_features
from src.routing.index_manager import IndexManager
from src.vm.state_updater import StateUpdater

logger = logging.getLogger(__name__)

# Templates for generating synthetic data
ACTIONS = [
    "user_action", "system_event", "observation",
    "user_action", "system_event", "observation",
    "user_action", "system_event",
]

SCOPES = [
    "user_behavior", "system_health", "authentication", "data_access",
    "general", "monitoring", "storage", "networking",
]

OUTCOMES = ["success", "failure", "partial", "timeout", "error"]


class LoadTest:
    """Load testing framework that benchmarks the Cognition Engine.

    Generates synthetic theories and events to test system performance
    at scale (5000+ theories).

    Attributes:
        db_path: Path to the DuckDB database.
        index_path: Path to the Tier 1 index JSON file.
        ingestor: EventIngestor instance.
        embedder: EmbeddingGenerator instance.
        index_manager: IndexManager instance.
        updater: StateUpdater instance.
        db: Direct DuckDB connection.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        index_path: str | None = None,
    ):
        if index_path is None:
            import tempfile
            import os
            f = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
            index_path = f.name
            f.close()
            os.unlink(index_path)

        self.db_path = db_path
        self.index_path = index_path
        self._temp_index = self.index_path

        self.ingestor = EventIngestor(db_path)
        self.embedder = EmbeddingGenerator(use_stub=True)
        self.index_manager = IndexManager(self.ingestor._conn, index_path)
        self.updater = StateUpdater(self.ingestor._conn)
        self.db = self.ingestor._conn

    def generate_synthetic_theories(self, count: int) -> list[str]:
        """Generate and seed synthetic theories into the database.

        Args:
            count: Number of theories to generate.

        Returns:
            List of theory UUIDs created.
        """
        theory_ids = []
        for i in range(count):
            theory_id = str(uuid.uuid4())
            action = ACTIONS[i % len(ACTIONS)]
            scope = SCOPES[i % len(SCOPES)]
            statement = (
                f"Synthetic theory #{i}: "
                f"{action} events in {scope} scope are generally "
                f"{OUTCOMES[i % len(OUTCOMES)]}"
            )

            self.db.execute(
                """
                INSERT INTO working_theories
                    (theory_id, statement, belief_scope, support_log_odds,
                     counter_log_odds, sample_size, derivation_version)
                VALUES (?, ?, ?, 0, 0, 0, 1)
                """,
                [theory_id, statement, scope],
            )

            # Register in index
            self.index_manager.register_theory(theory_id, scope, [action])
            theory_ids.append(theory_id)

        # Save the index
        self.index_manager.save()

        logger.info("Generated %d synthetic theories", count)
        return theory_ids

    def generate_synthetic_events(self, count: int) -> list[str]:
        """Generate and ingest synthetic events.

        Args:
            count: Number of events to generate.

        Returns:
            List of event UUIDs created.
        """
        event_ids = []
        for i in range(count):
            event = {
                "action": ACTIONS[i % len(ACTIONS)],
                "outcome": OUTCOMES[i % len(OUTCOMES)],
                "context": {
                    "index": i,
                    "batch": i // 100,
                    "source": "load_test",
                },
            }
            event_id = self.ingestor.ingest(event)
            event_ids.append(event_id)

        logger.info("Generated %d synthetic events", count)
        return event_ids

    def run_load_test(
        self,
        num_events: int = 100,
        num_theories: int = 50,
    ) -> dict[str, Any]:
        """Run a full load test: generate theories, process events, measure.

        Args:
            num_events: Number of events to process.
            num_theories: Number of theories to generate.

        Returns:
            Dictionary with throughput, latency, and timing metrics.
        """
        # 1. Generate theories
        theory_ids = self.generate_synthetic_theories(num_theories)

        # 2. Process events through the pipeline
        start_time = time.time()
        event_times: list[float] = []
        total_deltas = 0

        for i in range(num_events):
            evt_start = time.time()

            # Create an event
            event = {
                "action": ACTIONS[i % len(ACTIONS)],
                "outcome": OUTCOMES[i % len(OUTCOMES)],
                "context": {"index": i},
            }

            event_id = self.ingestor.ingest(event)
            features = extract_features(event)
            candidates = self.index_manager.route(action=event["action"])

            for theory_id in candidates:
                result = self.updater.apply_delta(event_id, theory_id, features)
                if not result.get("skipped"):
                    total_deltas += 1

            event_times.append((time.time() - evt_start) * 1000)  # ms

        total_time = time.time() - start_time

        # 3. Compile results
        results = {
            "num_theories": num_theories,
            "num_events": num_events,
            "total_time_s": round(total_time, 3),
            "throughput_eps": round(num_events / total_time, 1) if total_time > 0 else 0,
            "avg_latency_ms": round(
                sum(event_times) / len(event_times), 2
            ) if event_times else 0,
            "max_latency_ms": round(max(event_times), 2) if event_times else 0,
            "total_deltas": total_deltas,
            "theory_ids": theory_ids,
        }

        logger.info(
            "Load test complete: %d events, %.1f events/sec, %.2fms avg latency",
            num_events,
            results["throughput_eps"],
            results["avg_latency_ms"],
        )
        return results

    def cleanup(self) -> None:
        """Release resources."""
        self.embedder.close()
        self.ingestor.close()
