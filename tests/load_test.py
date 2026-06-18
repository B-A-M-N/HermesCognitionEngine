"""Load test - stress the core loop with many events."""

import argparse
import json
import os
import sys
import tempfile
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingestion.event_ingestor import EventIngestor
from src.embedding.embedding_generator import EmbeddingGenerator
from src.perception.deterministic_stub import extract_features
from src.routing.index_manager import IndexManager
from src.vm.state_updater import StateUpdater
from src.observability.audit_trail import AuditTrail
from src.observability.metrics_collector import MetricsCollector


EVENT_TEMPLATES = [
    {"action": "user_action", "outcome": "success", "context": {"user_id": "user_{i}"}},
    {"action": "user_action", "outcome": "failure", "context": {"user_id": "user_{i}", "error": "timeout"}},
    {"action": "system_event", "outcome": "success", "context": {"service": "auth"}},
    {"action": "system_event", "outcome": "failure", "context": {"service": "db", "error": "connection_lost"}},
    {"action": "observation", "outcome": "partial", "context": {"metric": "latency", "value": 150}},
]


def run_load_test(num_events: int = 100, rate: int = 10) -> dict[str, Any]:
    """Run a load test ingesting events at a given rate."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    os.unlink(db_path)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        index_path = f.name
    os.unlink(index_path)

    ingestor = EventIngestor(db_path)
    embedder = EmbeddingGenerator(use_stub=True)
    index_manager = IndexManager(ingestor._conn, index_path)
    updater = StateUpdater(ingestor._conn)
    audit = AuditTrail(ingestor._conn)
    metrics = MetricsCollector(ingestor._conn)

    theory_ids = index_manager.seed_initial_theories()

    print(f"\n{'='*60}")
    print(f"Load Test: {num_events} events at {rate} events/sec")
    print(f"{'='*60}")

    start_time = time.time()
    event_times = []
    delta_counts = []

    for i in range(num_events):
        evt_start = time.time()

        template = EVENT_TEMPLATES[i % len(EVENT_TEMPLATES)]
        event = {k: (v.format(i=i) if isinstance(v, str) else v) for k, v in template.items()}

        try:
            event_id = ingestor.ingest(event)
            features = extract_features(event)
            candidates = index_manager.route(action=event["action"])

            count = 0
            for theory_id in candidates:
                result = updater.apply_delta(event_id, theory_id, features)
                if not result.get("skipped"):
                    count += 1
                    metrics.record_delta(
                        result.get("effective_delta", 0),
                        result.get("evidence_type", "neutral"),
                    )
            delta_counts.append(count)

        except Exception as e:
            print(f"  ERROR at event {i}: {e}")

        event_times.append((time.time() - evt_start) * 1000)  # ms

    total_time = time.time() - start_time

    # Summary
    print(f"\nResults:")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Throughput: {num_events / total_time:.1f} events/sec")
    print(f"  Avg event latency: {sum(event_times) / len(event_times):.1f}ms")
    print(f"  Max event latency: {max(event_times):.1f}ms")
    print(f"  Total deltas applied: {sum(delta_counts)}")

    theory_state = updater.get_all_theories()
    print(f"\n  Theory States:")
    for t in theory_state:
        print(f"    {t['statement'][:50]}... | support={t['support_log_odds']:.4f} samples={t['sample_size']}")

    summary = {
        "num_events": num_events,
        "target_rate": rate,
        "total_time_s": round(total_time, 2),
        "throughput_eps": round(num_events / total_time, 1),
        "avg_latency_ms": round(sum(event_times) / len(event_times), 1),
        "max_latency_ms": round(max(event_times), 1),
        "total_deltas": sum(delta_counts),
        "theories": [
            {
                "statement": t["statement"][:60],
                "support_log_odds": t["support_log_odds"],
                "counter_log_odds": t["counter_log_odds"],
                "sample_size": t["sample_size"],
            }
            for t in theory_state
        ],
    }

    ingestor.close()
    embedder.close()
    os.unlink(db_path)
    os.unlink(index_path)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load test for Hermes Cognition Engine")
    parser.add_argument("--num_events", type=int, default=100)
    parser.add_argument("--rate", type=int, default=10)
    args = parser.parse_args()

    result = run_load_test(args.num_events, args.rate)

    # Save results
    with open("docs/load_test_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResults saved to docs/load_test_results.json")
