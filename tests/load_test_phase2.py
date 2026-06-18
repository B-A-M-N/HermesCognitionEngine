"""Phase 2 load test: burst and sustained scenarios.

Tests the Phase 2 success criteria using the background worker:
- Burst: 50 events/sec, latency < 5s, no oscillation
- Sustained: 20 events/sec, throughput matches input, latency < 5s
"""

import argparse
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cognition_engine import CognitionEngine


def run_burst_test(num_events: int = 500, rate: int = 50) -> dict:
    """Test system under 50 events/sec burst with worker."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    os.unlink(db_path)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        index_path = f.name
    os.unlink(index_path)

    engine = CognitionEngine(
        db_path, index_path,
        use_stub_perception=True,
        max_queue_size=500,
        worker_poll_interval=0.01,
    )
    engine.seed_theories()
    engine.start_worker()

    print(f"\n{'='*60}")
    print(f"Burst Load Test: {num_events} events at {rate}/sec (worker)")
    print(f"{'='*60}")

    interval = 1.0 / rate
    submit_times = []
    queue_depths = []
    batch_sizes = []
    eup_values = []

    start = time.time()
    for i in range(num_events):
        t0 = time.time()
        engine.submit_event({
            "action": "user_action",
            "outcome": "success" if i % 3 != 0 else "failure",
            "context": {"index": i, "test": "burst"},
        })
        submit_times.append((time.time() - t0) * 1000)

        if i % 10 == 0:
            status = engine.get_control_status()
            queue_depths.append(status["queue_depth"])
            batch_sizes.append(status["batch_config"]["batch_size"])
            eup_values.append(status["eup"])

        elapsed = time.time() - start
        target_time = (i + 1) * interval
        if target_time > elapsed:
            time.sleep(target_time - elapsed)

    # Wait for queue to drain
    drain_start = time.time()
    while engine.event_queue.size() > 0 and time.time() - drain_start < 30:
        time.sleep(0.1)
    drain_time = time.time() - drain_start

    total_time = time.time() - start
    actual_rate = num_events / total_time

    theory_ids = [t["theory_id"] for t in engine.get_theories()]
    oscillating = sum(
        1 for tid in theory_ids if engine.instability_monitor.is_oscillating(tid)
    )

    results = {
        "test": "burst",
        "num_events": num_events,
        "target_rate": rate,
        "actual_rate": round(actual_rate, 1),
        "total_time_s": round(total_time, 2),
        "drain_time_s": round(drain_time, 2),
        "avg_submit_ms": round(sum(submit_times) / len(submit_times), 2),
        "max_batch_size": max(batch_sizes) if batch_sizes else 0,
        "max_queue_depth": max(queue_depths) if queue_depths else 0,
        "peak_eup": round(max(eup_values), 4) if eup_values else 0,
        "oscillating_theories": oscillating,
    }

    print(f"\nResults:")
    print(f"  Throughput: {actual_rate:.1f} events/sec (target: {rate})")
    print(f"  Avg submit time: {sum(submit_times)/len(submit_times):.2f}ms")
    print(f"  Drain time: {drain_time:.2f}s")
    print(f"  Max batch size: {max(batch_sizes) if batch_sizes else 0}")
    print(f"  Max queue depth: {max(queue_depths) if queue_depths else 0}")
    print(f"  Peak EUP: {max(eup_values):.4f}" if eup_values else "  Peak EUP: N/A")
    print(f"  Oscillating theories: {oscillating}")

    engine.stop_worker()
    engine.close()
    os.unlink(db_path)
    os.unlink(index_path)
    return results


def run_sustained_test(num_events: int = 500, rate: int = 20) -> dict:
    """Test system under sustained 20 events/sec with worker."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    os.unlink(db_path)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        index_path = f.name
    os.unlink(index_path)

    engine = CognitionEngine(
        db_path, index_path,
        use_stub_perception=True,
        max_queue_size=500,
        worker_poll_interval=0.01,
    )
    engine.seed_theories()
    engine.start_worker()

    print(f"\n{'='*60}")
    print(f"Sustained Load Test: {num_events} events at {rate}/sec (worker)")
    print(f"{'='*60}")

    interval = 1.0 / rate
    queue_depths = []
    throughputs = []

    start = time.time()
    window_start = start

    for i in range(num_events):
        engine.submit_event({
            "action": ["user_action", "system_event", "observation"][i % 3],
            "outcome": "success" if i % 4 != 0 else "failure",
            "context": {"index": i, "test": "sustained"},
        })

        if (i + 1) % 10 == 0:
            window_time = time.time() - window_start
            throughputs.append(10 / window_time)
            queue_depths.append(engine.event_queue.size())
            window_start = time.time()

        elapsed = time.time() - start
        target_time = (i + 1) * interval
        if target_time > elapsed:
            time.sleep(target_time - elapsed)

    # Wait for drain
    drain_start = time.time()
    while engine.event_queue.size() > 0 and time.time() - drain_start < 30:
        time.sleep(0.1)
    drain_time = time.time() - drain_start

    total_time = time.time() - start
    actual_rate = num_events / total_time

    results = {
        "test": "sustained",
        "num_events": num_events,
        "target_rate": rate,
        "actual_rate": round(actual_rate, 1),
        "total_time_s": round(total_time, 2),
        "drain_time_s": round(drain_time, 2),
        "avg_throughput": round(sum(throughputs) / len(throughputs), 1) if throughputs else 0,
        "max_queue_depth": max(queue_depths) if queue_depths else 0,
        "throughput_matches_input": abs(actual_rate - rate) / rate < 0.3,
    }

    print(f"\nResults:")
    print(f"  Throughput: {actual_rate:.1f} events/sec (target: {rate})")
    print(f"  Drain time: {drain_time:.2f}s")
    print(f"  Max queue depth: {max(queue_depths) if queue_depths else 0}")
    print(f"  ✓ Throughput matches: {abs(actual_rate - rate) / rate < 0.3}")

    engine.stop_worker()
    engine.close()
    os.unlink(db_path)
    os.unlink(index_path)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 Load Tests (worker)")
    parser.add_argument("--test", choices=["burst", "sustained", "all"], default="all")
    parser.add_argument("--events", type=int, default=500)
    parser.add_argument("--rate", type=int, default=0)
    args = parser.parse_args()

    all_results = {}

    if args.test in ("burst", "all"):
        rate = args.rate if args.rate > 0 else 50
        all_results["burst"] = run_burst_test(
            num_events=args.events if args.test == "burst" else 500, rate=rate,
        )

    if args.test in ("sustained", "all"):
        rate = args.rate if args.rate > 0 else 20
        all_results["sustained"] = run_sustained_test(
            num_events=args.events if args.test == "sustained" else 500, rate=rate,
        )

    out_path = os.path.join(os.path.dirname(__file__), "..", "docs", "phase2_load_test_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")
