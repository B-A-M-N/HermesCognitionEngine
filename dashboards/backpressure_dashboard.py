"""Backpressure dashboard — real-time monitoring of queue depth and degradation.

Usage:
    python dashboards/backpressure_dashboard.py --demo
    python dashboards/backpressure_dashboard.py --json
"""

import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cognition_engine import CognitionEngine


def format_status(engine: CognitionEngine) -> str:
    """Format current backpressure/degradation status."""
    status = engine.get_control_status()
    bp = status["backpressure"]
    deg = status["degradation"]

    lines = []
    lines.append("=" * 50)
    lines.append("Backpressure Dashboard")
    lines.append(f"  {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}")
    lines.append("=" * 50)

    lines.append(f"\n  Queue:")
    lines.append(f"    Depth: {status['queue_depth']} / {status['queue_max']}")
    lines.append(f"    Fill:  {status['queue_depth']/max(status['queue_max'],1):.1%}")

    level = bp["level"]
    indicator = "🟢" if level == "normal" else "🟡" if level == "warning" else "🔴"
    lines.append(f"\n  Backpressure: {indicator} {level.upper()}")
    lines.append(f"    Throttle factor: {bp['throttle_factor']}")
    lines.append(f"    Shed fraction: {bp['shed_fraction']:.0%}")

    mode = deg["mode"]
    lines.append(f"\n  Degradation: {mode.upper()}")
    lines.append(f"    Tier 2 routing: {'ON' if deg['tier2_enabled'] else 'OFF'}")
    lines.append(f"    Model competition: {'ON' if deg['model_competition_enabled'] else 'OFF'}")
    lines.append(f"    Metrics: {'ON' if deg['metrics_enabled'] else 'OFF'}")
    lines.append(f"    Core only: {'YES' if deg['core_only'] else 'NO'}")

    lines.append(f"\n  EUP: {status['eup']:.4f} ({status['eup_level']})")
    lines.append(f"    Volatility: {status['volatility']:.4f}")
    lines.append(f"    Batch config: size={status['batch_config']['batch_size']} interval={status['batch_config']['interval_seconds']}s")

    lines.append(f"\n  Cooled theories: {len(status['cooled_theories'])}")
    lines.append(f"  Oscillating theories: {len(status['oscillating_theories'])}")

    return "\n".join(lines)


def run_demo():
    """Run a demo that shows backpressure with the worker."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    os.unlink(db_path)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        index_path = f.name
    os.unlink(index_path)

    # Small queue to trigger backpressure quickly
    engine = CognitionEngine(
        db_path, index_path,
        use_stub_perception=True,
        max_queue_size=20,
        worker_poll_interval=0.05,
    )
    engine.seed_theories()
    engine.start_worker()

    print("\nPhase 1: Normal processing (low pressure)")
    print("-" * 50)
    for i in range(5):
        engine.submit_event({
            "action": "user_action",
            "outcome": "success",
            "context": {"phase": 1, "i": i},
        })
    time.sleep(0.3)
    print(format_status(engine))

    print("\n\nPhase 2: Rapid fire (building pressure)")
    print("-" * 50)
    for i in range(15):
        engine.submit_event({
            "action": "user_action",
            "outcome": "success" if i % 2 == 0 else "failure",
            "context": {"phase": 2, "i": i},
        })
    time.sleep(0.3)
    print(format_status(engine))

    print("\n\nPhase 3: Drain queue (pressure relief)")
    print("-" * 50)
    while engine.event_queue.size() > 0:
        time.sleep(0.1)
    time.sleep(0.2)
    print(format_status(engine))

    engine.stop_worker()
    engine.close()
    os.unlink(db_path)
    os.unlink(index_path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.demo:
        run_demo()
    else:
        engine = CognitionEngine(use_stub_perception=True)
        engine.start_worker()
        if args.json:
            print(json.dumps(engine.get_control_status(), indent=2, default=str))
        else:
            print(format_status(engine))
        engine.stop_worker()
        engine.close()
