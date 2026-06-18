"""CLI tool for manual event ingestion.

Usage:
    python cli/ingest_event.py --action user_action --outcome success --context '{"user_id": "123"}'
    python cli/ingest_event.py --demo
"""

import argparse
import json
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cognition_engine import CognitionEngine


def main():
    parser = argparse.ArgumentParser(description="Hermes Cognition Engine - Event Ingestion CLI")
    parser.add_argument("--db", default="./data/hermes.db", help="Database path")
    parser.add_argument("--action", type=str, help="Event action")
    parser.add_argument("--outcome", type=str, help="Event outcome")
    parser.add_argument("--context", type=str, default="{}", help="Event context (JSON string)")
    parser.add_argument("--actor", type=str, help="Event actor")
    parser.add_argument("--show-control", action="store_true", help="Show Phase 2 control status")
    parser.add_argument("--demo", action="store_true", help="Run a demo with sample events")
    parser.add_argument("--show-theories", action="store_true", help="Show current theory states")
    parser.add_argument("--show-metrics", action="store_true", help="Show system metrics")

    args = parser.parse_args()

    engine = CognitionEngine(db_path=args.db, use_stub_perception=True)

    if args.demo:
        print("Running demo with 10 sample events...\n")
        engine.seed_theories()

        events = [
            {"action": "user_action", "outcome": "success", "context": {"user_id": "1"}},
            {"action": "user_action", "outcome": "success", "context": {"user_id": "2"}},
            {"action": "user_action", "outcome": "failure", "context": {"user_id": "3", "error": "timeout"}},
            {"action": "system_event", "outcome": "success", "context": {"service": "auth"}},
            {"action": "system_event", "outcome": "failure", "context": {"service": "db"}},
            {"action": "observation", "outcome": "partial", "context": {"metric": "latency"}},
            {"action": "user_action", "outcome": "success", "context": {"user_id": "4"}},
            {"action": "user_action", "outcome": "success", "context": {"user_id": "5"}},
            {"action": "system_event", "outcome": "success", "context": {"service": "api"}},
            {"action": "observation", "outcome": "partial", "context": {"metric": "errors"}},
        ]

        for i, event in enumerate(events):
            result = engine.process_event(event)
            print(f"  Event {i+1}: {event['action']}/{event['outcome']} -> "
                  f"{result['deltas_applied']} deltas, "
                  f"alignment={result['features']['alignment_score']:.2f}")

        print(f"\nTheories after processing:")
        for t in engine.get_theories():
            print(f"  [{t['belief_scope']}] {t['statement'][:60]}")
            print(f"    support={t['support_log_odds']:.4f} counter={t['counter_log_odds']:.4f} samples={t['sample_size']}")

        print(f"\nMetrics:")
        metrics = engine.get_metrics()
        print(f"  Events: {metrics['database']['event_count']}")
        print(f"  Evidence links: {metrics['database']['evidence_count']}")
        print(f"  Avg support: {metrics['belief_stats']['avg_support_log_odds']:.4f}")

    elif args.show_theories:
        theories = engine.get_theories()
        if not theories:
            print("No theories found. Run with --demo first.")
        for t in theories:
            print(json.dumps(t, indent=2, default=str))

    elif args.show_control:
        status = engine.get_control_status()
        print(json.dumps(status, indent=2, default=str))

    elif args.show_metrics:
        metrics = engine.get_metrics()
        print(json.dumps(metrics, indent=2, default=str))

    elif args.action:
        context = json.loads(args.context)
        event = {"action": args.action, "context": context}
        if args.outcome:
            event["outcome"] = args.outcome
        if args.actor:
            event["actor"] = args.actor

        # Seed theories if none exist
        if not engine.get_theories():
            engine.seed_theories()

        result = engine.process_event(event)
        print(json.dumps(result, indent=2, default=str))

    else:
        parser.print_help()

    engine.close()


if __name__ == "__main__":
    main()
