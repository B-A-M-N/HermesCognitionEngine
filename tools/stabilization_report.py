"""Stabilization report CLI tool.

Lists oscillating theories, shows recent delta history, and recommends actions:
- COOL: Theory is oscillating — apply cooling
- RETIRE: Theory has low confidence and is stale
- INVESTIGATE: Theory has unusual delta patterns
- STABLE: Theory is healthy

Usage:
    python tools/stabilization_report.py --demo
    python tools/stabilization_report.py --db ./data/hermes.db --json
"""

import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cognition_engine import CognitionEngine
from src.stabilization.oscillation_detector import OscillationDetector


def generate_report(engine: CognitionEngine, json_output: bool = False) -> str:
    """Generate a stabilization report for all theories."""
    theories = engine.get_theories()
    detector = engine.instability_monitor
    cooler = engine.theory_cooler

    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("Stabilization Report")
    report_lines.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    report_lines.append("=" * 60)

    oscillating = []
    cooled = []
    stable = []
    recommendations = []

    for theory in theories:
        tid = theory["theory_id"]
        is_osc = detector.is_oscillating(tid)
        is_cool = cooler.is_cooled(tid)
        osc_rate = detector.get_oscillation_rate(tid)
        avg_delta = detector.get_recent_delta_magnitude(tid)
        sample_size = theory["sample_size"]
        support = theory["support_log_odds"]
        counter = theory["counter_log_odds"]

        # Determine recommendation
        if is_osc and not is_cool:
            action = "COOL"
            reason = f"Oscillation rate {osc_rate:.0%} — apply elevated hysteresis"
            oscillating.append(tid)
        elif is_cool:
            action = "MONITOR"
            reason = f"Cooled ({cooler._cooling_state.get(tid, 0)} ticks remaining)"
            cooled.append(tid)
        elif sample_size > 20 and abs(support) < 0.1 and abs(counter) < 0.1:
            action = "INVESTIGATE"
            reason = f"Low evidence after {sample_size} samples — may need retirement"
            stable.append(tid)
        else:
            action = "STABLE"
            reason = f"Healthy (support={support:.2f}, counter={counter:.2f})"
            stable.append(tid)

        recommendations.append({
            "theory_id": tid,
            "statement": theory["statement"][:60],
            "action": action,
            "reason": reason,
            "oscillation_rate": osc_rate,
            "avg_delta": avg_delta,
            "sample_size": sample_size,
            "cooled": is_cool,
        })

        report_lines.append(f"\n  [{action}] {theory['statement'][:60]}")
        report_lines.append(f"    ID: {tid[:8]}...")
        report_lines.append(f"    Scope: {theory['belief_scope']}")
        report_lines.append(f"    Support: {support:.4f}  Counter: {counter:.4f}  Samples: {sample_size}")
        report_lines.append(f"    Oscillation rate: {osc_rate:.0%}  Avg delta: {avg_delta:.4f}")
        report_lines.append(f"    Cooled: {'Yes (' + str(cooler._cooling_state.get(tid, 0)) + ' ticks)' if is_cool else 'No'}")
        report_lines.append(f"    → {reason}")

    # Summary
    report_lines.append(f"\n{'='*60}")
    report_lines.append("Summary")
    report_lines.append(f"{'='*60}")
    report_lines.append(f"  Total theories: {len(theories)}")
    report_lines.append(f"  Oscillating: {len(oscillating)}")
    report_lines.append(f"  Cooled: {len(cooled)}")
    report_lines.append(f"  Stable: {len(stable)}")

    if oscillating:
        report_lines.append(f"\n  ⚠ {len(oscillating)} theory(ies) need cooling!")
    if not oscillating and not cooled:
        report_lines.append(f"\n  ✓ All theories stable.")

    report = "\n".join(report_lines)

    if json_output:
        return json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "summary": {
                "total": len(theories),
                "oscillating": len(oscillating),
                "cooled": len(cooled),
                "stable": len(stable),
            },
            "recommendations": recommendations,
        }, indent=2)

    return report


def main():
    parser = argparse.ArgumentParser(description="Stabilization Report")
    parser.add_argument("--db", default="./data/hermes.db", help="Database path")
    parser.add_argument("--index", default="./data/tier1_index.json", help="Index path")
    parser.add_argument("--demo", action="store_true", help="Run with demo data")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    if args.demo:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        os.unlink(db_path)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            index_path = f.name
        os.unlink(index_path)

        engine = CognitionEngine(db_path, index_path, use_stub_perception=True)
        engine.seed_theories()

        # Create some oscillation
        theory_ids = [t["theory_id"] for t in engine.get_theories()]
        for i in range(20):
            engine.process_event({
                "action": "user_action",
                "outcome": "success" if i % 2 == 0 else "failure",
                "context": {"demo": i},
            })

        print(generate_report(engine, json_output=args.json))
        engine.close()
        os.unlink(db_path)
        os.unlink(index_path)
    else:
        engine = CognitionEngine(args.db, args.index, use_stub_perception=True)
        print(generate_report(engine, json_output=args.json))
        engine.close()


if __name__ == "__main__":
    main()


# Public API for tests and external callers

def recommend_action(theory: dict) -> str:
    """Recommend an action for a theory based on its state.

    Args:
        theory: Dict with keys: oscillation_ratio, support_log_odds,
                counter_log_odds, sample_size

    Returns:
        String recommendation: "CRITICAL", "WARNING", "INFO", or "MONITOR"
    """
    ratio = theory.get("oscillation_ratio", 0.0)
    support = theory.get("support_log_odds", 0.0)
    counter = theory.get("counter_log_odds", 0.0)
    sample_size = theory.get("sample_size", 0)

    total = abs(support) + abs(counter)

    if ratio > 0.95 and total > 5.0 and sample_size > 50:
        return "CRITICAL: Theory is highly oscillating with strong beliefs — apply aggressive cooling or retire"
    elif ratio > 0.90 and total > 2.0:
        return "WARNING: Theory is oscillating — apply cooling and monitor"
    elif sample_size < 5:
        return "INFO: Theory is immature — gather more evidence before assessing"
    else:
        return "MONITOR: Theory is stable"
