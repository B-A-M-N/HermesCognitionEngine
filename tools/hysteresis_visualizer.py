"""Hysteresis visualizer — plot hysteresis threshold vs sample_size.

Shows how the dynamic hysteresis threshold changes as theories mature,
and how TheoryCooler elevates it for oscillating theories.

Usage:
    python tools/hysteresis_visualizer.py --ascii
    python tools/hysteresis_visualizer.py --output plot.png
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.control.bounded_elasticity import calculate_hysteresis_threshold


def ascii_plot(max_samples: int = 200, width: int = 60, height: int = 15) -> str:
    """Generate an ASCII plot of hysteresis threshold vs sample_size."""
    # Compute thresholds
    samples = list(range(0, max_samples + 1, max(1, max_samples // 100)))
    thresholds = [calculate_hysteresis_threshold(s) for s in samples]
    cooled_thresholds = [t * 2.0 for t in thresholds]  # 2x cooling

    max_t = max(cooled_thresholds) * 1.1
    min_t = 0

    lines = []
    lines.append("Hysteresis Threshold vs Sample Size")
    lines.append(f"  Base (bounded elasticity) and Cooled (2x multiplier)")
    lines.append("")

    # Y-axis labels
    for row in range(height, -1, -1):
        t = min_t + (max_t - min_t) * (row / height)
        label = f"{t:.4f} |"

        # Plot points
        row_str = [" "] * (width + 1)
        for i, (s, th, cth) in enumerate(zip(samples, thresholds, cooled_thresholds)):
            col = int(i * width / len(samples))
            if col > width:
                continue
            # Base threshold
            if abs(th - t) < (max_t - min_t) / (height * 2):
                row_str[col] = "·"
            # Cooled threshold
            if abs(cth - t) < (max_t - min_t) / (height * 2):
                row_str[col] = "○"

        lines.append(label + "".join(row_str))

    # X-axis
    lines.append(" " * 8 + "+" + "-" * width)
    x_label = f"     0{' ' * (width // 2 - 5)}{max_samples // 2}{' ' * (width // 2 - 5)}{max_samples}"
    lines.append(x_label)
    lines.append("     Sample Size")
    lines.append("")
    lines.append("  · = base threshold  ○ = cooled threshold (2x)")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Hysteresis Visualizer")
    parser.add_argument("--ascii", action="store_true", help="Print ASCII plot")
    parser.add_argument("--output", type=str, help="Output file (PNG/SVG, requires matplotlib)")
    parser.add_argument("--max-samples", type=int, default=200, help="Max sample size to plot")
    args = parser.parse_args()

    if args.ascii or not args.output:
        print(ascii_plot(max_samples=args.max_samples))
        return

    # Matplotlib plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Use --ascii for terminal plot.")
        sys.exit(1)

    samples = list(range(0, args.max_samples + 1))
    thresholds = [calculate_hysteresis_threshold(s) for s in samples]
    cooled = [t * 2.0 for t in thresholds]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(samples, thresholds, label="Base (bounded elasticity)", linewidth=2)
    ax.plot(samples, cooled, label="Cooled (2x multiplier)", linewidth=2, linestyle="--")
    ax.set_xlabel("Sample Size (Theory Maturity)")
    ax.set_ylabel("Hysteresis Threshold")
    ax.set_title("Dynamic Hysteresis: Threshold vs Theory Maturity")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.output, dpi=150)
    print(f"Plot saved to {args.output}")


# Public API for tests and external callers

def _compute_thresholds(max_samples: int = 100):
    """Compute hysteresis thresholds for sample sizes 0..max_samples.

    Returns:
        (sample_sizes, thresholds) — two lists of equal length.
    """
    ss = list(range(0, max_samples + 1))
    th = [calculate_hysteresis_threshold(s) for s in ss]
    return ss, th


def _ascii_plot(sample_sizes, thresholds, width=60, height=15) -> str:
    """Generate ASCII plot from pre-computed thresholds."""
    max_t = max(thresholds) * 1.1 if thresholds else 1.0
    min_t = 0

    lines = []
    lines.append("Hysteresis Threshold vs Sample Size")
    for row in range(height, -1, -1):
        t = min_t + (max_t - min_t) * (row / height)
        label = f"{t:.4f} |"
        row_str = [" "] * (width + 1)
        for i, th in enumerate(thresholds):
            col = int(i * width / len(thresholds)) if thresholds else 0
            if col > width:
                continue
            if abs(th - t) < (max_t - min_t) / (height * 2):
                row_str[col] = "·"
        lines.append(label + "".join(row_str))
    lines.append(" " * 8 + "+" + "-" * width)
    return "\n".join(lines)


if __name__ == "__main__":
    main()
