# Phase 2 Tuning Guide

## Overview

Phase 2 introduces adaptive control into the Hermes Cognition Engine. These parameters govern how the system responds to load, volatility, and instability.

## Configuration Parameters

### Epistemic Update Pressure (EUP)

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `saturation_weight` | 0.4 | 0.0-1.0 | How much queue fullness contributes to EUP |
| `volatility_weight` | 0.3 | 0.0-1.0 | How much feature variance contributes to EUP |
| `instability_weight` | 0.3 | 0.0-1.0 | How much delta magnitude contributes to EUP |

Weights are normalized to sum to 1.0. Increase `saturation_weight` if queue buildup is your primary concern. Increase `volatility_weight` if noisy inputs are common.

### Adaptive Batching

| Parameter | Low EUP | Medium EUP | High EUP |
|-----------|---------|------------|----------|
| Batch size | 1-5 | 5-20 | 20-100 |
| Interval | 1-2s | 2-5s | 5-10s |

These are interpolated linearly within each band. The batch scheduler reads EUP after each event and adjusts.

### Backpressure Thresholds

| Level | Queue Fill | Throttle | Shed |
|-------|-----------|----------|------|
| Normal | < 70% | 1.0 (none) | 0% |
| Warning | 70-90% | 0.5 (half) | 0% |
| Critical | >= 90% | 0.1 (90% reduction) | 50% |

### Degradation Modes

| Mode | Tier 2 | Model Competition | Metrics | Core Only |
|------|--------|-------------------|---------|-----------|
| Full | ✅ | ✅ | ✅ | ❌ |
| Reduced | ❌ | ✅ | ✅ | ❌ |
| Minimal | ❌ | ❌ | ✅ | ❌ |
| Survival | ❌ | ❌ | ❌ | ✅ |

### Theory Cooling

| Parameter | Default | Description |
|-----------|---------|-------------|
| `cooling_multiplier` | 2.0 | Hysteresis multiplier for cooled theories |
| `cooling_ticks` | 10 | Events before cooling fully decays |
| `max_multiplier` | 5.0 | Safety cap on cooling multiplier |

### Volatility Tracker

| Parameter | Default | Description |
|-----------|---------|-------------|
| `window_size` | 50 | Sliding window of recent feature samples |
| `spike_threshold` | 0.25 | Variance level that triggers spike detection |

### Instability Monitor

| Parameter | Default | Description |
|-----------|---------|-------------|
| `window_size` | 20 | Sliding window of recent deltas per theory |
| `oscillation_threshold` | 0.5 | Sign-change rate above which theory is oscillating |

## Tuning Recommendations

### High-throughput scenarios (100+ events/sec)
- Increase `saturation_weight` to 0.5-0.6
- Reduce `cooling_ticks` to 5 (faster recovery)
- Set `max_queue_size` to 500-1000

### Noisy input environments
- Increase `volatility_weight` to 0.4-0.5
- Increase `spike_threshold` to 0.3-0.4 (avoid false positives)
- Increase `cooling_multiplier` to 3.0

### Stability-critical applications
- Increase `instability_weight` to 0.4-0.5
- Reduce `oscillation_threshold` to 0.4 (detect earlier)
- Increase `cooling_ticks` to 20 (longer cooling)

### Resource-constrained environments
- Set `max_queue_size` to 50-100 (smaller queue)
- Reduce `window_size` in volatility tracker to 20
- Use `DegradationMode.SURVIVAL` as default

## Monitoring

Use `engine.get_control_status()` to monitor:
- `eup`: Current pressure (0.0-1.0)
- `backpressure.level`: normal/warning/critical
- `degradation.mode`: full/reduced/minimal/survival
- `volatility`: Feature variance
- `oscillating_theories`: List of oscillating theory IDs
- `cooled_theories`: List of cooled theory IDs
- `batch_config`: Current batch size and interval

## CLI

```bash
# Show control status
python cli/ingest_event.py --show-control

# Run demo with Phase 2 features
python cli/ingest_event.py --demo

# Run stabilization report
python tools/stabilization_report.py --demo

# Visualize hysteresis
python tools/hysteresis_visualizer.py --ascii

# Run backpressure dashboard
python dashboards/backpressure_dashboard.py --demo
```
