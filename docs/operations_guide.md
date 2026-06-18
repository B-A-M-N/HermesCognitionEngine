# Phase 2 Operations Guide

## System Overview

Phase 2 adds adaptive control to the Cognition Engine. The system monitors its own health and adjusts behavior to maintain stability under varying load conditions.

## Key Concepts

### Epistemic Update Pressure (EUP)
A composite score (0.0-1.0) measuring system stress from three signals:
- **Saturation**: How full the event queue is
- **Volatility**: Variance in incoming feature values
- **Instability**: Magnitude of recent belief changes

### Degradation Modes
The system has four operating modes that activate automatically:
1. **Full**: All features active
2. **Reduced**: Tier 2 routing disabled
3. **Minimal**: Tier 2 + model competition disabled
4. **Survival**: Only core pipeline active

### Theory Cooling
When a theory's belief oscillates (frequent sign changes), its hysteresis threshold is temporarily elevated to dampen the oscillation. Cooling decays over time.

## Monitoring

### Check Control Status
```python
status = engine.get_control_status()
print(f"EUP: {status['eup']:.4f} ({status['eup_level']})")
print(f"Backpressure: {status['backpressure']['level']}")
print(f"Degradation: {status['degradation']['mode']}")
```

### CLI Commands
```bash
# View current control state
python cli/ingest_event.py --show-control

# Generate stabilization report
python tools/stabilization_report.py --db ./data/hermes.db

# View backpressure dashboard
python dashboards/backpressure_dashboard.py --db ./data/hermes.db

# Visualize hysteresis curve
python tools/hysteresis_visualizer.py --ascii
```

## Common Issues

### High EUP (0.7+)
**Symptoms**: System under heavy load, queue building up
**Causes**: High event rate, noisy inputs, or oscillating theories
**Actions**:
1. Check `status['backpressure']['level']` — if critical, events may be shed
2. Check `status['oscillating_theories']` — cool oscillating theories
3. Increase `max_queue_size` if queue is consistently full
4. Consider reducing event ingestion rate

### Oscillating Theories
**Symptoms**: Theories with frequent belief reversals
**Causes**: Contradictory evidence, noisy perception, or unstable environment
**Actions**:
1. Run `python tools/stabilization_report.py` to identify oscillating theories
2. Check if cooling is applied (`status['cooled_theories']`)
3. If oscillation persists, consider retiring the theory (Phase 3 GC)
4. Increase `cooling_multiplier` for more aggressive damping

### Degradation Mode Stuck in Survival
**Symptoms**: System running in survival mode, features disabled
**Causes**: Sustained critical backpressure
**Actions**:
1. Check queue depth — drain if possible
2. Check for event backlog in upstream systems
3. Verify `max_queue_size` is appropriate for workload
4. Consider horizontal scaling (multiple engine instances)

### High Volatility
**Symptoms**: `status['volatility']` consistently > 0.3
**Causes**: Noisy perception features, adversarial inputs, or unstable environment
**Actions**:
1. Check perception layer — may need better feature extraction
2. Increase `spike_threshold` in VolatilityTracker
3. Increase `volatility_weight` in EUP to trigger earlier degradation

## Tuning Parameters

See `docs/tuning_guide.md` for the full parameter reference.

Quick adjustments:
- **More aggressive degradation**: Lower backpressure thresholds (0.6/0.8 instead of 0.7/0.9)
- **More sensitive cooling**: Lower `oscillation_threshold` to 0.4
- **Larger batches**: Increase `max_queue_size` to 500+
- **Faster recovery**: Reduce `cooling_ticks` to 5

## Load Testing

```bash
# Burst test: 500 events at 50/sec
python tests/load_test_phase2.py --test=burst --events=500 --rate=50

# Sustained test: 500 events at 20/sec
python tests/load_test_phase2.py --test=sustained --events=500 --rate=20

# Both
python tests/load_test_phase2.py --test=all
```

Success criteria:
- Burst: latency < 5s, no oscillation
- Sustained: throughput matches input rate

## Phase 2 Completion Checklist

- [x] EUP calculator wired into engine
- [x] Adaptive batch scheduler computes config from EUP
- [x] Dynamic hysteresis (bounded elasticity) in VM
- [x] Backpressure manager monitors queue fill
- [x] Degradation manager adjusts features under pressure
- [x] Oscillation detector identifies unstable theories
- [x] Theory cooler elevates hysteresis for oscillating theories
- [x] Backpressure dashboard shows real-time status
- [x] Stabilization report identifies problem theories
- [x] Hysteresis visualizer plots threshold curves
- [x] Load tests (burst + sustained)
- [x] Tuning guide documents all parameters
- [x] Operations guide for monitoring and troubleshooting
