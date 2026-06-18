# Phase 3 Operations Guide

## Overview

Phase 3 adds self-correcting routing and theory lifecycle management to the Cognition Engine. The system automatically promotes high-performing theories, demotes low-performing ones, and retires stale theories.

## Key Concepts

### Index Self-Correction
The Tier 1 routing index adapts based on VM performance:
- **Promotion**: Theories with high average deltas and frequent access stay in Tier 1
- **Demotion**: Theories with low average deltas and frequent access decay out of Tier 1
- **Decay**: Index weights decay exponentially based on events since last access
- **Pruning**: Entries with weight below threshold are removed

### Theory Lifecycle
Theories progress through stages:
1. **Active**: Receiving evidence, being routed to
2. **Stale**: Not updated for 30+ days, low confidence
3. **Retired**: Soft-deleted with `retired_at` timestamp
4. **Restored**: Can be manually restored to active status

## Monitoring

### Check Index Health
```python
status = engine.get_control_status()
print(f"Index size: {status.get('index_size', 'N/A')}")
print(f"Routing efficiency: {status.get('routing_efficiency', 'N/A')}")
```

### Check Feedback Stats
```python
for tid in engine.index_manager.feedback.tracked_theories:
    ac = engine.index_manager.feedback.get_access_count(tid)
    avg = engine.index_manager.feedback.get_avg_delta(tid)
    print(f"{tid[:8]}: access={ac}, avg_delta={avg:.4f}")
```

### Check Decay Weights
```python
weights = engine.index_manager.decay.get_all_weights()
for tid, w in sorted(weights.items(), key=lambda x: x[1]):
    print(f"{tid[:8]}: weight={w:.4f}")
```

### Check Retired Theories
```python
retired = engine.index_manager._retired_ids
print(f"Retired theories: {len(retired)}")
```

## Common Issues

### Index Not Self-Correcting
**Symptoms**: No promotions or demotions after many events
**Causes**:
- VM hysteresis filters most deltas as neutral (0.0), so avg_delta stays low
- Access counts below promotion/demotion thresholds
- Relevance heuristic produces low relevance (0.1 floor) for most theory/event pairs

**Actions**:
1. Check `avg_delta` per theory — if all < 0.01, the VM is filtering everything
2. Check `access_count` — need > 10 for promotion, > 50 for demotion
3. Improve relevance by using embedding cosine similarity instead of word overlap
4. Lower thresholds: `PROMOTION_DELTA_THRESHOLD = 0.05`

### GC Retiring Too Many Theories
**Symptoms**: >20% of theories retired in one cycle
**Causes**: Too-aggressive retirement criteria
**Actions**:
1. Increase `MIN_SAMPLE_SIZE` to 10+
2. Decrease `MAX_AGE_DAYS` to 14
3. Increase `MAX_CONFIDENCE` to 0.5
4. Run GC manually and review before committing

### Routing Latency Degrading
**Symptoms**: Routing latency > 20ms with many theories
**Causes**: Too many theories in Tier 1 index
**Actions**:
1. Run `engine.index_manager.rebalance()` to prune low-weight entries
2. Run GC to retire stale theories
3. Increase `DECAY_RATE` to prune faster

## Manual Operations

### Force Index Rebalance
```python
result = engine.index_manager.rebalance()
print(f"Promoted: {result['promoted']}")
print(f"Demoted: {result['demoted']}")
print(f"Pruned: {result['pruned']}")
```

### Force Garbage Collection
```python
retired = engine.garbage_collector.run_garbage_collector()
print(f"Retired {retired} theories")
```

### Restore a Retired Theory
```python
engine.garbage_collector.restore(theory_id)
engine.index_manager._retired_ids.discard(theory_id)
```

### Reset Decay for a Theory
```python
engine.index_manager.decay.record_access(theory_id)
```

## CLI Commands
```bash
# Show control status (includes Phase 3 metrics)
python cli/ingest_event.py --show-control

# Run stabilization report
python tools/stabilization_report.py --db ./data/hermes.db

# Run Phase 2 load tests
python tests/load_test_phase2.py --test=all
```
