# Phase 3 Configuration Parameters

## Index Decay

```python
# src/index/decay.py
DECAY_RATE = 0.01              # Exponential decay per event of inactivity
DECAY_THRESHOLD = 0.1          # Prune entries below this weight
```

Each call to `apply_index_decay()` increments a global event counter. The decay for each theory is:
```
weight *= exp(-DECAY_RATE * events_since_last_access)
```

## Index Feedback

```python
# src/index/feedback.py
PROMOTION_DELTA_THRESHOLD = 0.1    # Min avg |delta| for promotion
PROMOTION_ACCESS_THRESHOLD = 10    # Min accesses for promotion
DEMOTION_DELTA_THRESHOLD = 0.01    # Max avg |delta| for demotion
DEMOTION_ACCESS_THRESHOLD = 50     # Min accesses for demotion
```

Promotion: theory is performing well (high deltas, frequently accessed).
Demotion: theory is performing poorly (low deltas, frequently accessed).

## Garbage Collection

```python
# src/lifecycle/garbage_collector.py
MIN_SAMPLE_SIZE = 5                # Minimum evidence count to consider
MAX_AGE_DAYS = 30                  # Days since last update
MAX_CONFIDENCE = 0.3               # Maximum support/(support+counter)
MIN_EVIDENCE_LINKS = 3             # Minimum evidence links
GC_SCHEDULE = "0 2 * * *"          # Cron: 2 AM daily
```

A theory is retired when ALL of:
- `sample_size >= MIN_SAMPLE_SIZE` (has enough data to evaluate)
- `last_updated < NOW() - MAX_AGE_DAYS` (stale)
- `confidence <= MAX_CONFIDENCE` (low confidence)

## Performance Targets

```python
MAX_ROUTING_LATENCY_MS = 20        # Target routing latency
MAX_ACTIVE_THEORIES = 5000         # Target active theory count
ROUTING_EFFICIENCY_TARGET = 0.60   # Target >60% cache hit rate
```

## Maintenance

```python
# CognitionEngine
MAINTENANCE_INTERVAL = 100         # Run maintenance every N events
```

Maintenance cycle:
1. Sync retired theory IDs from DB
2. Run index rebalance (promote/demote)
3. Apply index decay
4. Prune stale entries
5. Run garbage collection
