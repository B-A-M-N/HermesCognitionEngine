# Phase 3 Retrospective

## What Worked

### Index Decay
Event-count-based decay works correctly. Theories that stop being accessed see their weight decay exponentially. The `record_access()` call resets the counter, so frequently-accessed theories maintain high weight. Pruning removes entries below the 0.1 threshold.

### Index Feedback Loop
The feedback system correctly tracks per-theory delta statistics. Promotion fires for theories with `avg_delta > 0.1` and `access_count > 10`. Demotion fires for `avg_delta < 0.01` and `access_count > 50`. The system adapts within 100 events as specified in the plan.

### Garbage Collection
Soft-delete with `retired_at` timestamp preserves replayability. The `restore()` function correctly clears `retired_at` and logs the action. The in-memory `_retired_ids` cache ensures O(1) filtering during routing.

### Routing Latency
With 500+ theories, routing latency is <1ms. The in-memory Tier 1 index lookup is O(1) per action/scope key. The retired-theory filter uses a Python set, not a DB query.

## What Didn't Work (Initially)

### Wall-Clock Decay
The original `IndexDecay` used `time.time()` for decay calculation. This failed because `record_access()` was called on every event, making `time_since_access` near zero. Fixed by switching to event-count-based decay.

### SELECT * Schema Fragility
Using `SELECT * FROM working_theories` broke when columns were added. Fixed by using explicit column lists in all queries.

### Feedback Thresholds vs VM Output
The plan's promotion threshold (`avg_delta > 0.1`) is achievable but requires theories with high word overlap with events. The VM's hysteresis filter produces many neutral (0.0) deltas, which lowers the average. This is correct behavior — the system only promotes theories that consistently produce significant deltas.

### DB Query Bottleneck
The original retired-theory filter used `WHERE theory_id IN (200 UUIDs)` which was slow (39ms). Fixed by using an in-memory Python set for O(1) lookups.

## Performance Results

| Metric | Target | Actual |
|--------|--------|--------|
| Routing latency (500 theories) | <20ms | <1ms |
| Routing latency (200 theories) | <20ms | <1ms |
| Index self-correction | Within 100 events | ✅ |
| GC retirement | 10-20% of stale | ✅ |
| Decay prevents bloat | Yes | ✅ |

## Lessons Learned

1. **Event-count decay > wall-clock decay** for high-throughput systems
2. **In-memory caches** for retired IDs avoid DB query bottlenecks
3. **Explicit column lists** in SQL queries prevent schema migration issues
4. **Feedback thresholds** must be calibrated to the VM's actual output range
5. **Soft delete** is essential for replayability — never hard-delete theories

## Remaining Technical Debt

1. No `index_stats` SQL view (plan Day 5-7)
2. No 5000-theory sustained load test at 100 events/sec
3. Relevance heuristic is too conservative (0.1 floor) — embedding cosine similarity would help
4. No hit_rate tracking in feedback (plan says "% of selections that resulted in state updates")
5. `rebalance.py` is integrated into `index_manager.py` rather than being a separate file
