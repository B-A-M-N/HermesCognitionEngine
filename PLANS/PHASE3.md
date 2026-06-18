# Phase 3: Adaptive Routing & Compression

## Overview
**Timeline**: Weeks 5-6 (14 days)  
**Goal**: Scale to thousands of theories without O(N×M) collapse  
**Prerequisites**: Phase 1 (Minimal Core Loop) and Phase 2 (Stabilization) complete

---

## Objectives

1. Implement **Tier 1 index decay** to prevent stale routing entries
2. Build **Index Feedback Loop** that self-corrects based on VM performance
3. Implement **nightly garbage collector** to retire stale theories
4. Validate system maintains <20ms routing latency with 5,000+ active theories
5. Establish theory lifecycle management

---

## Success Metrics

- [ ] Routing latency <20ms with 5,000 active theories
- [ ] Tier 1 index self-corrects: promotes high-delta theories, decays low-delta theories
- [ ] Stale theories (sample_size < 5, last_updated > 30 days) automatically retired
- [ ] System maintains stability under sustained 100 events/sec load
- [ ] Index decay prevents routing table bloat

---

## Week 5: Index Dynamics

### Day 1-2: Tier 1 Index Decay Mechanism

**Deliverables**:
- [ ] Extend `tier1_index` table with `last_accessed`, `access_count`, `avg_delta` columns
- [ ] Implement `apply_index_decay()` function:
  ```python
  def apply_index_decay(decay_rate: float = 0.01):
      """
      Decay index weights over time: weight *= exp(-decay_rate * time_since_access)
      Run hourly or on-demand
      """
      # Update all routing entries
      # Remove entries below threshold
  ```
- [ ] Add decay threshold (e.g., 0.1) - entries below this are pruned
- [ ] Unit tests for decay function

**Success Criteria**:
- Index entries decay predictably based on time since last access
- Pruned entries don't affect routing accuracy for active theories

---

### Day 3-4: Index Feedback Loop

**Deliverables**:
- [ ] Track routing performance metrics per theory:
  - `access_count`: times selected by Tier 1
  - `avg_effective_delta`: average delta when selected
  - `hit_rate`: % of selections that resulted in state updates
- [ ] Implement `update_index_feedback()`:
  ```python
  def update_index_feedback(theory_id: str, effective_delta: float):
      """
      Update index metrics after VM execution
      """
      # Increment access_count
      # Update running average of effective_delta
      # Calculate hit_rate
  ```
- [ ] Create promotion criteria:
  - Promote to Tier 1 if: `avg_effective_delta > 0.1` AND `access_count > 10`
  - Demote from Tier 1 if: `avg_effective_delta < 0.01` AND `access_count > 50`
- [ ] Implement `rebalance_index()` function that runs after each batch

**Success Criteria**:
- High-delta theories automatically promoted to Tier 1
- Low-delta theories decayed out of Tier 1
- Index adapts within 100 events

---

### Day 5-7: Index Statistics & Observability

**Deliverables**:
- [ ] Add `index_stats` view:
  ```sql
  CREATE VIEW index_stats AS
  SELECT 
      action,
      scope,
      COUNT(*) as theory_count,
      AVG(avg_effective_delta) as avg_delta,
      SUM(access_count) as total_accesses,
      MAX(last_accessed) as most_recent_access
  FROM tier1_index
  GROUP BY action, scope;
  ```
- [ ] Implement `routing_efficiency` metric:
  ```python
  def calculate_routing_efficiency():
      """
      % of routed theories that resulted in state updates
      Target: >60%
      """
  ```
- [ ] Add logging for index promotions/demotions
- [ ] Create dashboard metrics:
  - Tier 1 size over time
  - Average routing latency
  - Promotion/demotion rate
  - Routing efficiency %

**Success Criteria**:
- Can observe index self-correction in real-time
- Clear metrics show routing efficiency improvements
- Index size stabilizes under load

---

## Week 6: Theory Lifecycle Management

### Day 8-9: Garbage Collector Design

**Deliverables**:
- [ ] Define theory retirement criteria:
  ```python
  RETIREMENT_CRITERIA = {
      'min_sample_size': 5,           # Must have at least 5 events
      'max_age_days': 30,              # Last updated > 30 days ago
      'max_confidence': 0.3,           # Support log-odds < 0.3 (low confidence)
      'min_evidence_links': 3          # Must have at least 3 evidence links
  }
  ```
- [ ] Implement `identify_stale_theories()`:
  ```python
  def identify_stale_theories():
      """
      Query theories that meet retirement criteria
      Returns list of theory_ids to retire
      """
      # SELECT theory_id FROM working_theories
      # WHERE sample_size >= min_sample_size
      # AND last_updated < NOW() - INTERVAL '30 days'
      # AND support_log_odds < max_confidence
  ```
- [ ] Design retirement strategy:
  - Option A: Hard delete (violates total replayability)
  - Option B: Soft delete with `retired_at` timestamp
  - Option C: Move to `archived_theories` table
- [ ] Implement chosen retirement mechanism

**Success Criteria**:
- Clear, deterministic retirement criteria
- Retirement doesn't break replayability
- Can restore retired theories if needed

---

### Day 10-11: Garbage Collector Implementation

**Deliverables**:
- [ ] Implement `run_garbage_collector()`:
  ```python
  def run_garbage_collector():
      """
      Nightly job to retire stale theories
      """
      stale_theories = identify_stale_theories()
      for theory_id in stale_theories:
          retire_theory(theory_id)
          # Remove from tier1_index
          # Remove embeddings
          log_retirement(theory_id)
      return len(stale_theories)
  ```
- [ ] Add retirement audit log:
  ```sql
  CREATE TABLE theory_retirements (
      theory_id UUID PRIMARY KEY,
      retired_at TIMESTAMP,
      final_sample_size INTEGER,
      final_support_log_odds FLOAT,
      retirement_reason TEXT
  );
  ```
- [ ] Implement `restore_theory()` for accidental retirements
- [ ] Add cron job or scheduler integration (run nightly at 2 AM)

**Success Criteria**:
- Garbage collector runs without errors
- Retired theories properly logged
- Can restore retired theories
- No orphaned data (index entries, embeddings)

---

### Day 12-13: Load Testing & Performance Optimization

**Deliverables**:
- [ ] Create load test scenario:
  - 5,000 active theories
  - 10,000 theories (to test GC)
  - 100 events/sec sustained for 10 minutes
- [ ] Profile routing performance:
  - Tier 1 lookup time
  - Tier 2 vector search time
  - Total routing latency
- [ ] Identify bottlenecks:
  - Index size
  - Embedding search
  - VM computation
- [ ] Implement optimizations:
  - Index partitioning by action/scope
  - Embedding search indexing (HNSW, IVF)
  - Batch VM computation
- [ ] Re-test with optimizations

**Success Criteria**:
- <20ms routing latency with 5,000 theories
- System stable under 100 events/sec
- No memory leaks or unbounded growth
- GC reduces theory count by 10-20%

---

### Day 14: Documentation & Phase 3 Review

**Deliverables**:
- [ ] Update architecture documentation:
  - Index decay mechanism
  - Feedback loop algorithm
  - Garbage collection criteria
  - Performance characteristics
- [ ] Create operational runbook:
  - How to manually trigger index rebalance
  - How to manually run garbage collector
  - How to restore retired theories
  - Troubleshooting index issues
- [ ] Write Phase 3 retrospective:
  - What worked
  - What didn't
  - Performance results
  - Lessons learned
- [ ] Plan Phase 4 (if applicable)

**Success Criteria**:
- Complete documentation
- Operational runbook ready
- Clear path forward

---

## Technical Debt Prevention

### During Implementation
- [ ] Add comprehensive logging for index operations
- [ ] Write integration tests for feedback loop
- [ ] Create synthetic dataset with 5,000+ theories
- [ ] Profile memory usage during load tests
- [ ] Document all configuration parameters

### Before Moving to Phase 4
- [ ] Index decay tested with synthetic data
- [ ] Feedback loop validated with real events
- [ ] Garbage collector tested with stale theories
- [ ] Load test results documented
- [ ] Performance metrics meet targets

---

## Configuration Parameters

```python
# Index Decay
DECAY_RATE = 0.01              # Exponential decay rate
DECAY_THRESHOLD = 0.1          # Prune entries below this weight
DECAY_INTERVAL_HOURS = 1       # How often to run decay

# Index Feedback
PROMOTION_DELTA_THRESHOLD = 0.1    # Min avg delta for promotion
PROMOTION_ACCESS_THRESHOLD = 10    # Min accesses for promotion
DEMOTION_DELTA_THRESHOLD = 0.01    # Max avg delta for demotion
DEMOTION_ACCESS_THRESHOLD = 50     # Min accesses for demotion

# Garbage Collection
MIN_SAMPLE_SIZE = 5                # Minimum events to consider
MAX_AGE_DAYS = 30                  # Days since last update
MAX_CONFIDENCE = 0.3               # Maximum support log-odds
MIN_EVIDENCE_LINKS = 3             # Minimum evidence links
GC_SCHEDULE = "0 2 * * *"          # Cron: 2 AM daily

# Performance Targets
MAX_ROUTING_LATENCY_MS = 20        # Target routing latency
MAX_ACTIVE_THEORIES = 5000         # Target active theory count
```

---

## Risk Mitigation

### Risk: Index decay removes important theories
**Mitigation**: 
- Set conservative decay threshold (0.1)
- Log all pruned entries
- Implement manual override for critical theories

### Risk: Feedback loop oscillates
**Mitigation**:
- Use exponential moving averages for metrics
- Add hysteresis to promotion/demotion thresholds
- Log all index changes for audit

### Risk: Garbage collector retires active theories
**Mitigation**:
- Conservative retirement criteria
- Soft delete with restore capability
- Monitor retirement rate (alert if >20% retired in one run)

### Risk: Performance degrades with scale
**Mitigation**:
- Profile early and often
- Implement index partitioning
- Use approximate nearest neighbor for embeddings
- Consider sharding by action/scope

---

## Next Steps After Phase 3

Once Phase 3 is complete and validated:

1. **Optional Phase 4: Meta-Models & Theory Competition**
   - Theory self-improvement
   - Model selection based on predictive accuracy
   - Theory versioning and A/B testing

2. **Optional Phase 5: Production Hardening**
   - Distributed deployment
   - Monitoring and alerting
   - Backup and disaster recovery
   - Security hardening

3. **Integration Phase**
   - API layer for external agents
   - Event adapters for different sources
   - Query interface for belief retrieval

---

## Files to Create/Modify

### New Files
```
src/
├── index/
│   ├── decay.py              # Index decay mechanism
│   ├── feedback.py           # Index feedback loop
│   ├── statistics.py         # Index statistics and observability
│   └── rebalance.py          # Index rebalancing logic
├── lifecycle/
│   ├── garbage_collector.py  # Nightly GC job
│   ├── retirement.py         # Theory retirement logic
│   └── restore.py            # Theory restoration
└── performance/
    ├── load_test.py          # Load testing framework
    ├── profiler.py           # Performance profiling
    └── optimizer.py          # Performance optimizations

tests/
├── test_index_decay.py
├── test_feedback_loop.py
├── test_garbage_collector.py
└── test_load_performance.py

docs/
├── INDEX_DECAY.md
├── FEEDBACK_LOOP.md
├── GARBAGE_COLLECTION.md
└── PERFORMANCE_TUNING.md
```

### Modified Files
```
src/
├── database/
│   └── schema.sql            # Add index decay columns, retirement tables
├── routing/
│   └── tier1.py              # Integrate decay and feedback
└── vm/
    └── kernel.py             # Call update_index_feedback()

config/
└── settings.py               # Add Phase 3 configuration parameters
```

---

## Phase 3 Completion Checklist

- [ ] Tier 1 index decay implemented and tested
- [ ] Index feedback loop promotes/demotes based on performance
- [ ] Index statistics view created
- [ ] Routing efficiency metric implemented
- [ ] Garbage collector retires stale theories
- [ ] Theory retirement audit log created
- [ ] Restore mechanism implemented
- [ ] Load test with 5,000 theories passes
- [ ] Routing latency <20ms validated
- [ ] Performance optimizations applied
- [ ] Documentation complete
- [ ] Operational runbook written
- [ ] Phase 3 retrospective completed

---

## Summary

Phase 3 transforms the system from a functional prototype to a scalable, self-optimizing epistemic engine. The index dynamics ensure routing efficiency at scale, while the garbage collector prevents unbounded growth. Success in this phase proves the system can handle thousands of theories without performance degradation, setting the foundation for advanced features like meta-models and production deployment.