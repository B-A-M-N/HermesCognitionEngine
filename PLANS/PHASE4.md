# Phase 4: Meta-Models & Theory Competition

## Overview
**Timeline**: Weeks 7-8 (14 days)  
**Goal**: Enable theory self-improvement and predictive accuracy validation  
**Prerequisites**: Phase 1, 2, and 3 complete

---

## Objectives

1. Implement **theory versioning** to track belief evolution
2. Build **theory competition framework** for A/B testing hypotheses
3. Implement **predictive accuracy scoring** to validate theory quality
4. Enable **meta-learning** over theory populations
5. Establish theory quality metrics and ranking system

---

## Success Metrics

- [ ] Theories can be versioned and compared
- [ ] Multiple competing theories can coexist for same phenomenon
- [ ] Predictive accuracy scoring identifies best-performing theories
- [ ] System automatically promotes high-accuracy theories
- [ ] Theory quality ranking updates dynamically

---

## Week 7: Theory Versioning & Competition

### Day 1-2: Theory Versioning System

**Deliverables**:
- [ ] Extend `working_theories` table:
  ```sql
  ALTER TABLE working_theories ADD COLUMN (
      version INTEGER DEFAULT 1,
      parent_theory_id UUID NULL,
      created_at TIMESTAMP DEFAULT NOW(),
      derivation_chain JSONB
  );
  ```
- [ ] Implement `fork_theory()` function:
  ```python
  def fork_theory(parent_id: str, modification: dict) -> str:
      """
      Create new version of theory with modifications
      Returns new theory_id
      """
      # Copy parent theory
      # Apply modifications
      # Set parent_theory_id
      # Increment version
      # Track derivation_chain
  ```
- [ ] Implement `compare_theories()` function:
  ```python
  def compare_theories(theory_id_a: str, theory_id_b: str):
      """
      Compare two theory versions
      Returns diff of beliefs, deltas, and performance
      """
  ```
- [ ] Create `theory_lineage` view to track evolution

**Success Criteria**:
- Can fork theories without losing parent context
- Version history preserved
- Can compare any two versions

---

### Day 3-4: Theory Competition Framework

**Deliverables**:
- [ ] Create `theory_competitions` table:
  ```sql
  CREATE TABLE theory_competitions (
      competition_id UUID PRIMARY KEY,
      phenomenon TEXT,              # What we're trying to explain
      theory_ids UUID[],            # Competing theories
      started_at TIMESTAMP,
      ended_at TIMESTAMP NULL,
      winner_theory_id UUID NULL,
      scoring_method TEXT
  );
  ```
- [ ] Implement `start_competition()`:
  ```python
  def start_competition(phenomenon: str, theory_ids: list) -> str:
      """
      Start A/B test between competing theories
      All theories receive same events
      """
      # Create competition record
      # Tag theories with competition_id
      # Route events to all competing theories
  ```
- [ ] Implement competition routing:
  ```python
  def route_to_competition(event: dict, competition_id: str):
      """
      Route event to all theories in competition
      Track performance separately
      """
  ```
- [ ] Add competition metrics tracking per theory

**Success Criteria**:
- Can start competitions between theories
- Events routed to all competitors
- Performance tracked separately

---

### Day 5-7: Theory Mutation & Evolution

**Deliverables**:
- [ ] Implement `mutate_theory()`:
  ```python
  def mutate_theory(theory_id: str, mutation_type: str):
      """
      Create mutated version of theory
      Types: scope_expansion, scope_contraction, belief_adjustment
      """
      # Get current theory
      # Apply mutation
      # Fork theory with mutations
      # Enter into competition with parent
  ```
- [ ] Define mutation strategies:
  - **Scope Expansion**: Broaden theory applicability
  - **Scope Contraction**: Narrow theory applicability  
  - **Belief Adjustment**: Modify log-odds thresholds
  - **Evidence Weight**: Change how evidence is weighted
- [ ] Implement automatic mutation triggers:
  ```python
  def should_mutate(theory: dict) -> bool:
      """
      Trigger mutation if:
      - Low predictive accuracy (< 0.4)
      - Stale (no updates in 7 days)
      - High variance in deltas
      """
  ```
- [ ] Create mutation rate limiter (prevent excessive forking)

**Success Criteria**:
- Theories can be automatically mutated
- Mutations enter competitions with parents
- Mutation rate controlled

---

## Week 8: Predictive Accuracy & Meta-Learning

### Day 8-9: Predictive Accuracy Scoring

**Deliverables**:
- [ ] Implement prediction mechanism:
  ```python
  def make_prediction(theory_id: str, event_context: dict) -> dict:
      """
      Use theory to predict next event outcome
      Returns prediction with confidence
      """
      # Query theory beliefs
      # Apply to context
      # Generate prediction
  ```
- [ ] Create `predictions` table:
  ```sql
  CREATE TABLE predictions (
      prediction_id UUID PRIMARY KEY,
      theory_id UUID,
      event_id UUID,                # Event that validated/invalidated
      predicted_outcome JSONB,
      actual_outcome JSONB,
      accuracy_score FLOAT,
      created_at TIMESTAMP,
      validated_at TIMESTAMP NULL
  );
  ```
- [ ] Implement `validate_prediction()`:
  ```python
  def validate_prediction(prediction_id: str, actual_event: dict):
      """
      Compare prediction to actual outcome
      Calculate accuracy score
      """
      # Compare predicted vs actual
      # Calculate accuracy (0.0 to 1.0)
      # Update prediction record
      # Update theory accuracy metrics
  ```
- [ ] Add rolling accuracy metrics to `working_theories`:
  ```sql
  ALTER TABLE working_theories ADD COLUMN (
      prediction_accuracy FLOAT DEFAULT 0.5,
      prediction_count INTEGER DEFAULT 0,
      last_prediction_at TIMESTAMP NULL
  );
  ```

**Success Criteria**:
- Theories can make predictions
- Predictions validated against actual events
- Accuracy scores calculated and tracked

---

### Day 10-11: Theory Quality Ranking

**Deliverables**:
- [ ] Implement `calculate_theory_quality()`:
  ```python
  def calculate_theory_quality(theory_id: str) -> float:
      """
      Composite quality score (0.0 to 1.0)
      Factors:
      - Predictive accuracy (40%)
      - Sample size (20%)
      - Temporal stability (20%)
      - Evidence consistency (20%)
      """
      accuracy = get_prediction_accuracy(theory_id)
      sample_size = min(get_sample_size(theory_id) / 100, 1.0)
      stability = get_temporal_stability(theory_id)
      consistency = get_evidence_consistency(theory_id)
      
      quality = (
          0.4 * accuracy +
          0.2 * sample_size +
          0.2 * stability +
          0.2 * consistency
      )
      return quality
  ```
- [ ] Create `theory_rankings` view:
  ```sql
  CREATE VIEW theory_rankings AS
  SELECT 
      theory_id,
      statement,
      calculate_theory_quality(theory_id) as quality_score,
      prediction_accuracy,
      sample_size,
      temporal_stability
  FROM working_theories
  WHERE status = 'active'
  ORDER BY quality_score DESC;
  ```
- [ ] Implement `promote_high_quality_theories()`:
  ```python
  def promote_high_quality_theories(threshold: float = 0.7):
      """
      Auto-promote theories with quality > threshold
      - Increase routing priority
      - Expand scope
      - Create child theories for edge cases
      """
  ```
- [ ] Implement `demote_low_quality_theories()`:
  ```python
  def demote_low_quality_theories(threshold: float = 0.3):
      """
      Auto-demote theories with quality < threshold
      - Reduce routing priority
      - Trigger mutation
      - Schedule for retirement if no improvement
      """
  ```

**Success Criteria**:
- Quality scores calculated for all theories
- Rankings update dynamically
- High-quality theories promoted
- Low-quality theories demoted or mutated

---

### Day 12-13: Meta-Learning & Population Dynamics

**Deliverables**:
- [ ] Implement `analyze_theory_population()`:
  ```python
  def analyze_theory_population(phenomenon: str):
      """
      Analyze all theories about a phenomenon
      Identify patterns, best strategies, common failures
      """
      # Get all theories for phenomenon
      # Calculate population statistics
      # Identify successful mutation patterns
      # Generate meta-insights
  ```
- [ ] Create `meta_insights` table:
  ```sql
  CREATE TABLE meta_insights (
      insight_id UUID PRIMARY KEY,
      phenomenon TEXT,
      insight_type TEXT,              # 'successful_pattern', 'failure_mode', etc.
      insight_data JSONB,
      confidence FLOAT,
      created_at TIMESTAMP
  );
  ```
- [ ] Implement `learn_from_competitions()`:
  ```python
  def learn_from_competitions(competition_id: str):
      """
      After competition ends, extract meta-insights
      - What made winner successful?
      - What mutations worked?
      - What scopes were optimal?
      """
  ```
- [ ] Create `theory_templates` from successful patterns:
  ```python
  def create_template(winning_theory_id: str) -> str:
      """
      Extract template from winning theory
      Can be used to seed new theories for similar phenomena
      """
  ```

**Success Criteria**:
- Meta-insights extracted from competitions
- Successful patterns identified
- Templates created for reuse
- System learns from theory population

---

### Day 14: Documentation & Phase 4 Review

**Deliverables**:
- [ ] Update architecture documentation:
  - Theory versioning system
  - Competition framework
  - Predictive accuracy scoring
  - Quality ranking algorithm
  - Meta-learning mechanisms
- [ ] Create operational runbook:
  - How to start a competition
  - How to manually mutate a theory
  - How to view quality rankings
  - How to extract meta-insights
- [ ] Write Phase 4 retrospective:
  - Theory evolution results
  - Prediction accuracy improvements
  - Quality ranking effectiveness
  - Meta-learning insights
- [ ] Plan Phase 5 (Production Hardening)

**Success Criteria**:
- Complete documentation
- Operational runbook ready
- Clear evidence of theory improvement
- Path to production deployment

---

## Technical Debt Prevention

### During Implementation
- [ ] Add comprehensive logging for theory mutations
- [ ] Write integration tests for competitions
- [ ] Create synthetic phenomena for testing
- [ ] Profile prediction accuracy over time
- [ ] Document all mutation strategies

### Before Moving to Phase 5
- [ ] Theory versioning tested with real data
- [ ] Competitions completed and analyzed
- [ ] Predictive accuracy validated (>0.6 average)
- [ ] Quality rankings stable
- [ ] Meta-insights extracted and documented

---

## Configuration Parameters

```python
# Theory Versioning
MAX_VERSIONS_PER_THEORY = 10         # Keep last 10 versions
VERSION_RETENTION_DAYS = 90          # Delete older versions

# Competitions
MIN_COMPETITORS = 2                  # Minimum theories per competition
MAX_COMPETITORS = 5                  # Maximum theories per competition
COMPETITION_DURATION_EVENTS = 100    # Events before competition ends
COMPETITION_COOLDOWN_HOURS = 24      # Hours before new competition

# Mutations
MUTATION_RATE_LIMIT = 0.1            # Max 10% of theories mutated per day
MUTATION_COOLDOWN_HOURS = 48         # Hours before theory can mutate again
MAX_MUTATION_DEPTH = 3               # Max generations from original

# Predictive Accuracy
PREDICTION_CONFIDENCE_THRESHOLD = 0.6  # Min confidence to make prediction
ACCURACY_WINDOW_SIZE = 50              # Rolling window for accuracy calc
MIN_PREDICTIONS_FOR_SCORING = 10       # Min predictions before scoring

# Quality Ranking
QUALITY_PROMOTION_THRESHOLD = 0.7    # Promote theories above this
QUALITY_DEMOTION_THRESHOLD = 0.3     # Demote theories below this
QUALITY_WEIGHTS = {
    'accuracy': 0.4,
    'sample_size': 0.2,
    'stability': 0.2,
    'consistency': 0.2
}

# Meta-Learning
MIN_COMPETITIONS_FOR_INSIGHT = 5     # Min competitions before extracting insights
INSIGHT_CONFIDENCE_THRESHOLD = 0.6   # Min confidence for insight
TEMPLATE_REUSE_LIMIT = 10            # Max times a template can be used
```

---

## Risk Mitigation

### Risk: Theory explosion (too many mutations)
**Mitigation**:
- Strict mutation rate limiting
- Maximum version depth
- Automatic pruning of low-quality versions
- Competition limits per phenomenon

### Risk: Predictions always wrong (low accuracy)
**Mitigation**:
- Start with high-confidence predictions only
- Gradually expand prediction scope
- Log all prediction failures for analysis
- Adjust theory beliefs based on prediction errors

### Risk: Quality rankings unstable
**Mitigation**:
- Use rolling windows for metrics
- Add hysteresis to promotion/demotion
- Require minimum sample size before ranking
- Log all ranking changes

### Risk: Meta-insights not actionable
**Mitigation**:
- Focus on specific, measurable patterns
- Validate insights with controlled experiments
- Track insight application success rate
- Retire ineffective insights

---

## Next Steps After Phase 4

Once Phase 4 is complete and validated:

1. **Phase 5: Production Hardening & Observability**
   - Distributed deployment
   - Monitoring and alerting
   - Backup and disaster recovery
   - Security hardening

2. **Integration Phase**
   - API layer for external agents
   - Event adapters for different sources
   - Query interface for belief retrieval

3. **Advanced Features** (Optional)
   - Cross-phenomenon theory transfer
   - Automated hypothesis generation
   - Causal inference mechanisms
   - Multi-modal evidence integration

---

## Files to Create/Modify

### New Files
```
src/
├── versioning/
│   ├── fork.py               # Theory forking logic
│   ├── compare.py            # Theory comparison
│   └── lineage.py            # Lineage tracking
├── competition/
│   ├── manager.py            # Competition lifecycle
│   ├── routing.py            # Competition routing
│   └── scoring.py            # Competition scoring
├── mutation/
│   ├── strategies.py         # Mutation strategies
│   ├── trigger.py            # Mutation triggers
│   └── limiter.py            # Mutation rate limiting
├── prediction/
│   ├── predictor.py          # Prediction engine
│   ├── validator.py          # Prediction validation
│   └── accuracy.py           # Accuracy scoring
├── quality/
│   ├── ranking.py            # Quality ranking
│   ├── promotion.py          # Promotion/demotion logic
│   └── metrics.py            # Quality metrics
└── meta/
    ├── analyzer.py           # Population analysis
    ├── insights.py           # Meta-insight extraction
    └── templates.py          # Theory templates

tests/
├── test_versioning.py
├── test_competitions.py
├── test_mutations.py
├── test_predictions.py
└── test_quality_ranking.py

docs/
├── THEORY_VERSIONING.md
├── COMPETITIONS.md
├── PREDICTIVE_ACCURACY.md
├── QUALITY_RANKING.md
└── META_LEARNING.md
```

### Modified Files
```
src/
├── database/
│   └── schema.sql            # Add versioning, competition, prediction tables
├── routing/
│   └── tier1.py              # Integrate quality-based routing
└── vm/
    └── kernel.py             # Add prediction and validation

config/
└── settings.py               # Add Phase 4 configuration parameters
```

---

## Phase 4 Completion Checklist

- [ ] Theory versioning implemented and tested
- [ ] Theory competition framework operational
- [ ] Mutations can be triggered and tracked
- [ ] Predictive accuracy scoring implemented
- [ ] Predictions validated against actual events
- [ ] Quality ranking system operational
- [ ] High-quality theories automatically promoted
- [ ] Low-quality theories demoted or mutated
- [ ] Meta-insights extracted from competitions
- [ ] Theory templates created from winners
- [ ] Documentation complete
- [ ] Operational runbook written
- [ ] Phase 4 retrospective completed

---

## Summary

Phase 4 transforms the system from a static belief tracker to a dynamic, self-improving epistemic engine. Theory versioning enables evolution, competitions validate hypotheses, predictive accuracy measures quality, and meta-learning extracts population-level insights. Success in this phase proves the system can autonomously improve its theories over time, approaching the goal of a true cognitive compiler.