# Phase 1: Minimal Viable Epistemology

## Overview

**Duration**: Weeks 1-2  
**Goal**: Establish the feedback loop and observe early-stage instability  
**Success Metric**: System can ingest 100 events, extract features, route to candidates, and update log-odds without crashing, even if resulting beliefs are noisy.

---

## Week 1: Foundation & Core Loop

### Day 1-2: Database Schema & Event Ingestion

#### Tasks
1. **Initialize DuckDB database**
   ```bash
   mkdir -p data
   touch data/hermes.db
   ```

2. **Create minimal schema**
   ```sql
   -- events table (append-only)
   CREATE TABLE events (
       event_id UUID PRIMARY KEY,
       timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
       actor VARCHAR(255),
       action VARCHAR(100) NOT NULL,
       outcome VARCHAR(100),
       context JSONB,
       provenance_depth INTEGER DEFAULT 0,
       derivation_version INTEGER NOT NULL
   );
   
   -- working_theories table (state)
   CREATE TABLE working_theories (
       theory_id UUID PRIMARY KEY,
       statement TEXT NOT NULL,
       belief_scope VARCHAR(100),
       temporal_stability FLOAT,
       support_log_odds FLOAT DEFAULT 0,
       counter_log_odds FLOAT DEFAULT 0,
       sample_size INTEGER DEFAULT 0,
       derivation_version INTEGER NOT NULL,
       created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
   );
   
   -- evidence_links table (audit log)
   CREATE TABLE evidence_links (
       event_id UUID REFERENCES events(event_id),
       theory_id UUID REFERENCES working_theories(theory_id),
       evidence_type VARCHAR(50) NOT NULL,
       evidence_source VARCHAR(100),
       effective_delta FLOAT NOT NULL,
       derivation_version INTEGER NOT NULL,
       PRIMARY KEY (event_id, theory_id)
   );
   ```

3. **Build event ingestion module**
   - File: `src/ingestion/event_ingestor.py`
   - Validate event schema
   - Generate UUID for event_id
   - Append to events table (no updates/deletes)
   - Return event_id

4. **Create basic event validator**
   - File: `src/ingestion/event_validator.py`
   - Check required fields: action, timestamp
   - Validate action enum (initially: user_action, system_event, observation)
   - Reject malformed events

#### Deliverables
- `src/ingestion/event_ingestor.py`
- `src/ingestion/event_validator.py`
- `schemas/events.sql`
- `tests/test_event_ingestion.py`

#### Success Criteria
- [ ] Can ingest 10 events without errors
- [ ] All events are append-only (no updates)
- [ ] Malformed events are rejected with clear error messages

---

### Day 3-4: LLM Perception Layer

#### Tasks
1. **Design perception prompt**
   ```python
   PERCEPTION_PROMPT = """
   Analyze this event and extract theory-agnostic features.
   
   Event:
   Action: {action}
   Outcome: {outcome}
   Context: {context}
   
   Extract the following continuous features:
   1. alignment_score (float -1.0 to 1.0): How aligned is this with general system goals?
   2. confidence (float 0.0 to 1.0): How certain are you about this assessment?
   3. semantic_implication (string): Brief description of what this event implies
   
   Do NOT:
   - Reference specific theories
   - Assign truth values
   - Make classifications
   - Output discrete evidence types
   
   Return JSON with these exact keys:
   {
       "alignment_score": <float>,
       "confidence": <float>,
       "semantic_implication": "<string>"
   }
   """
   ```

2. **Build LLM perception module**
   - File: `src/perception/llm_perceiver.py`
   - Call LLM with temperature=0
   - Parse structured JSON response
   - Validate output schema
   - Handle LLM errors gracefully

3. **Create perception cache**
   - File: `src/perception/perception_cache.py`
   - Cache LLM responses by event hash
   - Prevent redundant LLM calls for duplicate events

4. **Implement deterministic stub**
   - File: `src/perception/deterministic_stub.py`
   - Mock LLM for testing
   - Return predictable features based on action/outcome

#### Deliverables
- `src/perception/llm_perceiver.py`
- `src/perception/perception_cache.py`
- `src/perception/deterministic_stub.py`
- `prompts/perception_v0.txt`
- `tests/test_perception_layer.py`

#### Success Criteria
- [ ] LLM returns valid JSON with required features
- [ ] Temperature is locked at 0
- [ ] Perception cache reduces LLM calls for duplicates
- [ ] Deterministic stub works for offline testing

---

### Day 5-6: Embedding & Tier 1 Routing Index

#### Tasks
1. **Build embedding generator**
   - File: `src/embedding/embedding_generator.py`
   - Generate embeddings for semantic_implication
   - Use OpenAI text-embedding-3-small or local model
   - Store embeddings in separate table or file

2. **Create embedding storage**
   ```sql
   CREATE TABLE event_embeddings (
       event_id UUID PRIMARY KEY REFERENCES events(event_id),
       embedding VECTOR(1536),
       model_version VARCHAR(50),
       created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
   );
   ```

3. **Design Tier 1 routing index**
   - File: `src/routing/tier1_index.py`
   - Simple dictionary: `action → [theory_ids]`
   - Simple dictionary: `scope → [theory_ids]`
   - Persist to JSON file

4. **Build index manager**
   - File: `src/routing/index_manager.py`
   - Load index from disk
   - Query index by action/scope
   - Handle index misses (return empty list)

5. **Create initial theories**
   - Seed 5-10 placeholder theories
   - Example: "User actions are generally successful"
   - These will be updated by the VM

#### Deliverables
- `src/embedding/embedding_generator.py`
- `src/routing/tier1_index.py`
- `src/routing/index_manager.py`
- `data/tier1_index.json`
- `tests/test_routing_index.py`

#### Success Criteria
- [ ] Embeddings generated for 10 events
- [ ] Tier 1 index returns theory IDs for known actions
- [ ] Index miss returns empty list (no crash)
- [ ] Initial theories exist in database

---

### Day 7: Integration Testing & Bug Fixes

#### Tasks
1. **Write integration test**
   ```python
   def test_minimal_core_loop():
       # 1. Ingest event
       event = {
           "action": "user_login",
           "outcome": "success",
           "context": {"user_id": "123"}
       }
       event_id = ingestor.ingest(event)
       
       # 2. Extract features
       features = perceiver.extract_features(event)
       
       # 3. Generate embedding
       embedding = embedder.generate(features["semantic_implication"])
       
       # 4. Route to theories
       theory_ids = router.route(event["action"])
       
       # 5. Compute deltas
       deltas = vm.compute_deltas(features, theory_ids)
       
       # 6. Store updates
       for theory_id, delta in deltas.items():
           vm.apply_delta(theory_id, delta)
       
       # 7. Verify
       assert len(deltas) > 0
       assert all(abs(d) > 0 for d in deltas.values())
   ```

2. **Fix integration bugs**
   - Type mismatches
   - Database connection issues
   - LLM API errors

3. **Create CLI tool**
   - File: `cli/ingest_event.py`
   - Manual event ingestion for testing

#### Deliverables
- `tests/test_integration.py`
- `cli/ingest_event.py`
- Bug fixes and improvements

#### Success Criteria
- [ ] Full core loop executes without errors
- [ ] Event ingestion → feature extraction → routing → VM → storage works
- [ ] CLI tool can manually ingest events

---

## Week 2: Deterministic VM & Observation

### Day 8-9: Deterministic VM Kernel

#### Tasks
1. **Design VM function**
   ```python
   def compute_effective_delta(
       alignment_score: float,
       confidence: float,
       relevance: float,
       provenance_depth: int,
       current_support_log_odds: float,
       current_sample_size: int
   ) -> Tuple[float, str]:
       """
       Compute effective delta and evidence type.
       
       Returns:
           (effective_delta, evidence_type)
       """
       # 1. Compute raw delta
       raw_delta = alignment_score * confidence * relevance
       
       # 2. Apply provenance decay
       provenance_decay = 0.5 ** provenance_depth
       decayed_delta = raw_delta * provenance_decay
       
       # 3. Apply hysteresis
       hysteresis_factor = 1.0 + math.log(1 + current_sample_size)
       if abs(decayed_delta) < (0.01 * hysteresis_factor):
           # Micro-delta, discard as noise
           return 0.0, "neutral"
       
       # 4. Discretize to evidence type
       if decayed_delta > 0.1:
           evidence_type = "supporting"
       elif decayed_delta < -0.1:
           evidence_type = "counter"
       else:
           evidence_type = "neutral"
       
       return decayed_delta, evidence_type
   ```

2. **Build VM module**
   - File: `src/vm/deterministic_vm.py`
   - Implement compute_effective_delta
   - Implement apply_delta (update log-odds)
   - Implement batch processing

3. **Create VM state updater**
   - File: `src/vm/state_updater.py`
   - Update working_theories table
   - Append to evidence_links table
   - Ensure atomic transactions

4. **Add derivation versioning**
   - Track which version of VM computed each update
   - Allow future replay with specific version

#### Deliverables
- `src/vm/deterministic_vm.py`
- `src/vm/state_updater.py`
- `tests/test_deterministic_vm.py`

#### Success Criteria
- [ ] VM computes deltas deterministically (same input → same output)
- [ ] Hysteresis filters micro-deltas
- [ ] Provenance decay reduces delta magnitude
- [ ] State updates are atomic (no partial writes)

---

### Day 10-11: Observation & Metrics

#### Tasks
1. **Build observation module**
   - File: `src/observability/metrics_collector.py`
   - Track event ingestion rate
   - Track theory update rate
   - Track delta distribution
   - Track routing hit rates

2. **Create simple dashboard**
   - File: `dashboards/basic_dashboard.py`
   - Display current theory states
   - Show recent evidence links
   - Plot delta distribution

3. **Implement audit trail**
   - File: `src/observability/audit_trail.py`
   - Query evidence_links by theory_id
   - Replay update history
   - Export audit log to CSV

4. **Add logging**
   - Structured logging (JSON)
   - Log all VM computations
   - Log routing decisions
   - Log hysteresis filtering

#### Deliverables
- `src/observability/metrics_collector.py`
- `src/observability/audit_trail.py`
- `dashboards/basic_dashboard.py`
- `logs/hermes.log`

#### Success Criteria
- [ ] Metrics collected for all operations
- [ ] Audit trail shows full update history
- [ ] Dashboard displays current state
- [ ] Logs are structured and queryable

---

### Day 12-13: Load Testing & Instability Observation

#### Tasks
1. **Create load test script**
   - File: `tests/load_test.py`
   - Generate 100 synthetic events
   - Ingest at varying rates (10, 50, 100 events)
   - Measure latency and throughput

2. **Run load test**
   ```bash
   python tests/load_test.py --num_events=100 --rate=10
   python tests/load_test.py --num_events=100 --rate=50
   python tests/load_test.py --num_events=100 --rate=100
   ```

3. **Observe instability**
   - Document belief oscillations
   - Track which theories are most volatile
   - Identify routing bottlenecks
   - Note LLM latency issues

4. **Create instability report**
   - File: `docs/phase1_instability_report.md`
   - Document all observed issues
   - Propose solutions for Phase 2

#### Deliverables
- `tests/load_test.py`
- `docs/phase1_instability_report.md`
- Performance metrics

#### Success Criteria
- [ ] System ingests 100 events without crashing
- [ ] Instability issues documented
- [ ] Performance bottlenecks identified
- [ ] Solutions proposed for Phase 2

---

### Day 14: Documentation & Phase 1 Completion

#### Tasks
1. **Write Phase 1 completion report**
   - File: `docs/phase1_completion_report.md`
   - Summarize what was built
   - Document known issues
   - List technical debt

2. **Update README**
   - Add "Getting Started" section
   - Add example usage
   - Document known limitations

3. **Create demo script**
   - File: `demos/phase1_demo.py`
   - End-to-end demonstration
   - Show event ingestion
   - Show theory updates
   - Show audit trail

4. **Code review & cleanup**
   - Remove debug code
   - Add docstrings
   - Fix linting issues
   - Ensure all tests pass

#### Deliverables
- `docs/phase1_completion_report.md`
- `demos/phase1_demo.py`
- Updated README.md
- Clean, tested codebase

#### Success Criteria
- [ ] Phase 1 completion report written
- [ ] Demo script runs successfully
- [ ] README updated with examples
- [ ] Code is clean and documented

---

## Phase 1 Deliverables Summary

### Core Components
- [x] Event ingestion system (append-only)
- [x] LLM perception layer (feature extraction only)
- [x] Embedding generator
- [x] Tier 1 routing index
- [x] Deterministic VM kernel
- [x] State updater (atomic transactions)
- [x] Audit trail system

### Infrastructure
- [x] DuckDB database schema
- [x] Structured logging
- [x] Basic observability dashboard
- [x] Integration tests
- [x] Load testing framework

### Documentation
- [x] Phase 1 instability report
- [x] Phase 1 completion report
- [x] Updated README with examples
- [x] Demo script

### Known Issues (To Be Addressed in Phase 2)
- Belief oscillation under load
- No adaptive batching
- Static hysteresis thresholds
- No Epistemic Update Pressure (EUP)
- Routing index doesn't self-correct

---

## Technical Debt

1. **LLM perception latency**: No caching strategy for similar events
2. **Tier 1 index rigidity**: Index doesn't adapt based on routing performance
3. **VM hysteresis**: Static formula doesn't account for theory maturity
4. **No backpressure**: System doesn't slow down when overloaded
5. **Embedding storage**: Not optimized for vector search

---

## Next Steps

After completing Phase 1:
1. Review instability report
2. Prioritize issues for Phase 2
3. Begin implementing Epistemic Update Pressure (EUP)
4. Add adaptive batching
5. Implement bounded elasticity for hysteresis

---

## Resources

- [DuckDB Documentation](https://duckdb.org/docs/)
- [OpenAI API Documentation](https://platform.openai.com/docs/)
- [Control Theory Basics](https://en.wikipedia.org/wiki/Control_theory)
- [Bayesian Epistemology](https://plato.stanford.edu/entries/epistemology-bayesian/)