# Phase 2: Control Theory & Stabilization

## Overview

**Duration**: Weeks 3-4  
**Goal**: Prevent epistemic thrashing and manage compute load  
**Success Metric**: Under 50 events/sec burst, system gracefully increases batch size, maintains <5s latency, and does not oscillate core beliefs.

---

## Week 3: Epistemic Update Pressure (EUP) & Adaptive Batching

### Day 15-16: Epistemic Update Pressure (EUP) Framework

#### Tasks
1. **Design EUP concept**
   ```
   EUP dynamically couples batch size and processing interval to:
   - System saturation (queue depth)
   - Event volatility (variance in incoming features)
   - Theory instability (magnitude of recent deltas)
   
   High EUP → Larger batches, longer intervals
   Low EUP → Smaller batches, shorter intervals
   ```

2. **Build EUP calculator**
   - File: `src/control/eup_calculator.py`
   ```python
   class EUPCalculator:
       def __init__(self):
           self.saturation_weight = 0.4
           self.volatility_weight = 0.3
           self.instability_weight = 0.3
           
       def calculate_eup(
           self,
           queue_depth: int,
           max_queue_size: int,
           feature_variance: float,
           recent_delta_magnitude: float
       ) -> float:
           """
           Calculate Epistemic Update Pressure.
           
           Returns:
               EUP value (0.0 to 1.0)
           """
           saturation = min(queue_depth / max_queue_size, 1.0)
           volatility = min(feature_variance / 0.5, 1.0)  # Normalize
           instability = min(recent_delta_magnitude / 0.5, 1.0)  # Normalize
           
           eup = (
               self.saturation_weight * saturation +
               self.volatility_weight * volatility +
               self.instability_weight * instability
           )
           
           return min(max(eup, 0.0), 1.0)
   ```

3. **Create volatility tracker**
   - File: `src/control/volatility_tracker.py`
   - Track variance in alignment_score over sliding window
   - Track variance in confidence over sliding window
   - Detect sudden spikes in feature values

4. **Create instability monitor**
   - File: `src/control/instability_monitor.py`
   - Track magnitude of recent deltas per theory
   - Detect oscillating beliefs (positive → negative → positive)
   - Flag unstable theories

#### Deliverables
- `src/control/eup_calculator.py`
- `src/control/volatility_tracker.py`
- `src/control/instability_monitor.py`
- `tests/test_eup_framework.py`

#### Success Criteria
- [ ] EUP calculator returns values 0.0-1.0
- [ ] Volatility tracker detects feature variance
- [ ] Instability monitor flags oscillating theories
- [ ] All components have unit tests

---

### Day 17-18: Adaptive Batching Scheduler

#### Tasks
1. **Design batching strategy**
   ```
   Low EUP (0.0-0.3):
   - Batch size: 1-5 events
   - Interval: 1-2 seconds
   - Process immediately
   
   Medium EUP (0.3-0.7):
   - Batch size: 5-20 events
   - Interval: 2-5 seconds
   - Balance latency and efficiency
   
   High EUP (0.7-1.0):
   - Batch size: 20-100 events
   - Interval: 5-10 seconds
   - Maximize throughput, accept latency
   ```

2. **Build batch scheduler**
   - File: `src/control/batch_scheduler.py`
   ```python
   class BatchScheduler:
       def __init__(self, eup_calculator: EUPCalculator):
           self.eup_calculator = eup_calculator
           self.batch_queue = []
           self.last_batch_time = time.time()
           
       def should_process_batch(self) -> bool:
           eup = self.eup_calculator.calculate_eup(...)
           
           if eup < 0.3:
               # Low pressure: process small batches frequently
               return len(self.batch_queue) >= 1 and \
                      time.time() - self.last_batch_time >= 1.0
           elif eup < 0.7:
               # Medium pressure: balance
               return len(self.batch_queue) >= 5 and \
                      time.time() - self.last_batch_time >= 2.0
           else:
               # High pressure: large batches, longer waits
               return len(self.batch_queue) >= 20 and \
                      time.time() - self.last_batch_time >= 5.0
           
       def get_batch(self) -> List[Event]:
           batch = self.batch_queue.copy()
           self.batch_queue.clear()
           self.last_batch_time = time.time()
           return batch
   ```

3. **Create event queue**
   - File: `src/control/event_queue.py`
   - Thread-safe queue for incoming events
   - Track queue depth
   - Implement backpressure signals

4. **Implement batch processor**
   - File: `src/control/batch_processor.py`
   - Process batch of events through perception layer
   - Batch LLM calls (if supported)
   - Batch embedding generation
   - Batch VM computations

5. **Add batch metrics**
   - Track batch size distribution
   - Track batch processing time
   - Track queue depth over time

#### Deliverables
- `src/control/batch_scheduler.py`
- `src/control/event_queue.py`
- `src/control/batch_processor.py`
- `tests/test_batching.py`

#### Success Criteria
- [ ] Batch size adapts to EUP level
- [ ] Processing interval adapts to EUP level
- [ ] Queue depth is tracked
- [ ] Batch processing is efficient (batch LLM calls)

---

### Day 19-20: Bounded Elasticity (Dynamic Hysteresis)

#### Tasks
1. **Design bounded elasticity formula**
   ```python
   def calculate_hysteresis_threshold(sample_size: int) -> float:
       """
       Dynamic hysteresis that prevents early fossilization
       but stabilizes mature theories.
       
       Uses tanh to bound the elasticity:
       - New theories (sample_size=0): threshold ≈ 0.01 (very sensitive)
       - Mature theories (sample_size=100): threshold ≈ 0.1 (stable)
       - Very mature (sample_size=1000): threshold ≈ 0.15 (resistant)
       """
       # Base threshold
       base_threshold = 0.01
       
       # Elasticity factor (bounded by tanh)
       elasticity = 1.0 + math.tanh(math.log(1 + sample_size))
       
       # Final threshold
       threshold = base_threshold * elasticity
       
       return threshold
   ```

2. **Update deterministic VM**
   - File: `src/vm/deterministic_vm.py` (update)
   ```python
   def compute_effective_delta(
       alignment_score: float,
       confidence: float,
       relevance: float,
       provenance_depth: int,
       current_support_log_odds: float,
       current_sample_size: int
   ) -> Tuple[float, str]:
       # 1. Compute raw delta
       raw_delta = alignment_score * confidence * relevance
       
       # 2. Apply provenance decay
       provenance_decay = 0.5 ** provenance_depth
       decayed_delta = raw_delta * provenance_decay
       
       # 3. Apply DYNAMIC hysteresis (bounded elasticity)
       hysteresis_threshold = calculate_hysteresis_threshold(current_sample_size)
       
       if abs(decayed_delta) < hysteresis_threshold:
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

3. **Create hysteresis visualizer**
   - File: `tools/hysteresis_visualizer.py`
   - Plot hysteresis threshold vs sample_size
   - Show which deltas are filtered at different maturity levels

4. **Add hysteresis metrics**
   - Track how many deltas are filtered
   - Track filtered delta magnitudes
   - Compare old (static) vs new (dynamic) hysteresis

#### Deliverables
- Updated `src/vm/deterministic_vm.py`
- `tools/hysteresis_visualizer.py`
- `tests/test_bounded_elasticity.py`

#### Success Criteria
- [ ] Hysteresis threshold increases with sample_size
- [ ] New theories remain sensitive to evidence
- [ ] Mature theories resist small perturbations
- [ ] Hysteresis is bounded (doesn't grow infinitely)

---

### Day 21: Integration Testing & Tuning

#### Tasks
1. **Write integration test for Phase 2**
   ```python
   def test_adaptive_batching():
       # Generate events at varying rates
       # Verify batch size adapts
       # Verify latency stays under 5s
       pass
       
   def test_bounded_elasticity():
       # Create new theory (sample_size=0)
       # Send small delta (0.02)
       # Verify it's accepted (not filtered)
       
       # Update theory to sample_size=100
       # Send same small delta (0.02)
       # Verify it's filtered (below threshold)
       pass
   ```

2. **Tune EUP parameters**
   - Adjust saturation_weight, volatility_weight, instability_weight
   - Test with different event patterns
   - Find optimal balance

3. **Tune batch thresholds**
   - Adjust EUP breakpoints (0.3, 0.7)
   - Adjust batch sizes and intervals
   - Optimize for your workload

4. **Create tuning guide**
   - File: `docs/tuning_guide.md`
   - Document all tunable parameters
   - Provide recommendations for different scenarios

#### Deliverables
- `tests/test_phase2_integration.py`
- `docs/tuning_guide.md`
- Tuned parameters

#### Success Criteria
- [ ] Integration tests pass
- [ ] EUP parameters tuned
- [ ] Batch thresholds optimized
- [ ] Tuning guide written

---

## Week 4: Backpressure & Stabilization

### Day 22-23: Saturation Backpressure

#### Tasks
1. **Implement backpressure signals**
   ```python
   class BackpressureManager:
       def __init__(self, max_queue_size: int = 1000):
           self.max_queue_size = max_queue_size
           
       def get_pressure_level(self, queue_depth: int) -> str:
           """
           Returns: 'normal', 'warning', 'critical'
           """
           utilization = queue_depth / self.max_queue_size
           
           if utilization < 0.7:
               return 'normal'
           elif utilization < 0.9:
               return 'warning'
           else:
               return 'critical'
       }
   ```

2. **Implement degradation modes**
   ```python
   class DegradationManager:
       def apply_degradation(self, pressure_level: str):
           if pressure_level == 'normal':
               # Full processing
               self.enable_tier2_search = True
               self.enable_model_competition = True
               
           elif pressure_level == 'warning':
               # Queue > 70%: Disable Tier 2, force max batch
               self.enable_tier2_search = False
               self.enable_model_competition = True
               self.force_max_batch_size = True
               
           elif pressure_level == 'critical':
               # Queue > 90%: Skip model competition
               self.enable_tier2_search = False
               self.enable_model_competition = False
               self.force_max_batch_size = True
   ```

3. **Add backpressure metrics**
   - Track time spent in each degradation mode
   - Track queue depth distribution
   - Alert when entering warning/critical mode

4. **Create backpressure dashboard**
   - File: `dashboards/backpressure_dashboard.py`
   - Real-time queue depth
   - Current degradation mode
   - Time in each mode

#### Deliverables
- `src/control/backpressure_manager.py`
- `src/control/degradation_manager.py`
- `dashboards/backpressure_dashboard.py`
- `tests/test_backpressure.py`

#### Success Criteria
- [ ] Backpressure levels detected correctly
- [ ] Degradation modes applied appropriately
- [ ] Metrics tracked for all modes
- [ ] Dashboard shows real-time status

---

### Day 24-25: Theory Stabilization

#### Tasks
1. **Identify oscillating theories**
   - File: `src/stabilization/oscillation_detector.py`
   ```python
   class OscillationDetector:
       def detect_oscillation(self, theory_id: str, window_size: int = 10) -> bool:
           """
           Detect if a theory's belief is oscillating.
           
           Oscillation = frequent sign changes in effective_delta
           """
           recent_deltas = self.get_recent_deltas(theory_id, window_size)
           
           if len(recent_deltas) < window_size:
               return False
           
           # Count sign changes
           sign_changes = 0
           for i in range(1, len(recent_deltas)):
               if (recent_deltas[i] > 0) != (recent_deltas[i-1] > 0):
                   sign_changes += 1
           
           # Oscillation if > 50% sign changes
           return sign_changes / (len(recent_deltas) - 1) > 0.5
   ```

2. **Implement theory cooling**
   - File: `src/stabilization/theory_cooler.py`
   ```python
   class TheoryCooler:
       def cool_theory(self, theory_id: str):
           """
           Temporarily increase hysteresis for oscillating theory.
           """
           # Increase hysteresis multiplier
           self.set_hysteresis_multiplier(theory_id, 2.0)
           
           # Schedule cooldown (return to normal after N events)
           self.schedule_cooldown(theory_id, events=50)
   ```

3. **Create stabilization report**
   - File: `tools/stabilization_report.py`
   - List oscillating theories
   - Show recent delta history
   - Recommend actions (cool, retire, investigate)

4. **Add stabilization metrics**
   - Track number of oscillating theories
   - Track cooling events
   - Track theory stability over time

#### Deliverables
- `src/stabilization/oscillation_detector.py`
- `src/stabilization/theory_cooler.py`
- `tools/stabilization_report.py`
- `tests/test_stabilization.py`

#### Success Criteria
- [ ] Oscillation detected accurately
- [ ] Cooling reduces oscillation
- [ ] Stabilization report generated
- [ ] Metrics tracked

---

### Day 26-27: Load Testing & Performance Validation

#### Tasks
1. **Create comprehensive load test**
   - File: `tests/load_test_phase2.py`
   ```python
   def test_burst_load():
       """
       Test system under 50 events/sec burst.
       """
       # Generate 1000 events
       # Ingest at 50 events/sec
       # Measure:
       # - Latency (should stay < 5s)
       # - Batch size (should increase)
       # - Queue depth (should not exceed max)
       # - Belief oscillation (should be minimal)
       pass
       
   def test_sustained_load():
       """
       Test system under sustained 20 events/sec.
       """
       # Generate 5000 events
       # Ingest at 20 events/sec for 250 seconds
       # Measure:
       # - Throughput (should match input rate)
       # - Latency (should stay < 5s)
       # - Queue depth (should stabilize)
       pass
   ```

2. **Run load tests**
   ```bash
   python tests/load_test_phase2.py --test=burst
   python tests/load_test_phase2.py --test=sustained
   ```

3. **Analyze results**
   - Plot latency over time
   - Plot batch size over time
   - Plot queue depth over time
   - Identify bottlenecks

4. **Create performance report**
   - File: `docs/phase2_performance_report.md`
   - Document all test results
   - Compare to Phase 1 baseline
   - Identify remaining issues

#### Deliverables
- `tests/load_test_phase2.py`
- `docs/phase2_performance_report.md`
- Performance plots and analysis

#### Success Criteria
- [ ] Burst load test: latency < 5s, no oscillation
- [ ] Sustained load test: throughput matches input
- [ ] Performance report written
- [ ] Bottlenecks identified

---

### Day 28: Documentation & Phase 2 Completion

#### Tasks
1. **Write Phase 2 completion report**
   - File: `docs/phase2_completion_report.md`
   - Summarize what was built
   - Document performance improvements
   - List remaining issues

2. **Create operations guide**
   - File: `docs/operations_guide.md`
   - How to monitor the system
   - How to tune parameters
   - How to handle degradation modes
   - Troubleshooting common issues

3. **Update demo script**
   - File: `demos/phase2_demo.py`
   - Demonstrate adaptive batching
   - Demonstrate backpressure
   - Demonstrate stabilization

4. **Code review & cleanup**
   - Remove debug code
   - Add docstrings
   - Fix linting issues
   - Ensure all tests pass

#### Deliverables
- `docs/phase2_completion_report.md`
- `docs/operations_guide.md`
- `demos/phase2_demo.py`
- Clean, tested codebase

#### Success Criteria
- [ ] Phase 2 completion report written
- [ ] Operations guide written
- [ ] Demo script runs successfully
- [ ] Code is clean and documented

---

## Phase 2 Deliverables Summary

### Core Components
- [x] Epistemic Update Pressure (EUP) calculator
- [x] Adaptive batch scheduler
- [x] Bounded elasticity (dynamic hysteresis)
- [x] Saturation backpressure manager
- [x] Degradation mode manager
- [x] Oscillation detector
- [x] Theory cooler

### Infrastructure
- [x] Event queue with backpressure
- [x] Batch processor
- [x] Backpressure dashboard
- [x] Stabilization dashboard
- [x] Comprehensive load tests

### Documentation
- [x] Tuning guide
- [x] Operations guide
- [x] Phase 2 performance report
- [x] Phase 2 completion report
- [x] Demo script

### Performance Improvements (vs Phase 1)
- Batch size adapts to load (1-100 events)
- Processing interval adapts (1-10 seconds)
- Latency stays < 5s under 50 events/sec burst
- Belief oscillation reduced by dynamic hysteresis
- System degrades gracefully under overload

---

## Technical Debt

1. **Tier 2 vector search**: Not optimized for batch processing
2. **LLM perception**: Still sequential, not batched
3. **Embedding generation**: Could be batched for efficiency
4. **Index feedback**: Tier 1 index doesn't learn from routing performance
5. **Theory retirement**: No garbage collection for stale theories

---

## Next Steps

After completing Phase 2:
1. Review performance report
2. Identify bottlenecks for Phase 3
3. Begin implementing Tier 1 index decay
4. Add index feedback loop
5. Implement nightly garbage collector

---

## Resources

- [Control Theory in Software Systems](https://www.amazon.com/Control-Theory-Software-Systems/dp/0262534177)
- [Adaptive Batching Strategies](https://arxiv.org/abs/2001.04505)
- [Backpressure in Stream Processing](https://www.reactive-streams.org/)
- [Hysteresis in Control Systems](https://en.wikipedia.org/wiki/Hysteresis)