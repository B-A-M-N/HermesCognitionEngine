# Hermes Cognition Engine — Hostile Audit & Extension Plan

## Part 1: Audit Findings

### Executive Summary

Hermes is a structurally sound event processing pipeline with real infrastructure (API, persistence, batch processing, observability). The "cognition" layer — perception, VM, theory evolution — is mechanically functional but intellectually hollow. The system processes events and accumulates numbers, but does not learn patterns, discover relationships, or adapt behavior. The theory population is static. The embeddings are generated, stored, and never used.

**Verdict:** Suitable as an event ingestion API. Not suitable as a cognition engine without the extensions in Part 2.

### What's Real

| Component | Status | Notes |
|-----------|--------|-------|
| FastAPI server | Real | CORS, auth, rate limiting, health checks, Prometheus |
| DuckDB persistence | Real | Append-only events, updatable theories, audit trail |
| Batch processing | Real | Background worker, adaptive batching, backpressure |
| Test suite | Real | 429 tests covering edge cases, adversarial, chaos |
| JWT auth | Real | Token creation, verification, role-based permissions |
| Config management | Real | Env vars, .env support, validation |

### What's Hollow

#### 1. Perception Layer (deterministic stub)

The default mode uses `deterministic_stub.py` — a 30-line if/else tree:

```python
if outcome == "success":
    alignment_score = 0.7
    confidence = 0.8
elif outcome == "failure":
    alignment_score = -0.6
    confidence = 0.75
```

Every "success" event gets the same score. Every "failure" gets the same score. The event's actual content, context, and meaning are ignored. The "semantic implication" is string concatenation, not analysis.

Even with the LLM enabled, the output is constrained to 3 scalars — the LLM cannot express what it observed about the event.

**Status (post-audit fix):** The hollow-default problem is addressed by the perception-mode system documented in [Part 4](#part-4-perception-routing-a--c). In `stub` mode the layer remains as described above (neutral, deterministic, test-safe). In `feature_stub` or `llm` mode, validated `_hermes_perception` envelopes from upstream producers (e.g. the hermes-agent plugin) or engine-side LLM perception supply continuous, theory-agnostic features. The LLM never assigns truth labels and the VM remains the sole evidence discretizer.

#### 2. VM Computation

`compute_effective_delta` computes:

```
raw_delta = alignment_score * confidence * relevance
```

This is a dot product of three scalars. "Relevance" is Jaccard word-overlap between the theory statement and the event's semantic implication string. With the stub, every event about "success" gets the same alignment_score (0.7), the same confidence (0.8), and similar relevance. The VM accumulates a running sum of a fixed-weight product.

#### 3. Routing Index

`Tier1Index` is a Python dict mapping action strings to theory UUIDs. No embedding-based retrieval, no semantic similarity, no ranking.

#### 4. Embeddings — Generated, Stored, Never Used

1536-dimensional vectors are created and stored in `event_embeddings`. `cosine_similarity` exists in `EmbeddingGenerator` but is never called. Embeddings are dead data.

#### 5. Theories — Static Placeholders

`seed_initial_theories()` inserts 5 fixed statements. These never change. The VM accumulates `support_log_odds` against them, but:
- Statements are never updated
- No new theories are created from data
- "User actions are generally successful" just increases linearly with every user_action event

#### 6. Competition — Synthetic Evidence

The `/competitions` endpoint generates synthetic events (`success` if round is even, `failure` if odd). The "winner" is whichever theory accumulated more support from this alternation.

---

## Part 2: Integration Architecture — Cognition Engine + Hermes Agent

### The Two Systems

**Hermes Agent** (`/home/bamn/hermes-agent`) is a personal AI agent with:
- `MemoryProvider` ABC for pluggable memory backends (honcho, mem0, supermemory, etc.)
- `MemoryManager` that orchestrates providers — one external provider at a time
- Session state in SQLite (`hermes_state.py`) with FTS5 search
- Skills system, plugin system, context engine
- The agent learns across sessions (memory + skills), delegates to subagents, runs scheduled jobs

**Hermes Cognition Engine** (`/home/bamn/HermesCognitionEngine`) is a 5-phase event processing pipeline:
- DuckDB-backed event ingestion and theory accumulation
- Deterministic VM for belief updates
- REST API for event submission and theory queries
- Background worker with adaptive batching

### How They Connect

The cognition engine becomes a **memory provider plugin** for hermes-agent. This means:

```
hermes-agent                              cognition engine
─────────────                              ────────────────
conversation turn
  → sync_turn(user_msg, asst_response)
    → CognitionMemoryProvider.sync_turn()
      → POST /events (event payload)
                                              ↓
                                        ingest → embed → route → VM → store
                                              ↓
                                        maintenance (every N events):
                                          cluster → generate theories → refine
                                              
next turn:
  → prefetch(user_message)
    → CognitionMemoryProvider.prefetch()
      → GET /theories (relevant theories)
      → GET /insights/{phenomenon} (patterns)
    → theories injected into system prompt
```

The agent doesn't know it's talking to a cognition engine. It just sees a memory provider that returns relevant context. The cognition engine doesn't know it's serving an agent. It just receives events and returns theories.

### Why This Architecture

1. **Separation of concerns.** The agent handles conversation, tool use, delegation. The cognition engine handles pattern recognition, theory evolution, belief accumulation. Neither needs to know about the other's internals.

2. **The LLM never touches the hot path.** The cognition engine's per-event processing is deterministic math. The LLM only runs during background maintenance (theory generation, refinement). The agent's LLM calls are for conversation, not cognition.

3. **The cognition engine learns autonomously.** Once wired, events flow in automatically from every conversation turn. Theories emerge from data without explicit API calls. The agent gets richer context over time without any configuration changes.

4. **Single-instance, single-user is fine.** DuckDB single-writer, one cognition engine process, one hermes-agent process. The REST API runs on localhost. No distributed systems needed.

---

## Part 3: Extension Plan — Filling the Hollow Spots

### Architecture Principle

**The LLM never touches the hot path.** All autonomous learning happens in the background maintenance cycle, which already runs every N events. The hot path stays deterministic and fast.

```
Hot Path (per-event, deterministic):
  event → ingest → embed → route → VM delta → store

Background Maintenance (every N events, LLM allowed):
  cluster embeddings → propose theories → refine statements → quality rank → mutate/retire
```

### Phase 5A: Embedding-Powered Semantic Routing (Tier 2 Index)

**Goal:** Replace word-overlap relevance with cosine similarity against stored embeddings.

**What changes:**
- Add `Tier2SemanticIndex` class in `src/routing/`
- Query `event_embeddings` table for recent events similar to the current event
- Return theory_ids from matching events via `evidence_links`
- Wire into `IndexManager.route()` as fallback after Tier 1 misses
- VM's `compute_relevance()` uses embedding similarity instead of Jaccard

**Files to create/modify:**
- `src/routing/tier2_semantic.py` (new)
- `src/routing/index_manager.py` (modify route())
- `src/vm/deterministic_vm.py` (modify compute_relevance to accept embedding similarity)

**No LLM required.** Pure vector math over stored data.

### Phase 5B: Autonomous Theory Generation from Event Clustering

**Goal:** The cognition engine discovers new theories from data without explicit API calls.

**What changes:**
- Add `TheoryGenerator` class in `src/meta/`
- During maintenance: cluster recent event embeddings (simple threshold-based grouping)
- When a cluster exceeds size threshold → extract the common pattern
- Insert new theory into `working_theories` and register in index
- New theories start with `sample_size=0`, `support_log_odds=0`

**Files to create/modify:**
- `src/meta/theory_generator.py` (new)
- `src/cognition_engine.py` (call theory_generator in `_run_maintenance()`)

**No LLM required for basic clustering.** The pattern extraction can be deterministic (most common action+outcome combination in the cluster). LLM is optional for richer theory statements.

### Phase 5C: LLM-Driven Theory Refinement During Maintenance

**Goal:** The LLM periodically reviews evidence and refines theory statements.

**What changes:**
- Add `TheoryRefiner` class in `src/meta/`
- During maintenance: for theories with sample_size > threshold, gather recent evidence
- Call LLM once per theory: "Given these events, refine this theory statement"
- Update the statement if the LLM proposes a better one
- This is a batch operation, not per-event

**Files to create/modify:**
- `src/meta/theory_refiner.py` (new)
- `src/cognition_engine.py` (call theory_refiner in `_run_maintenance()`)

**LLM called once per maintenance cycle, not per event.** Cost: ~1 API call per 100 events for ~5-10 theories.

### Phase 5D: Richer Perception Schema (Optional, Backward-Compatible)

**Goal:** Allow the perception layer to return richer analysis when using the LLM.

**What changes:**
- Expand perception output schema with optional fields:
  - `detected_patterns: list[str]` — patterns the LLM noticed
  - `anomaly_score: float` — how unusual this event is
  - `suggested_theory: str | None` — if the LLM thinks this suggests a new theory
- `deterministic_stub.py` returns defaults for new fields (backward-compatible)
- `llm_perceiver.py` populates them when LLM is available
- VM uses `anomaly_score` to weight evidence quality

**Files to create/modify:**
- `src/perception/deterministic_stub.py` (add default fields)
- `src/perception/llm_perceiver.py` (expand output)
- `src/vm/deterministic_vm.py` (use anomaly_score if present)

**Fully backward-compatible.** Stub returns zeros/empty lists for new fields.

### Phase 5E: Hermes Agent Memory Provider Plugin

**Goal:** Wire the cognition engine as a memory provider for hermes-agent.

**What changes:**
- Create `plugins/memory/cognition/` in hermes-agent
- Implement `CognitionMemoryProvider(MemoryProvider)`:
  - `sync_turn()` → converts conversation messages to events, POSTs to cognition engine
  - `prefetch()` → queries cognition engine for relevant theories, returns as memory context
  - `get_tool_schemas()` → exposes theory query tool to the agent
  - `handle_tool_call()` → dispatches `query_cognition` tool calls
- The provider auto-starts the cognition engine process if not running
- Config: `memory.provider: cognition` in hermes-agent's config.yaml

**Files to create (in hermes-agent):**
- `plugins/memory/cognition/__init__.py`
- `plugins/memory/cognition/provider.py`
- `plugins/memory/cognition/cli.py` (setup wizard integration)

**The cognition engine's REST API is the integration seam.** The plugin talks HTTP. The engine doesn't know it's serving an agent.

---

## Implementation Order

```
Phase 5A (Tier 2 Semantic Routing)          ✅ COMPLETE
  → Phase 5B (Theory Generation)            ✅ COMPLETE
    → Phase 5C (Theory Refinement)          ✅ COMPLETE
      → Phase 5D (Richer Perception)        ✅ COMPLETE
        → Phase 5E (Memory Provider Plugin) — requires hermes-agent repo
```

Phases 5A–5D are implemented and tested. Phase 5E requires
changes to the hermes-agent codebase (`/home/bamn/hermes-agent`) and is documented
here for reference. The perception-routing extension (Part 4) brings the total
to 500 tests.

---

## Part 4: Perception Routing (A + C)

Addresses the audit follow-up: `sync_turn` was fixed to stop hardcoding `outcome="success"` for assistant turns (it now sends `outcome=None`), but in `stub` mode that meant the engine learned nothing from assistant turns — even when the plugin's LLM had already extracted perception features. The fix implements **option C (feature-preserving stub)** as the default-safe path and **option A (engine-side LLM perceiver)** as an optional higher-fidelity mode, per the spec.

### Architecture

```
sync_turn (plugin)
  → posts honest event with outcome=None
  → may include _hermes_perception envelope if plugin extracted it

engine perception (CognitionEngine._perceive)
  → stub mode:        always neutral deterministic stub
  → feature_stub mode: use valid supplied envelope, else neutral stub
  → llm mode:         use valid supplied envelope, else call LLM perceiver

VM (unchanged)
  → deterministic evidence calculation
  → deterministic hysteresis
  → deterministic log-odds update
```

The VM is never modified by this work. It remains the sole component that discretizes evidence from continuous features.

### Mode selection

`HERMES_PERCEPTION_MODE` selects the mode. Empty/unset auto-resolves from `HERMES_USE_STUB_PERCEPTION` for backward compatibility (`True` → `stub`, `False` → `llm`, with fallback to `stub` if no `OPENAI_API_KEY`). All 459 pre-existing tests run in `stub` mode and behave exactly as before. The mode is validated against `{stub, feature_stub, llm}` in both `config.validate()` and the `CognitionEngine` constructor — typos raise `ValueError`, not silent degradation.

### Envelope validation

`_hermes_perception` is a reserved internal field on `event.context`. Validated by `src/perception/validate_perception_envelope()`:

- `alignment_score` ∈ [-1.0, 1.0]
- `confidence` ∈ [0.0, 1.0]
- `semantic_implication` non-empty, ≤ 1000 chars
- `perception_version` must be a known version (currently `{1}`)
- `perception_source` non-empty string

On rejection: neutral stub fallback + warning log. No belief update from invalid envelopes.

### LLM output hardening

`LLMPerceiver._validate_and_clamp()` constructs a fresh dict with ONLY allowed continuous feature keys. This strips any `evidence_type`, `supporting`, `counter`, or `theory_id` keys that the LLM might emit. The LLM is perception only — it cannot assign truth or reference theories.

### Replayability

Features are persisted to the append-only `event_features` table (migration `0004_event_features.sql`) BEFORE the VM applies belief deltas. Schema:

| Column | Type | Notes |
|--------|------|-------|
| `event_id` | UUID | Primary key |
| `perception_version` | INTEGER | Envelope version |
| `perception_source` | VARCHAR(100) | `deterministic_stub` / `plugin_llm` / `engine_llm` |
| `alignment_score` | FLOAT | Continuous |
| `confidence` | FLOAT | Continuous |
| `semantic_implication` | TEXT | Bounded |
| `feature_hash` | VARCHAR(64) | SHA-256 of canonical feature JSON, for integrity |
| `created_at` | TIMESTAMPTZ | Default `NOW()` |

`CognitionEngine.get_stored_features(event_id)` reads back without calling any LLM. Replay reconstructs theory state from this table. The table uses `INSERT ... ON CONFLICT (event_id) DO NOTHING` — the first extraction wins, so replay is deterministic even if the LLM returns different output on a second pass.

### Guardrails enforced

1. `sync_turn` never infers outcome — `outcome=None` for assistant turns.
2. The LLM never outputs `supporting` / `counter` / truth labels.
3. The VM is the only component that discretizes evidence.
4. No belief update occurs without an `event_id` + persisted/validated feature link.
5. `feature_stub` mode never calls an LLM.
6. `llm` mode calls the LLM only when no valid envelope is present.
7. **Invalid `perception_mode` values raise `ValueError`** (config + constructor) — no silent degradation on typos.
8. **LLM perception runs outside the write lock** — the 30s LLM timeout never blocks other event processing.
9. **First feature extraction wins** — `INSERT ON CONFLICT DO NOTHING` preserves the original extraction; replay is deterministic.

### Files

**New:**
- `migrations/0004_event_features.sql` — append-only feature store
- `src/perception/__init__.py` — envelope validation (`validate_perception_envelope`, `extract_validated_envelope`)
- `src/perception/feature_preserving_stub.py` — `FeaturePreservingStubPerceiver` (envelope-first, never calls LLM)
- `tests/test_perception_modes.py` — 34 tests covering all 11 required cases from the spec

**Modified:**
- `src/config.py` — `perception_mode` field + `validate()` raises `ValueError` + import-time production/dev handling
- `src/cognition_engine.py` — `_perceive()` dispatch by mode, `store_features()` before belief update, `get_stored_features()` accessor
- `src/ingestion/event_ingestor.py` — `store_features()` / `get_stored_features()` (removed legacy `_ensure_schema()`)
- `src/perception/llm_perceiver.py` — `_validate_and_clamp()` builds fresh dict with only allowed keys
- hermes-agent `plugins/memory/cognition/__init__.py` — `_extract_features()` emits `_hermes_perception` envelope

### Test results

- `tests/test_perception_modes.py`: 41 passed (34 original + 7 production-hardening)
- `tests/` (full suite): 500 passed (459 existing + 41 new)
- `tests/test_cognition_plugin.py` (hermes-agent): 23 passed

### Test counts
- Original suite: 429 tests
- Tier 2 semantic routing: +13 tests
- Theory generation: +9 tests
- Theory refiner: +8 tests
- **Subtotal: 459 tests**
- Perception modes (envelope validation, feature-preserving stub, LLM hardening, replayability): +34 tests
- Production hardening (mode validation, lock-scope, first-extraction-wins): +7 tests
- **Total: 500 tests, all passing**

---

## Performance Budget

| Operation | Hot path (per-event) | Background (per maintenance) |
|-----------|---------------------|------------------------------|
| Current | ~2ms (stub) / ~200ms (embeddings) | ~5ms |
| After 5A | +1ms (cosine similarity) | ~10ms |
| After 5B | +0ms | ~50ms (clustering) + 0 LLM calls |
| After 5C | +0ms | ~2s (LLM batch call for ~5 theories) |
| After 5D | +0ms (stub) / +200ms (LLM) | +0ms |
| After 5E | +0ms (plugin is async) | +0ms (plugin just forwards) |

Total per-event cost after all phases: ~3ms (stub) / ~200ms (embeddings). LLM cost: ~1 call per maintenance cycle (every 100 events). The memory provider plugin adds negligible overhead — it's just HTTP POST/GET on localhost.
