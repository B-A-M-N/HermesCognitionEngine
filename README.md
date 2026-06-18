# Hermes Cognition Engine

A service that watches a stream of events and maintains **explainable, auditable beliefs** about what's happening — then updates those beliefs as new evidence arrives.

## Why this exists

LLMs are good at understanding text, but bad at tracking truth over time. They hallucinate, drift, and can't tell you *why* they believe something. If you ask an LLM "do users usually succeed at login?" it answers from training data, not from what it just observed.

Hermes flips that. The LLM is used **only** to extract features from each event (alignment, confidence, semantic meaning). A deterministic engine then decides how beliefs update — so every belief is:

- **Explainable** — ask "why do you believe X?" and get a full audit trail back to the exact events that built it
- **Reproducible** — replay the event log and get identical beliefs every time
- **Stable** — beliefs don't flip-flop on noise; hysteresis prevents thrashing

## What you put in, what you get out

```python
# Feed it an event
engine.process_event({
    "action": "user_action",      # user_action | system_event | observation
    "outcome": "success",
    "context": {"user_id": "123", "ip": "192.168.1.1"},
})

# Get back theories with confidence levels
theory = engine.get_theories()[0]
# → "User actions are generally successful"
#   support_log_odds=0.12  samples=1

# Ask why it believes that — full audit trail
audit = engine.get_audit_trail(theory["theory_id"])
# → every event that contributed, the delta it applied, and why
```

## Who this is for

You'd use Hermes if you're building a system that needs to:

- **Track beliefs about a changing world** from an event stream (user behavior, system health, sensor observations)
- **Explain its reasoning** — not just "the model said so," but a traceable chain back to source events
- **Re-derive conclusions from scratch** — no hidden state, no fine-tuned weights, just the event log + deterministic code
- **Keep the LLM out of the truth loop** — use it for perception, not for deciding what's real

If you just want an LLM to answer questions, use an LLM directly. If you need a system whose beliefs you can audit, replay, and trust, that's what Hermes is for.

## How it differs from familiar systems

| | Stores facts | Derives beliefs from events | Explainable | Reproducible |
|---|---|---|---|---|
| **Memory / RAG** | yes (you put them in) | no | no | no |
| **Knowledge graph** | yes (you define edges) | no | partly | no |
| **LLM agent** | no | implicitly (unreliable) | no | no |
| **Hermes** | no (events only) | **yes** | **yes** | **yes** |

---

## Limitations

Be honest about what this is **not** before you adopt it:

- **Single-process, single-machine.** DuckDB is single-writer. No horizontal scaling, no multi-worker deployment, no clustering. Designed for one user on one box.
- **Not a fact store.** Hermes derives *probabilistic beliefs* from events. It won't tell you "user 123 logged in at 3pm" — it tells you "we believe user actions usually succeed, confidence X." If you need fact retrieval, use a database.
- **The LLM cannot reason here.** The LLM extracts features only. It never decides what's true. If you want LLM-driven reasoning, this is the wrong system — Hermes deliberately keeps the LLM out of the truth loop.
- **Events must be one of three types.** `user_action`, `system_event`, or `observation`. No other action values are accepted. Your event source must fit this model.
- **Throughput ceiling.** ~100 events/sec before emergency batch mode kicks in. This is not a high-throughput streaming platform.
- **Theory population cap.** ~10,000 active theories before forced compression/pruning. Not designed for millions of concurrent beliefs.
- **No multi-tenancy.** One engine, one event log, one belief set. There is no notion of per-user or per-tenant isolation.

If any of these are dealbreakers, Hermes isn't the right tool. It's a deliberate trade-off: small, auditable, and explainable — not fast, big, or flexible.

---

## HermesAgent Integration

The primary use case: the engine runs as a standalone localhost REST API, and **hermes-agent** (a sibling project) talks to it through a **memory provider plugin** at `hermes-agent/plugins/memory/cognition/`. The agent doesn't know it's talking to a cognition engine — it sees a `MemoryProvider` that returns context and accepts turns. The engine doesn't know it's serving an agent — it just receives events and returns theories.

### Data flow

```
hermes-agent                                 Hermes Cognition Engine
─────────────                                 ──────────────────────
conversation turn
  → MemoryManager.sync_turn()
    → CognitionMemoryProvider.sync_turn()
      → queue event (no HTTP, no LLM on hot path)
        → background worker:
            → agent's own LLM extracts features
            → POST /events  ──────────────────►  ingest → embed → route → VM → store

next turn:
  → prefetch(query)
    → returns cached string from _do_prefetch()
      → GET /theories  ──────────────────────►  returns top theories
      → (theories formatted into system prompt)
```

The hot path is non-blocking — `sync_turn()` puts items on a bounded queue (`maxsize=100`) and returns immediately. The agent's LLM call happens in a background thread, not on the conversation path. If the engine is down, `is_available()` returns false and the plugin silently no-ops; the agent keeps working without cognition.

### The critical setting: `HERMES_PERCEPTION_MODE=feature_stub`

The plugin spends an LLM call extracting features and attaches them in `context._hermes_perception`. The engine must be configured to consume that envelope, or the plugin's work is silently discarded.

| `HERMES_PERCEPTION_MODE` | Envelope consumed? | Engine-side LLM? | Use when |
|---|---|---|---|
| `stub` | No | No | Standalone, no plugin, cheapest |
| `feature_stub` | **Yes** | No | **hermes-agent plugin** ← use this |
| `llm` | Yes | Yes (fallback) | Engine does its own perception, needs `OPENAI_API_KEY` |

**Do not set `HERMES_USE_STUB_PERCEPTION=true` when using the plugin.** That legacy boolean auto-resolves to `stub` mode, which ignores the envelope entirely (`src/cognition_engine.py:400-405`). Set `HERMES_PERCEPTION_MODE=feature_stub` explicitly and leave `HERMES_USE_STUB_PERCEPTION` unset.

### How the envelope flows

1. Plugin's `_extract_features()` (`plugins/memory/cognition/__init__.py:356`) calls the agent's own LLM via `agent.auxiliary_client.call_llm` — same model, same credentials, no second API key.
2. Features are packed into `context._hermes_perception` with `perception_source="plugin_llm"`.
3. Engine's `FeaturePreservingStubPerceiver` (`src/perception/feature_preserving_stub.py`) validates the envelope (range checks on `alignment_score` [-1,1], `confidence` [0,1], schema version) and uses it directly.
4. If validation fails or no envelope is present, the deterministic stub runs as fallback. The VM is always the sole discretizer of evidence — the LLM never decides what's true.

### End-to-end setup

```bash
# 1. Run the engine
cd HermesCognitionEngine
export HERMES_SECRET_KEY="$(python -c "import secrets; print(secrets.token_hex(32))")"
export HERMES_PERCEPTION_MODE=feature_stub    # ← critical: consume plugin envelopes
uvicorn src.api.server:app --host 127.0.0.1 --port 8000 &

# 2. Mint a token the plugin will use
python cli/create_token.py --subject hermes-agent --role agent --ttl 86400

# 3. Point hermes-agent at the engine
export HERMES_COGNITION_URL=http://localhost:8000
# (or write $HERMES_HOME/cognition/config.json with {"url": "...", "token": "<token>"})

# 4. Run hermes-agent normally — the plugin auto-loads via plugin.yaml
```

### What the agent sees

- **System prompt block:** `"The cognition engine tracks patterns across your conversations and builds theories about your behavior. Use query_cognition to explore what it has learned."`
- **`query_cognition` tool:** lets the agent explicitly query `/theories` and `/insights/{phenomenon}` mid-conversation.
- **Prefetched context:** top 5 theories with confidence (sigmoid of net log-odds) and evidence count, injected into the system prompt each turn.

### Why standalone

| Hermes Cognition Engine | hermes-agent |
|---|---|
| Immutable, deterministic | Mutable, conversational |
| LLM as perception only | LLM for reasoning and action |
| Theories (probabilistic beliefs) | Skills (procedures), Memories (facts) |
| What is true? | What to do? |

Complementary and orthogonal. Both run as separate processes on the same machine — DuckDB's single-writer model is fine because there's exactly one engine process. They communicate via a well-defined REST API rather than merging codebases.

---

## System Architecture

```
[ EVENT STREAM ] (Immutable, Append-Only)
       │
       ▼
[ PERCEPTION LAYER ] (LLM Compiler Pass)
  └─> Extracts theory-agnostic features (alignment_score, confidence, semantic_implication)
       │
       ▼
[ ROUTING CASCADE ] (O(1) → O(log M) → O(K))
  ├─> Tier 1: Hard Routing Index (action/scope → candidate theory IDs)
  ├─> Tier 2: Vector Shortlist (Embedding similarity on Tier 1 candidates only)
  └─> Tier 3: Epistemic VM (Deterministic computation on top K candidates)
       │
       ▼
[ DETERMINISTIC VM KERNEL ]
  ├─> Compute raw_delta (alignment × confidence × relevance)
  ├─> Apply provenance decay (0.5 ^ depth)
  ├─> Apply bounded hysteresis (resistance based on evidence mass)
  └─> Discretize to evidence_type (supporting/counter/neutral/unknown)
       │
       ▼
[ MATERIALIZED STATE ] (DuckDB Cache)
  └─> Update support/counter log-odds, sample_size, and evidence_links
       │
       ▼
[ PROJECTION LAYER ] (Human-Readable Audit)
  └─> theory_audit tool replays deterministic chain for explainability
```

---

## The 5 Non-Negotiable Invariants

These are the physical laws of the system. Violating them results in epistemic drift and un-debuggable state corruption.

### 1. Event Immutability
The `events` log is **append-only**. No updates, no deletes. It is the sole canonical ground truth.

### 2. LLM as Perception Only
The LLM extracts continuous features and semantic implications. It **never** outputs discrete evidence types (supporting/counter), assigns truth values, or references specific theories.

### 3. No Orphan Updates
No belief update may occur without a direct, traceable link to an ingested event feature.

### 4. Hysteresis Enforcement
The VM never writes to the state table without first passing the dynamic hysteresis threshold check. Micro-deltas are discarded as noise.

### 5. Total Replayability
All derived state (`working_theories`, `evidence_links`) must be **100% reproducible** by re-running the deterministic VM over the `events` log with a specific `derivation_version`.

---

## Data Schema (Minimal v0)

Only three tables are required to establish the feedback loop. All other tables (meta-models, model competition) are layered optimizations.

### `events` - The Canonical Log
```sql
CREATE TABLE events (
    event_id UUID PRIMARY KEY,
    timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    actor VARCHAR(255),
    action VARCHAR(100) NOT NULL,  -- normalized enum
    outcome VARCHAR(100),
    context JSONB,  -- raw event data
    provenance_depth INTEGER DEFAULT 0,
    derivation_version INTEGER NOT NULL
);
```

### `working_theories` - The State Table
```sql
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
```

### `evidence_links` - The Audit Log
```sql
CREATE TABLE evidence_links (
    event_id UUID REFERENCES events(event_id),
    theory_id UUID REFERENCES working_theories(theory_id),
    evidence_type VARCHAR(50) NOT NULL,  -- supporting/counter/neutral/unknown
    evidence_source VARCHAR(100),
    effective_delta FLOAT NOT NULL,
    derivation_version INTEGER NOT NULL,
    PRIMARY KEY (event_id, theory_id)
);
```

---

## The Minimal Core Loop

Before adding batching, EUP, or meta-models, this exact loop must be built, tested, and observed breaking under load.

1. **Ingest**: Validate and append a single raw event to the database
2. **Extract**: Pass the event to the LLM (or deterministic stub) to generate theory-agnostic features
3. **Embed**: Generate a vector embedding for the feature's `semantic_implication`
4. **Route**: Query the basic Tier 1 index to retrieve candidate theories (fallback to broad vector search if index is empty)
5. **Compute**: Run the single-function deterministic VM to calculate `effective_delta`
6. **Store**: Apply the delta to the theory's log-odds and append to the `evidence_links` table
7. **Observe**: Query the state to measure drift, variance, and early overfitting

---

## Operational Envelope (Hard Limits)

| Parameter | Limit | Behavior When Exceeded |
|-----------|-------|----------------------|
| Max Event Throughput | 100 events/sec | Triggers emergency batch mode |
| Max Active Theories | 10,000 | Triggers forced compression/pruning |
| Max Batch Latency | 10s | Hard cutoff for LLM perception pass |
| Index Staleness Tolerance | Tier 1: 60s, Tier 2: 10min | Fallback routing engages |

---

## Graceful Degradation

The system acknowledges that early-stage theories are not robust epistemic objects; they are clustering artifacts.

### Delayed Commitment
New theories are born with `provisional` status. They cannot trigger high-level expectations or actions until they survive:
- `sample_size >= 10`
- `confidence >= 0.6`

### Fallback Routing
If Tier 1 index is empty or misses:
- System degrades to pure Tier 2 vector search
- Accuracy sacrificed for continuity
- No signal is dropped

### Saturation Backpressure
- **Queue > 70%**: Disable Tier 2, rely on Tier 1 only, force maximum batch sizes
- **Queue > 90%**: Skip model competition scoring, update only raw log-odds

---

## Implementation Phases

### Phase 1: Minimal Viable Epistemology (Weeks 1-2)
Establish the feedback loop and observe early-stage instability.

**Success Metric**: System can ingest 100 events, extract features, route to candidates, and update log-odds without crashing.

See `PLANS/PHASE1.md` for detailed implementation plan.

### Phase 2: Control Theory & Stabilization (Weeks 3-4)
Prevent epistemic thrashing and manage compute load.

**Success Metric**: Under 50 events/sec burst, system gracefully increases batch size, maintains <5s latency, and does not oscillate core beliefs.

See `PLANS/PHASE2.md` for detailed implementation plan.

### Phase 3: Adaptive Routing & Compression (Weeks 5-6)
Scale to thousands of theories without O(N×M) collapse.

**Success Metric**: Maintain <20ms routing latency with 5,000 active theories; Tier 1 index self-corrects based on actual VM performance.

---

## Technology Stack

- **Database**: DuckDB >=1.0.0 (embedded, single-writer, file-persisted)
- **Embeddings**: OpenAI `text-embedding-3-small` or deterministic stub (no API key needed)
- **LLM for Perception**: OpenAI GPT-4o-mini (temperature=0) — optional, stub is default
- **API Layer**: FastAPI + Uvicorn (single-worker, REST + Prometheus metrics)
- **Auth**: Self-contained HMAC-SHA256 JWT (no PyJWT dependency)
- **Monitoring**: Prometheus metrics endpoint, structured logging with rotation
- **Python**: 3.11+ (tested on 3.13)

---

## Getting Started

### Prerequisites

- Python 3.11+
- DuckDB (installed automatically via `pip`)
- OpenAI API key (only if using real LLM perception; stub mode works without one)

### Installation

```bash
cd HermesCognitionEngine

# Create virtual environment
python -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env
# Edit .env — at minimum:
#   HERMES_SECRET_KEY=<generate: python -c "import secrets; print(secrets.token_hex(32))">
#   HERMES_ENV=production        # fail fast on misconfiguration
#   HERMES_PERCEPTION_MODE=stub  # standalone: no LLM, no plugin. Use feature_stub
#                                # for hermes-agent plugin (see HermesAgent Integration).
#                                # Use llm + OPENAI_API_KEY for engine-side perception.
```

See `src/config.py` for the full list of environment variables.

### Running the API Server

```bash
python -m src.api.server
# Or:
uvicorn src.api.server:app --host 0.0.0.0 --port 8000
```

The server exposes:
- `POST /events` — ingest and process events
- `GET /theories` / `GET /theories/{id}` — query theories
- `GET /theories/{id}/audit` — audit trail for a theory
- `POST /competitions` — run theory competitions
- `GET /rankings` — quality rankings
- `GET /health` — health check (no auth)
- `GET /metrics` — JSON metrics (no auth)

All endpoints except `/health` and `/metrics` require a JWT bearer token.

### Minting a Token

```bash
python cli/create_token.py --subject admin:alice --role admin
# Paste the token into Authorization: Bearer <token>
```

### Minimal Example

```python
from src.cognition_engine import CognitionEngine

# Initialize (stub perception — no OpenAI key needed)
engine = CognitionEngine(
    db_path="./data/hermes.db",
    use_stub_perception=True,
)

# Seed initial theories if none exist
if not engine.get_theories():
    engine.seed_theories()

# Ingest and process an event
result = engine.process_event({
    "action": "user_action",       # must be: user_action | system_event | observation
    "outcome": "success",
    "context": {"user_id": "123", "ip": "192.168.1.1"},
})
print(f"Processed: {result['deltas_applied']} deltas applied")

# Query theories
for t in engine.get_theories():
    print(f"  [{t['belief_scope']}] {t['statement'][:60]}")
    print(f"    support={t['support_log_odds']:.4f} samples={t['sample_size']}")

# Audit trail — trace every belief update back to its source event
audit = engine.get_audit_trail(theory_id=t["theory_id"])
for entry in audit.get("evidence_history", []):
    print(f"  {entry['evidence_type']:10s} delta={entry['effective_delta']:.4f}")

engine.close()
```

### CLI Tools

```bash
# Mint a JWT token
python cli/create_token.py --subject agent:bob --role agent

# Ingest events / run demos / inspect state
python cli/ingest_event.py --demo
python cli/ingest_event.py --action user_action --outcome success --context '{"user_id":"1"}'
python cli/ingest_event.py --show-theories
python cli/ingest_event.py --show-metrics

# Backup and restore
python tools/backup.py --backup
python tools/backup.py --verify ./backups/hermes_backup_TIMESTAMP.db
python tools/backup.py --restore ./backups/hermes_backup_TIMESTAMP.db --db ./data/hermes.db
```

---

## Production Deployment

See **[`PRODUCTION.md`](PRODUCTION.md)** for the full guide. Summary:

1. **Configure**: `cp .env.example .env`, set `HERMES_ENV=production` + a random `HERMES_SECRET_KEY`
2. **systemd**: install `deploy/systemd/hermes-cognition.service` (hardened: NoNewPrivileges, ProtectSystem=strict, MemoryMax=2G)
3. **TLS proxy** (optional, for remote access):
   ```bash
   sudo bash deploy/setup_nginx.sh    # interactive: real domain (Let's Encrypt) or self-signed
   ```
   Or skip nginx entirely — bind to `127.0.0.1` for local-only access:
   ```bash
   # .env
   HERMES_API_HOST=127.0.0.1
   ```
4. **Backups**: `python tools/backup.py --backup` (cron-friendly; stop engine before restore)

**Single-writer constraint**: DuckDB does not support concurrent writers. Never run `uvicorn --workers > 1`. The system is designed for single-process, single-machine deployment.

---

## Contributing

This is a research system with strict architectural constraints. Before contributing:

1. Review the 5 Non-Negotiable Invariants
2. Ensure your changes maintain determinism and replayability
3. Never introduce LLM calls outside the perception layer
4. All state mutations must be traceable to events

Review the invariants and architecture docs above before opening a PR.

---

## License

Functional Source License, Version 1.1, MIT Future License (FSL-1.1-MIT). See `LICENSE.md` for details.

---

## Contact & Support

- **Issues**: GitHub Issues
- **Architecture Questions**: Open a discussion with `[ARCH]` prefix
- **Integration Help**: See the [HermesAgent Integration](#hermesagent-integration) section above

---

## Acknowledgments

This system is inspired by:
- Control theory and feedback systems
- Bayesian epistemology
- Streaming data architectures
- The need for explainable, auditable AI reasoning

The repo scaffold (directory layout, CI templates, license file) was adapted from [OB1 (Open Brain)](https://github.com/NateBJones-Projects/OB1) by Nate B. Jones, used under FSL-1.1-MIT. The cognition engine code is original to this project.