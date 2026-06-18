# CLAUDE.md — Hermes Cognition Engine

AI coding assistant instructions for the Hermes Cognition Engine repository.

## What This Repo Is

Hermes Cognition Engine — a 5-phase AI cognition system. DuckDB-backed, FastAPI REST API.

**What it does:** Ingests events (user_action, system_event, observation), extracts features via LLM or deterministic stub, routes events to theory candidates via Tier 1 index, computes belief deltas via a deterministic VM, applies updates to working theories, and supports competition/forking/mutation of theories.

**License:** FSL-1.1-MIT (see LICENSE.md). Repo scaffold adapted from [OB1 (Open Brain)](https://github.com/NateBJones-Projects/OB1) by Nate B. Jones.

## Repo Structure

```
src/                  — Core source code
  api/                — FastAPI REST server, schemas, auth
  cognition_engine.py — Main orchestrator class
  config.py           — Configuration management (env vars)
  circuit_breaker.py  — Circuit breaker for LLM calls
  embedding/          — Embedding generator (OpenAI + deterministic stub)
  ingestion/          — Event validator + ingestor (append-only DuckDB)
  perception/         — LLM perceiver + deterministic stub + feature-preserving stub + envelope validation + LRU cache
  vm/                 — Deterministic VM (compute_effective_delta, state updater)
  routing/            — Tier 1 index + manager (Phase 3: feedback + decay)
  control/            — Phase 2: batch scheduler, backpressure, degradation
  stabilization/      — Oscillation detector + theory cooler
  lifecycle/          — Garbage collector (retire stale theories)
  versioning/         — Theory fork + comparison
  competition/        — Competition manager
  mutation/           — Mutation strategies
  prediction/         — Predictor + validation
  quality/            — Quality ranker
  meta/               — Meta-learner (insights, templates)
  index/              — Index feedback, decay, statistics
  monitoring/         — Health checker + Prometheus metrics
  observability/      — Audit trail + system metrics
  security/           — JWT auth + rate limiter
  log_config.py       — Structured logging
  migrations.py       — Schema migration manager
migrations/           — SQL migration files (NNNN_description.sql)
tests/                — 506 tests across 25 test files
cli/                  — CLI tools (create_token, ingest_event)
tools/                — Backup/restore CLI tools
deploy/               — Deployment configs (systemd, nginx)
dashboards/           — Backpressure monitoring dashboard
demos/                — Phase demos
PLANS/                — Phase implementation plans
docs/                 — Documentation
```

## Key Production Rules

1. **DuckDB is single-writer only.** All write operations go through `CognitionEngine._write_lock`. Never use `uvicorn --workers > 1`.
2. **Event validator strictly enforces:** action must be exactly `user_action`, `system_event`, or `observation`. No other values.
3. **tempfile.NamedTemporaryFile creates a 0-byte file.** Must `os.unlink()` before DuckDB uses the path, or get "not a valid DuckDB database file".
4. **Auth role from JWT payload** (`role` claim), not from identity string. The `AuthManager.verify_token()` returns the full payload dict.
5. **Embeddings are stored** in `event_embeddings` table after generation — not discarded.
6. **Perception features are persisted** in the append-only `event_features` table BEFORE the VM applies belief deltas. Replay reads from this table — it never re-calls the LLM. `feature_hash` (SHA-256 of canonical feature JSON) provides integrity checking.
7. **The VM is the only component that discretizes evidence.** Perception (stub or LLM) produces continuous, theory-agnostic features (`alignment_score`, `confidence`, `semantic_implication`). It must never emit `evidence_type`, `supporting`/`counter` counts, or `theory_id`. `_validate_and_clamp()` in `LLMPerceiver` constructs a fresh dict with only allowed keys to enforce this.
8. **All API endpoints require JWT auth** except `/health` and `/metrics`.
9. **Secret key must not be default** — `create_app()` raises `RuntimeError` if secret is "change-me-in-production".
10. **`config.validate()` raises `ValueError`** on misconfiguration. At import time, production (`HERMES_ENV=production`) re-raises (fatal); dev/test downgrades to a warning so default values don't block local workflows. `HERMES_PERCEPTION_MODE` is validated against the allowed set (`stub`, `feature_stub`, `llm`, or empty for auto) — typos are rejected, not silently accepted.
11. **LLM perception runs outside the write lock.** `process_event()` calls `_perceive()` (which may invoke the LLM with a 30s timeout) BEFORE acquiring `self._write_lock` and the DuckDB transaction. The lock only covers the transactional write path (ingest → store_features → VM delta → commit).
12. **First feature extraction wins.** `event_features` uses `INSERT ... ON CONFLICT (event_id) DO NOTHING` — reprocessing an event does NOT overwrite the original extraction. Replay is deterministic even if the LLM returns different output on a second pass.

## How to Run

```bash
pip install -r requirements.txt

# Set required env vars
export HERMES_SECRET_KEY="your-secret-key"
export HERMES_DB_PATH="./data/hermes.db"
export HERMES_USE_STUB_PERCEPTION=true
# Optional: choose perception mode (see Perception Modes below)
# export HERMES_PERCEPTION_MODE=feature_stub

# Run tests (506 tests)
python -m pytest tests/ -v --timeout=30

# Run API server
python -m src.api.server --host 0.0.0.0 --port 8000
# Or:
uvicorn src.api.server:app --host 0.0.0.0 --port 8000
```

## Configuration

All config via env vars (or `.env` file). See `src/config.py` for full list:

| Variable | Default | Purpose |
|----------|---------|---------|
| `HERMES_SECRET_KEY` | `change-me-in-production` | JWT signing key (REQUIRED in prod) |
| `HERMES_ENV` | (unset) | Set to `production` to fail fast on misconfig; dev/test warns |
| `HERMES_DB_PATH` | `./data/hermes.db` | DuckDB file path |
| `HERMES_USE_STUB_PERCEPTION` | `true` | Use deterministic stub instead of LLM (legacy; superseded by `HERMES_PERCEPTION_MODE`) |
| `HERMES_PERCEPTION_MODE` | (unset → auto) | Perception mode: `stub`, `feature_stub`, or `llm` (see below) |
| `HERMES_CORS_ORIGINS` | `http://localhost:3000,...` | CORS allowed origins |
| `HERMES_LOG_LEVEL` | `INFO` | Logging level |
| `OPENAI_API_KEY` | None | Required if `HERMES_PERCEPTION_MODE=llm` (or `HERMES_USE_STUB_PERCEPTION=false`) |

## Perception Modes

The engine extracts features from each event before the VM applies belief deltas. Three modes are supported, selected via `HERMES_PERCEPTION_MODE` (or the `perception_mode` arg to `CognitionEngine`). When unset, the mode auto-resolves from `use_stub_perception` for backward compatibility — `True` → `stub`, `False` → `llm` (with fallback to `stub` if no `OPENAI_API_KEY`).

| Mode | Behavior | LLM call? |
|------|----------|-----------|
| `stub` | Always returns neutral deterministic stub features (alignment 0.0, confidence 0.3). Existing 459 tests run in this mode. | Never |
| `feature_stub` | If the event carries a validated `_hermes_perception` envelope in `event.context`, use those features. Otherwise fall back to neutral stub. | Never |
| `llm` | Envelope-first (same as `feature_stub`). If no valid envelope, call the engine-side `LLMPerceiver` (temperature 0, structured JSON). | Only when no valid envelope |

**The `_hermes_perception` envelope** is a reserved internal field that lets upstream producers (e.g. the hermes-agent plugin) hand the engine pre-extracted perception features without the engine re-running an LLM. Validated strictly by `src/perception/validate_perception_envelope()`:

- `alignment_score` ∈ [-1.0, 1.0]
- `confidence` ∈ [0.0, 1.0]
- `semantic_implication` non-empty string, ≤ 1000 chars
- `perception_version` must be a known version (currently `{1}`)
- `perception_source` non-empty string

On rejection: neutral stub fallback + warning log. No belief update from invalid envelopes.

**Replayability:** features are persisted to the append-only `event_features` table (migration `0004`) BEFORE the VM applies deltas. `CognitionEngine.get_stored_features(event_id)` reads them back without calling any LLM. `feature_hash` (SHA-256 of canonical feature JSON) provides integrity checking.
