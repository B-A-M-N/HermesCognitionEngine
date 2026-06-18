"""FastAPI server for the Hermes Cognition Engine.

Production-ready with Prometheus metrics, CORS, security headers,
request timeouts, input validation, and structured error responses.

Usage:
    uvicorn src.api.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from src.api.schemas import (
    AuditResponse,
    CompetitionCreate,
    CompetitionResponse,
    CompetitionResult,
    EventCreate,
    EventResponse,
    HealthResponse,
    RankingEntry,
    RankingResponse,
    TheoryDetailResponse,
    TheoryResponse,
)
from src.config import config
from src.log_config import get_logger
from src.monitoring.health import HealthChecker
from src.monitoring.metrics import MetricsCollector as APIMetrics
from src.security.auth import AuthManager, ROLE_PERMISSIONS
from src.security.rate_limiter import RateLimiter

logger = get_logger(__name__)

# Application state
engine = None
health_checker: HealthChecker
api_metrics: APIMetrics
auth: AuthManager
rate_limiter: RateLimiter


def create_app(
    db_path: str | None = None,
    secret_key: str | None = None,
    existing_engine=None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        db_path: Path to DuckDB database. Defaults to config.db_path.
        secret_key: JWT signing key. Defaults to config.api_secret_key.
        existing_engine: Pre-configured CognitionEngine (for testing/production).
    """
    global engine, health_checker, api_metrics, auth, rate_limiter

    from src.cognition_engine import CognitionEngine
    from src.log_config import setup_logging

    # Configure structured logging (file + rotation) before any other work.
    # Idempotent — safe to call from multiple entrypoints.
    setup_logging()

    _db_path = db_path or config.db_path
    _secret = secret_key or config.api_secret_key

    _is_prod = os.environ.get("HERMES_ENV", "").lower() == "production"
    app = FastAPI(
        title="Hermes Cognition Engine",
        version="0.5.0",
        description="REST API for the Hermes Cognition Engine (All 5 Phases)",
        docs_url=None if _is_prod else "/docs",
        redoc_url=None if _is_prod else "/redoc",
    )

    # Initialise shared components
    engine = existing_engine or CognitionEngine(
        db_path=_db_path,
        use_stub_perception=config.use_stub_perception,
        max_queue_size=config.worker_max_queue_size,
        worker_poll_interval=config.worker_poll_interval,
    )
    health_checker = HealthChecker(engine)
    api_metrics = APIMetrics()
    auth = AuthManager(secret_key=_secret, token_ttl=3600)
    rate_limiter = RateLimiter(
        default_limit=config.api_rate_limit,
        default_window=config.api_rate_window,
        persist_path=os.path.join(os.path.dirname(_db_path), "rate_limiter.json"),
    )

    # Secret validation is handled by AuthManager.__init__ above.

    # ── Lifespan: startup + shutdown ──────────────────────────────────

    # Seed theories eagerly (not inside lifespan, because TestClient
    # doesn't trigger it by default)
    if not engine.get_theories():
        engine.seed_theories()

    # Start the worker eagerly for the same reason — TestClient doesn't
    # trigger lifespan.  start_worker() is idempotent.
    engine.start_worker()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        logger.info("Shutdown signal received, cleaning up...")
        rate_limiter.save_state()
        engine.stop_worker()
        engine.close()

    app.router.lifespan_context = lifespan

    # ── Middleware stack ───────────────────────────────────────────────

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins_list(),
        allow_credentials=config.cors_allow_credentials,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-Id", "X-Process-Time"],
    )

    # Security headers + request timing
    @app.middleware("http")
    async def security_middleware(request: Request, call_next):
        start = time.time()

        # Request size limit — check Content-Length header before reading body.
        # This avoids consuming the body stream (which causes deadlocks when
        # reconstructing the ASGI request). FastAPI/Pydantic will enforce
        # field-level limits on the parsed body; this is the coarse pre-check.
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > config.api_max_request_size:
            return JSONResponse(
                status_code=413,
                content={"detail": "Request body too large"},
            )

        response = await call_next(request)

        # Add security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["X-Process-Time"] = f"{time.time() - start:.4f}"

        return response

    # Metrics + rate limiting
    @app.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        start = time.time()
        response = await call_next(request)
        latency_ms = (time.time() - start) * 1000
        api_metrics.record_request(
            endpoint=f"{request.method} {request.url.path}",
            latency_ms=latency_ms,
            status_code=response.status_code,
        )
        return response

    # ── Auth dependency ───────────────────────────────────────────────

    def get_current_user(request: Request) -> dict:
        """Extract and verify JWT from Authorization header.

        Localhost bypass: ONLY applies to direct connections (no proxy)
        and only when HERMES_ALLOW_LOCALHOST_BYPASS=true.
        If X-Forwarded-For is present, the request came through a reverse
        proxy and must authenticate with a real JWT token. This prevents
        the bypass from negating auth when nginx runs on the same host.
        """
        # Direct localhost bypass — only when explicitly enabled and no proxy headers
        has_proxy_headers = (
            request.headers.get("X-Forwarded-For")
            or request.headers.get("X-Real-IP")
            or request.headers.get("X-Forwarded-Proto")
        )
        if not has_proxy_headers and config.allow_localhost_bypass:
            client_host = request.client.host if request.client else ""
            if client_host in ("127.0.0.1", "::1"):
                return {"sub": "localhost", "role": "system"}

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing bearer token")
        token = auth_header[7:]
        try:
            return auth.verify_token(token)
        except ValueError as e:
            raise HTTPException(status_code=401, detail=str(e))

    def require_permission(user: dict, permission: str) -> None:
        """Raise 403 if user lacks the required permission."""
        role = user.get("role", "agent")
        allowed = ROLE_PERMISSIONS.get(role, set())
        if permission not in allowed:
            raise HTTPException(status_code=403, detail=f"Missing permission: {permission}")

    # ── Endpoints ─────────────────────────────────────────────────────

    @app.post("/events", response_model=EventResponse, status_code=201)
    def ingest_event(
        payload: EventCreate,
        user: dict = Depends(get_current_user),
        async_mode: bool = Query(False, description="Queue for async processing (returns 202)"),
    ) -> Any:
        """Ingest a new event and process it through the cognition pipeline."""
        require_permission(user, "ingest")
        if not rate_limiter.is_allowed(user.get("sub", "default")):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

        event_data: dict[str, Any] = {
            "action": payload.action,
            "outcome": payload.outcome,
            "context": payload.context,
            "actor": payload.actor,
            "scope": payload.scope,
            "provenance_depth": payload.provenance_depth,
        }
        if payload.timestamp:
            event_data["timestamp"] = payload.timestamp.isoformat()

        if async_mode:
            import uuid as _uuid
            event_id = str(_uuid.uuid4())
            event_data["event_id"] = event_id
            queued = engine.submit_event(event_data)
            if not queued:
                raise HTTPException(status_code=503, detail="Queue full — event dropped")
            api_metrics.record_event_ingestion()
            return JSONResponse(
                status_code=202,
                content={"event_id": event_id, "status": "queued"},
            )

        try:
            result = engine.process_event(event_data)
        except Exception as exc:
            logger.exception("Event processing failed")
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        api_metrics.record_event_ingestion()
        api_metrics.record_theory_update()

        return EventResponse(
            event_id=result["event_id"],
            candidates_found=result["candidates_found"],
            deltas_applied=result["deltas_applied"],
            results=result["results"],
        )

    @app.get("/events/{event_id}/result")
    def get_event_result(
        event_id: str,
        user: dict = Depends(get_current_user),
    ) -> dict:
        """Poll for the result of an asynchronously submitted event."""
        require_permission(user, "query")
        result = engine.peek_result(event_id)
        if result is None:
            return {"event_id": event_id, "status": "pending"}
        return {"event_id": event_id, "status": "completed", "result": result}

    @app.get("/theories", response_model=list[TheoryResponse])
    def list_theories(
        scope: Optional[str] = Query(None, description="Filter by belief scope"),
        user: dict = Depends(get_current_user),
    ) -> list[TheoryResponse]:
        """List all current theories, optionally filtered by scope."""
        require_permission(user, "query")
        theories = engine.get_theories()
        if scope:
            theories = [t for t in theories if t.get("belief_scope") == scope]
        return [TheoryResponse(**t) for t in theories]

    @app.get("/theory/{theory_id}", response_model=TheoryDetailResponse)
    def get_theory(
        theory_id: str,
        user: dict = Depends(get_current_user),
    ) -> TheoryDetailResponse:
        """Get detailed information about a single theory."""
        require_permission(user, "query")
        theory = engine.get_theory(theory_id)
        if theory is None:
            raise HTTPException(status_code=404, detail=f"Theory {theory_id} not found")
        return TheoryDetailResponse(**theory)

    @app.get("/theory/{theory_id}/audit", response_model=AuditResponse)
    def get_audit_trail(
        theory_id: str,
        user: dict = Depends(get_current_user),
    ) -> AuditResponse:
        """Get the full audit trail for a theory."""
        require_permission(user, "query")
        theory = engine.get_theory(theory_id)
        if theory is None:
            raise HTTPException(status_code=404, detail=f"Theory {theory_id} not found")
        trail = engine.get_audit_trail(theory_id)
        return AuditResponse(**trail)

    # ── Phase 4: Competition & Ranking Endpoints ───────────────────────

    @app.post("/competitions", response_model=CompetitionResponse, status_code=201)
    def start_competition(
        payload: CompetitionCreate,
        user: dict = Depends(get_current_user),
    ) -> CompetitionResponse:
        """Start a competition between theories for a phenomenon."""
        require_permission(user, "competition")
        if not rate_limiter.is_allowed(user.get("sub", "default")):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

        # Validate theory IDs exist
        for tid in payload.theory_ids:
            if engine.get_theory(tid) is None:
                raise HTTPException(status_code=404, detail=f"Theory {tid} not found")

        comp_id = engine.start_competition(payload.phenomenon, payload.theory_ids)

        # Process competition rounds — give each theory the same evidence
        # and compare how well each one predicts the outcome
        for round_idx in range(payload.rounds):
            for tid in payload.theory_ids:
                theory = engine.get_theory(tid)
                if theory is None:
                    continue
                # Generate a theory-specific prediction event
                event_data = {
                    "action": "observation",
                    "outcome": "success" if round_idx % 2 == 0 else "failure",
                    "context": {
                        "competition": comp_id,
                        "theory_id": tid,
                        "round": round_idx,
                    },
                    "scope": theory.get("belief_scope", ""),
                }
                try:
                    engine.process_event(event_data, candidate_theories=payload.theory_ids)
                except Exception:
                    logger.exception("Competition round failed for theory %s", tid[:8])

        results = engine.end_competition(comp_id)

        # Build standings from competition results
        standings = []
        for tid in payload.theory_ids:
            theory = engine.get_theory(tid)
            if theory:
                standings.append({
                    "theory_id": tid,
                    "support_log_odds": theory.get("support_log_odds", 0),
                    "counter_log_odds": theory.get("counter_log_odds", 0),
                    "sample_size": theory.get("sample_size", 0),
                })

        return CompetitionResponse(
            competition_id=comp_id,
            theories=[
                CompetitionResult(
                    theory_id=s["theory_id"],
                    final_support_log_odds=s.get("support_log_odds", 0),
                    final_counter_log_odds=s.get("counter_log_odds", 0),
                    sample_size=s.get("sample_size", 0),
                    rounds_processed=payload.rounds,
                )
                for s in results.get("standings", [])
            ],
            rounds=payload.rounds,
        )

    @app.get("/rankings", response_model=RankingResponse)
    def get_rankings(
        phenomenon: Optional[str] = Query(None, description="Filter by phenomenon"),
        user: dict = Depends(get_current_user),
    ) -> RankingResponse:
        """Get quality rankings for all theories."""
        require_permission(user, "query")
        rankings = engine.get_quality_rankings()
        if phenomenon:
            rankings = [r for r in rankings if phenomenon.lower() in r.get("statement", "").lower()]

        return RankingResponse(
            rankings=[
                RankingEntry(
                    theory_id=r["theory_id"],
                    statement=r["statement"],
                    support_log_odds=r.get("support_log_odds", 0),
                    counter_log_odds=r.get("counter_log_odds", 0),
                    sample_size=r.get("sample_size", 0),
                    quality_score=r.get("quality_score", 0.5),
                    rank=idx + 1,
                )
                for idx, r in enumerate(rankings)
            ],
            total_theories=len(rankings),
        )

    @app.post("/theories/{theory_id}/mutate", status_code=201)
    def mutate_theory(
        theory_id: str,
        mutation_type: str = "scope_expansion",
        user: dict = Depends(get_current_user),
    ) -> dict:
        """Apply a mutation to a theory. Returns new theory_id."""
        require_permission(user, "admin")
        try:
            child_id = engine.mutate_theory(theory_id, mutation_type)
            return {"child_id": child_id, "parent_id": theory_id, "mutation_type": mutation_type}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/theories/{theory_id}/compare/{other_id}")
    def compare_theories(
        theory_id: str,
        other_id: str,
        user: dict = Depends(get_current_user),
    ) -> dict:
        """Compare two theory versions."""
        require_permission(user, "query")
        return engine.compare_theories(theory_id, other_id)

    @app.get("/insights/{phenomenon}")
    def get_meta_insights(
        phenomenon: str,
        user: dict = Depends(get_current_user),
    ) -> dict:
        """Get meta-insights for a phenomenon."""
        require_permission(user, "query")
        return engine.get_meta_insights(phenomenon)

    # ── Phase 5: Health & Metrics ─────────────────────────────────────

    @app.get("/health", response_model=HealthResponse)
    def health_check() -> HealthResponse:
        """Health check endpoint for load balancers and orchestrators."""
        result = health_checker.check_all()
        return HealthResponse(**result)

    @app.get("/metrics")
    def get_metrics() -> dict:
        """JSON metrics endpoint."""
        return api_metrics.get_metrics()

    @app.get("/metrics/prometheus", response_class=PlainTextResponse)
    def get_prometheus_metrics() -> str:
        """Prometheus-text format metrics endpoint for scraping."""
        metrics = api_metrics.get_metrics()
        lines = []

        # Uptime
        lines.append(f"hermes_uptime_seconds {metrics['uptime_seconds']}")

        # Domain counters
        lines.append(f"hermes_events_ingested_total {metrics['events_ingested']}")
        lines.append(f"hermes_theory_updates_total {metrics['theory_updates']}")

        # Per-endpoint metrics
        for endpoint, data in metrics.get("requests", {}).items():
            safe_name = endpoint.replace(" ", "_").replace("/", "_").lower()
            lines.append(f'hermes_http_requests_total{{endpoint="{endpoint}"}} {data["count"]}')
            lines.append(f'hermes_http_request_duration_avg_ms{{endpoint="{endpoint}"}} {data.get("avg_latency_ms", 0)}')
            lines.append(f'hermes_http_request_duration_p95_ms{{endpoint="{endpoint}"}} {data.get("p95_latency_ms", 0)}')
            lines.append(f'hermes_http_request_duration_p99_ms{{endpoint="{endpoint}"}} {data.get("p99_latency_ms", 0)}')
            for status, count in data.get("status_codes", {}).items():
                lines.append(f'hermes_http_responses_total{{endpoint="{endpoint}",status="{status}"}} {count}')

        # System metrics from engine health
        if engine:
            try:
                control = engine.get_control_status()
                lines.append(f"hermes_eup {control.get('eup', 0)}")
                lines.append(f"hermes_queue_depth {control.get('queue_depth', 0)}")
                lines.append(f"hermes_index_size {control.get('index_size', 0)}")
                lines.append(f"hermes_routing_efficiency {control.get('routing_efficiency', 0)}")
                lines.append(f"hermes_quality_rankings {control.get('quality_rankings_count', 0)}")
            except Exception:
                pass

        return "\n".join(lines) + "\n"

    @app.get("/status")
    def get_status(user: dict = Depends(get_current_user)) -> dict:
        """Full system status including all phases."""
        require_permission(user, "query")
        return engine.get_control_status()

    return app


# Module-level app for `uvicorn src.api.server:app`.
# Uses config values — requires HERMES_SECRET_KEY to be set in production.
import os as _os
try:
    app = create_app()
except Exception:
    # Startup without valid config — app is None, uvicorn will fail with context
    app = None  # type: ignore[assignment]
