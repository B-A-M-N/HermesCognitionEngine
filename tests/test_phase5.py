"""Tests for Phase 5: Production Hardening & Observability.

Covers:
- API server endpoints (status codes, response shapes)
- JWT authentication (token create / verify / permissions)
- Rate limiting (fixed-window counter)
- Health checks (database + queue)
- API metrics collection
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_db():
    """Create a temporary database path."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    os.unlink(path)
    yield path
    if os.path.exists(path):
        os.unlink(path)


# ===========================================================================
# 1. Authentication tests
# ===========================================================================

class TestAuthManager:
    """Tests for the JWT authentication manager (src.security.auth)."""

    def test_create_token_returns_string(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="test-secret")
        token = mgr.create_token("agent:alice")
        assert isinstance(token, str)
        assert len(token) > 0

    def test_create_token_has_three_parts(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="test")
        token = mgr.create_token("test")
        parts = token.split(".")
        assert len(parts) == 3

    def test_verify_token_returns_claims(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="s3cret")
        token = mgr.create_token("agent:bob", role="agent")
        claims = mgr.verify_token(token)
        assert claims["sub"] == "agent:bob"
        assert claims["role"] == "agent"

    def test_verify_token_with_wrong_secret_fails(self):
        from src.security.auth import AuthManager
        mgr1 = AuthManager(secret_key="secret-a")
        mgr2 = AuthManager(secret_key="secret-b")
        token = mgr1.create_token("test")
        with pytest.raises(ValueError):
            mgr2.verify_token(token)

    def test_verify_expired_token_fails(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="s", token_ttl=-1)
        token = mgr.create_token("test")
        with pytest.raises(ValueError, match="expired"):
            mgr.verify_token(token)

    def test_verify_malformed_token_fails(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="s")
        with pytest.raises(ValueError):
            mgr.verify_token("not-a-valid-token")

    def test_check_permission_agent_can_ingest(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="test-secret")
        assert mgr.check_permission("agent:alice", "ingest") is True

    def test_check_permission_agent_can_query(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="test-secret")
        assert mgr.check_permission("agent:alice", "query") is True

    def test_check_permission_agent_cannot_admin(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="test-secret")
        assert mgr.check_permission("agent:alice", "admin") is False

    def test_check_permission_admin_has_all(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="test-secret")
        identity = "admin:root"
        assert mgr.check_permission(identity, "ingest") is True
        assert mgr.check_permission(identity, "query") is True
        assert mgr.check_permission(identity, "admin") is True
        assert mgr.check_permission(identity, "competition") is True
        assert mgr.check_permission(identity, "system") is True

    def test_check_permission_system_has_all(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="test-secret")
        identity = "system:scheduler"
        assert mgr.check_permission(identity, "system") is True
        assert mgr.check_permission(identity, "admin") is True

    def test_token_identity_with_custom_role(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="k")
        token = mgr.create_token("user:x", role="admin")
        claims = mgr.verify_token(token)
        assert claims["role"] == "admin"


# ===========================================================================
# 2. Rate limiter tests
# ===========================================================================

class TestRateLimiter:
    """Tests for the fixed-window rate limiter (src.security.rate_limiter)."""

    def test_first_request_always_allowed(self):
        from src.security.rate_limiter import RateLimiter
        rl = RateLimiter(default_limit=5, default_window=60)
        assert rl.is_allowed("client-1") is True

    def test_within_limit_allowed(self):
        from src.security.rate_limiter import RateLimiter
        rl = RateLimiter(default_limit=3, default_window=60)
        assert rl.is_allowed("c1") is True
        assert rl.is_allowed("c1") is True
        assert rl.is_allowed("c1") is True

    def test_over_limit_blocked(self):
        from src.security.rate_limiter import RateLimiter
        rl = RateLimiter(default_limit=2, default_window=60)
        assert rl.is_allowed("c1") is True
        assert rl.is_allowed("c1") is True
        assert rl.is_allowed("c1") is False

    def test_separate_clients_independent(self):
        from src.security.rate_limiter import RateLimiter
        rl = RateLimiter(default_limit=1, default_window=60)
        assert rl.is_allowed("c1") is True
        assert rl.is_allowed("c1") is False  # c1 exhausted
        assert rl.is_allowed("c2") is True    # c2 has own window

    def test_get_remaining_initial(self):
        from src.security.rate_limiter import RateLimiter
        rl = RateLimiter(default_limit=10, default_window=60)
        assert rl.get_remaining("c1") == 10

    def test_get_remaining_decreases(self):
        from src.security.rate_limiter import RateLimiter
        rl = RateLimiter(default_limit=5, default_window=60)
        rl.is_allowed("c1")
        rl.is_allowed("c1")
        assert rl.get_remaining("c1") == 3

    def test_get_remaining_zero_when_exhausted(self):
        from src.security.rate_limiter import RateLimiter
        rl = RateLimiter(default_limit=1, default_window=60)
        rl.is_allowed("c1")
        assert rl.get_remaining("c1") == 0

    def test_reset_restores_quota(self):
        from src.security.rate_limiter import RateLimiter
        rl = RateLimiter(default_limit=1, default_window=60)
        rl.is_allowed("c1")
        assert rl.is_allowed("c1") is False
        rl.reset("c1")
        assert rl.is_allowed("c1") is True

    def test_reset_all_clears_state(self):
        from src.security.rate_limiter import RateLimiter
        rl = RateLimiter(default_limit=1, default_window=60)
        rl.is_allowed("c1")
        rl.is_allowed("c2")
        rl.reset_all()
        assert rl.is_allowed("c1") is True
        assert rl.is_allowed("c2") is True

    def test_custom_limit_and_window(self):
        from src.security.rate_limiter import RateLimiter
        rl = RateLimiter()
        assert rl.is_allowed("c1", limit=1, window=60) is True
        assert rl.is_allowed("c1", limit=1, window=60) is False


# ===========================================================================
# 3. Health checker tests
# ===========================================================================

class TestHealthChecker:
    """Tests for the health check system (src.monitoring.health)."""

    def test_check_all_with_no_engine(self):
        from src.monitoring.health import HealthChecker
        hc = HealthChecker(engine=None)
        result = hc.check_all()
        assert result["status"] == "unhealthy"
        assert result["database"] is False
        assert result["queue"] is False

    def test_check_database_returns_false_when_no_engine(self):
        from src.monitoring.health import HealthChecker
        hc = HealthChecker(engine=None)
        assert hc.check_database() is False

    def test_check_queue_returns_false_when_no_engine(self):
        from src.monitoring.health import HealthChecker
        hc = HealthChecker(engine=None)
        assert hc.check_queue() is False

    def test_check_database_with_mock_engine(self):
        from src.monitoring.health import HealthChecker
        mock_conn = MagicMock()
        mock_conn.execute.return_value.fetchone.return_value = (1,)
        mock_engine = MagicMock()
        mock_engine.ingestor._conn = mock_conn
        hc = HealthChecker(engine=mock_engine)
        assert hc.check_database() is True

    def test_check_database_returns_false_on_exception(self):
        from src.monitoring.health import HealthChecker
        mock_engine = MagicMock()
        mock_engine.ingestor._conn.execute.side_effect = Exception("DB error")
        hc = HealthChecker(engine=mock_engine)
        assert hc.check_database() is False

    def test_check_queue_with_mock_engine(self):
        from src.monitoring.health import HealthChecker
        hc = HealthChecker(engine=MagicMock())
        assert hc.check_queue() is True

    def test_check_all_healthy(self):
        from src.monitoring.health import HealthChecker
        mock_conn = MagicMock()
        mock_conn.execute.return_value.fetchone.return_value = (1,)
        mock_engine = MagicMock()
        mock_engine.ingestor._conn = mock_conn
        hc = HealthChecker(engine=mock_engine)
        result = hc.check_all()
        assert result["status"] == "healthy"
        assert result["database"] is True
        assert result["queue"] is True

    def test_check_all_degraded(self):
        from src.monitoring.health import HealthChecker
        mock_engine = MagicMock()
        mock_engine.ingestor._conn.execute.side_effect = Exception("DB down")
        hc = HealthChecker(engine=mock_engine)
        result = hc.check_all()
        assert result["status"] == "degraded"
        assert result["database"] is False
        assert result["queue"] is True

    def test_health_response_includes_version(self):
        from src.monitoring.health import HealthChecker
        hc = HealthChecker(engine=MagicMock())
        result = hc.check_all()
        assert "version" in result
        assert result["version"] == "0.5.0"

    def test_health_response_includes_uptime(self):
        from src.monitoring.health import HealthChecker
        import time
        hc = HealthChecker(engine=MagicMock())
        result = hc.check_all()
        assert "uptime_seconds" in result
        assert result["uptime_seconds"] >= 0


# ===========================================================================
# 4. Metrics collector tests
# ===========================================================================

class TestMetricsCollector:
    """Tests for the API-level metrics collector (src.monitoring.metrics)."""

    def test_empty_metrics(self):
        from src.monitoring.metrics import MetricsCollector
        mc = MetricsCollector()
        data = mc.get_metrics()
        assert data["events_ingested"] == 0
        assert data["theory_updates"] == 0
        assert data["requests"] == {}

    def test_record_event_ingestion(self):
        from src.monitoring.metrics import MetricsCollector
        mc = MetricsCollector()
        mc.record_event_ingestion()
        mc.record_event_ingestion()
        assert mc.get_metrics()["events_ingested"] == 2

    def test_record_theory_update(self):
        from src.monitoring.metrics import MetricsCollector
        mc = MetricsCollector()
        mc.record_theory_update()
        assert mc.get_metrics()["theory_updates"] == 1

    def test_record_request(self):
        from src.monitoring.metrics import MetricsCollector
        mc = MetricsCollector()
        mc.record_request("POST /events", 15.5, 201)
        mc.record_request("POST /events", 20.3, 201)
        mc.record_request("GET /theories", 5.1, 200)

        data = mc.get_metrics()
        assert data["requests"]["POST /events"]["count"] == 2
        assert data["requests"]["GET /theories"]["count"] == 1
        assert data["requests"]["POST /events"]["status_codes"][201] == 2

    def test_avg_latency(self):
        from src.monitoring.metrics import MetricsCollector
        mc = MetricsCollector()
        mc.record_request("GET /test", 10.0, 200)
        mc.record_request("GET /test", 20.0, 200)
        data = mc.get_metrics()
        assert data["requests"]["GET /test"]["avg_latency_ms"] == 15.0

    def test_reset_clears_all(self):
        from src.monitoring.metrics import MetricsCollector
        mc = MetricsCollector()
        mc.record_event_ingestion()
        mc.record_theory_update()
        mc.record_request("/test", 1.0, 200)
        mc.reset()
        data = mc.get_metrics()
        assert data["events_ingested"] == 0
        assert data["theory_updates"] == 0
        assert data["requests"] == {}


# ===========================================================================
# 5. API server tests
# ===========================================================================

class TestAPIServer:
    """Tests for the FastAPI server (src.api.server)."""

    @pytest.fixture(autouse=True)
    def setup(self, temp_db):
        """Create a test client with a temporary database."""
        from src.api.server import create_app
        from src.security.auth import AuthManager
        self._secret = "test-secret"
        self._auth = AuthManager(secret_key=self._secret)
        self._token = self._auth.create_token("admin:test", role="admin")
        self.headers = {"Authorization": f"Bearer {self._token}"}
        self.app = create_app(db_path=temp_db, secret_key=self._secret)
        from fastapi.testclient import TestClient
        self.client = TestClient(self.app)
        self.client.headers.update(self.headers)

    def test_health_endpoint_returns_200(self):
        response = self.client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "database" in data
        assert "queue" in data

    def test_health_status_is_healthy(self):
        response = self.client.get("/health")
        data = response.json()
        assert data["status"] == "healthy"

    def test_get_theories_returns_200(self):
        response = self.client.get("/theories", headers=self.headers)
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_get_theories_has_seeded_data(self):
        response = self.client.get("/theories", headers=self.headers)
        data = response.json()
        assert len(data) > 0
        assert "theory_id" in data[0]

    def test_get_theory_by_id(self):
        theories = self.client.get("/theories", headers=self.headers).json()
        theory_id = theories[0]["theory_id"]
        response = self.client.get(f"/theory/{theory_id}", headers=self.headers)
        assert response.status_code == 200
        data = response.json()
        assert data["theory_id"] == theory_id

    def test_get_theory_not_found(self):
        response = self.client.get("/theory/00000000-0000-0000-0000-000000000000", headers=self.headers)
        assert response.status_code == 404

    def test_get_audit_trail(self):
        theories = self.client.get("/theories", headers=self.headers).json()
        theory_id = theories[0]["theory_id"]
        response = self.client.get(f"/theory/{theory_id}/audit", headers=self.headers)
        assert response.status_code == 200
        data = response.json()
        assert data["theory_id"] == theory_id
        assert "evidence_history" in data

    def test_get_audit_trail_not_found(self):
        response = self.client.get(
            "/theory/00000000-0000-0000-0000-000000000000/audit",
            headers=self.headers,
        )
        assert response.status_code == 404

    def test_rankings_returns_200(self):
        response = self.client.get("/rankings", headers=self.headers)
        assert response.status_code == 200
        data = response.json()
        assert "rankings" in data
        assert "total_theories" in data

    def test_rankings_has_seeded_entries(self):
        response = self.client.get("/rankings", headers=self.headers)
        data = response.json()
        assert data["total_theories"] > 0

    def test_post_event_returns_201(self):
        payload = {
            "action": "user_action",
            "outcome": "success",
            "context": {"test": True},
        }
        response = self.client.post("/events", json=payload, headers=self.headers)
        assert response.status_code == 201
        data = response.json()
        assert "event_id" in data
        assert "candidates_found" in data
        assert "deltas_applied" in data

    def test_post_event_invalid_action(self):
        payload = {"action": "invalid_action_type"}
        response = self.client.post("/events", json=payload, headers=self.headers)
        assert response.status_code == 400

    def test_post_event_missing_action(self):
        payload = {"outcome": "success"}
        response = self.client.post("/events", json=payload, headers=self.headers)
        assert response.status_code == 422

    def test_post_competition_returns_201(self):
        theories = self.client.get("/theories", headers=self.headers).json()
        theory_ids = [t["theory_id"] for t in theories[:2]]
        payload = {
            "phenomenon": "test",
            "theory_ids": theory_ids,
            "rounds": 5,
        }
        response = self.client.post("/competitions", json=payload, headers=self.headers)
        assert response.status_code == 201
        data = response.json()
        assert "competition_id" in data
        assert "theories" in data
        assert data["rounds"] == 5

    def test_post_competition_single_theory_fails(self):
        theories = self.client.get("/theories", headers=self.headers).json()
        payload = {
            "phenomenon": "test",
            "theory_ids": [theories[0]["theory_id"]],
            "rounds": 5,
        }
        response = self.client.post("/competitions", json=payload, headers=self.headers)
        assert response.status_code == 422

    def test_post_competition_invalid_theory(self):
        payload = {
            "phenomenon": "test",
            "theory_ids": [
                "00000000-0000-0000-0000-000000000000",
                "00000000-0000-0000-0000-000000000001",
            ],
            "rounds": 5,
        }
        response = self.client.post("/competitions", json=payload, headers=self.headers)
        assert response.status_code == 404


# ===========================================================================
# 6. Schema validation tests
# ===========================================================================

class TestSchemas:
    """Tests for Pydantic schema validation (src.api.schemas)."""

    def test_event_create_valid(self):
        from src.api.schemas import EventCreate
        e = EventCreate(action="user_action", outcome="success")
        assert e.action == "user_action"
        assert e.provenance_depth == 0

    def test_event_create_invalid_action(self):
        from src.api.schemas import EventCreate
        # action is a free-form string; validation happens at ingestion
        e = EventCreate(action="custom_event")
        assert e.action == "custom_event"

    def test_event_create_negative_provenance_fails(self):
        from pydantic import ValidationError
        from src.api.schemas import EventCreate
        with pytest.raises(ValidationError):
            EventCreate(action="user_action", provenance_depth=-1)

    def test_competition_create_minimum_two_theories(self):
        from pydantic import ValidationError
        from src.api.schemas import CompetitionCreate
        with pytest.raises(ValidationError):
            CompetitionCreate(theory_ids=["only-one"], rounds=5)

    def test_competition_create_default_rounds(self):
        from src.api.schemas import CompetitionCreate
        c = CompetitionCreate(theory_ids=["a", "b"])
        assert c.rounds == 10


# ===========================================================================
# 7. Stabilization report tests
# ===========================================================================

class TestStabilizationReport:
    """Tests for the CLI stabilisation report tool."""

    def test_recommend_action_critical(self):
        from tools.stabilization_report import recommend_action
        theory = {
            "oscillation_ratio": 0.97,
            "support_log_odds": 5.0,
            "counter_log_odds": 4.9,
            "sample_size": 60,
        }
        rec = recommend_action(theory)
        assert "CRITICAL" in rec

    def test_recommend_action_warning(self):
        from tools.stabilization_report import recommend_action
        theory = {
            "oscillation_ratio": 0.92,
            "support_log_odds": 3.0,
            "counter_log_odds": 2.9,
            "sample_size": 25,
        }
        rec = recommend_action(theory)
        assert "WARNING" in rec

    def test_recommend_action_info_immature(self):
        from tools.stabilization_report import recommend_action
        theory = {
            "oscillation_ratio": 0.85,
            "support_log_odds": 0.1,
            "counter_log_odds": 0.1,
            "sample_size": 3,
        }
        rec = recommend_action(theory)
        assert "immature" in rec.lower() or "INFO" in rec


# ===========================================================================
# 8. Hysteresis visualizer tests
# ===========================================================================

class TestHysteresisVisualizer:
    """Tests for the hysteresis visualizer tool."""

    def test_compute_thresholds(self):
        from tools.hysteresis_visualizer import _compute_thresholds
        ss, th = _compute_thresholds(100)
        assert len(ss) == 101
        assert len(th) == 101
        assert ss[0] == 0
        assert ss[-1] == 100
        # Threshold should increase with sample size
        assert th[0] < th[-1]

    def test_ascii_plot_returns_string(self):
        from tools.hysteresis_visualizer import _ascii_plot, _compute_thresholds
        ss, th = _compute_thresholds(50)
        plot = _ascii_plot(ss, th)
        assert isinstance(plot, str)
        assert "Hysteresis" in plot

    def test_threshold_at_zero(self):
        from tools.hysteresis_visualizer import _compute_thresholds
        ss, th = _compute_thresholds(0)
        # At sample_size=0, threshold = 0.01 * (1 + tanh(log(1))) = 0.01 * (1 + tanh(0)) = 0.01 * 1.0 = 0.01
        assert th[0] == round(0.01 * (1.0 + __import__("math").tanh(__import__("math").log(1))), 6)
