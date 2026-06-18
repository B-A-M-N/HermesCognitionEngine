"""Integration tests verifying Phase 5 components are wired into CognitionEngine and API server."""

import os
import sys
import tempfile
import uuid

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def auth_headers():
    """Get auth headers with a valid admin token."""
    from src.security.auth import AuthManager
    auth = AuthManager(secret_key="test-secret")
    token = auth.create_token("admin:test", role="admin")
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def api_client():
    """Create a test client for the API server."""
    from fastapi.testclient import TestClient
    from src.api.server import create_app

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    os.unlink(db_path)

    app = create_app(db_path=db_path, secret_key="test-secret")
    client = TestClient(app)
    yield client

    # Cleanup
    if os.path.exists(db_path):
        os.unlink(db_path)


class TestPhase5API:
    """Verify API server exposes all Phase 1-5 endpoints."""

    def test_health_no_auth(self, api_client):
        """Health check should work without auth."""
        resp = api_client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["database"] is True

    def test_ingest_requires_auth(self, api_client):
        """Event ingestion should require authentication."""
        resp = api_client.post("/events", json={
            "action": "user_action",
            "outcome": "success",
            "context": {},
        })
        assert resp.status_code == 401

    def test_ingest_with_auth(self, api_client, auth_headers):
        """Event ingestion should work with valid token."""
        resp = api_client.post("/events", json={
            "action": "user_action",
            "outcome": "success",
            "context": {},
        }, headers=auth_headers)
        assert resp.status_code == 201
        data = resp.json()
        assert "event_id" in data

    def test_list_theories(self, api_client, auth_headers):
        """Theory listing should work."""
        resp = api_client.get("/theories", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) > 0

    def test_get_theory_detail(self, api_client, auth_headers):
        """Theory detail should work."""
        theories = api_client.get("/theories", headers=auth_headers).json()
        tid = theories[0]["theory_id"]
        resp = api_client.get(f"/theory/{tid}", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json()["theory_id"] == tid

    def test_get_audit_trail(self, api_client, auth_headers):
        """Audit trail should work."""
        # First ingest an event to create audit data
        api_client.post("/events", json={
            "action": "user_action",
            "outcome": "success",
            "context": {},
        }, headers=auth_headers)

        theories = api_client.get("/theories", headers=auth_headers).json()
        tid = theories[0]["theory_id"]
        resp = api_client.get(f"/theory/{tid}/audit", headers=auth_headers)
        assert resp.status_code == 200

    def test_competition_endpoint(self, api_client, auth_headers):
        """Competition endpoint should work."""
        theories = api_client.get("/theories", headers=auth_headers).json()
        tids = [t["theory_id"] for t in theories[:2]]

        resp = api_client.post("/competitions", json={
            "phenomenon": "test",
            "theory_ids": tids,
            "rounds": 5,
        }, headers=auth_headers)
        assert resp.status_code == 201
        data = resp.json()
        assert "competition_id" in data
        assert "theories" in data

    def test_rankings_endpoint(self, api_client, auth_headers):
        """Rankings endpoint should work."""
        resp = api_client.get("/rankings", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "rankings" in data

    def test_mutate_endpoint(self, api_client, auth_headers):
        """Mutation endpoint should work."""
        theories = api_client.get("/theories", headers=auth_headers).json()
        tid = theories[0]["theory_id"]

        resp = api_client.post(f"/theories/{tid}/mutate?mutation_type=scope_expansion",
                              headers=auth_headers)
        assert resp.status_code == 201
        assert "child_id" in resp.json()

    def test_compare_endpoint(self, api_client, auth_headers):
        """Compare endpoint should work."""
        theories = api_client.get("/theories", headers=auth_headers).json()
        t1 = theories[0]["theory_id"]
        t2 = theories[1]["theory_id"]

        resp = api_client.get(f"/theories/{t1}/compare/{t2}", headers=auth_headers)
        assert resp.status_code == 200

    def test_insights_endpoint(self, api_client, auth_headers):
        """Insights endpoint should work."""
        resp = api_client.get("/insights/user", headers=auth_headers)
        assert resp.status_code == 200

    def test_metrics_endpoint(self, api_client):
        """Metrics endpoint should work without auth."""
        resp = api_client.get("/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "requests" in data

    def test_status_endpoint(self, api_client, auth_headers):
        """Status endpoint should include Phase 4 metrics."""
        resp = api_client.get("/status", headers=auth_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "quality_rankings_count" in data
        assert "index_size" in data


class TestPhase5Backup:
    """Verify backup and DR tools."""

    def test_backup_creates_file(self):
        from tools.backup import backup
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        os.unlink(db_path)

        # Create a minimal DB
        import duckdb
        conn = duckdb.connect(db_path)
        conn.execute("CREATE TABLE events (event_id UUID PRIMARY KEY)")
        conn.execute("CREATE TABLE working_theories (theory_id UUID PRIMARY KEY, statement TEXT NOT NULL, belief_scope VARCHAR(100), support_log_odds FLOAT DEFAULT 0, counter_log_odds FLOAT DEFAULT 0, sample_size INTEGER DEFAULT 0, derivation_version INTEGER NOT NULL, version INTEGER DEFAULT 1, parent_theory_id UUID, created_at TIMESTAMPTZ DEFAULT NOW(), last_updated TIMESTAMPTZ DEFAULT NOW(), prediction_accuracy FLOAT DEFAULT 0.5, prediction_count INTEGER DEFAULT 0, last_prediction_at TIMESTAMPTZ)")
        conn.execute("CREATE TABLE evidence_links (event_id UUID, theory_id UUID, evidence_type VARCHAR(50) NOT NULL, evidence_source VARCHAR(100), effective_delta FLOAT NOT NULL, derivation_version INTEGER NOT NULL, PRIMARY KEY (event_id, theory_id))")
        conn.close()

        with tempfile.TemporaryDirectory() as backup_dir:
            path = backup(db_path, backup_dir)
            assert os.path.exists(path)
            assert path.endswith(".db")

        os.unlink(db_path)

    def test_verify_valid_backup(self):
        from tools.backup import backup, verify
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        os.unlink(db_path)

        import duckdb
        conn = duckdb.connect(db_path)
        conn.execute("CREATE TABLE events (event_id UUID PRIMARY KEY)")
        conn.execute("CREATE TABLE working_theories (theory_id UUID PRIMARY KEY, statement TEXT NOT NULL, belief_scope VARCHAR(100), support_log_odds FLOAT DEFAULT 0, counter_log_odds FLOAT DEFAULT 0, sample_size INTEGER DEFAULT 0, derivation_version INTEGER NOT NULL, version INTEGER DEFAULT 1, parent_theory_id UUID, created_at TIMESTAMPTZ DEFAULT NOW(), last_updated TIMESTAMPTZ DEFAULT NOW(), prediction_accuracy FLOAT DEFAULT 0.5, prediction_count INTEGER DEFAULT 0, last_prediction_at TIMESTAMPTZ)")
        conn.execute("CREATE TABLE evidence_links (event_id UUID, theory_id UUID, evidence_type VARCHAR(50) NOT NULL, evidence_source VARCHAR(100), effective_delta FLOAT NOT NULL, derivation_version INTEGER NOT NULL, PRIMARY KEY (event_id, theory_id))")
        conn.close()

        with tempfile.TemporaryDirectory() as backup_dir:
            path = backup(db_path, backup_dir)
            assert verify(path) is True

        os.unlink(db_path)

    def test_restore(self):
        from tools.backup import backup, restore
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        os.unlink(db_path)

        import duckdb
        conn = duckdb.connect(db_path)
        conn.execute("CREATE TABLE events (event_id UUID PRIMARY KEY)")
        conn.execute("CREATE TABLE working_theories (theory_id UUID PRIMARY KEY, statement TEXT NOT NULL, belief_scope VARCHAR(100), support_log_odds FLOAT DEFAULT 0, counter_log_odds FLOAT DEFAULT 0, sample_size INTEGER DEFAULT 0, derivation_version INTEGER NOT NULL, version INTEGER DEFAULT 1, parent_theory_id UUID, created_at TIMESTAMPTZ DEFAULT NOW(), last_updated TIMESTAMPTZ DEFAULT NOW(), prediction_accuracy FLOAT DEFAULT 0.5, prediction_count INTEGER DEFAULT 0, last_prediction_at TIMESTAMPTZ)")
        conn.execute("CREATE TABLE evidence_links (event_id UUID, theory_id UUID, evidence_type VARCHAR(50) NOT NULL, evidence_source VARCHAR(100), effective_delta FLOAT NOT NULL, derivation_version INTEGER NOT NULL, PRIMARY KEY (event_id, theory_id))")
        conn.execute("INSERT INTO events VALUES (gen_random_uuid())")
        conn.close()

        with tempfile.TemporaryDirectory() as backup_dir:
            path = backup(db_path, backup_dir)
            target = os.path.join(backup_dir, "restored.db")
            assert restore(path, target) is True
            assert os.path.exists(target)

            # Verify restored DB has data
            conn2 = duckdb.connect(target)
            count = conn2.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            assert count == 1
            conn2.close()

        os.unlink(db_path)


class TestPhase5Security:
    """Verify auth and rate limiting."""

    def test_token_creation(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="test")
        token = mgr.create_token("agent:alice", role="agent")
        assert isinstance(token, str)
        assert len(token) > 0

    def test_token_verification(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="test")
        token = mgr.create_token("admin:bob", role="admin")
        claims = mgr.verify_token(token)
        assert claims["sub"] == "admin:bob"
        assert claims["role"] == "admin"

    def test_token_expiry(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="test", token_ttl=-1)  # Already expired
        token = mgr.create_token("agent:alice", role="agent")
        with pytest.raises(ValueError, match="expired"):
            mgr.verify_token(token)

    def test_permission_check(self):
        from src.security.auth import AuthManager
        mgr = AuthManager(secret_key="test")
        assert mgr.check_permission("admin:bob", "admin") is True
        assert mgr.check_permission("agent:alice", "admin") is False
        assert mgr.check_permission("agent:alice", "ingest") is True

    def test_rate_limiter(self):
        from src.security.rate_limiter import RateLimiter
        rl = RateLimiter(default_limit=3, default_window=60)
        assert rl.is_allowed("client1") is True
        assert rl.is_allowed("client1") is True
        assert rl.is_allowed("client1") is True
        assert rl.is_allowed("client1") is False  # Exceeded
        assert rl.get_remaining("client1") == 0

    def test_rate_limiter_separate_clients(self):
        from src.security.rate_limiter import RateLimiter
        rl = RateLimiter(default_limit=2, default_window=60)
        assert rl.is_allowed("c1") is True
        assert rl.is_allowed("c2") is True
        assert rl.is_allowed("c1") is True
        assert rl.is_allowed("c1") is False  # c1 exceeded
        assert rl.is_allowed("c2") is True   # c2 still has quota


class TestPhase5Health:
    """Verify health check system."""

    def test_healthy_system(self):
        from src.monitoring.health import HealthChecker
        from src.cognition_engine import CognitionEngine
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        os.unlink(db_path)
        eng = CognitionEngine(db_path, use_stub_perception=True)
        eng.start_worker()
        hc = HealthChecker(eng)
        result = hc.check_all()
        assert result["status"] == "healthy"
        assert result["database"] is True
        eng.stop_worker()
        eng.close()
        os.unlink(db_path)

    def test_no_engine(self):
        from src.monitoring.health import HealthChecker
        hc = HealthChecker(None)
        result = hc.check_all()
        assert result["status"] == "unhealthy"
        assert result["database"] is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
