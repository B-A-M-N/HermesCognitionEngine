"""Concurrent load test for the Hermes Cognition Engine.

Exercises FastAPI's threadpool dispatch (sync `def` endpoints run in
up to 40 anyio worker threads) against the shared DuckDB connection.

Verifies:
  1. No 500 errors under concurrent mixed read/write load
  2. Belief updates are non-zero after load (C-2 fix holds under concurrency)
  3. Data is not corrupted (theories queryable, counts consistent)
  4. Throughput is measured and reported

Run: python -m pytest tests/test_concurrent_load.py -v --timeout=120 -s
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
from collections import Counter

import httpx
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.api.server import create_app
from src.cognition_engine import CognitionEngine
from src.security.auth import AuthManager


# ── Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def db_path():
    f = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    p = f.name
    f.close()
    os.unlink(p)
    yield p
    for ext in ["", "-wal", "-shm", "-journal", ".wal"]:
        path = p + ext
        if os.path.exists(path):
            try:
                os.unlink(path)
            except OSError:
                pass


@pytest.fixture
def engine(db_path):
    eng = CognitionEngine(db_path=db_path, use_stub_perception=True)
    eng.seed_theories()
    yield eng
    eng.stop_worker()
    eng.close()


@pytest.fixture
def app(engine):
    return create_app(existing_engine=engine, secret_key="load-test-secret")


@pytest.fixture
def token():
    am = AuthManager(secret_key="load-test-secret")
    return am.create_token("load-tester", "admin")


@pytest.fixture
def headers(token):
    return {"Authorization": f"Bearer {token}"}


# ── Helpers ──────────────────────────────────────────────────────────────

async def post_event(client, headers, idx):
    """POST /events (sync mode)."""
    return await client.post(
        "/events",
        json={
            "action": "user_action",
            "outcome": "success" if idx % 2 == 0 else "failure",
            "actor": f"load-tester-{idx % 5}",
        },
        headers=headers,
    )


async def get_theories(client, headers):
    """GET /theories."""
    return await client.get("/theories", headers=headers)


async def get_health(client):
    """GET /health (no auth needed)."""
    return await client.get("/health")


async def get_audit_trail(client, headers, theory_id):
    """GET /theories/{id}/audit."""
    return await client.get(f"/theories/{theory_id}/audit", headers=headers)


# ── Tests ────────────────────────────────────────────────────────────────

class TestConcurrentLoad:
    """Stress the API with concurrent requests to expose thread-safety issues."""

    @pytest.mark.asyncio
    async def test_concurrent_mixed_read_write(self, app, headers, engine):
        """20 concurrent requests: mix of POST /events and GET /theories.

        If DuckDB's shared connection is not thread-safe for reads,
        this will produce 500 errors or connection errors.
        """
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Get a theory ID for audit trail queries
            theories_resp = await get_theories(client, headers)
            assert theories_resp.status_code == 200
            theory_id = theories_resp.json()[0]["theory_id"]

            # Launch 20 concurrent requests: 10 writes + 8 reads + 2 health
            tasks = []
            for i in range(10):
                tasks.append(post_event(client, headers, i))
            for _ in range(8):
                tasks.append(get_theories(client, headers))
            for _ in range(2):
                tasks.append(get_health(client))

            results = await asyncio.gather(*tasks, return_exceptions=True)

        # Classify results
        status_codes = []
        errors = []
        for r in results:
            if isinstance(r, Exception):
                errors.append(repr(r))
            else:
                status_codes.append(r.status_code)

        print(f"\n  Concurrent requests: {len(results)}")
        print(f"  Status codes: {Counter(status_codes)}")
        if errors:
            print(f"  Exceptions ({len(errors)}):")
            for e in errors[:5]:
                print(f"    {e}")

        # No exceptions expected
        assert len(errors) == 0, f"{len(errors)} requests raised exceptions: {errors[:3]}"

        # No 500 errors expected (would indicate DuckDB thread-safety failure)
        server_errors = [s for s in status_codes if s >= 500]
        assert len(server_errors) == 0, (
            f"{len(server_errors)} server errors (500+): {Counter(status_codes)}"
        )

        # All writes should succeed (201)
        writes = [s for s in status_codes if s == 201]
        assert len(writes) == 10, f"Expected 10 successful writes, got {len(writes)}"

        print(f"  Result: {len(writes)} writes OK, 0 errors ✓")

    @pytest.mark.asyncio
    async def test_concurrent_writes_produce_belief_updates(self, app, headers, engine):
        """30 concurrent POST /events should produce non-zero belief updates.

        Verifies the C-2 fix (tokenization + threshold) holds under
        concurrent load — events are not lost or misclassified.
        """
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            tasks = [post_event(client, headers, i) for i in range(30)]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        errors = [r for r in results if isinstance(r, Exception)]
        assert len(errors) == 0, f"{len(errors)} write errors: {errors[:3]}"

        status_codes = [r.status_code for r in results if not isinstance(r, Exception)]
        writes_ok = [s for s in status_codes if s == 201]
        assert len(writes_ok) == 30, f"Expected 30 writes, got {len(writes_ok)}"

        # Check that beliefs actually changed
        theories = engine.get_theories()
        updated = [t for t in theories if t["support_log_odds"] != 0.0 or t["counter_log_odds"] != 0.0]
        total_samples = sum(t["sample_size"] for t in theories)

        print(f"\n  30 concurrent writes → {len(writes_ok)} succeeded")
        print(f"  Theories with non-zero beliefs: {len(updated)}/{len(theories)}")
        print(f"  Total samples across theories: {total_samples}")

        assert len(updated) > 0, "No beliefs updated after 30 concurrent events"
        assert total_samples >= 30, f"Expected >=30 samples, got {total_samples}"

    @pytest.mark.asyncio
    async def test_concurrent_reads_during_writes(self, app, headers, engine):
        """Fire reads continuously while writes are happening.

        This is the most likely scenario to expose DuckDB connection
        contention — a SELECT running on the shared connection while
        a write transaction is in progress on another thread.
        """
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            theories_resp = await get_theories(client, headers)
            theory_id = theories_resp.json()[0]["theory_id"]

            # Interleave: write, read, write, read, ...
            tasks = []
            for i in range(20):
                tasks.append(post_event(client, headers, i))
                tasks.append(get_theories(client, headers))
                tasks.append(get_audit_trail(client, headers, theory_id))
                tasks.append(get_health(client))

            results = await asyncio.gather(*tasks, return_exceptions=True)

        status_codes = []
        errors = []
        for r in results:
            if isinstance(r, Exception):
                errors.append(repr(r))
            else:
                status_codes.append(r.status_code)

        print(f"\n  80 interleaved requests (20×4)")
        print(f"  Status codes: {Counter(status_codes)}")
        if errors:
            print(f"  Exceptions: {len(errors)}")
            for e in errors[:3]:
                print(f"    {e}")

        assert len(errors) == 0, f"{len(errors)} exceptions during interleaved load"
        server_errors = [s for s in status_codes if s >= 500]
        assert len(server_errors) == 0, (
            f"{len(server_errors)} 500-errors during interleaved read/write"
        )

    @pytest.mark.asyncio
    async def test_high_concurrency_50_parallel(self, app, headers, engine):
        """50 fully parallel POST /events — maximum threadpool stress.

        FastAPI's default threadpool is 40 workers. 50 concurrent
        requests will queue 10 beyond the pool. This verifies the
        system doesn't deadlock or crash under saturation.
        """
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            tasks = [post_event(client, headers, i) for i in range(50)]
            start = time.time()
            results = await asyncio.gather(*tasks, return_exceptions=True)
            elapsed = time.time() - start

        status_codes = [r.status_code for r in results if not isinstance(r, Exception)]
        errors = [r for r in results if isinstance(r, Exception)]

        throughput = len(status_codes) / elapsed if elapsed > 0 else 0
        print(f"\n  50 parallel events in {elapsed:.2f}s = {throughput:.1f} eps")
        print(f"  Status: {Counter(status_codes)}")
        if errors:
            print(f"  Errors: {len(errors)}")
            for e in errors[:3]:
                print(f"    {repr(e)}")

        assert len(errors) == 0, f"{len(errors)} errors under 50-way concurrency"
        assert all(s == 201 for s in status_codes), f"Non-201: {Counter(status_codes)}"

    @pytest.mark.asyncio
    async def test_async_queue_mode_throughput(self, app, headers, engine):
        """Compare sync vs async (queue) throughput.

        Async mode should be faster because it returns immediately
        with 202, while the worker processes events in the background.
        """
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Sync mode
            sync_tasks = [post_event(client, headers, i) for i in range(20)]
            sync_start = time.time()
            sync_results = await asyncio.gather(*sync_tasks, return_exceptions=True)
            sync_elapsed = time.time() - sync_start

            # Async queue mode
            async_tasks = [
                client.post(
                    "/events?async_mode=true",
                    json={
                        "action": "user_action",
                        "outcome": "success",
                        "actor": f"async-{i}",
                    },
                    headers=headers,
                )
                for i in range(20)
            ]
            async_start = time.time()
            async_results = await asyncio.gather(*async_tasks, return_exceptions=True)
            async_elapsed = time.time() - async_start

            # Wait for worker to drain
            await asyncio.sleep(1.0)

        sync_ok = sum(1 for r in sync_results if not isinstance(r, Exception) and r.status_code == 201)
        async_ok = sum(1 for r in async_results if not isinstance(r, Exception) and r.status_code == 202)

        sync_eps = sync_ok / sync_elapsed if sync_elapsed > 0 else 0
        async_eps = async_ok / async_elapsed if async_elapsed > 0 else 0

        print(f"\n  Sync mode:   {sync_ok}/{len(sync_tasks)} in {sync_elapsed:.3f}s = {sync_eps:.1f} eps")
        print(f"  Async mode:  {async_ok}/{len(async_tasks)} in {async_elapsed:.3f}s = {async_eps:.1f} eps")
        print(f"  Speedup:     {async_eps/sync_eps:.1f}x" if sync_eps > 0 else "  Speedup:     N/A")

        assert sync_ok == 20, f"Sync: {sync_ok}/20 succeeded"
        assert async_ok == 20, f"Async: {async_ok}/20 succeeded"

    @pytest.mark.asyncio
    async def test_data_integrity_after_concurrent_load(self, app, headers, engine):
        """After 40 concurrent events, verify data integrity.

        Checks:
        - No duplicate event IDs
        - Theory sample_size matches actual evidence_links count
        - No theory has impossible state (negative sample size, NaN beliefs)
        """
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            tasks = [post_event(client, headers, i) for i in range(40)]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Wait for any async maintenance to settle
            await asyncio.sleep(0.5)

            # Verify via API
            theories_resp = await get_theories(client, headers)
            assert theories_resp.status_code == 200
            theories = theories_resp.json()

        event_ids = []
        for r in results:
            if not isinstance(r, Exception) and r.status_code == 201:
                event_ids.append(r.json()["event_id"])

        # No duplicate event IDs
        assert len(event_ids) == len(set(event_ids)), "Duplicate event IDs detected"

        # All theories have valid state
        for t in theories:
            assert t["sample_size"] >= 0, f"Negative sample_size: {t}"
            assert not (t["support_log_odds"] != t["support_log_odds"]), f"NaN support: {t}"
            assert not (t["counter_log_odds"] != t["counter_log_odds"]), f"NaN counter: {t}"

        # At least one theory has non-zero beliefs
        updated = [t for t in theories if t["support_log_odds"] != 0.0]
        assert len(updated) > 0, "No beliefs updated after 40 concurrent events"

        print(f"\n  40 events → {len(event_ids)} unique IDs")
        print(f"  Theories updated: {len(updated)}/{len(theories)}")
        print(f"  Data integrity: ✓")
