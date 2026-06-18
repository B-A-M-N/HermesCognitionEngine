"""Tests for the perception layer."""

import pytest

from src.perception.deterministic_stub import extract_features
from src.perception.perception_cache import PerceptionCache


class TestDeterministicStub:
    def test_success_outcome(self):
        features = extract_features({"action": "user_action", "outcome": "success"})
        assert features["alignment_score"] > 0
        assert features["confidence"] > 0.5
        assert "success" in features["semantic_implication"]

    def test_failure_outcome(self):
        features = extract_features({"action": "user_action", "outcome": "failure"})
        assert features["alignment_score"] < 0
        assert features["confidence"] > 0.5

    def test_no_outcome(self):
        features = extract_features({"action": "observation"})
        assert features["alignment_score"] == 0.0
        # observation action multiplies confidence by 0.6: 0.3 * 0.6 = 0.18
        assert features["confidence"] == 0.18

    def test_determinism(self):
        event = {"action": "user_action", "outcome": "success", "context": {"x": 1}}
        f1 = extract_features(event)
        f2 = extract_features(event)
        assert f1 == f2

    def test_alignment_score_clamped(self):
        features = extract_features({"action": "user_action", "outcome": "success"})
        assert -1.0 <= features["alignment_score"] <= 1.0

    def test_confidence_clamped(self):
        features = extract_features({"action": "user_action", "outcome": "success"})
        assert 0.0 <= features["confidence"] <= 1.0

    def test_semantic_implication_contains_context(self):
        features = extract_features({
            "action": "user_action",
            "outcome": "success",
            "context": {"user_id": "42", "ip": "10.0.0.1"},
        })
        assert "user_id=42" in features["semantic_implication"]


class TestPerceptionCache:
    def test_cache_miss(self):
        cache = PerceptionCache()
        assert cache.get({"action": "test"}) is None

    def test_cache_hit(self):
        cache = PerceptionCache()
        event = {"action": "user_action", "outcome": "success"}
        features = {"alignment_score": 0.5, "confidence": 0.8, "semantic_implication": "test"}
        cache.put(event, features)
        assert cache.get(event) == features

    def test_cache_different_events(self):
        cache = PerceptionCache()
        e1 = {"action": "user_action"}
        e2 = {"action": "system_event"}
        cache.put(e1, {"alignment_score": 0.5})
        assert cache.get(e2) is None
        assert cache.get(e1) is not None

    def test_cache_size(self):
        cache = PerceptionCache()
        assert cache.size == 0
        cache.put({"action": "a"}, {})
        cache.put({"action": "b"}, {})
        assert cache.size == 2

    def test_cache_clear(self):
        cache = PerceptionCache()
        cache.put({"action": "a"}, {})
        cache.clear()
        assert cache.size == 0
