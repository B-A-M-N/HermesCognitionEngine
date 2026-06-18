"""Tests for the deterministic VM kernel."""

import math

import pytest

from src.vm.deterministic_vm import compute_effective_delta, compute_relevance


class TestComputeEffectiveDelta:
    def test_supporting_evidence(self):
        delta, evidence_type = compute_effective_delta(
            alignment_score=0.8,
            confidence=0.9,
            relevance=0.7,
            provenance_depth=0,
            current_support_log_odds=0.0,
            current_sample_size=0,
        )
        assert delta > 0
        assert evidence_type == "supporting"

    def test_counter_evidence(self):
        delta, evidence_type = compute_effective_delta(
            alignment_score=-0.8,
            confidence=0.9,
            relevance=0.7,
            provenance_depth=0,
            current_support_log_odds=0.0,
            current_sample_size=0,
        )
        assert delta < 0
        assert evidence_type == "counter"

    def test_hysteresis_filters_micro_delta(self):
        delta, evidence_type = compute_effective_delta(
            alignment_score=0.01,
            confidence=0.01,
            relevance=0.01,
            provenance_depth=0,
            current_support_log_odds=0.0,
            current_sample_size=100,  # high sample size = high hysteresis
        )
        assert delta == 0.0
        assert evidence_type == "neutral"

    def test_provenance_decay(self):
        delta_shallow, _ = compute_effective_delta(
            alignment_score=0.8, confidence=0.9, relevance=0.7,
            provenance_depth=0, current_support_log_odds=0.0, current_sample_size=0,
        )
        delta_deep, _ = compute_effective_delta(
            alignment_score=0.8, confidence=0.9, relevance=0.7,
            provenance_depth=3, current_support_log_odds=0.0, current_sample_size=0,
        )
        # Deeper provenance = smaller delta
        assert abs(delta_deep) < abs(delta_shallow)
        # Specifically: depth 3 means 0.5^3 = 0.125 decay
        assert abs(delta_deep - delta_shallow * 0.125) < 1e-6

    def test_determinism(self):
        """Same inputs must always produce same outputs."""
        args = dict(
            alignment_score=0.5, confidence=0.6, relevance=0.7,
            provenance_depth=1, current_support_log_odds=0.3, current_sample_size=5,
        )
        r1 = compute_effective_delta(**args)
        r2 = compute_effective_delta(**args)
        assert r1 == r2

    def test_neutral_zone(self):
        """Small positive delta that doesn't cross supporting threshold."""
        delta, evidence_type = compute_effective_delta(
            alignment_score=0.2, confidence=0.3, relevance=0.5,
            provenance_depth=0, current_support_log_odds=0.0, current_sample_size=0,
        )
        # raw = 0.2 * 0.3 * 0.5 = 0.03, which is < 0.1 threshold
        assert evidence_type == "neutral"

    def test_zero_alignment(self):
        delta, evidence_type = compute_effective_delta(
            alignment_score=0.0, confidence=0.9, relevance=0.9,
            provenance_depth=0, current_support_log_odds=0.0, current_sample_size=0,
        )
        assert delta == 0.0
        assert evidence_type == "neutral"


class TestComputeRelevance:
    def test_exact_match(self):
        rel = compute_relevance("user login success", "user login success")
        assert rel > 0.5

    def test_partial_overlap(self):
        rel = compute_relevance("user authentication flow", "user login attempt")
        assert 0.1 <= rel <= 1.0

    def test_no_overlap(self):
        rel = compute_relevance("xyz abc def", "ghi jkl mno")
        assert rel == 0.1  # minimum relevance floor

    def test_empty_strings(self):
        rel = compute_relevance("", "")
        assert rel == 0.1

    def test_key_phrase_boost(self):
        rel_with = compute_relevance("user success rate", "user success observed")
        rel_without = compute_relevance("authentication flow", "database query")
        assert rel_with > rel_without
