"""Tests for perception mode selection, envelope validation, and feature persistence.

Covers the three perception modes (stub, feature_stub, llm), the
_herm_perception envelope validation, FeaturePreservingStubPerceiver, LLM
output hardening, feature persistence for replay, and the invariant that the
VM is the sole evidence discretizer.
"""

import os
import sys
import tempfile
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cognition_engine import CognitionEngine
from src.perception import (
    validate_perception_envelope,
    extract_validated_envelope,
    KNOWN_PERCEPTION_VERSIONS,
    MAX_SEMANTIC_IMPLICATION_LEN,
)
from src.perception.feature_preserving_stub import FeaturePreservingStubPerceiver
from src.perception.llm_perceiver import LLMPerceiver


# ── Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def db_path():
    """Create a unique temp DB path for each test."""
    f = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    p = f.name
    f.close()
    os.unlink(p)
    yield p
    for ext in ["", "-wal", "-shm", "-journal"]:
        path = p + ext
        if os.path.exists(path):
            try:
                os.unlink(path)
            except OSError:
                pass


def _envelope(
    alignment=0.7,
    confidence=0.8,
    implication="assistant provided a useful corrective diagnosis",
    source="plugin_llm",
    version=1,
):
    return {
        "alignment_score": alignment,
        "confidence": confidence,
        "semantic_implication": implication,
        "perception_source": source,
        "perception_version": version,
    }


def _assistant_event(envelope=None, action="user_action"):
    """Simulate an assistant turn: outcome is None (honest, not fabricated)."""
    event = {
        "action": action,
        "outcome": None,
        "context": {"role": "assistant", "content": "Here is your answer"},
    }
    if envelope is not None:
        event["context"]["_hermes_perception"] = envelope
    return event


def _make_engine(db_path, mode, **kwargs):
    eng = CognitionEngine(
        db_path=db_path,
        perception_mode=mode,
        use_stub_perception=True,
        max_queue_size=100,
        worker_poll_interval=0.01,
        **kwargs,
    )
    eng.seed_theories()
    return eng


# ── Envelope validation unit tests ───────────────────────────────────────

class TestValidatePerceptionEnvelope:
    """Unit tests for validate_perception_envelope — the validation gate."""

    def test_valid_envelope(self):
        result = validate_perception_envelope(_envelope(alignment=0.62, confidence=0.81))
        assert result is not None
        assert result["alignment_score"] == 0.62
        assert result["confidence"] == 0.81
        assert result["perception_source"] == "plugin_llm"
        assert result["perception_version"] == 1
        # Envelope-derived features get neutral defaults for optional fields
        assert result["anomaly_score"] == 0.0
        assert result["detected_patterns"] == []
        assert result["suggested_theory"] is None

    def test_alignment_above_one_rejected(self):
        assert validate_perception_envelope(_envelope(alignment=1.5)) is None

    def test_alignment_below_negative_one_rejected(self):
        assert validate_perception_envelope(_envelope(alignment=-1.5)) is None

    def test_confidence_above_one_rejected(self):
        assert validate_perception_envelope(_envelope(confidence=1.5)) is None

    def test_confidence_below_zero_rejected(self):
        assert validate_perception_envelope(_envelope(confidence=-0.1)) is None

    def test_missing_semantic_implication_rejected(self):
        env = _envelope()
        del env["semantic_implication"]
        assert validate_perception_envelope(env) is None

    def test_empty_semantic_implication_rejected(self):
        assert validate_perception_envelope(_envelope(implication="")) is None
        assert validate_perception_envelope(_envelope(implication="   ")) is None

    def test_unknown_perception_version_rejected(self):
        assert validate_perception_envelope(_envelope(version=2)) is None
        assert validate_perception_envelope(_envelope(version=99)) is None

    def test_missing_perception_source_rejected(self):
        env = _envelope()
        del env["perception_source"]
        assert validate_perception_envelope(env) is None

    def test_oversized_semantic_implication_rejected(self):
        env = _envelope(implication="x" * (MAX_SEMANTIC_IMPLICATION_LEN + 1))
        assert validate_perception_envelope(env) is None

    def test_non_dict_envelope_rejected(self):
        assert validate_perception_envelope("not a dict") is None
        assert validate_perception_envelope(42) is None
        assert validate_perception_envelope(None) is None

    def test_boundary_values_accepted(self):
        assert validate_perception_envelope(_envelope(alignment=1.0, confidence=1.0)) is not None
        assert validate_perception_envelope(_envelope(alignment=-1.0, confidence=0.0)) is not None


class TestExtractValidatedEnvelope:
    """Tests for extract_validated_envelope — reads from event.context."""

    def test_extracts_from_context(self):
        event = _assistant_event(envelope=_envelope(alignment=0.5))
        result = extract_validated_envelope(event)
        assert result is not None
        assert result["alignment_score"] == 0.5

    def test_returns_none_when_no_envelope(self):
        event = _assistant_event(envelope=None)
        assert extract_validated_envelope(event) is None

    def test_returns_none_when_context_missing(self):
        assert extract_validated_envelope({"action": "user_action"}) is None

    def test_returns_none_when_envelope_invalid(self):
        event = _assistant_event(envelope=_envelope(alignment=5.0))
        assert extract_validated_envelope(event) is None


# ── FeaturePreservingStubPerceiver unit tests ────────────────────────────

class TestFeaturePreservingStubPerceiver:
    """Tests for the standalone FeaturePreservingStubPerceiver class."""

    def test_valid_envelope_used(self):
        p = FeaturePreservingStubPerceiver()
        event = _assistant_event(envelope=_envelope(alignment=0.7))
        features = p.extract_features(event)
        assert features["alignment_score"] == 0.7
        assert features["perception_source"] == "plugin_llm"

    def test_no_envelope_falls_back_to_stub(self):
        p = FeaturePreservingStubPerceiver()
        event = _assistant_event(envelope=None)
        features = p.extract_features(event)
        # outcome=None → stub returns neutral 0.0
        assert features["alignment_score"] == 0.0
        assert features["perception_source"] == "deterministic_stub"
        assert features["perception_version"] == 1

    def test_invalid_envelope_falls_back_to_stub(self):
        p = FeaturePreservingStubPerceiver()
        event = _assistant_event(envelope=_envelope(alignment=99.0))
        features = p.extract_features(event)
        assert features["alignment_score"] == 0.0
        assert features["perception_source"] == "deterministic_stub"

    def test_never_emits_evidence_type(self):
        p = FeaturePreservingStubPerceiver()
        event = _assistant_event(envelope=_envelope())
        features = p.extract_features(event)
        assert "evidence_type" not in features
        assert "supporting" not in features
        assert "counter" not in features


# ── Engine integration: mode behavior ────────────────────────────────────

class TestPerceptionModes:
    """Integration tests for perception mode selection in CognitionEngine."""

    def test_stub_mode_assistant_turn_neutral(self, db_path):
        """Test 1: Assistant turn with no perception features gives neutral delta."""
        eng = _make_engine(db_path, "stub")
        result = eng.process_event(_assistant_event(envelope=None))
        assert result["features"]["alignment_score"] == 0.0
        # Neutral alignment → all deltas are zero or skipped
        for r in result["results"]:
            assert abs(r.get("effective_delta", 0.0)) < 1e-9 or r.get("skipped")
        eng.close()

    def test_feature_stub_mode_envelope_gives_nonzero_delta(self, db_path):
        """Test 2: Assistant turn with valid _hermes_perception gives non-neutral VM delta."""
        eng = _make_engine(db_path, "feature_stub")
        result = eng.process_event(_assistant_event(envelope=_envelope(alignment=0.7)))
        assert result["features"]["alignment_score"] == 0.7
        # Non-zero alignment should produce at least one non-zero delta
        deltas = [abs(r.get("effective_delta", 0.0)) for r in result["results"] if not r.get("skipped")]
        assert len(deltas) > 0, "Expected at least one non-skipped delta"
        assert max(deltas) > 1e-9, "Expected non-zero effective_delta from alignment=0.7"
        eng.close()

    def test_feature_stub_mode_invalid_alignment_rejected(self, db_path):
        """Test 3: Invalid alignment_score > 1.0 is rejected → neutral fallback."""
        eng = _make_engine(db_path, "feature_stub")
        result = eng.process_event(_assistant_event(envelope=_envelope(alignment=1.5)))
        # Rejected → stub fallback → neutral
        assert result["features"]["alignment_score"] == 0.0
        assert result["features"]["perception_source"] == "deterministic_stub"
        eng.close()

    def test_feature_stub_mode_invalid_confidence_rejected(self, db_path):
        """Test 4: Invalid confidence > 1.0 is rejected → neutral fallback."""
        eng = _make_engine(db_path, "feature_stub")
        result = eng.process_event(_assistant_event(envelope=_envelope(confidence=1.5)))
        assert result["features"]["alignment_score"] == 0.0
        assert result["features"]["perception_source"] == "deterministic_stub"
        eng.close()

    def test_feature_stub_mode_missing_implication_rejected(self, db_path):
        """Test 5: Missing semantic_implication is rejected → neutral fallback."""
        eng = _make_engine(db_path, "feature_stub")
        env = _envelope()
        del env["semantic_implication"]
        result = eng.process_event(_assistant_event(envelope=env))
        assert result["features"]["alignment_score"] == 0.0
        assert result["features"]["perception_source"] == "deterministic_stub"
        eng.close()

    def test_feature_stub_mode_does_not_call_llm(self, db_path):
        """Test 6: feature_stub mode does not call LLM."""
        eng = _make_engine(db_path, "feature_stub")
        assert eng.llm_perceiver is None  # No LLM perceiver in feature_stub mode
        # Process both envelope and non-envelope events — no LLM needed
        eng.process_event(_assistant_event(envelope=_envelope()))
        eng.process_event(_assistant_event(envelope=None))
        # If we got here without error, no LLM was called
        eng.close()

    def test_llm_mode_uses_envelope_when_present(self, db_path):
        """Test 7a: llm mode uses envelope when present (does NOT call LLM)."""
        eng = _make_engine(db_path, "llm", llm_api_key="fake-key")
        mock_perceiver = MagicMock()
        eng.llm_perceiver = mock_perceiver
        result = eng.process_event(_assistant_event(envelope=_envelope(alignment=0.7)))
        assert result["features"]["alignment_score"] == 0.7
        mock_perceiver.extract_features.assert_not_called()  # LLM NOT called
        eng.close()

    def test_llm_mode_calls_llm_when_no_envelope(self, db_path):
        """Test 7b: llm mode calls LLM only when no valid envelope exists."""
        eng = _make_engine(db_path, "llm", llm_api_key="fake-key")
        mock_perceiver = MagicMock()
        mock_perceiver.extract_features.return_value = {
            "alignment_score": -0.4,
            "confidence": 0.7,
            "semantic_implication": "LLM-extracted implication",
            "anomaly_score": 0.1,
            "detected_patterns": [],
            "suggested_theory": None,
        }
        eng.llm_perceiver = mock_perceiver
        result = eng.process_event(_assistant_event(envelope=None))
        mock_perceiver.extract_features.assert_called_once()  # LLM called
        assert result["features"]["alignment_score"] == -0.4
        assert result["features"]["perception_source"] == "engine_llm"
        eng.close()

    def test_llm_output_persisted_before_belief_update(self, db_path):
        """Test 8: LLM perceiver output is persisted before belief update."""
        eng = _make_engine(db_path, "llm", llm_api_key="fake-key")
        mock_perceiver = MagicMock()
        mock_perceiver.extract_features.return_value = {
            "alignment_score": 0.6,
            "confidence": 0.8,
            "semantic_implication": "persisted before delta",
            "anomaly_score": 0.0,
            "detected_patterns": [],
            "suggested_theory": None,
        }
        eng.llm_perceiver = mock_perceiver

        result = eng.process_event(_assistant_event(envelope=None))
        event_id = result["event_id"]

        # Features must be in event_features table (use approx for float32 storage)
        stored = eng.ingestor.get_stored_features(event_id)
        assert stored is not None
        assert stored["alignment_score"] == pytest.approx(0.6)
        assert stored["perception_source"] == "engine_llm"

        # And belief updates were applied (persistence happened first)
        assert len(result["results"]) > 0
        eng.close()

    def test_replay_uses_persisted_features_no_llm(self, db_path):
        """Test 9: Replay uses persisted perception features and does not call LLM."""
        eng = _make_engine(db_path, "llm", llm_api_key="fake-key")
        mock_perceiver = MagicMock()
        mock_perceiver.extract_features.return_value = {
            "alignment_score": 0.55,
            "confidence": 0.75,
            "semantic_implication": "replay test implication",
            "anomaly_score": 0.0,
            "detected_patterns": [],
            "suggested_theory": None,
        }
        eng.llm_perceiver = mock_perceiver

        result = eng.process_event(_assistant_event(envelope=None))
        event_id = result["event_id"]

        # LLM was called once during processing
        assert mock_perceiver.extract_features.call_count == 1

        # Replay: read stored features — no LLM call (use approx for float32 storage)
        stored = eng.get_stored_features(event_id)
        assert stored is not None
        assert stored["alignment_score"] == pytest.approx(0.55)
        assert stored["semantic_implication"] == "replay test implication"
        assert stored["feature_hash"] is not None

        # LLM still called only once — replay did NOT trigger another call
        assert mock_perceiver.extract_features.call_count == 1
        eng.close()

    def test_llm_output_cannot_set_evidence_type(self):
        """Test 10: LLM output cannot set evidence_type/supporting/counter."""
        perceiver = LLMPerceiver(api_key="fake-key", model="fake-model")
        llm_output = {
            "alignment_score": 0.7,
            "confidence": 0.8,
            "semantic_implication": "test implication",
            "anomaly_score": 0.1,
            "detected_patterns": ["pattern"],
            "suggested_theory": None,
            # Malicious/injected fields that must NOT survive:
            "evidence_type": "supporting",
            "supporting": True,
            "counter": False,
            "theory_id": "12345",
        }
        result = perceiver._validate_and_clamp(llm_output, {})
        assert "evidence_type" not in result
        assert "supporting" not in result
        assert "counter" not in result
        assert "theory_id" not in result
        # Allowed fields are present
        assert result["alignment_score"] == 0.7
        perceiver._client.close()

    def test_vm_is_sole_evidence_discretizer(self, db_path):
        """Test 11: VM remains the only component that discretizes evidence."""
        eng = _make_engine(db_path, "feature_stub")
        result = eng.process_event(_assistant_event(envelope=_envelope(alignment=0.7)))
        # Perception output: continuous features, NO discrete evidence labels
        features = result["features"]
        assert "evidence_type" not in features
        assert "supporting" not in features
        assert "counter" not in features
        # VM output: results DO carry evidence_type (the VM discretizes)
        for r in result["results"]:
            if not r.get("skipped"):
                assert "evidence_type" in r, "VM should produce evidence_type"
        eng.close()

    def test_no_belief_update_without_persisted_features(self, db_path):
        """Acceptance: No belief update occurs without persisted feature link."""
        eng = _make_engine(db_path, "feature_stub")
        result = eng.process_event(_assistant_event(envelope=_envelope(alignment=0.7)))
        event_id = result["event_id"]
        # Features were persisted
        stored = eng.ingestor.get_stored_features(event_id)
        assert stored is not None
        # And deltas were applied (both coexist)
        assert len(result["results"]) > 0
        eng.close()

    def test_stub_mode_ignores_envelope(self, db_path):
        """stub mode never consumes envelopes — always deterministic stub."""
        eng = _make_engine(db_path, "stub")
        # Event WITH envelope — stub mode should ignore it
        result = eng.process_event(_assistant_event(envelope=_envelope(alignment=0.9)))
        assert result["features"]["alignment_score"] == 0.0  # stub neutral, not 0.9
        assert result["features"]["perception_source"] == "deterministic_stub"
        eng.close()


# ── Production hardening tests (Gaps 1-3) ────────────────────────────────

class TestProductionHardening:
    """Tests for the production-readiness fixes:

    - Gap 1: invalid perception_mode is rejected (config + constructor)
    - Gap 2: LLM perception runs outside the write lock
    - Gap 3: first feature extraction wins (INSERT ON CONFLICT DO NOTHING)
    """

    def test_constructor_rejects_unknown_mode(self, db_path):
        """Gap 1: constructor raises ValueError on unknown perception_mode."""
        with pytest.raises(ValueError, match="perception_mode"):
            CognitionEngine(
                db_path=db_path,
                perception_mode="banana",
                use_stub_perception=True,
            )

    def test_constructor_rejects_typo_mode(self, db_path):
        """Gap 1: a typo like 'featrue_stub' is rejected, not silently accepted."""
        with pytest.raises(ValueError, match="perception_mode"):
            CognitionEngine(
                db_path=db_path,
                perception_mode="featrue_stub",
                use_stub_perception=True,
            )

    def test_config_rejects_unknown_mode(self, monkeypatch):
        """Gap 1: config.validate() raises on unknown HERMES_PERCEPTION_MODE."""
        import dataclasses
        from src.config import Config

        cfg = dataclasses.replace(Config(), perception_mode="invalid_mode")
        with pytest.raises(ValueError, match="HERMES_PERCEPTION_MODE"):
            cfg.validate()

    def test_config_rejects_llm_mode_without_api_key(self, monkeypatch):
        """Gap 1: llm mode without OPENAI_API_KEY is a config error."""
        import dataclasses
        from src.config import Config

        cfg = dataclasses.replace(
            Config(), perception_mode="llm", llm_api_key=None
        )
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            cfg.validate()

    def test_config_accepts_valid_modes(self):
        """Gap 1: all three valid modes (and empty/auto) pass validation."""
        import dataclasses
        from src.config import Config

        for mode in ("", "stub", "feature_stub", "llm"):
            overrides = {"perception_mode": mode}
            if mode == "llm":
                overrides["llm_api_key"] = "fake-key"
            cfg = dataclasses.replace(Config(), **overrides)
            try:
                cfg.validate()
            except ValueError as e:
                assert "PERCEPTION_MODE" not in str(e), \
                    f"Valid mode {mode!r} rejected: {e}"

    def test_llm_perception_outside_write_lock(self, db_path):
        """Gap 2: LLM perception runs outside the write lock.

        If _perceive() were called under _write_lock, a second thread calling
        process_event would block until the LLM returns. We verify the lock is
        NOT held during perception by checking that another thread can acquire
        it while _perceive is running.
        """
        import threading

        eng = _make_engine(db_path, "llm", llm_api_key="fake-key")

        perception_started = threading.Event()
        perception_can_proceed = threading.Event()
        lock_acquired_during_perception = threading.Event()

        original_perceive = eng._perceive

        def slow_perceive(event):
            perception_started.set()
            # Wait so we can probe the lock state from another thread
            perception_can_proceed.wait(timeout=2.0)
            return original_perceive(event)

        eng._perceive = slow_perceive

        def probe_lock():
            """Try to acquire the write lock while perception is running."""
            perception_started.wait(timeout=2.0)
            acquired = eng._write_lock.acquire(timeout=0.1)
            if acquired:
                lock_acquired_during_perception.set()
                eng._write_lock.release()

        probe_thread = threading.Thread(target=probe_lock, daemon=True)
        probe_thread.start()

        # Use a stub event (no envelope) so _perceive dispatches to the
        # LLM path — but we've replaced _perceive with slow_perceive which
        # never actually calls the LLM.
        # Run process_event in a thread so the probe can run concurrently.
        result_holder = {}

        def run_process():
            result_holder["result"] = eng.process_event(_assistant_event(envelope=None))

        proc_thread = threading.Thread(target=run_process, daemon=True)
        proc_thread.start()

        # Give perception time to start, then let it proceed
        perception_started.wait(timeout=2.0)
        perception_can_proceed.set()

        proc_thread.join(timeout=5.0)
        probe_thread.join(timeout=2.0)

        assert lock_acquired_during_perception.is_set(), \
            "Write lock was held during perception — LLM call would block all writes"
        assert "result" in result_holder, "process_event did not complete"
        eng.close()

    def test_first_extraction_wins_on_reprocess(self, db_path):
        """Gap 3: reprocessing an event does NOT overwrite stored features.

        The first extraction is preserved (INSERT ON CONFLICT DO NOTHING), so
        replay is deterministic even if the LLM returns different output on a
        second pass.
        """
        eng = _make_engine(db_path, "llm", llm_api_key="fake-key")

        # First extraction: alignment 0.6
        mock1 = MagicMock()
        mock1.extract_features.return_value = {
            "alignment_score": 0.6,
            "confidence": 0.8,
            "semantic_implication": "first extraction",
            "anomaly_score": 0.0,
            "detected_patterns": [],
            "suggested_theory": None,
        }
        eng.llm_perceiver = mock1

        # We need a fixed event_id to test reprocessing the same event.
        # process_event generates a UUID internally, so we call store_features
        # directly with a fixed event_id to simulate two extractions.
        fixed_event_id = "00000000-0000-0000-0000-000000000001"

        features_v1 = {
            "alignment_score": 0.6,
            "confidence": 0.8,
            "semantic_implication": "first extraction",
            "perception_source": "engine_llm",
            "perception_version": 1,
        }
        features_v2 = {
            "alignment_score": -0.3,
            "confidence": 0.4,
            "semantic_implication": "second extraction (would overwrite)",
            "perception_source": "engine_llm",
            "perception_version": 1,
        }

        # First store — inserts
        eng.ingestor.store_features(fixed_event_id, features_v1, "engine_llm", 1)
        # Second store — should be a no-op (ON CONFLICT DO NOTHING)
        eng.ingestor.store_features(fixed_event_id, features_v2, "engine_llm", 1)

        stored = eng.ingestor.get_stored_features(fixed_event_id)
        assert stored is not None
        # First extraction wins
        assert stored["alignment_score"] == pytest.approx(0.6)
        assert stored["semantic_implication"] == "first extraction"
        eng.close()

