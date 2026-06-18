"""Tests for event ingestion and validation."""

import os
import tempfile

import pytest

from src.ingestion.event_ingestor import EventIngestor
from src.ingestion.event_validator import EventValidationError, validate_event


class TestEventValidator:
    def test_valid_event(self):
        event = {"action": "user_action", "outcome": "success"}
        validate_event(event)  # should not raise

    def test_missing_action(self):
        with pytest.raises(EventValidationError, match="action"):
            validate_event({})

    def test_invalid_action(self):
        with pytest.raises(EventValidationError, match="Invalid action"):
            validate_event({"action": "invalid_action"})

    def test_non_dict_event(self):
        with pytest.raises(EventValidationError):
            validate_event("not a dict")

    def test_invalid_outcome_type(self):
        with pytest.raises(EventValidationError, match="outcome"):
            validate_event({"action": "user_action", "outcome": 123})

    def test_invalid_context_type(self):
        with pytest.raises(EventValidationError, match="context"):
            validate_event({"action": "user_action", "context": "not a dict"})

    def test_all_valid_actions(self):
        for action in ["user_action", "system_event", "observation"]:
            validate_event({"action": action})


class TestEventIngestor:
    @pytest.fixture
    def ingestor(self):
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        os.unlink(db_path)  # DuckDB needs to create the file itself
        ingestor = EventIngestor(db_path)
        yield ingestor
        ingestor.close()
        if os.path.exists(db_path):
            os.unlink(db_path)

    def test_ingest_single_event(self, ingestor):
        event = {"action": "user_action", "outcome": "success", "context": {"user_id": "123"}}
        event_id = ingestor.ingest(event)
        assert event_id is not None
        assert len(event_id) == 36  # UUID length

    def test_ingest_10_events(self, ingestor):
        for i in range(10):
            event = {"action": "user_action", "outcome": "success", "context": {"index": i}}
            ingestor.ingest(event)
        assert ingestor.count_events() == 10

    def test_events_are_append_only(self, ingestor):
        event = {"action": "user_action", "outcome": "success"}
        event_id = ingestor.ingest(event)
        retrieved = ingestor.get_event(event_id)
        assert retrieved is not None
        assert retrieved["action"] == "user_action"
        assert retrieved["outcome"] == "success"

    def test_malformed_event_rejected(self, ingestor):
        with pytest.raises(EventValidationError):
            ingestor.ingest({"action": "invalid"})

    def test_event_with_all_fields(self, ingestor):
        event = {
            "action": "system_event",
            "outcome": "failure",
            "actor": "test_user",
            "context": {"service": "auth", "error": "timeout"},
            "provenance_depth": 2,
        }
        event_id = ingestor.ingest(event)
        retrieved = ingestor.get_event(event_id)
        assert retrieved["actor"] == "test_user"
        assert retrieved["provenance_depth"] == 2
        assert retrieved["context"]["service"] == "auth"
