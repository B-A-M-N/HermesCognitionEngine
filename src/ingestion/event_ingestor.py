"""Event ingestor - validates and appends events to DuckDB (append-only)."""

import json
import uuid
from datetime import datetime, timezone
from typing import Any

import duckdb

from src.config import config
from src.ingestion.event_validator import EventValidationError, validate_event
from src.log_config import get_logger
from src.migrations import MigrationManager

logger = get_logger(__name__)


class EventIngestor:
    """Validates and ingests events into the DuckDB events table.

    The events table is append-only. No updates, no deletes.
    """

    def __init__(self, db_path: str, derivation_version: int = 1):
        self.db_path = db_path
        self.derivation_version = derivation_version
        self._conn = duckdb.connect(db_path)
        # Migrations (migrations/*.sql) are the single source of schema.
        self._run_migrations()

    def _run_migrations(self) -> None:
        """Run pending database migrations."""
        try:
            mgr = MigrationManager(self._conn)
            applied = mgr.migrate()
            if applied:
                logger.info("Applied %d migrations: %s", len(applied), applied)
        except Exception as e:
            logger.error("Migration failed: %s", e)
            raise

    def ingest(self, event: dict[str, Any]) -> str:
        """Validate and append an event. Returns the event_id UUID string.

        Raises:
            EventValidationError: if the event is malformed.
        """
        validate_event(event)

        provided_id = event.get("event_id")
        if provided_id:
            try:
                uuid.UUID(str(provided_id))  # validate it's a real UUID
                event_id = str(provided_id)
            except (ValueError, TypeError, AttributeError):
                event_id = str(uuid.uuid4())
        else:
            event_id = str(uuid.uuid4())
        timestamp = event.get("timestamp")
        if timestamp is None:
            timestamp = datetime.now(timezone.utc)
        elif isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

        context_json = json.dumps(event.get("context")) if event.get("context") else None

        self._conn.execute(
            """
            INSERT INTO events (event_id, timestamp, actor, action, outcome, context,
                                scope, semantic_implication, provenance_depth, derivation_version)
            VALUES (?, ?, ?, ?, ?, ?::JSON, ?, ?, ?, ?)
            """,
            [
                event_id,
                timestamp,
                event.get("actor"),
                event["action"],
                event.get("outcome"),
                context_json,
                event.get("scope"),
                event.get("semantic_implication"),
                event.get("provenance_depth", 0),
                self.derivation_version,
            ],
        )
        return event_id

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        """Retrieve a single event by ID."""
        row = self._conn.execute(
            "SELECT event_id, timestamp, actor, action, outcome, context, provenance_depth, derivation_version FROM events WHERE event_id = ?",
            [event_id],
        ).fetchone()
        if row is None:
            return None
        return {
            "event_id": str(row[0]),
            "timestamp": str(row[1]),
            "actor": row[2],
            "action": row[3],
            "outcome": row[4],
            "context": json.loads(row[5]) if row[5] and row[5] != "" else None,
            "provenance_depth": row[6],
            "derivation_version": row[7],
        }

    def count_events(self) -> int:
        """Return total number of events."""
        row = self._conn.execute("SELECT COUNT(*) FROM events").fetchone()
        return row[0]

    def store_features(
        self,
        event_id: str,
        features: dict[str, Any],
        source: str,
        version: int,
    ) -> None:
        """Persist extracted perception features for replayability.

        Features are stored BEFORE the VM applies belief deltas, so replay
        can reconstruct theory state from the event log + this table without
        re-calling any LLM. Uses INSERT ... ON CONFLICT DO NOTHING so the
        first extraction wins — replay is deterministic even if the event is
        reprocessed (e.g. LLM returns different output on a second pass).
        event_id is the PK.
        """
        import hashlib
        import json as _json

        canonical = _json.dumps(
            {
                "alignment_score": features.get("alignment_score"),
                "confidence": features.get("confidence"),
                "semantic_implication": features.get("semantic_implication"),
            },
            sort_keys=True,
        )
        feature_hash = hashlib.sha256(canonical.encode()).hexdigest()
        self._conn.execute(
            """
            INSERT INTO event_features
                (event_id, perception_version, perception_source,
                 alignment_score, confidence, semantic_implication, feature_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (event_id) DO NOTHING
            """,
            [
                event_id,
                version,
                source,
                features["alignment_score"],
                features["confidence"],
                features["semantic_implication"],
                feature_hash,
            ],
        )

    def get_stored_features(self, event_id: str) -> dict[str, Any] | None:
        """Retrieve persisted perception features for an event (replay path).

        Returns None if no features were stored. This is the replay source of
        truth — it never calls an LLM.
        """
        row = self._conn.execute(
            """
            SELECT alignment_score, confidence, semantic_implication,
                   perception_source, perception_version, feature_hash
            FROM event_features WHERE event_id = ?
            """,
            [event_id],
        ).fetchone()
        if row is None:
            return None
        return {
            "alignment_score": row[0],
            "confidence": row[1],
            "semantic_implication": row[2],
            "perception_source": row[3],
            "perception_version": row[4],
            "feature_hash": row[5],
        }

    def store_embedding(self, event_id: str, embedding: list[float], model_version: str = "text-embedding-3-small") -> None:
        """Store an embedding vector for an event.

        Uses INSERT OR REPLACE so reprocessing an event updates its embedding.
        """
        self._conn.execute(
            """
            INSERT OR REPLACE INTO event_embeddings (event_id, embedding, model_version)
            VALUES (?, ?, ?)
            """,
            [event_id, embedding, model_version],
        )

    def close(self) -> None:
        """Close the database connection, flushing WAL first."""
        try:
            self._conn.execute("CHECKPOINT")
        except Exception:
            pass
        self._conn.close()
