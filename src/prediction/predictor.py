"""Prediction engine.

Makes predictions based on theory state and event contexts, and
validates those predictions against actual outcomes.
"""

import logging
import math
import uuid
from datetime import datetime, timezone
from typing import Any

import duckdb

logger = logging.getLogger(__name__)


class Predictor:
    """Generates and validates predictions based on theory state.

    Predictions are based on the log-odds of a theory, converted to
    a probability. As events are processed, predictions can be validated
    against actual outcomes.

    Attributes:
        db: DuckDB connection.
        _ensure_table: Creates the predictions table if needed.
    """

    def __init__(self, db: duckdb.DuckDBPyConnection):
        self.db = db
        self._ensure_table()

    def _ensure_table(self) -> None:
        """Create the predictions table if it doesn't exist."""
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id UUID PRIMARY KEY,
                theory_id UUID NOT NULL,
                event_context TEXT,
                predicted_probability FLOAT NOT NULL,
                predicted_outcome VARCHAR(50),
                actual_outcome VARCHAR(50),
                accuracy FLOAT,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                validated_at TIMESTAMPTZ
            )
        """)

    def _log_odds_to_probability(self, log_odds: float) -> float:
        """Convert log-odds to a probability in [0, 1].

        Args:
            log_odds: The log-odds value.

        Returns:
            Probability value between 0 and 1.
        """
        try:
            prob = 1.0 / (1.0 + math.exp(-log_odds))
        except (OverflowError, ValueError):
            prob = 1.0 if log_odds > 0 else 0.0
        return round(prob, 4)

    def make_prediction(
        self, theory_id: str, event_context: str = ""
    ) -> dict[str, Any]:
        """Generate a prediction based on a theory's current state.

        The predicted probability is derived from the theory's
        support_log_odds converted from log-odds space.

        Args:
            theory_id: The UUID of the theory making the prediction.
            event_context: Optional string describing the event context.

        Returns:
            Dictionary with prediction details including:
            - prediction_id: UUID of the prediction
            - theory_id: UUID of the theory
            - predicted_probability: Probability of a positive outcome
            - predicted_outcome: 'success' or 'failure'
        """
        try:
            uuid.UUID(theory_id)
        except (ValueError, AttributeError):
            raise ValueError(f"Invalid theory_id: {theory_id}")

        row = self.db.execute(
            """
            SELECT support_log_odds, counter_log_odds
            FROM working_theories WHERE theory_id = ?
            """,
            [theory_id],
        ).fetchone()

        if row is None:
            raise ValueError(f"Theory not found: {theory_id}")

        support_lo = row[0] or 0.0
        counter_lo = row[1] or 0.0

        # Predicted probability from support vs counter
        net_log_odds = support_lo - counter_lo
        probability = self._log_odds_to_probability(net_log_odds)
        predicted_outcome = "success" if probability >= 0.5 else "failure"

        prediction_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)

        self.db.execute(
            """
            INSERT INTO predictions
                (prediction_id, theory_id, event_context,
                 predicted_probability, predicted_outcome, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [prediction_id, theory_id, event_context,
             probability, predicted_outcome, now],
        )

        logger.info(
            "Prediction %s: theory=%s prob=%.4f outcome=%s",
            prediction_id[:8],
            theory_id[:8],
            probability,
            predicted_outcome,
        )

        return {
            "prediction_id": prediction_id,
            "theory_id": theory_id,
            "predicted_probability": probability,
            "predicted_outcome": predicted_outcome,
            "event_context": event_context,
        }

    def validate_prediction(
        self, prediction_id: str, actual_event: dict[str, Any]
    ) -> float:
        """Validate a prediction against the actual outcome.

        Accuracy is computed as:
        - 1.0 if the predicted outcome matches the actual outcome
        - 0.0 if it does not match

        Args:
            prediction_id: UUID of the prediction to validate.
            actual_event: Dictionary with at least an 'outcome' key.

        Returns:
            Accuracy score (0.0 to 1.0).
        """
        actual_outcome = actual_event.get("outcome", "")

        row = self.db.execute(
            """
            SELECT predicted_outcome FROM predictions
            WHERE prediction_id = ?
            """,
            [prediction_id],
        ).fetchone()

        if row is None:
            raise ValueError(f"Prediction not found: {prediction_id}")

        predicted_outcome = row[0]
        accuracy = 1.0 if predicted_outcome == actual_outcome else 0.0

        now = datetime.now(timezone.utc)
        self.db.execute(
            """
            UPDATE predictions
            SET actual_outcome = ?, accuracy = ?, validated_at = ?
            WHERE prediction_id = ?
            """,
            [actual_outcome, accuracy, now, prediction_id],
        )

        logger.info(
            "Validated prediction %s: predicted=%s actual=%s accuracy=%.1f",
            prediction_id[:8],
            predicted_outcome,
            actual_outcome,
            accuracy,
        )
        return accuracy
