"""Perception layer — feature extraction and validation.

Exports the shared validation used by all perception modes to consume
``_hermes_perception`` envelopes safely. The envelope is a reserved internal
field on ``event.context`` that carries pre-extracted perception features
(e.g. from the hermes-agent plugin's LLM). It is NEVER blindly trusted —
it is validated against range and type constraints before use.

Envelope shape:
    {
        "_hermes_perception": {
            "alignment_score": float in [-1.0, 1.0],
            "confidence": float in [0.0, 1.0],
            "semantic_implication": non-empty string (bounded length),
            "perception_source": non-empty string,
            "perception_version": int (must be a known version)
        }
    }
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

KNOWN_PERCEPTION_VERSIONS = {1}
MAX_SEMANTIC_IMPLICATION_LEN = 1000


def validate_perception_envelope(env: Any) -> dict[str, Any] | None:
    """Validate a ``_hermes_perception`` envelope.

    Returns a normalized features dict (with engine-expected keys) if the
    envelope is valid, or None if validation fails. On failure, logs a warning.

    The returned dict includes ``perception_source`` and ``perception_version``
    so callers can persist provenance. ``anomaly_score``, ``detected_patterns``,
    and ``suggested_theory`` default to neutral — the envelope intentionally
    carries only the fields needed for belief updates.
    """
    if not isinstance(env, dict):
        logger.warning("Rejected _hermes_perception: not a dict")
        return None

    # --- alignment_score: float in [-1.0, 1.0] ---
    alignment = env.get("alignment_score")
    try:
        alignment = float(alignment)
    except (TypeError, ValueError):
        logger.warning("Rejected _hermes_perception: alignment_score not numeric (%r)", alignment)
        return None
    if not -1.0 <= alignment <= 1.0:
        logger.warning("Rejected _hermes_perception: alignment_score %.4f out of [-1, 1]", alignment)
        return None

    # --- confidence: float in [0.0, 1.0] ---
    confidence = env.get("confidence")
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        logger.warning("Rejected _hermes_perception: confidence not numeric (%r)", confidence)
        return None
    if not 0.0 <= confidence <= 1.0:
        logger.warning("Rejected _hermes_perception: confidence %.4f out of [0, 1]", confidence)
        return None

    # --- semantic_implication: non-empty string, bounded ---
    implication = env.get("semantic_implication")
    if not isinstance(implication, str) or not implication.strip():
        logger.warning("Rejected _hermes_perception: semantic_implication missing or empty")
        return None
    if len(implication) > MAX_SEMANTIC_IMPLICATION_LEN:
        logger.warning("Rejected _hermes_perception: semantic_implication too long (%d)", len(implication))
        return None

    # --- perception_version: must be a known version ---
    version = env.get("perception_version")
    if isinstance(version, bool) or not isinstance(version, (int, float)):
        logger.warning("Rejected _hermes_perception: perception_version not numeric (%r)", version)
        return None
    if version != 1:
        logger.warning("Rejected _hermes_perception: unknown perception_version %r", version)
        return None

    # --- perception_source: non-empty string ---
    source = env.get("perception_source")
    if not isinstance(source, str) or not source.strip():
        logger.warning("Rejected _hermes_perception: perception_source missing or empty")
        return None

    return {
        "alignment_score": alignment,
        "confidence": confidence,
        "semantic_implication": implication,
        "anomaly_score": 0.0,
        "detected_patterns": [],
        "suggested_theory": None,
        "perception_source": source,
        "perception_version": 1,
    }


def extract_validated_envelope(event: dict[str, Any]) -> dict[str, Any] | None:
    """Extract and validate ``_hermes_perception`` from an event's context.

    Returns the normalized features dict if a valid envelope is present,
    or None if the event has no envelope or the envelope fails validation.
    """
    context = event.get("context")
    if not isinstance(context, dict):
        return None
    env = context.get("_hermes_perception")
    if env is None:
        return None
    return validate_perception_envelope(env)
