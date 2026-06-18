"""Deterministic stub for LLM perception - returns predictable features for testing."""

import hashlib
import json
from typing import Any


def _hash_event(event: dict[str, Any]) -> str:
    """Create a deterministic hash of the event for reproducible stub output."""
    canonical = json.dumps(event, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def extract_features(event: dict[str, Any]) -> dict[str, Any]:
    """Extract theory-agnostic features deterministically from an event.

    This is a deterministic stub that replaces the LLM perception layer
    for offline testing. It returns predictable features based on action/outcome.

    Returns dict with keys:
        - alignment_score (float, -1.0 to 1.0)
        - confidence (float, 0.0 to 1.0)
        - semantic_implication (str)
    """
    action = event.get("action", "")
    outcome = event.get("outcome", "")
    context = event.get("context", {})

    # Deterministic feature extraction based on action/outcome patterns
    if outcome == "success":
        alignment_score = 0.7
        confidence = 0.8
    elif outcome == "failure":
        alignment_score = -0.6
        confidence = 0.75
    elif outcome == "partial":
        alignment_score = 0.1
        confidence = 0.5
    else:
        alignment_score = 0.0
        confidence = 0.3

    # Adjust based on action type
    if action == "user_action":
        alignment_score *= 1.0
    elif action == "system_event":
        alignment_score *= 0.5
        confidence *= 0.9
    elif action == "observation":
        alignment_score *= 0.3
        confidence *= 0.6

    # Clamp values
    alignment_score = max(-1.0, min(1.0, alignment_score))
    confidence = max(0.0, min(1.0, confidence))

    # Generate semantic implication
    actor = event.get("actor", "unknown")
    semantic_implication = f"{actor} performed {action} with outcome {outcome}"

    if context:
        key_info = ", ".join(f"{k}={v}" for k, v in list(context.items())[:3])
        semantic_implication += f" ({key_info})"

    return {
        "alignment_score": round(alignment_score, 4),
        "confidence": round(confidence, 4),
        "semantic_implication": semantic_implication,
        # Richer schema fields (v0 defaults — stub returns neutral values)
        "anomaly_score": 0.0,
        "detected_patterns": [],
        "suggested_theory": None,
    }
