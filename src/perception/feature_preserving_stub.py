"""Feature-preserving stub perceiver — consumes validated perception envelopes.

In ``feature_stub`` mode, this perceiver checks whether the ingested event
carries a validated ``_hermes_perception`` envelope (e.g. extracted by the
hermes-agent plugin's own LLM). If present and valid, those features are used
directly — the engine does not waste already-produced perception.

If no valid envelope is present, the perceiver falls back to the deterministic
stub. This keeps ``feature_stub`` mode cheap, deterministic, and testable
while allowing the engine to learn from plugin-extracted features without
enabling full engine-side LLM perception.

This perceiver NEVER calls an LLM and NEVER emits discrete evidence labels.
The VM remains the sole component that discretizes evidence.
"""

from __future__ import annotations

from typing import Any

from src.perception import extract_validated_envelope
from src.perception.deterministic_stub import extract_features as stub_extract_features


class FeaturePreservingStubPerceiver:
    """Envelope-first perceiver with deterministic-stub fallback."""

    def extract_features(self, event: dict[str, Any]) -> dict[str, Any]:
        """Return validated envelope features if present, else stub features.

        The returned dict always carries ``perception_source`` and
        ``perception_version`` so the engine can persist provenance.
        """
        validated = extract_validated_envelope(event)
        if validated is not None:
            return validated
        features = stub_extract_features(event)
        features["perception_source"] = "deterministic_stub"
        features["perception_version"] = 1
        return features
