"""LLM perception layer - extracts theory-agnostic features using an LLM.

Uses sync HTTP with connection pooling and circuit breaker for production resilience.
The LLM is used ONLY as a perceptual feature extractor. It never:
- References specific theories
- Assigns truth values
- Outputs discrete evidence types
- Makes classifications
"""

import json
import logging
from typing import Any

import httpx

from src.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)

PERCEPTION_PROMPT = """Analyze this event and extract theory-agnostic features.

Event:
Action: {action}
Outcome: {outcome}
Context: {context}

Extract the following continuous features:
1. alignment_score (float -1.0 to 1.0): How aligned is this with general system goals?
2. confidence (float 0.0 to 1.0): How certain are you about this assessment?
3. semantic_implication (string): Brief description of what this event implies
4. anomaly_score (float 0.0 to 1.0): How unusual or unexpected is this event? (0.0 = routine, 1.0 = highly anomalous)
5. detected_patterns (list of strings): Any patterns you notice in this event (e.g. "repeated failure", "new behavior type"). Empty list if nothing notable.
6. suggested_theory (string or null): If this event suggests a new hypothesis or theory, state it briefly. null if the event is routine.

Do NOT:
- Reference specific theories
- Assign truth values
- Make classifications
- Output discrete evidence types

Return JSON with these exact keys:
{{
    "alignment_score": <float>,
    "confidence": <float>,
    "semantic_implication": "<string>",
    "anomaly_score": <float>,
    "detected_patterns": ["<string>", ...],
    "suggested_theory": "<string>" or null
}}
"""


class LLMPerceiver:
    """Calls an LLM to extract theory-agnostic features from events.

    Uses sync HTTP with connection pooling and circuit breaker.
    Falls back to deterministic stub if circuit is open.
    Safe to call from both sync and async contexts (FastAPI runs sync
    endpoints in a threadpool by default).
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        timeout: float = 30.0,
        max_connections: int = 10,
        circuit_breaker: CircuitBreaker | None = None,
    ):
        self.model = model
        self.temperature = temperature
        self._breaker = circuit_breaker or CircuitBreaker(name="llm-perceiver")
        # Sync client with connection pooling — safe from any thread/context
        limits = httpx.Limits(max_connections=max_connections, max_keepalive_connections=5)
        self._client = httpx.Client(
            base_url=base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(timeout, connect=5.0),
            limits=limits,
        )

    def extract_features(self, event: dict[str, Any]) -> dict[str, Any]:
        """Extract features from an event using the LLM (sync, thread-safe)."""
        if not self._breaker.allow_request():
            logger.warning("Circuit OPEN for LLM perceiver, using fallback")
            return self._fallback_features(event)

        prompt = PERCEPTION_PROMPT.format(
            action=event.get("action", "unknown"),
            outcome=event.get("outcome", "unknown"),
            context=json.dumps(event.get("context", {}), default=str),
        )

        try:
            response = self._client.post(
                "/chat/completions",
                json={
                    "model": self.model,
                    "temperature": self.temperature,
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                },
            )
            response.raise_for_status()
            self._breaker.record_success()

            content = response.json()["choices"][0]["message"]["content"]
            features = json.loads(content)
            return self._validate_and_clamp(features, event)

        except Exception as e:
            self._breaker.record_failure()
            logger.error("LLM perception failed: %s, using fallback", e)
            return self._fallback_features(event)

    def _validate_and_clamp(self, features: dict, event: dict) -> dict[str, Any]:
        """Validate and clamp LLM output.

        Constructs a fresh dict with ONLY the allowed feature keys, so the
        LLM cannot inject disallowed fields (e.g. ``evidence_type``,
        ``supporting``, ``counter``). The VM is the sole component that
        discretizes evidence — perception output must be continuous and
        theory-agnostic.
        """
        if "alignment_score" not in features:
            raise ValueError("LLM output missing 'alignment_score'")
        if "confidence" not in features:
            raise ValueError("LLM output missing 'confidence'")
        if "semantic_implication" not in features:
            raise ValueError("LLM output missing 'semantic_implication'")

        alignment_score = max(-1.0, min(1.0, float(features["alignment_score"])))
        confidence = max(0.0, min(1.0, float(features["confidence"])))
        semantic_implication = str(features["semantic_implication"])

        # Richer schema fields (optional, with defaults)
        anomaly_score = max(0.0, min(1.0, float(features.get("anomaly_score", 0.0))))
        patterns = features.get("detected_patterns", [])
        if not isinstance(patterns, list):
            patterns = [str(patterns)] if patterns else []
        detected_patterns = [str(p) for p in patterns[:10]]  # Cap at 10
        suggested_theory = features.get("suggested_theory") or None

        logger.info(
            "LLM perception: action=%s outcome=%s -> alignment=%.3f confidence=%.3f anomaly=%.3f",
            event.get("action"),
            event.get("outcome"),
            alignment_score,
            confidence,
            anomaly_score,
        )
        # Fresh dict — unknown keys from the LLM JSON are dropped
        return {
            "alignment_score": alignment_score,
            "confidence": confidence,
            "semantic_implication": semantic_implication,
            "anomaly_score": anomaly_score,
            "detected_patterns": detected_patterns,
            "suggested_theory": suggested_theory,
        }

    def _fallback_features(self, event: dict[str, Any]) -> dict[str, Any]:
        """Deterministic fallback when LLM is unavailable.
        Uses continuous values, not discrete truth assignments.
        """
        outcome = event.get("outcome", "")
        # Continuous alignment based on outcome semantics
        alignment_map = {"success": 0.5, "failure": -0.5, "unknown": 0.0}
        alignment = alignment_map.get(outcome, 0.0)
        return {
            "alignment_score": alignment,
            "confidence": 0.6,
            "semantic_implication": f"{event.get('action', 'unknown')}:{outcome or 'unknown'}",
            "anomaly_score": 0.0,
            "detected_patterns": [],
            "suggested_theory": None,
        }

    def generate_text(self, prompt: str, system: str = "", max_tokens: int = 200) -> str | None:
        """Generate text from a prompt. General-purpose LLM call for non-perception tasks.

        Used by TheoryRefiner, TheoryGenerator, and other subsystems that need
        LLM text generation without the perception schema constraints.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.
            max_tokens: Maximum tokens in the response.

        Returns:
            The generated text, or None on failure.
        """
        if not self._breaker.allow_request():
            logger.warning("Circuit OPEN for LLM text generation")
            return None

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self._client.post(
                "/chat/completions",
                json={
                    "model": self.model,
                    "temperature": self.temperature,
                    "messages": messages,
                    "max_tokens": max_tokens,
                },
            )
            response.raise_for_status()
            self._breaker.record_success()

            content = response.json()["choices"][0]["message"]["content"]
            return content.strip() if content else None

        except Exception as e:
            self._breaker.record_failure()
            logger.error("LLM text generation failed: %s", e)
            return None

    def close(self) -> None:
        self._client.close()
