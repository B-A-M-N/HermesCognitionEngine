"""Embedding generator - creates vector embeddings for semantic implications.

Backend priority:
  1. FastEmbed (local, no API key, ONNX-optimized)
  2. OpenAI API (requires API key)
  3. Deterministic stub (testing only)

FastEmbed uses BAAI/bge-small-en-v1.5 by default (384 dimensions).
The OpenAI fallback uses text-embedding-3-small (1536 dimensions).
The stub produces dimension-matched pseudo-vectors.
"""

import hashlib
import logging
import math
from typing import Any

from src.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)

# Default model dimensions
_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
_FASTEMBED_DIM = 384
_OPENAI_MODEL = "text-embedding-3-small"
_OPENAI_DIM = 1536


class EmbeddingGenerator:
    """Generates embeddings with automatic backend selection.

    Tries FastEmbed first (local, fast, free), falls back to OpenAI,
    then to stub for testing.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        use_stub: bool = False,
        timeout: float = 30.0,
        max_connections: int = 10,
        circuit_breaker: CircuitBreaker | None = None,
    ):
        self._breaker = circuit_breaker or CircuitBreaker(name="embedding-generator")
        self._fastembed_model = None
        self._client = None  # OpenAI HTTP client
        self.use_stub = use_stub
        self.model = model or _FASTEMBED_MODEL
        self.dim = _FASTEMBED_DIM

        # 1. Try FastEmbed (always preferred — local, free, fast)
        if not use_stub:
            try:
                from fastembed import TextEmbedding
                self._fastembed_model = TextEmbedding(self.model)
                self.dim = _FASTEMBED_DIM
                logger.info("Embedding backend: FastEmbed (%s, %d dims)", self.model, self.dim)
                return
            except Exception as e:
                logger.debug("FastEmbed unavailable: %s", e)

        # 2. Try OpenAI API (if key provided)
        if not use_stub and api_key:
            try:
                import httpx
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
                self.model = model or _OPENAI_MODEL
                self.dim = _OPENAI_DIM
                logger.info("Embedding backend: OpenAI (%s, %d dims)", self.model, self.dim)
                return
            except Exception as e:
                logger.debug("OpenAI client init failed: %s", e)

        # 3. Stub fallback
        self.model = "stub"
        self.dim = _FASTEMBED_DIM
        logger.info("Embedding backend: stub (%d dims)", self.dim)

    def generate(self, text: str) -> list[float]:
        """Generate an embedding vector (sync, thread-safe)."""
        # FastEmbed path
        if self._fastembed_model is not None:
            try:
                embeddings = list(self._fastembed_model.embed([text]))
                return [round(float(v), 6) for v in embeddings[0]]
            except Exception as e:
                logger.error("FastEmbed failed: %s, falling back", e)
                return self._stub_embed(text)

        # OpenAI path
        if self._client is not None:
            if not self._breaker.allow_request():
                logger.warning("Circuit OPEN for embedding, using stub")
                return self._stub_embed(text)
            try:
                response = self._client.post(
                    "/embeddings",
                    json={"model": self.model, "input": text},
                )
                response.raise_for_status()
                self._breaker.record_success()
                return response.json()["data"][0]["embedding"]
            except Exception as e:
                self._breaker.record_failure()
                logger.error("OpenAI embedding failed: %s, using stub", e)
                return self._stub_embed(text)

        # Stub path
        return self._stub_embed(text)

    def _stub_embed(self, text: str) -> list[float]:
        """Deterministic pseudo-embedding for testing."""
        vec = []
        for i in range(self.dim):
            seed = hashlib.sha256(f"{text}:{i}".encode()).hexdigest()
            val = int(seed[:8], 16) / 0xFFFFFFFF
            val = val * 2 - 1
            vec.append(round(val, 6))
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [round(v / norm, 6) for v in vec]
        return vec

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def close(self) -> None:
        if self._client:
            self._client.close()
