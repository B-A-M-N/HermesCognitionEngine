"""Deterministic VM kernel - computes belief updates from features.

This is the core epistemic engine. All computation is pure and deterministic:
same inputs always produce same outputs. No randomness, no LLM involvement.

The VM computes:
1. raw_delta = alignment_score * confidence * relevance
2. Applies provenance decay: 0.5 ^ depth
3. Applies hysteresis: micro-deltas discarded as noise
4. Discretizes to evidence type: supporting/counter/neutral
"""

import logging
import math
import re
from typing import Any

from src.control.bounded_elasticity import calculate_hysteresis_threshold

logger = logging.getLogger(__name__)

# Evidence type thresholds
SUPPORTING_THRESHOLD = 0.1
COUNTER_THRESHOLD = -0.1


def compute_effective_delta(
    alignment_score: float,
    confidence: float,
    relevance: float,
    provenance_depth: int,
    current_support_log_odds: float,
    current_sample_size: int,
    hysteresis_threshold: float | None = None,
) -> tuple[float, str]:
    """Compute effective delta and evidence type.

    Uses dynamic hysteresis (bounded elasticity) that scales with theory
    maturity: new theories are sensitive, mature theories resist noise.
    An optional hysteresis_threshold override allows TheoryCooler to
    elevate the threshold for oscillating theories.

    Args:
        alignment_score: -1.0 to 1.0 (direction and strength of alignment)
        confidence: 0.0 to 1.0 (certainty of the feature extraction)
        relevance: 0.0 to 1.0 (how relevant this event is to the theory)
        provenance_depth: int (how many hops from original observation)
        current_support_log_odds: current state of the theory
        current_sample_size: number of evidence items so far
        hysteresis_threshold: Optional override for the hysteresis threshold.
            When provided (e.g. by TheoryCooler), this value is used instead
            of the default bounded-elasticity calculation.

    Returns:
        (effective_delta, evidence_type) where evidence_type is one of:
        "supporting", "counter", "neutral"
    """
    # 1. Compute raw delta
    raw_delta = alignment_score * confidence * relevance

    # 2. Apply provenance decay
    provenance_decay = 0.5 ** provenance_depth
    decayed_delta = raw_delta * provenance_decay

    # 3. Apply DYNAMIC hysteresis (bounded elasticity)
    if hysteresis_threshold is None:
        hysteresis_threshold = calculate_hysteresis_threshold(current_sample_size)

    if abs(decayed_delta) < hysteresis_threshold:
        logger.debug(
            "Hysteresis filtered: |%.6f| < %.6f (sample_size=%d)",
            decayed_delta,
            hysteresis_threshold,
            current_sample_size,
        )
        return 0.0, "neutral"

    # 4. Discretize to evidence type
    if decayed_delta > SUPPORTING_THRESHOLD:
        evidence_type = "supporting"
    elif decayed_delta < COUNTER_THRESHOLD:
        evidence_type = "counter"
    else:
        evidence_type = "neutral"

    logger.debug(
        "VM computed: raw=%.4f decayed=%.4f type=%s (depth=%d samples=%d)",
        raw_delta, decayed_delta, evidence_type, provenance_depth, current_sample_size,
    )

    return decayed_delta, evidence_type


def compute_relevance(
    theory_statement: str,
    semantic_implication: str,
    embedding_relevance: float | None = None,
) -> float:
    """Compute relevance between a theory and an event.

    Combines two signals:
      1. Word-overlap heuristic (Jaccard + key phrase boost) — fast, always available.
      2. Embedding cosine similarity — semantic, requires stored embeddings.

    When embedding_relevance is provided, it is blended with the word-overlap
    score. The embedding score is weighted higher (0.7) because it captures
    semantic meaning, while word overlap (0.3) catches exact keyword matches
    that embeddings might miss.

    Args:
        theory_statement: The theory's text.
        semantic_implication: The event's semantic implication string.
        embedding_relevance: Optional cosine similarity from Tier 2 routing.
            Float between 0.0 and 1.0. When None, falls back to word-overlap only.

    Returns:
        Relevance score between 0.1 and 1.0.
    """
    # Word-overlap heuristic — tokenize on non-alpha to split
    # "user_action" into {"user", "action"} and normalise plurals.
    theory_text = theory_statement.lower()
    implication_text = semantic_implication.lower()
    theory_words = set(re.findall(r"[a-z]+", theory_text))
    implication_words = set(re.findall(r"[a-z]+", implication_text))

    if not theory_words or not implication_words:
        word_overlap = 0.1
    else:
        overlap = len(theory_words & implication_words)
        total = len(theory_words | implication_words)
        word_overlap = max(0.1, overlap / total)

        # Boost for key phrase matches (substring check catches
        # morphological variants like "success" in "successful")
        key_phrases = ["success", "failure", "error", "stable", "reliable", "user", "system"]
        for phrase in key_phrases:
            if phrase in theory_text and phrase in implication_text:
                word_overlap = min(1.0, word_overlap + 0.2)

    # Blend with embedding similarity when available
    if embedding_relevance is not None and embedding_relevance > 0.0:
        # Weighted blend: 70% embedding, 30% word overlap
        blended = 0.7 * embedding_relevance + 0.3 * word_overlap
        return round(max(0.1, min(1.0, blended)), 4)

    return round(max(0.1, word_overlap), 4)
