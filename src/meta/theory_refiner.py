"""LLM-driven theory refinement — improves theory statements from evidence.

During maintenance, for theories with enough evidence, gathers recent
events and asks the LLM to refine the theory statement. This is a batch
operation — one LLM call per theory, not per event.

The LLM is called only during maintenance cycles (every N events),
keeping the hot path deterministic and fast.

When the LLM is not configured (stub mode), this is a no-op.

Uses Jinja2 templates for prompt construction.
"""

import logging
import uuid
from typing import Any

import duckdb
from jinja2 import Template

logger = logging.getLogger(__name__)

REFINEMENT_PROMPT_TEMPLATE = Template("""\
You are refining a theory statement based on accumulated evidence.

Current theory: "{{ current_statement }}"
Scope: {{ belief_scope }}
Support log-odds: {{ "%.2f"|format(support_log_odds) }}
Counter log-odds: {{ "%.2f"|format(counter_log_odds) }}
Total evidence: {{ sample_size }} events

Recent evidence:
{% for ev in evidence %}
  - {{ ev.evidence_type }} evidence: {{ ev.action }}→{{ ev.outcome }}{% if ev.semantic_implication %}
    "{{ ev.semantic_implication[:80] }}"{% endif %}

{% endfor %}
Based on this evidence, refine the theory statement to be more accurate and specific.
The statement should be a concise claim about what this theory explains.
Do NOT add prefixes like "[auto]" or "[refined]".
Return ONLY the refined statement text, nothing else.""")


class TheoryRefiner:
    """Refines theory statements using the LLM based on accumulated evidence.

    Attributes:
        db: DuckDB connection.
        llm_perceiver: Optional LLM perceiver for making refinement calls.
        min_sample_size: Minimum evidence before attempting refinement.
        max_evidence_events: How many recent events to send to the LLM.
        refinement_interval: Only refine theories whose last refinement
            was at least this many maintenance cycles ago (prevents thrashing).
    """

    def __init__(
        self,
        db: duckdb.DuckDBPyConnection,
        llm_perceiver=None,
        min_sample_size: int = 10,
        max_evidence_events: int = 20,
    ):
        self.db = db
        self.llm_perceiver = llm_perceiver
        self.min_sample_size = min_sample_size
        self.max_evidence_events = max_evidence_events

    def refine_all(self) -> list[dict[str, Any]]:
        """Refine all eligible theories. Returns list of refinements made.

        A theory is eligible if:
          - sample_size >= min_sample_size
          - LLM perceiver is available (not in stub mode)
          - Theory statement doesn't start with '[auto]' (auto-generated
            theories need to accumulate evidence first)

        Each refinement:
          1. Gathers recent evidence events for the theory
          2. Sends them to the LLM with a refinement prompt
          3. If the LLM proposes a different statement, updates the theory
        """
        if self.llm_perceiver is None:
            logger.debug("No LLM perceiver available, skipping theory refinement")
            return []

        theories = self._get_eligible_theories()
        if not theories:
            return []

        refinements = []
        for theory in theories:
            result = self._refine_theory(theory)
            if result:
                refinements.append(result)

        if refinements:
            logger.info("Refined %d theories", len(refinements))

        return refinements

    def _get_eligible_theories(self) -> list[dict[str, Any]]:
        """Get theories eligible for refinement."""
        try:
            rows = self.db.execute(
                """
                SELECT theory_id, statement, belief_scope,
                       support_log_odds, counter_log_odds, sample_size
                FROM working_theories
                WHERE retired_at IS NULL
                  AND sample_size >= ?
                  AND statement NOT LIKE '[auto]%'
                ORDER BY sample_size DESC
                LIMIT 10
                """,
                [self.min_sample_size],
            ).fetchall()
        except Exception:
            return []

        return [
            {
                "theory_id": str(r[0]),
                "statement": r[1],
                "belief_scope": r[2],
                "support_log_odds": r[3] or 0.0,
                "counter_log_odds": r[4] or 0.0,
                "sample_size": r[5] or 0,
            }
            for r in rows
        ]

    def _refine_theory(self, theory: dict[str, Any]) -> dict[str, Any] | None:
        """Attempt to refine a single theory using the LLM.

        Returns refinement details if the statement was updated, None otherwise.
        """
        theory_id = theory["theory_id"]
        old_statement = theory["statement"]

        # Gather evidence
        evidence = self._gather_evidence(theory_id)
        if not evidence:
            return None

        # Build the refinement prompt
        prompt = self._build_refinement_prompt(old_statement, evidence, theory)

        # Call the LLM
        try:
            new_statement = self._call_llm(prompt)
        except Exception as e:
            logger.debug("LLM refinement failed for %s: %s", theory_id[:8], e)
            return None

        if not new_statement or new_statement.strip() == old_statement.strip():
            return None

        # Update the theory
        try:
            self.db.execute(
                """
                UPDATE working_theories
                SET statement = ?,
                    last_refined_at = NOW(),
                    refinement_count = refinement_count + 1
                WHERE theory_id = ?
                """,
                [new_statement.strip(), theory_id],
            )
            logger.info(
                "Refined theory %s: '%s' → '%s'",
                theory_id[:8],
                old_statement[:40],
                new_statement[:40],
            )
            return {
                "theory_id": theory_id,
                "old_statement": old_statement,
                "new_statement": new_statement.strip(),
                "evidence_count": len(evidence),
            }
        except Exception as e:
            logger.error("Failed to update theory %s: %s", theory_id[:8], e)
            return None

    def _gather_evidence(self, theory_id: str) -> list[dict[str, Any]]:
        """Gather recent evidence events for a theory."""
        try:
            rows = self.db.execute(
                """
                SELECT e.event_id, e.action, e.outcome, e.context,
                       e.semantic_implication, el.evidence_type, el.effective_delta
                FROM evidence_links el
                JOIN events e ON el.event_id = e.event_id
                WHERE el.theory_id = ?
                ORDER BY el.timestamp DESC
                LIMIT ?
                """,
                [theory_id, self.max_evidence_events],
            ).fetchall()
        except Exception:
            return []

        return [
            {
                "event_id": str(r[0]),
                "action": r[1],
                "outcome": r[2],
                "context": r[3],
                "semantic_implication": r[4],
                "evidence_type": r[5],
                "effective_delta": r[6],
            }
            for r in rows
        ]

    def _build_refinement_prompt(
        self,
        current_statement: str,
        evidence: list[dict[str, Any]],
        theory: dict[str, Any],
    ) -> str:
        """Build a refinement prompt using Jinja2 template."""
        return REFINEMENT_PROMPT_TEMPLATE.render(
            current_statement=current_statement,
            belief_scope=theory["belief_scope"],
            support_log_odds=theory["support_log_odds"],
            counter_log_odds=theory["counter_log_odds"],
            sample_size=theory["sample_size"],
            evidence=evidence[:10],  # Cap at 10 for prompt size
        )

    def _call_llm(self, prompt: str) -> str | None:
        """Call the LLM with a refinement prompt.

        Uses the perceiver's generate_text() method — no direct client access.
        Returns the refined statement or None on failure.
        """
        if not self.llm_perceiver or not hasattr(self.llm_perceiver, "generate_text"):
            return None

        try:
            return self.llm_perceiver.generate_text(
                prompt=prompt,
                system="You are a precise theory refinement assistant. Return only the refined statement.",
                max_tokens=200,
            )
        except Exception as e:
            logger.debug("LLM refinement call failed: %s", e)
            return None
