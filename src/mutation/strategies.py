"""Mutation strategies for theories.

Supports theory evolution through mutation operations:
- scope_expansion: Broaden the scope of a theory
- scope_contraction: Narrow the scope of a theory
- belief_adjustment: Adjust the support/counter log-odds
"""

import logging
import uuid
from typing import Any

import duckdb

logger = logging.getLogger(__name__)

# Scope hierarchy for expansion/contraction
SCOPE_HIERARCHY: dict[str, str] = {
    # narrow -> broad
    "authentication": "user_behavior",
    "data_access": "user_behavior",
    "user_behavior": "general",
    "system_health": "monitoring",
    "storage": "system_health",
    "networking": "system_health",
    "monitoring": "general",
}

# Reverse mapping for expansion targets
SCOPE_EXPANSION_TARGETS: dict[str, str] = {
    v: k for k, v in SCOPE_HIERARCHY.items()
}


class MutationStrategy:
    """Manages theory mutation operations.

    Mutation types:
        - scope_expansion: Broaden a theory's belief_scope
        - scope_contraction: Narrow a theory's belief_scope
        - belief_adjustment: Adjust support/counter log-odds

    Attributes:
        db: DuckDB connection.
    """

    def __init__(self, db: duckdb.DuckDBPyConnection):
        self.db = db

    def should_mutate(self, theory: dict[str, Any]) -> bool:
        """Determine if a theory is a good candidate for mutation.

        A theory should be mutated if:
            - It has moderate sample size (>= 5)
            - Support is neither very high nor very low

        Args:
            theory: Dictionary with theory state.

        Returns:
            True if the theory should be mutated.
        """
        sample_size = theory.get("sample_size", 0)
        support_lo = theory.get("support_log_odds", 0)

        if sample_size < 5:
            return False

        # Mutate if support is moderate (not strongly confirmed or refuted)
        return 0.0 < support_lo < 5.0

    def mutate(self, theory_id: str, mutation_type: str) -> str:
        """Apply a mutation to a theory.

        Args:
            theory_id: UUID of the theory to mutate.
            mutation_type: One of 'scope_expansion', 'scope_contraction',
                          'belief_adjustment'.

        Returns:
            UUID of the new mutated theory (the original is forked).

        Raises:
            ValueError: If theory not found or invalid mutation_type.
        """
        try:
            uuid.UUID(theory_id)
        except (ValueError, AttributeError):
            raise ValueError(f"Invalid theory_id: {theory_id}")

        # Get current theory
        row = self.db.execute(
            """
            SELECT statement, belief_scope, support_log_odds,
                   counter_log_odds, sample_size, derivation_version
            FROM working_theories WHERE theory_id = ?
            """,
            [theory_id],
        ).fetchone()

        if row is None:
            raise ValueError(f"Theory not found: {theory_id}")

        statement, scope, support_lo, counter_lo, sample_size, deriv_version = row
        child_id = str(uuid.uuid4())

        if mutation_type == "scope_expansion":
            new_scope = SCOPE_HIERARCHY.get(scope, scope)
            mod_desc = f"scope_expansion: {scope} -> {new_scope}"
            new_statement = f"{statement} [EXPANDED to {new_scope}]"
        elif mutation_type == "scope_contraction":
            # Find a narrower scope
            narrower = [k for k, v in SCOPE_HIERARCHY.items() if v == scope]
            new_scope = narrower[0] if narrower else scope
            mod_desc = f"scope_contraction: {scope} -> {new_scope}"
            new_statement = f"{statement} [CONTRACTED to {new_scope}]"
        elif mutation_type == "belief_adjustment":
            new_scope = scope
            # Slightly adjust support toward zero (theory revision)
            adjustment = -0.5 if support_lo > 0 else 0.5
            support_lo = support_lo + adjustment
            mod_desc = f"belief_adjustment: support_lo adjusted by {adjustment:+.1f}"
            new_statement = f"{statement} [BELIEF_ADJUSTED]"
        else:
            raise ValueError(
                f"Unknown mutation_type: {mutation_type}. "
                f"Valid types: scope_expansion, scope_contraction, belief_adjustment"
            )

        self.db.execute(
            """
            INSERT INTO working_theories
                (theory_id, statement, belief_scope, support_log_odds,
                 counter_log_odds, sample_size, derivation_version)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [child_id, new_statement, new_scope, support_lo,
             counter_lo, sample_size, deriv_version],
        )

        logger.info(
            "Mutated theory %s -> %s (%s)",
            theory_id[:8],
            child_id[:8],
            mod_desc,
        )
        return child_id
