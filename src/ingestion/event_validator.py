"""Event validator - validates raw events before ingestion."""

from typing import Any

VALID_ACTIONS = {"user_action", "system_event", "observation"}


class EventValidationError(Exception):
    """Raised when an event fails validation."""

    def __init__(self, field: str, reason: str):
        self.field = field
        self.reason = reason
        super().__init__(f"Event validation failed on '{field}': {reason}")


def validate_event(event: dict[str, Any]) -> None:
    """Validate an event dict. Raises EventValidationError on failure.

    Required fields:
      - action (str): must be one of VALID_ACTIONS
    Optional fields:
      - outcome (str)
      - context (dict)
      - actor (str)
      - timestamp (str, ISO format)
      - provenance_depth (int)
    """
    if not isinstance(event, dict):
        raise EventValidationError("event", "Event must be a dict")

    # Required: action
    action = event.get("action")
    if not action:
        raise EventValidationError("action", "Missing required field 'action'")
    if not isinstance(action, str):
        raise EventValidationError("action", f"Must be a string, got {type(action).__name__}")
    if action not in VALID_ACTIONS:
        raise EventValidationError(
            "action",
            f"Invalid action '{action}'. Must be one of: {sorted(VALID_ACTIONS)}",
        )

    # Optional: outcome
    outcome = event.get("outcome")
    if outcome is not None and not isinstance(outcome, str):
        raise EventValidationError("outcome", f"Must be a string or null, got {type(outcome).__name__}")

    # Optional: context
    context = event.get("context")
    if context is not None and not isinstance(context, dict):
        raise EventValidationError("context", f"Must be a dict or null, got {type(context).__name__}")

    # Optional: actor
    actor = event.get("actor")
    if actor is not None and not isinstance(actor, str):
        raise EventValidationError("actor", f"Must be a string or null, got {type(actor).__name__}")

    # Optional: provenance_depth
    depth = event.get("provenance_depth")
    if depth is not None and not isinstance(depth, int):
        raise EventValidationError("provenance_depth", f"Must be an int or null, got {type(depth).__name__}")
