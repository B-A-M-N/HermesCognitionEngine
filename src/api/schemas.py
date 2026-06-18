"""Pydantic models for API request/response validation.

Defines all schema models used by the Hermes Cognition Engine REST API.
Each model includes validation, documentation, and example values.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Event schemas
# ---------------------------------------------------------------------------

class EventCreate(BaseModel):
    """Schema for ingesting a new event into the cognition engine.

    Attributes:
        action: The type of event (user_action, system_event, observation).
        outcome: Optional outcome description (e.g. "success", "failure").
        context: Optional free-form metadata dict.
        actor: Optional identifier for the actor that triggered the event.
        provenance_depth: Hops from the original observation (default 0).
        timestamp: Optional ISO-8601 timestamp (defaults to now).
    """

    action: str = Field(
        ...,
        description="Event action type",
        examples=["user_action", "system_event", "observation"],
    )
    outcome: Optional[str] = Field(
        None,
        description="Outcome of the event",
        examples=["success", "failure"],
    )
    context: Optional[dict[str, Any]] = Field(
        None,
        description="Arbitrary context metadata",
        examples=[{"user_id": "123", "session": "abc"}],
    )
    actor: Optional[str] = Field(
        None,
        description="Actor that triggered the event",
        examples=["user:alice", "service:inference"],
    )
    scope: Optional[str] = Field(
        None,
        description="Scope/domain of the event (e.g. 'authentication', 'database')",
        examples=["authentication", "database", "general"],
    )
    provenance_depth: int = Field(
        0,
        ge=0,
        description="Provenance decay depth (hops from original observation)",
    )
    timestamp: Optional[datetime] = Field(
        None,
        description="ISO-8601 timestamp (defaults to current UTC time)",
    )


class EventResponse(BaseModel):
    """Response after successfully ingesting an event."""

    event_id: str = Field(..., description="UUID of the ingested event")
    candidates_found: int = Field(..., description="Number of theory candidates found")
    deltas_applied: int = Field( ..., description="Number of deltas applied to theories")
    results: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Per-theory delta results",
    )


# ---------------------------------------------------------------------------
# Theory schemas
# ---------------------------------------------------------------------------

class TheoryResponse(BaseModel):
    """Summary representation of a theory."""

    theory_id: str = Field(..., description="Theory UUID")
    statement: str = Field(..., description="Theory statement text")
    belief_scope: Optional[str] = Field(None, description="Scope of the belief")
    support_log_odds: float = Field(..., description="Current support log-odds")
    counter_log_odds: float = Field(..., description="Current counter log-odds")
    sample_size: int = Field(..., description="Number of evidence items consumed")
    derivation_version: int = Field(..., description="Derivation pipeline version")
    created_at: Optional[str] = Field(None, description="Creation timestamp")


class TheoryDetailResponse(TheoryResponse):
    """Detailed theory representation (same as summary for now, extensible)."""

    temporal_stability: Optional[float] = Field(
        None, description="Temporal stability score"
    )


# ---------------------------------------------------------------------------
# Audit schemas
# ---------------------------------------------------------------------------

class AuditEntry(BaseModel):
    """Single entry in an audit trail."""

    event_id: str
    action: str
    outcome: Optional[str] = None
    evidence_type: str
    effective_delta: float
    timestamp: Optional[str] = None
    actor: Optional[str] = None
    derivation_version: int


class AuditResponse(BaseModel):
    """Full audit trail for a theory."""

    theory_id: str
    statement: Optional[str] = None
    current_support_log_odds: Optional[float] = None
    current_counter_log_odds: Optional[float] = None
    current_sample_size: Optional[int] = None
    evidence_history: list[AuditEntry] = Field(default_factory=list)
    total_evidence_items: int = 0


# ---------------------------------------------------------------------------
# Competition schemas
# ---------------------------------------------------------------------------

class CompetitionCreate(BaseModel):
    """Request body to start a competition between theories."""

    theory_ids: list[str] = Field(
        ...,
        min_length=2,
        max_length=50,
        description="List of theory IDs to compete",
    )
    phenomenon: str = Field(
        "general",
        description="The phenomenon being investigated",
    )
    rounds: int = Field(
        10,
        ge=1,
        le=100,
        description="Number of evidence rounds",
    )
    scope: Optional[str] = Field(
        None,
        description="Optional scope filter for the competition",
    )


class CompetitionResult(BaseModel):
    """Result of a single competition round."""

    theory_id: str
    final_support_log_odds: float
    final_counter_log_odds: float
    sample_size: int
    rounds_processed: int


class CompetitionResponse(BaseModel):
    """Response after starting a competition."""

    competition_id: str = Field(..., description="Competition run ID")
    theories: list[CompetitionResult] = Field(
        ..., description="Results for each theory"
    )
    rounds: int = Field(..., description="Number of rounds executed")


# ---------------------------------------------------------------------------
# Ranking schemas
# ---------------------------------------------------------------------------

class RankingEntry(BaseModel):
    """Single entry in the quality rankings."""

    theory_id: str
    statement: str
    support_log_odds: float
    counter_log_odds: float
    sample_size: int
    quality_score: float = Field(
        ..., description="Computed quality score (higher is better)"
    )
    rank: int = Field(..., description="Position in the ranking")


class RankingResponse(BaseModel):
    """Quality rankings for all theories."""

    rankings: list[RankingEntry] = Field(default_factory=list)
    total_theories: int = Field(0, description="Total number of theories ranked")
    generated_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp of ranking generation",
    )


# ---------------------------------------------------------------------------
# Health schema
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Overall health status: healthy | degraded | unhealthy")
    database: bool = Field(..., description="Whether the database is reachable")
    queue: bool = Field(..., description="Whether the internal queue is operational")
    worker: bool = Field(True, description="Whether the background worker is running")
    degradation: str = Field("full", description="Current degradation mode")
    queue_depth: int = Field(0, description="Number of events waiting in the queue")
    version: str = Field("0.5.0", description="API version")
    uptime_seconds: float = Field(0.0, description="Server uptime in seconds")
