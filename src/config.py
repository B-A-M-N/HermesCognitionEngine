"""Production configuration management.

Loads configuration from environment variables, with sensible defaults.
Supports .env files via python-dotenv.

Usage:
    from src.config import config
    
    db_path = config.db_path
    secret_key = config.secret_key
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env file if it exists
env_path = Path(__file__).resolve().parent.parent / ".env"
if env_path.exists():
    load_dotenv(env_path)


def _env(key: str, default: str | None = None) -> str | None:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    val = os.environ.get(key)
    if val is None:
        return default
    try:
        return int(val)
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    val = os.environ.get(key)
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.environ.get(key, "").lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


@dataclass(frozen=True)
class Config:
    """Immutable application configuration."""

    # ── Database ──────────────────────────────────────────────────────
    db_path: str = field(default_factory=lambda: _env("HERMES_DB_PATH", "./data/hermes.db"))
    index_path: str = field(default_factory=lambda: _env("HERMES_INDEX_PATH", "./data/hermes_index.json"))

    # ── API ───────────────────────────────────────────────────────────
    api_host: str = field(default_factory=lambda: _env("HERMES_API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: _env_int("HERMES_API_PORT", 8000))
    api_secret_key: str = field(
        default_factory=lambda: _env("HERMES_SECRET_KEY", "change-me-in-production")
    )
    api_rate_limit: int = field(default_factory=lambda: _env_int("HERMES_RATE_LIMIT", 100))
    api_rate_window: int = field(default_factory=lambda: _env_int("HERMES_RATE_WINDOW", 60))
    api_request_timeout: int = field(default_factory=lambda: _env_int("HERMES_REQUEST_TIMEOUT", 30))
    api_max_request_size: int = field(
        default_factory=lambda: _env_int("HERMES_MAX_REQUEST_SIZE", 1048576)  # 1MB
    )
    api_workers: int = field(default_factory=lambda: _env_int("HERMES_API_WORKERS", 1))
    allow_localhost_bypass: bool = field(
        default_factory=lambda: _env_bool("HERMES_ALLOW_LOCALHOST_BYPASS", False)
    )

    # ── CORS ──────────────────────────────────────────────────────────
    cors_origins: str = field(
        default_factory=lambda: _env("HERMES_CORS_ORIGINS", "http://localhost:3000,http://localhost:8080")
    )
    cors_allow_credentials: bool = field(
        default_factory=lambda: _env_bool("HERMES_CORS_ALLOW_CREDENTIALS", True)
    )

    # ── Worker ────────────────────────────────────────────────────────
    worker_max_queue_size: int = field(
        default_factory=lambda: _env_int("HERMES_WORKER_QUEUE_SIZE", 10000)
    )
    worker_poll_interval: float = field(
        default_factory=lambda: _env_float("HERMES_WORKER_POLL_INTERVAL", 0.05)
    )
    worker_batch_min: int = field(default_factory=lambda: _env_int("HERMES_BATCH_MIN", 1))
    worker_batch_max: int = field(default_factory=lambda: _env_int("HERMES_BATCH_MAX", 100))

    # ── VM Parameters ────────────────────────────────────────────────
    vm_hysteresis_base: float = field(
        default_factory=lambda: _env_float("HERMES_HYSTERESIS_BASE", 0.01)
    )
    vm_provenance_decay_rate: float = field(
        default_factory=lambda: _env_float("HERMES_PROVENANCE_DECAY", 0.9)
    )

    # ── Index Decay ──────────────────────────────────────────────────
    index_decay_rate: float = field(
        default_factory=lambda: _env_float("HERMES_DECAY_RATE", 0.01)
    )
    index_decay_threshold: float = field(
        default_factory=lambda: _env_float("HERMES_DECAY_THRESHOLD", 0.1)
    )
    index_promotion_delta: float = field(
        default_factory=lambda: _env_float("HERMES_PROMOTION_DELTA", 0.1)
    )
    index_demote_delta: float = field(
        default_factory=lambda: _env_float("HERMES_DEMOTE_DELTA", 0.01)
    )

    # ── Maintenance ──────────────────────────────────────────────────
    maintenance_interval: int = field(
        default_factory=lambda: _env_int("HERMES_MAINTENANCE_INTERVAL", 100)
    )
    mutation_quality_threshold: float = field(
        default_factory=lambda: _env_float("HERMES_MUTATION_QUALITY_THRESHOLD", 0.3)
    )

    # ── LLM Perception ───────────────────────────────────────────────
    llm_api_key: str | None = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    llm_model: str = field(default_factory=lambda: _env("HERMES_LLM_MODEL", "gpt-4o-mini"))
    llm_temperature: float = field(
        default_factory=lambda: _env_float("HERMES_LLM_TEMPERATURE", 0.0)
    )
    use_stub_perception: bool = field(
        default_factory=lambda: _env_bool("HERMES_USE_STUB_PERCEPTION", True)
    )
    # Perception mode: "stub" (neutral deterministic), "feature_stub"
    # (consume validated _hermes_perception envelopes, else stub fallback),
    # or "llm" (envelope-first, then engine-side LLM perceiver). Empty string
    # auto-resolves from use_stub_perception for backward compatibility.
    perception_mode: str = field(
        default_factory=lambda: _env("HERMES_PERCEPTION_MODE", "")
    )

    # ── Logging ───────────────────────────────────────────────────────
    log_level: str = field(default_factory=lambda: _env("HERMES_LOG_LEVEL", "INFO"))
    log_file: str | None = field(default_factory=lambda: _env("HERMES_LOG_FILE"))
    log_max_bytes: int = field(
        default_factory=lambda: _env_int("HERMES_LOG_MAX_BYTES", 10485760)  # 10MB
    )
    log_backup_count: int = field(
        default_factory=lambda: _env_int("HERMES_LOG_BACKUP_COUNT", 5)
    )

    # ── Cache ─────────────────────────────────────────────────────────
    perception_cache_size: int = field(
        default_factory=lambda: _env_int("HERMES_PERCEPTION_CACHE_SIZE", 10000)
    )
    backup_dir: str = field(default_factory=lambda: _env("HERMES_BACKUP_DIR", "./backups"))
    backup_retention_days: int = field(
        default_factory=lambda: _env_int("HERMES_BACKUP_RETENTION_DAYS", 30)
    )

    def cors_origins_list(self) -> list[str]:
        """Parse CORS origins from comma-separated string."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def validate(self) -> None:
        """Validate configuration. Raises ValueError if misconfigured.

        In production (HERMES_ENV=production) misconfiguration is fatal — the
        import-time check below re-raises. In dev/test it is downgraded to a
        warning so local workflows keep working with default values.
        """
        errors: list[str] = []
        if not self.api_secret_key or self.api_secret_key.startswith(
            "change-me-in-production"
        ):
            errors.append(
                "HERMES_SECRET_KEY must be set to a random value "
                "(shipped defaults are rejected)"
            )
        if self.use_stub_perception is False and self.llm_api_key is None:
            errors.append("OPENAI_API_KEY required when HERMES_USE_STUB_PERCEPTION=false")
        if self.db_path == ":memory:":
            errors.append("In-memory DB not recommended for production")
        # perception_mode: empty/unset is valid (auto-resolves). When set
        # explicitly, it must be one of the known modes — a typo here would
        # otherwise silently behave like feature_stub.
        _allowed_modes = {"", "stub", "feature_stub", "llm"}
        if self.perception_mode not in _allowed_modes:
            errors.append(
                f"HERMES_PERCEPTION_MODE={self.perception_mode!r} not in "
                f"{sorted(m for m in _allowed_modes if m)} (or unset for auto)"
            )
        if self.perception_mode == "llm" and self.llm_api_key is None:
            errors.append(
                "OPENAI_API_KEY required when HERMES_PERCEPTION_MODE=llm"
            )
        if errors:
            raise ValueError("; ".join(errors))


# Singleton instance — validated at import time.
# Production fails fast on misconfiguration; dev/test only warns so default
# values (e.g. the stub secret key) don't block local development.
config = Config()
_is_production = os.environ.get("HERMES_ENV", "").lower() == "production"
try:
    config.validate()
except ValueError as e:
    if _is_production:
        raise
    import warnings
    warnings.warn(f"Configuration issues detected: {e}", stacklevel=2)
