"""JWT-based authentication manager.

Provides token creation, verification, and role-based permission checking
for the Hermes Cognition Engine API.

Roles:
    - agent: Can ingest events and query theories.
    - admin: Full access to all endpoints.
    - system: Full access (reserved for internal services).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Role -> set of permission strings
ROLE_PERMISSIONS: dict[str, set[str]] = {
    "agent": {"ingest", "query"},
    "admin": {"ingest", "query", "admin", "competition", "system"},
    "system": {"ingest", "query", "admin", "competition", "system"},
}

# Default permissions granted to every role
BASE_PERMISSIONS: set[str] = set()

# Known-insecure default secrets shipped in templates/docs. Any secret
# starting with these prefixes is rejected so a copy-paste of .env.example
# cannot produce a working deployment with a publicly-known key.
_INSECURE_SECRET_PREFIXES: tuple[str, ...] = ("change-me-in-production",)


def _is_insecure_secret(secret: str) -> bool:
    """Return True if *secret* is a known-shipped default."""
    return any(secret.startswith(p) for p in _INSECURE_SECRET_PREFIXES)


def _base64url_encode(data: bytes) -> str:
    """Encode bytes using URL-safe Base64 without padding."""
    import base64

    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _base64url_decode(data: str) -> bytes:
    """Decode a URL-safe Base64 string (without padding) to bytes."""
    import base64

    # Add back missing padding
    remainder = len(data) % 4
    if remainder:
        data += "=" * (4 - remainder)
    return base64.urlsafe_b64decode(data.encode("ascii"))


class AuthManager:
    """Manages JWT-style authentication tokens.

    This is a self-contained implementation that does not depend on the
    ``PyJWT`` library. It uses HMAC-SHA256 for signing / verification
    which is sufficient for service-to-service authentication within the
    Hermes Cognition Engine.

    Args:
        secret_key: Secret used to sign / verify tokens.
        algorithm: Signing algorithm (default ``HS256``).
        token_ttl: Token time-to-live in seconds (default 3600).
    """

    def __init__(
        self,
        secret_key: str,
        algorithm: str = "HS256",
        token_ttl: int = 3600,
    ) -> None:
        if not secret_key or _is_insecure_secret(secret_key):
            raise ValueError(
                "AuthManager requires a strong secret_key. "
                "Set HERMES_SECRET_KEY env var to a random value "
                "(shipped defaults are rejected)."
            )
        self._secret = secret_key.encode("utf-8")
        self._algorithm = algorithm
        self._token_ttl = token_ttl

    # ------------------------------------------------------------------
    # Token lifecycle
    # ------------------------------------------------------------------

    def create_token(
        self,
        identity: str,
        role: str = "agent",
        extra_claims: Optional[dict[str, Any]] = None,
    ) -> str:
        """Create a signed JWT token for the given identity.

        Args:
            identity: Unique identifier for the caller (e.g. ``"agent:alice"``).
            role: One of ``agent``, ``admin``, ``system``.
            extra_claims: Optional additional claims to embed.

        Returns:
            Encoded JWT string.
        """
        now = int(time.time())
        header = {"alg": self._algorithm, "typ": "JWT"}
        payload: dict[str, Any] = {
            "sub": identity,
            "role": role,
            "iat": now,
            "exp": now + self._token_ttl,
        }
        if extra_claims:
            payload.update(extra_claims)

        header_b64 = _base64url_encode(json.dumps(header, separators=(",", ":")).encode())
        payload_b64 = _base64url_encode(json.dumps(payload, separators=(",", ":")).encode())

        signing_input = f"{header_b64}.{payload_b64}".encode()
        signature = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
        sig_b64 = _base64url_encode(signature)

        return f"{header_b64}.{payload_b64}.{sig_b64}"

    def verify_token(self, token: str) -> dict[str, Any]:
        """Verify a token and return its decoded claims.

        Args:
            token: The JWT string to verify.

        Returns:
            Decoded payload dict.

        Raises:
            ValueError: If the token is malformed, expired, or has an
                invalid signature.
        """
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("Invalid token format: expected 3 parts")

        header_b64, payload_b64, signature_b64 = parts

        # Verify signature
        signing_input = f"{header_b64}.{payload_b64}".encode()
        expected_sig = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
        actual_sig = _base64url_decode(signature_b64)

        if not hmac.compare_digest(expected_sig, actual_sig):
            raise ValueError("Invalid token signature")

        # Decode payload
        payload = json.loads(_base64url_decode(payload_b64).decode("utf-8"))

        # Check expiration
        if "exp" in payload and payload["exp"] < time.time():
            raise ValueError("Token has expired")

        return payload

    # ------------------------------------------------------------------
    # Permission helpers
    # ------------------------------------------------------------------

    def check_permission(self, identity_or_role: str, required_permission: str, role: str | None = None) -> bool:
        """Check whether *identity_or_role* holds *required_permission*.

        Prefer passing the ``role`` directly from the JWT payload
        (``verify_token()`` returns the full claims dict including
        ``"role"``).  When ``role`` is omitted the method falls back to
        deriving the role from the identity string prefix (``admin:*``,
        ``system:*``) for backward compatibility.

        Args:
            identity_or_role: The caller identity (e.g. ``"agent:alice"``)
                **or** a plain role name (e.g. ``"admin"``) when called
                with ``role`` explicitly set.
            required_permission: The permission to check (e.g. ``"ingest"``).
            role: Optional explicit role from JWT payload.  When provided,
                ``identity_or_role`` is ignored for role resolution.

        Returns:
            ``True`` if the caller has the required permission.
        """
        # Prefer explicit role from JWT payload
        if role is not None:
            resolved_role = role
        else:
            # Fallback: derive role from identity prefix
            resolved_role = "agent"
            if identity_or_role.startswith("admin:"):
                resolved_role = "admin"
            elif identity_or_role.startswith("system:"):
                resolved_role = "system"

        allowed = ROLE_PERMISSIONS.get(resolved_role, set()) | BASE_PERMISSIONS
        return required_permission in allowed


# Module-level convenience helpers — require explicit secret_key.
# The API server creates its own AuthManager via create_app().
# These helpers are deprecated; prefer dependency injection.
