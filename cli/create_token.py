"""CLI tool for minting JWT authentication tokens.

Usage:
    python cli/create_token.py --subject admin:alice --role admin
    python cli/create_token.py --subject agent:bob --role agent --ttl 86400

The secret is read from HERMES_SECRET_KEY (env var or .env file).
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mint a JWT token for the Hermes Cognition Engine API.",
    )
    parser.add_argument(
        "--subject",
        required=True,
        help="Token subject (e.g. 'admin:alice', 'agent:bob')",
    )
    parser.add_argument(
        "--role",
        default="agent",
        choices=["agent", "admin", "system"],
        help="Role to embed in the token (default: agent)",
    )
    parser.add_argument(
        "--ttl",
        type=int,
        default=3600,
        help="Token time-to-live in seconds (default: 3600)",
    )
    args = parser.parse_args()

    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)

    secret = os.environ.get("HERMES_SECRET_KEY")
    if not secret:
        print("ERROR: HERMES_SECRET_KEY is not set. Set it in .env or env.", file=sys.stderr)
        sys.exit(1)

    from src.security.auth import AuthManager

    try:
        auth = AuthManager(secret_key=secret, token_ttl=args.ttl)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    token = auth.create_token(identity=args.subject, role=args.role)
    print(token)


if __name__ == "__main__":
    main()
