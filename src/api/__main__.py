"""CLI entry point for the Hermes Cognition Engine API server.

Usage:
    python -m src.api.server [--host HOST] [--port PORT] [--db-path PATH] [--secret-key KEY]

Environment variables (or use .env file):
    HERMES_API_HOST       Bind host (default: 0.0.0.0)
    HERMES_API_PORT       Bind port (default: 8000)
    HERMES_DB_PATH        DuckDB database path
    HERMES_SECRET_KEY     JWT signing key (required)
    HERMES_INDEX_PATH     Index JSON path
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    """Parse args, load .env, create app, run uvicorn."""
    parser = argparse.ArgumentParser(
        description="Hermes Cognition Engine API Server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--host",
        default=os.getenv("HERMES_API_HOST", "0.0.0.0"),
        help="Bind host",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("HERMES_API_PORT", "8000")),
        help="Bind port",
    )
    parser.add_argument(
        "--db-path",
        default=os.getenv("HERMES_DB_PATH"),
        help="DuckDB database path (overrides HERMES_DB_PATH env var)",
    )
    parser.add_argument(
        "--secret-key",
        default=os.getenv("HERMES_SECRET_KEY"),
        help="JWT signing key (overrides HERMES_SECRET_KEY env var)",
    )
    parser.add_argument(
        "--index-path",
        default=os.getenv("HERMES_INDEX_PATH"),
        help="Index JSON path (overrides HERMES_INDEX_PATH env var)",
    )
    args = parser.parse_args()

    # Load .env from project root (two levels up from this file)
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)

    # Build kwargs for create_app — only pass non-None values
    kwargs: dict[str, str] = {}
    if args.db_path:
        kwargs["db_path"] = args.db_path
    if args.secret_key:
        kwargs["secret_key"] = args.secret_key

    # Configure logging before creating the app so config warnings and
    # startup errors are captured (including to HERMES_LOG_FILE if set).
    from src.log_config import setup_logging

    setup_logging()

    from src.api.server import create_app

    app = create_app(**kwargs)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
