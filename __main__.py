"""Top-level entry point for the Hermes Cognition Engine.

Usage:
    python -m hermes_cognition_engine
    python -m hermes_cognition_engine --host 0.0.0.0 --port 8000
"""

from src.api.__main__ import main

if __name__ == "__main__":
    main()
