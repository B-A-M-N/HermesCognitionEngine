"""Database migration system.

Manages schema versioning for DuckDB. Each migration is a script in the
migrations/ directory, named NNNN_description.sql.

Usage:
    from src.migrations import MigrationManager
    mgr = MigrationManager(conn)
    mgr.migrate()  # Run all pending migrations
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"


class MigrationManager:
    """Manages database schema migrations for DuckDB."""

    def __init__(self, conn):
        self.conn = conn
        self._ensure_migration_table()

    def _ensure_migration_table(self) -> None:
        """Create the migration tracking table if it doesn't exist."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS _migrations (
                id INTEGER PRIMARY KEY,
                name VARCHAR(255) NOT NULL,
                applied_at TIMESTAMPTZ DEFAULT NOW()
            )
        """)

    def get_applied(self) -> set[int]:
        """Get set of already-applied migration IDs."""
        rows = self.conn.execute("SELECT id FROM _migrations").fetchall()
        return {r[0] for r in rows}

    def migrate(self) -> list[str]:
        """Run all pending migrations. Returns list of applied migration names."""
        applied = self.get_applied()
        applied_names = []

        if not MIGRATIONS_DIR.exists():
            logger.warning("Migrations directory not found: %s", MIGRATIONS_DIR)
            return applied_names

        # Find all migration files, sorted by ID
        migration_files = []
        for f in sorted(MIGRATIONS_DIR.glob("*.sql")):
            match = re.match(r"^(\d{4})_(.+)\.sql$", f.name)
            if match:
                migration_files.append((int(match.group(1)), match.group(2), f))

        for mid, name, path in migration_files:
            if mid in applied:
                continue

            logger.info("Applying migration %04d: %s", mid, name)
            sql = path.read_text()

            try:
                # Execute the entire migration script as one block.
                # DuckDB handles multiple statements in a single execute() call.
                self.conn.execute("BEGIN TRANSACTION")
                self.conn.execute(sql)
                self.conn.execute(
                    "INSERT INTO _migrations (id, name) VALUES (?, ?)",
                    (mid, name),
                )
                self.conn.execute("COMMIT")
                applied_names.append(f"{mid:04d}_{name}")
                logger.info("Migration %04d applied successfully", mid)
            except Exception as e:
                self.conn.execute("ROLLBACK")
                logger.error("Migration %04d failed: %s", mid, e)
                raise RuntimeError(f"Migration {mid} ({name}) failed: {e}") from e

        # Flush WAL after applying migrations. ALTER TABLE ADD COLUMN with
        # function-based DEFAULTs (e.g. NOW()) on the same table can otherwise
        # leave the DB unopenable after a crash, because WAL replay re-binds
        # those functions before the catalog is fully initialized. See:
        # DuckDB WriteAheadLogDeserializer::ReplayAlter -> BindDefaultValues.
        if applied_names:
            try:
                self.conn.execute("CHECKPOINT")
                logger.info("Checkpointed after %d migration(s)", len(applied_names))
            except Exception as e:
                logger.warning("Post-migration checkpoint failed: %s", e)

        return applied_names

    def status(self) -> dict:
        """Get migration status."""
        applied = self.get_applied()
        all_migrations = []
        if MIGRATIONS_DIR.exists():
            for f in sorted(MIGRATIONS_DIR.glob("*.sql")):
                match = re.match(r"^(\d{4})_(.+)\.sql$", f.name)
                if match:
                    mid = int(match.group(1))
                    all_migrations.append({
                        "id": mid,
                        "name": match.group(2),
                        "applied": mid in applied,
                    })
        return {
            "applied_count": len(applied),
            "total_count": len(all_migrations),
            "migrations": all_migrations,
        }
