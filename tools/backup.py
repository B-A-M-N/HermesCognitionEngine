"""Backup and disaster recovery tools for the Hermes Cognition Engine.

Provides:
- Automated backup of DuckDB database
- Point-in-time recovery
- Backup retention policy
- Integrity verification

Usage:
    python tools/backup.py --backup
    python tools/backup.py --restore ./backups/20260608_120000.db
    python tools/backup.py --verify ./backups/20260608_120000.db
"""

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)

BACKUP_DIR = "./backups"
RETENTION = {
    "hourly": 24,    # hours
    "daily": 30,     # days
    "weekly": 365,   # days
}


def backup(db_path: str, backup_dir: str = BACKUP_DIR) -> str:
    """Create a backup of the DuckDB database.

    Returns:
        Path to the backup file.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")

    os.makedirs(backup_dir, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(backup_dir, f"hermes_backup_{timestamp}.db")

    # Detect writes during the copy (TOCTOU window). We stat the source
    # before and after copying; if mtime changed the engine wrote while we
    # were copying and the .db/.wal pair may be torn. The post-copy
    # CHECKPOINT on the backup still replays the WAL to a consistent state,
    # but a torn pair can miss or double-apply pages. When this is detected
    # we warn and recommend stopping the engine for a guaranteed-consistent
    # backup.
    try:
        pre_stat = os.stat(db_path)
    except OSError:
        pre_stat = None

    # Copy the main database file and its WAL (if present). A raw
    # shutil.copy2 of just the .db file can miss uncommitted WAL
    # entries and produce an inconsistent or unopenable backup.
    # Copying the WAL as well and then opening the copy lets DuckDB
    # replay it to a consistent state, same as crash recovery.
    shutil.copy2(db_path, backup_path)
    wal_path = db_path + ".wal"
    if os.path.exists(wal_path):
        shutil.copy2(wal_path, backup_path + ".wal")

    # Check whether the source DB changed during the copy.
    try:
        post_stat = os.stat(db_path)
    except OSError:
        post_stat = None
    if pre_stat and post_stat and pre_stat.st_mtime_ns != post_stat.st_mtime_ns:
        logger.warning(
            "Database was modified during backup (TOCTOU detected). "
            "The backup may be inconsistent. For guaranteed consistency, "
            "stop the engine before backing up."
        )

    # Open the copy to replay WAL entries, checkpoint, and verify
    # integrity. This produces a clean, self-contained backup file.
    try:
        import duckdb
        conn = duckdb.connect(backup_path)
        conn.execute("CHECKPOINT")
        conn.close()
    except Exception as e:
        logger.error("Backup integrity check failed: %s", e)
        for suffix in ("", ".wal"):
            p = backup_path + suffix
            if os.path.exists(p):
                os.unlink(p)
        raise

    # Remove the WAL from the backup (now checkpointed into the main file)
    backup_wal = backup_path + ".wal"
    if os.path.exists(backup_wal):
        os.unlink(backup_wal)

    # Also copy the index file
    index_path = db_path.replace(".db", "_index.json")
    if os.path.exists(index_path):
        shutil.copy2(index_path, backup_path.replace(".db", "_index.json"))

    # Write metadata
    meta = {
        "timestamp": timestamp,
        "source_db": db_path,
        "backup_path": backup_path,
    }
    with open(backup_path.replace(".db", "_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Backup created: %s", backup_path)
    return backup_path


def verify(backup_path: str) -> bool:
    """Verify backup integrity.

    Returns:
        True if backup is valid.
    """
    if not os.path.exists(backup_path):
        logger.error("Backup not found: %s", backup_path)
        return False

    try:
        import duckdb
        conn = duckdb.connect(backup_path)

        # Check core tables exist
        tables = conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall()
        table_names = {t[0] for t in tables}

        required = {"events", "working_theories", "evidence_links"}
        missing = required - table_names
        if missing:
            logger.error("Missing tables in backup: %s", missing)
            return False

        # Check row counts
        events = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        theories = conn.execute("SELECT COUNT(*) FROM working_theories").fetchone()[0]
        logger.info("Backup verified: %d events, %d theories", events, theories)

        conn.close()
        return True
    except Exception as e:
        logger.error("Backup verification failed: %s", e)
        return False


def restore(backup_path: str, target_path: str, force: bool = False) -> bool:
    """Restore database from backup.

    Refuses to overwrite a database that is currently in use (has an active
    WAL file or can't be opened exclusively) unless ``force`` is True.

    Returns:
        True if restore succeeded.
    """
    if not verify(backup_path):
        return False

    # Guard against overwriting a live database. A .wal file beside the
    # target indicates the engine is running (or crashed without cleanup).
    # We also try to open the target exclusively — if another process holds
    # the write lock, DuckDB will refuse the connection.
    if os.path.exists(target_path) and not force:
        target_wal = target_path + ".wal"
        if os.path.exists(target_wal):
            logger.error(
                "Refusing to restore: target %s has an active WAL file (%s). "
                "The database appears to be in use. Stop the engine first, "
                "or pass --force to override.",
                target_path,
                target_wal,
            )
            return False
        try:
            import duckdb
            conn = duckdb.connect(target_path)
            conn.close()
        except Exception as e:
            logger.error(
                "Refusing to restore: target %s is locked or unreadable (%s). "
                "The database appears to be in use. Stop the engine first, "
                "or pass --force to override.",
                target_path,
                e,
            )
            return False

    try:
        # Copy backup to target
        shutil.copy2(backup_path, target_path)

        # Copy index if exists
        index_backup = backup_path.replace(".db", "_index.json")
        if os.path.exists(index_backup):
            shutil.copy2(index_backup, target_path.replace(".db", "_index.json"))

        logger.info("Restored %s -> %s", backup_path, target_path)
        return True
    except Exception as e:
        logger.error("Restore failed: %s", e)
        return False


def cleanup_old_backups(backup_dir: str = BACKUP_DIR) -> int:
    """Remove backups older than retention policy.

    Returns:
        Number of backups removed.
    """
    if not os.path.exists(backup_dir):
        return 0

    now = datetime.now(timezone.utc)
    removed = 0

    for f in os.listdir(backup_dir):
        if not f.endswith(".db"):
            continue
        path = os.path.join(backup_dir, f)
        mtime = datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc)
        age_days = (now - mtime).total_seconds() / 86400

        if age_days > RETENTION["weekly"]:
            os.unlink(path)
            # Also remove associated files
            for ext in ["_index.json", "_meta.json"]:
                assoc = path.replace(".db", ext)
                if os.path.exists(assoc):
                    os.unlink(assoc)
            removed += 1
            logger.info("Removed old backup: %s (%.0f days)", f, age_days)

    return removed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backup and DR tools")
    parser.add_argument("--backup", action="store_true", help="Create a backup")
    parser.add_argument("--restore", type=str, help="Restore from backup path")
    parser.add_argument("--force", action="store_true", help="Force restore even if target DB is in use")
    parser.add_argument("--verify", type=str, help="Verify backup integrity")
    parser.add_argument("--cleanup", action="store_true", help="Clean old backups")
    parser.add_argument("--db", default="./data/hermes.db", help="Database path")
    parser.add_argument("--dir", default=BACKUP_DIR, help="Backup directory")
    args = parser.parse_args()

    if args.backup:
        path = backup(args.db, args.dir)
        print(f"Backup: {path}")
    elif args.restore:
        ok = restore(args.restore, args.db, force=args.force)
        print(f"Restore: {'OK' if ok else 'FAIL'}")
    elif args.verify:
        ok = verify(args.verify)
        print(f"Verify: {'OK' if ok else 'FAIL'}")
    elif args.cleanup:
        n = cleanup_old_backups(args.dir)
        print(f"Cleaned {n} old backups")
    else:
        parser.print_help()
