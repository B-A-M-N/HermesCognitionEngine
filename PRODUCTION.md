# Hermes Cognition Engine — Production Deployment

## Architecture Note

This system uses DuckDB with a single-writer model. It is designed for **single-process deployment**.
Do NOT use multiple uvicorn workers (`--workers > 1`) — DuckDB cannot handle concurrent writes
from multiple processes and will crash with file lock errors. Use a single worker with an external
process manager (systemd, supervisord) for high availability.

## Quick Start

```bash
# Install dependencies (creates .venv if needed)
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# Or with uv: uv sync

# Configure
cp .env.example .env
# Edit .env: set HERMES_ENV=production, generate a random HERMES_SECRET_KEY,
#   and set OPENAI_API_KEY if using real LLM perception.

# Run
python -m src.api.server
# Or with uvicorn directly:
uvicorn src.api.server:app --host 0.0.0.0 --port 8000
```

> **Required for production:** set `HERMES_ENV=production` in `.env`. This makes
> misconfiguration (e.g. a default `HERMES_SECRET_KEY`) fatal at import time
> rather than a warning, so a misconfigured deployment fails to start instead
> of running insecurely.

## Systemd Service

```ini
# /etc/systemd/system/hermes-cognition.service
[Unit]
Description=Hermes Cognition Engine
After=network.target

[Service]
Type=simple
User=hermes
WorkingDirectory=/opt/hermes-cognition
ExecStart=/opt/hermes-cognition/.venv/bin/uvicorn src.api.server:app --host 0.0.0.0 --port 8000
EnvironmentFile=/opt/hermes-cognition/.env
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

## Nginx Reverse Proxy

```nginx
server {
    listen 443 ssl;
    server_name cognition.example.com;

    ssl_certificate /etc/ssl/certs/hermes.crt;
    ssl_certificate_key /etc/ssl/private/hermes.key;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

## Health Checks

```bash
# Liveness
curl http://localhost:8000/health

# Readiness (includes DB check)
curl http://localhost:8000/health | jq '.status'
```

## Backup

```bash
# Automated backup via cron
0 * * * * cd /opt/hermes-cognition && .venv/bin/python tools/backup.py --backup
0 0 * * 0 cd /opt/hermes-cognition && .venv/bin/python tools/backup.py --cleanup

# Manual backup
python tools/backup.py --backup --db /path/to/hermes.db

# Restore (STOP THE ENGINE FIRST — restoring into a live DB corrupts it)
systemctl stop hermes-cognition
python tools/backup.py --restore ./backups/hermes_backup_TIMESTAMP.db --db /path/to/hermes.db
systemctl start hermes-cognition
```

## Monitoring

Metrics endpoint: `GET /metrics`

Key metrics:
- `events_ingested` — total events processed
- `theory_updates` — total belief updates
- `requests.*.avg_latency_ms` — API latency per endpoint
- `requests.*.p95_latency_ms` — p95 latency

## Security Checklist

- [ ] Set `HERMES_ENV=production` (makes misconfiguration fatal at startup)
- [ ] Generate a random `HERMES_SECRET_KEY` (e.g. `python -c "import secrets; print(secrets.token_hex(32))"`) — shipped defaults are rejected
- [ ] Set `HERMES_CORS_ORIGINS` to your actual frontend domains
- [ ] Configure HTTPS (TLS 1.3)
- [ ] Set `HERMES_LOG_FILE` for audit trail
- [ ] Use `HERMES_USE_STUB_PERCEPTION=false` + `OPENAI_API_KEY` for production LLM
- [ ] Configure firewall (only expose 443 → nginx → 8000)
- [ ] Set up log rotation for `HERMES_LOG_FILE`
- [ ] Configure backup retention policy
