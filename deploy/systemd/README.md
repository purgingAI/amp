# systemd units

How the AMP hub and the payments demo ran on one Ubuntu VM (repo checked out at `/home/ubuntu/amp`, venv in `.venv`).

| Unit | Port | |
|---|---|---|
| `ace.service` | 8090 | AMP hub (`app.hub`), secrets from `amp/.env` |
| `amp-pay-wallet.service` | 8100 | payee agent |
| `amp-pay-flow.service` | 8200 | observer / flow view |
| `amp-pay-monitor.service` | 8300 | monitor API |

All listen on 127.0.0.1; a reverse proxy (see ace-go's `deploy/Caddyfile`) exposes them.
