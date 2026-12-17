#!/usr/bin/env bash
# build, remove the old container, run. Cleans up any prior v100-calc instance.
set -euo pipefail
cd "$(dirname "$0")"
podman build -t docker.io/local/v100-calc:latest .
podman rm -f v100-calc 2>/dev/null || true
podman run -d --name v100-calc -p 8090:8090 --env-file .env \
  -v ./data:/app/data:z docker.io/local/v100-calc:latest
echo "http://127.0.0.1:8090"
