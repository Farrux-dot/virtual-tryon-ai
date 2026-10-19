#!/usr/bin/env bash
# Read-only, fast checks to run immediately after the approved Pod is started.

set -Eeuo pipefail

echo "=== operating system ==="
cat /etc/os-release
echo "=== Python ==="
python3 --version || true
python3.11 --version || true
echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader
echo "=== /workspace mount ==="
findmnt -T /workspace || true
df -h /workspace
echo "=== memory ==="
free -h
echo "=== active GPU processes ==="
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
