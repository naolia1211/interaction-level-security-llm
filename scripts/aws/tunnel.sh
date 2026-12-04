#!/usr/bin/env bash
# Open an SSH port-forward tunnel from your Mac to services running on AWS EC2.
# Keeps vLLM / Qdrant / MLflow bound to 127.0.0.1 on EC2 (never exposed to the public internet).
#
# Usage (on Mac):
#   bash scripts/aws/tunnel.sh <EC2_IP_OR_SSH_HOST> [--all]
#   EC2_IP=1.2.3.4 SSH_KEY=~/.ssh/thesis-gpu.pem bash scripts/aws/tunnel.sh
#
# Ports forwarded (avoids local 8001-8006):
#   Default : 8000 (vLLM OpenAI API -> http://localhost:8000/v1)
#   --all   : 8000 (vLLM), 5000 (MLflow), 6333 (Qdrant), 8080 (assessor-api), 9001 (MinIO console)
set -euo pipefail

TARGET=""
FORWARD_ALL=0
for arg in "$@"; do
  case "$arg" in
    --all) FORWARD_ALL=1 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      if [ -z "$TARGET" ]; then
        TARGET="$arg"
      else
        echo "ERROR: Unexpected argument: $arg" >&2
        exit 1
      fi
      ;;
  esac
done

TARGET="${TARGET:-${EC2_IP:-}}"
if [ -z "$TARGET" ]; then
  echo "ERROR: Provide EC2 Public IPv4 or ~/.ssh/config alias (e.g. 'thesis-gpu') as \$1 or EC2_IP." >&2
  exit 1
fi

SSH_USER="${SSH_USER:-ubuntu}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/thesis-gpu.pem}"

SSH_ARGS=(-N -o ExitOnForwardFailure=yes -o ServerAliveInterval=60 -o ServerAliveCountMax=3)
SSH_ARGS+=(-L "127.0.0.1:8000:127.0.0.1:8000")
if [ "$FORWARD_ALL" -eq 1 ]; then
  SSH_ARGS+=(
    -L "127.0.0.1:5000:127.0.0.1:5000"
    -L "127.0.0.1:6333:127.0.0.1:6333"
    -L "127.0.0.1:8080:127.0.0.1:8080"
    -L "127.0.0.1:9001:127.0.0.1:9001"
  )
fi

# If TARGET looks like an IP/hostname (contains a dot or colon), pass -i and user@target.
# Otherwise treat TARGET as an alias defined in ~/.ssh/config (e.g. Host thesis-gpu).
if [[ "$TARGET" == *.* || "$TARGET" == *:* ]]; then
  if [ ! -f "$SSH_KEY" ]; then
    echo "ERROR: SSH key not found at $SSH_KEY (override via SSH_KEY=/path/to/key.pem)." >&2
    exit 1
  fi
  SSH_ARGS+=(-i "$SSH_KEY")
  DEST="${SSH_USER}@${TARGET}"
else
  DEST="$TARGET"
fi

echo "Opening SSH tunnel to $DEST (Ctrl+C to close)..."
echo "  vLLM API: http://localhost:8000/v1"
if [ "$FORWARD_ALL" -eq 1 ]; then
  echo "  MLflow  : http://localhost:5000"
  echo "  Qdrant  : http://localhost:6333"
  echo "  Assessor: http://localhost:8080"
  echo "  MinIO UI: http://localhost:9001"
fi

exec ssh "${SSH_ARGS[@]}" "$DEST"
