#!/usr/bin/env bash
# Safely pull results_v2/ from AWS EC2 back to your Mac without overwriting existing local files.
# Never touches testbed/results/ (pilot archive).
#
# Usage (on Mac):
#   bash scripts/aws/sync_results.sh <EC2_IP_OR_SSH_HOST> [--dry-run]
#   EC2_IP=1.2.3.4 SSH_KEY=~/.ssh/thesis-gpu.pem REMOTE_DIR=~/testbed/results_v2/ bash scripts/aws/sync_results.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

TARGET=""
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      sed -n '2,8p' "$0"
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
REMOTE_DIR="${REMOTE_DIR:-~/testbed/results_v2/}"
LOCAL_DIR="${LOCAL_DIR:-$REPO_ROOT/results_v2/}"

mkdir -p "$LOCAL_DIR"

RSYNC_ARGS=(-avz --ignore-existing --exclude '*.log' --exclude '*_mock/')
if [ "$DRY_RUN" -eq 1 ]; then
  RSYNC_ARGS+=(--dry-run)
fi

if [[ "$TARGET" == *.* || "$TARGET" == *:* ]]; then
  if [ ! -f "$SSH_KEY" ]; then
    echo "ERROR: SSH key not found at $SSH_KEY (override via SSH_KEY=/path/to/key.pem)." >&2
    exit 1
  fi
  SSH_CMD="ssh -i \"$SSH_KEY\" -o IdentitiesOnly=yes"
  SRC="${SSH_USER}@${TARGET}:${REMOTE_DIR}"
else
  SSH_CMD="ssh"
  SRC="${TARGET}:${REMOTE_DIR}"
fi

echo "Syncing ${SRC} -> ${LOCAL_DIR} (--ignore-existing, dry_run=${DRY_RUN})"
rsync "${RSYNC_ARGS[@]}" -e "$SSH_CMD" "$SRC" "$LOCAL_DIR"
echo "Done. Remember to Stop your EC2 instance on AWS Console when finished."
