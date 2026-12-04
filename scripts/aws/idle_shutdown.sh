#!/usr/bin/env bash
# Auto-stop safety guard for AWS EC2 GPU instance (run via systemd timer every 5 minutes).
# Only install on EC2 after explicit user approval during instance setup (see docs/aws_setup.md).
#
# Behavior:
#   - If DISABLE_FLAG (/tmp/no-autostop) exists: reset idle timer and exit 0.
#   - If max GPU utilization >= GPU_UTIL_THRESHOLD (default 5%) OR any Docker container matching
#     ACTIVE_CONTAINERS_REGEX (default 'testbed|trainer') is running: reset idle timer and exit 0.
#   - If continuously idle for >= IDLE_MINUTES (default 60): run `sudo shutdown -h now`.
#     NOTE: On an EBS-backed EC2 instance (Shutdown behavior = Stop), `shutdown -h now` STOPS
#     the instance (does NOT Terminate it); EBS volumes and HF cache are preserved.
#
# Usage:
#   IDLE_MINUTES=60 GPU_UTIL_THRESHOLD=5 bash scripts/aws/idle_shutdown.sh [--dry-run]
set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

IDLE_MINUTES="${IDLE_MINUTES:-60}"
GPU_UTIL_THRESHOLD="${GPU_UTIL_THRESHOLD:-5}"
DISABLE_FLAG="${DISABLE_FLAG:-/tmp/no-autostop}"
STATE_FILE="${STATE_FILE:-/var/tmp/thesis_idle_since}"
ACTIVE_CONTAINERS_REGEX="${ACTIVE_CONTAINERS_REGEX:-testbed|trainer}"

log() {
  echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] [idle_shutdown] $*"
}

if [ -f "$DISABLE_FLAG" ]; then
  rm -f "$STATE_FILE"
  log "Bypass flag present ($DISABLE_FLAG); idle timer reset."
  exit 0
fi

# 1. Check max GPU utilization across all NVIDIA GPUs
GPU_MAX=0
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_MAX="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
    | awk 'BEGIN{m=0} {gsub(/[^0-9]/,"",$1); if($1+0>m) m=$1+0} END{print m}')"
fi

# 2. Check if any testbed or trainer container is currently running
ACTIVE_CONTAINERS=""
if command -v docker >/dev/null 2>&1; then
  ACTIVE_CONTAINERS="$(docker ps --format '{{.Names}} {{.Image}}' 2>/dev/null \
    | grep -E "$ACTIVE_CONTAINERS_REGEX" || true)"
fi

if [ "$GPU_MAX" -ge "$GPU_UTIL_THRESHOLD" ] || [ -n "$ACTIVE_CONTAINERS" ]; then
  rm -f "$STATE_FILE"
  log "Active (gpu_max=${GPU_MAX}% >= ${GPU_UTIL_THRESHOLD}% or active containers present); idle timer reset."
  exit 0
fi

NOW="$(date +%s)"
if [ ! -f "$STATE_FILE" ]; then
  echo "$NOW" > "$STATE_FILE"
  log "Idle started (gpu_max=${GPU_MAX}%, no testbed/trainer containers). Will stop after ${IDLE_MINUTES}m."
  exit 0
fi

IDLE_SINCE="$(cat "$STATE_FILE" 2>/dev/null || echo "$NOW")"
ELAPSED_SEC=$(( NOW - IDLE_SINCE ))
THRESHOLD_SEC=$(( IDLE_MINUTES * 60 ))

if [ "$ELAPSED_SEC" -lt "$THRESHOLD_SEC" ]; then
  log "Idle for $(( ELAPSED_SEC / 60 ))m / ${IDLE_MINUTES}m (gpu_max=${GPU_MAX}%)."
  exit 0
fi

log "Idle threshold reached ($(( ELAPSED_SEC / 60 ))m >= ${IDLE_MINUTES}m, gpu_max=${GPU_MAX}%)."
if [ "$DRY_RUN" -eq 1 ]; then
  log "[DRY-RUN] Would run: sudo shutdown -h now (EBS Stop, not Terminate)."
  exit 0
fi

rm -f "$STATE_FILE"
log "Executing sudo shutdown -h now (EBS Stop, not Terminate)..."
exec sudo shutdown -h now
