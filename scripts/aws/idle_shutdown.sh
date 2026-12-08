#!/usr/bin/env bash
# Auto-stop safety guard for AWS EC2 GPU instance (run via systemd timer every 5 minutes).
# Only install on EC2 after explicit user approval during instance setup (see docs/aws_setup.md).
#
# Busy semantics (no nvidia-smi dependency; decided by scripts/aws/idle_decide.py):
#   - DISABLE_FLAG (/tmp/no-autostop) exists                              -> reset idle timer, stay alive.
#   - `docker ps` fails / docker unavailable                              -> fail-safe BUSY, stay alive.
#   - Running container with compose service label in ACTIVE_SERVICES
#     (`testbed trainer`, via `label=com.docker.compose.service=<svc>`)   -> busy, reset idle timer.
#     NOTE: container name matching is NOT used because `thesis-testbed-llm-1` contains "testbed".
#   - vLLM /metrics (http://127.0.0.1:8000/metrics) has running/waiting>0
#     or request_success_total changed since previous check               -> busy, reset idle timer.
#   - State older than STALE_STATE_MINUTES (default 15m across Stop/Start)-> discarded; timer restarts.
#   - Continuously idle for >= IDLE_MINUTES (default 60)                  -> `sudo shutdown -h now`
#     (on EBS-backed EC2 with Shutdown behavior = Stop, this STOPS the instance without terminating it).
#
# Usage:
#   IDLE_MINUTES=60 bash scripts/aws/idle_shutdown.sh [--dry-run]
set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
IDLE_MINUTES="${IDLE_MINUTES:-60}"
STALE_STATE_MINUTES="${STALE_STATE_MINUTES:-15}"
DISABLE_FLAG="${DISABLE_FLAG:-/tmp/no-autostop}"
STATE_FILE="${STATE_FILE:-/var/tmp/thesis_idle_state.json}"
VLLM_METRICS_URL="${VLLM_METRICS_URL:-http://127.0.0.1:8000/metrics}"
ACTIVE_SERVICES="${ACTIVE_SERVICES:-testbed trainer}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

log() {
  echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] [idle_shutdown] $*"
}

DOCKER_ERROR=0
ACTIVE_CONTAINERS=""
if ! command -v docker >/dev/null 2>&1; then
  log "WARN: docker command not found; treating as fail-safe BUSY." >&2
  DOCKER_ERROR=1
else
  for svc in $ACTIVE_SERVICES; do
    if SVC_OUT="$(docker ps --filter "label=com.docker.compose.service=${svc}" --format '{{.ID}} {{.Names}}' 2>&1)"; then
      if [ -n "$SVC_OUT" ]; then
        if [ -n "$ACTIVE_CONTAINERS" ]; then
          ACTIVE_CONTAINERS="${ACTIVE_CONTAINERS}"$'\n'"${SVC_OUT}"
        else
          ACTIVE_CONTAINERS="${SVC_OUT}"
        fi
      fi
    else
      log "WARN: docker ps failed for compose service=${svc} (${SVC_OUT}); treating as fail-safe BUSY." >&2
      DOCKER_ERROR=1
      break
    fi
  done
fi

PY_ARGS=(
  -B "$SCRIPT_DIR/idle_decide.py"
  --idle-minutes "$IDLE_MINUTES"
  --stale-state-minutes "$STALE_STATE_MINUTES"
  --disable-flag "$DISABLE_FLAG"
  --state-file "$STATE_FILE"
  --metrics-url "$VLLM_METRICS_URL"
  --active-containers "$ACTIVE_CONTAINERS"
)
if [ "$DOCKER_ERROR" -eq 1 ]; then
  PY_ARGS+=(--docker-error)
fi

set +e
DECISION_OUT="$("$PYTHON_BIN" "${PY_ARGS[@]}")"
RC=$?
set -e

log "$DECISION_OUT"

if [ "$RC" -eq 0 ]; then
  exit 0
fi

if [ "$RC" -eq 10 ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    log "[DRY-RUN] Would run: sudo shutdown -h now (EBS Stop, not Terminate)."
    exit 0
  fi
  log "Executing sudo shutdown -h now (EBS Stop, not Terminate)..."
  exec sudo shutdown -h now
fi

log "ERROR: idle_decide.py exited with unexpected code $RC; refusing to shut down (fail-safe)." >&2
exit "$RC"
