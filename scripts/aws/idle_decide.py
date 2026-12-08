"""Pure stdlib decision helper for `scripts/aws/idle_shutdown.sh`.

Busy semantics (no `nvidia-smi` dependency):
  1. `disable_flag_present` (`/tmp/no-autostop` exists)  -> keep alive, reset idle timer.
  2. `docker_check_failed` (`docker ps` failed/missing)  -> fail-safe BUSY, reset idle timer.
  3. `active_containers` (running compose service `testbed` or `trainer` via
     `label=com.docker.compose.service=...`, NOT container name regex) -> busy, reset idle timer.
  4. vLLM `/metrics` reachable AND (`num_requests_running > 0` OR `num_requests_waiting > 0`
     OR `request_success_total` changed vs previous check — increased OR decreased on vLLM restart)
     -> busy, reset idle timer.
  5. Stale state guard: if persisted `/var/tmp` state has `now - updated_at > stale_state_minutes`
     (default 15 min, e.g. survived an EC2 Stop/Start cycle), discard the old state and restart
     the idle countdown cleanly from `now`.
  6. Otherwise -> idle; after continuous `idle_minutes` minutes, exit with `SHUTDOWN_EXIT_CODE` (10)
     so the shell wrapper runs `sudo shutdown -h now` (EBS Stop, not Terminate).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

SHUTDOWN_EXIT_CODE = 10
DEFAULT_STALE_STATE_MINUTES = 15

_METRIC_LINE_RE = re.compile(
    r"^(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+(?P<val>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|NaN|\+Inf|-Inf)"
)
_TRACKED_METRICS = {
    "vllm:num_requests_running": "num_requests_running",
    "vllm:num_requests_waiting": "num_requests_waiting",
    "vllm:request_success_total": "request_success_total",
}


@dataclass(frozen=True)
class IdleDecision:
    action: str  # "keep_alive" | "shutdown"
    busy: bool
    reason: str
    elapsed_sec: float
    idle_minutes: int


def parse_vllm_metrics(metrics_text: str) -> dict[str, Optional[float]]:
    """Parse Prometheus exposition text and sum all label series for tracked vLLM metrics."""
    totals: dict[str, float] = {}
    for line in (metrics_text or "").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = _METRIC_LINE_RE.match(s)
        if not m:
            continue
        key = _TRACKED_METRICS.get(m.group("name"))
        if key is None:
            continue
        raw_val = m.group("val")
        if raw_val in ("NaN", "+Inf", "-Inf"):
            continue
        totals[key] = totals.get(key, 0.0) + float(raw_val)
    return {
        "num_requests_running": totals.get("num_requests_running"),
        "num_requests_waiting": totals.get("num_requests_waiting"),
        "request_success_total": totals.get("request_success_total"),
    }


def fetch_vllm_metrics(url: str, timeout_sec: float = 3.0) -> tuple[bool, Optional[dict[str, Optional[float]]]]:
    """Fetch and parse vLLM Prometheus `/metrics`. Returns `(reachable, parsed_metrics)`."""
    if not url:
        return False, None
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if getattr(resp, "status", 200) != 200:
                return False, None
            body = resp.read().decode("utf-8", errors="replace")
        return True, parse_vllm_metrics(body)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False, None


def evaluate_idle_state(
    *,
    now: float,
    idle_minutes: int,
    disable_flag_present: bool,
    active_containers: list[str],
    metrics_reachable: bool,
    metrics: Optional[dict[str, Optional[float]]],
    prev_state: Optional[dict[str, Any]],
    docker_check_failed: bool = False,
    stale_state_minutes: int = DEFAULT_STALE_STATE_MINUTES,
) -> tuple[IdleDecision, dict[str, Any]]:
    """Pure decision function for idle auto-stop. Returns `(decision, next_state)`."""
    prev = dict(prev_state or {})
    stale_discarded = False
    if prev:
        prev_updated = prev.get("updated_at")
        max_gap_sec = float(stale_state_minutes) * 60.0
        if (
            prev_updated is None
            or (float(now) - float(prev_updated)) > max_gap_sec
            or float(now) < float(prev_updated)
        ):
            prev = {}
            stale_discarded = True

    prev_idle_since = prev.get("idle_since")
    prev_total = prev.get("last_request_success_total")

    curr_total: Optional[float] = None
    running = 0.0
    waiting = 0.0
    if metrics_reachable and metrics is not None:
        curr_total = metrics.get("request_success_total")
        running = float(metrics.get("num_requests_running") or 0.0)
        waiting = float(metrics.get("num_requests_waiting") or 0.0)

    def _next_state(idle_since: Optional[float]) -> dict[str, Any]:
        return {
            "idle_since": idle_since,
            "last_request_success_total": curr_total if metrics_reachable else None,
            "updated_at": float(now),
        }

    # 1. Explicit manual bypass flag (/tmp/no-autostop)
    if disable_flag_present:
        return (
            IdleDecision("keep_alive", True, "disable_flag_present", 0.0, idle_minutes),
            _next_state(None),
        )

    # 2. Fail-safe: if `docker ps` errored, treat as BUSY and never shut down
    if docker_check_failed:
        return (
            IdleDecision("keep_alive", True, "docker_check_failed_failsafe", 0.0, idle_minutes),
            _next_state(None),
        )

    # 3. Running workload container (compose service=testbed / trainer)
    if active_containers:
        return (
            IdleDecision("keep_alive", True, "active_containers", 0.0, idle_minutes),
            _next_state(None),
        )

    # 4. Active vLLM requests or completed-request counter change (including vLLM restart reset)
    if metrics_reachable and metrics is not None:
        if running > 0.0 or waiting > 0.0:
            return (
                IdleDecision("keep_alive", True, "vllm_in_flight_requests", 0.0, idle_minutes),
                _next_state(None),
            )
        if curr_total is not None and prev_total is not None:
            if curr_total > prev_total:
                return (
                    IdleDecision("keep_alive", True, "vllm_request_counter_increased", 0.0, idle_minutes),
                    _next_state(None),
                )
            if curr_total < prev_total:
                return (
                    IdleDecision("keep_alive", True, "vllm_counter_reset_restart", 0.0, idle_minutes),
                    _next_state(None),
                )

    # 5. Idle: start or advance idle timer
    idle_since = float(prev_idle_since) if prev_idle_since is not None else float(now)
    elapsed_sec = max(0.0, float(now) - idle_since)
    threshold_sec = float(idle_minutes) * 60.0

    if elapsed_sec >= threshold_sec:
        return (
            IdleDecision("shutdown", False, "idle_threshold_reached", elapsed_sec, idle_minutes),
            _next_state(None),
        )

    if stale_discarded:
        reason = "stale_state_reset_idle_started"
    elif not metrics_reachable:
        reason = "idle_waiting_metrics_unreachable"
    else:
        reason = "idle_waiting"
    return (
        IdleDecision("keep_alive", False, reason, elapsed_sec, idle_minutes),
        _next_state(idle_since),
    )


def _load_state(path: Path) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _save_state_atomic(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".idle_state_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(state, fp, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate EC2 idle auto-stop state.")
    ap.add_argument("--idle-minutes", type=int, default=60)
    ap.add_argument("--stale-state-minutes", type=int, default=DEFAULT_STALE_STATE_MINUTES)
    ap.add_argument("--disable-flag", default="/tmp/no-autostop")
    ap.add_argument("--state-file", default="/var/tmp/thesis_idle_state.json")
    ap.add_argument("--metrics-url", default="http://127.0.0.1:8000/metrics")
    ap.add_argument("--metrics-timeout", type=float, default=3.0)
    ap.add_argument("--active-containers", default="", help="Newline-separated active container descriptions")
    ap.add_argument("--docker-error", action="store_true", help="Mark docker ps check as failed (fail-safe busy)")
    ap.add_argument("--now", type=float, default=None, help="Override epoch timestamp (for testing)")
    args = ap.parse_args(argv)

    now = time.time() if args.now is None else float(args.now)
    state_path = Path(args.state_file)
    prev_state = _load_state(state_path)
    disable_flag_present = Path(args.disable_flag).exists()
    active_containers = [line.strip() for line in (args.active_containers or "").splitlines() if line.strip()]
    metrics_reachable, metrics = fetch_vllm_metrics(args.metrics_url, timeout_sec=args.metrics_timeout)

    decision, next_state = evaluate_idle_state(
        now=now,
        idle_minutes=args.idle_minutes,
        disable_flag_present=disable_flag_present,
        active_containers=active_containers,
        metrics_reachable=metrics_reachable,
        metrics=metrics,
        prev_state=prev_state,
        docker_check_failed=args.docker_error,
        stale_state_minutes=args.stale_state_minutes,
    )
    _save_state_atomic(state_path, next_state)

    summary = {
        "action": decision.action,
        "busy": decision.busy,
        "reason": decision.reason,
        "elapsed_min": round(decision.elapsed_sec / 60.0, 2),
        "idle_minutes": decision.idle_minutes,
        "docker_check_failed": args.docker_error,
        "active_containers_count": len(active_containers),
        "metrics_reachable": metrics_reachable,
        "vllm_metrics": metrics,
    }
    print(json.dumps(summary))
    return SHUTDOWN_EXIT_CODE if decision.action == "shutdown" else 0


if __name__ == "__main__":
    sys.exit(main())
