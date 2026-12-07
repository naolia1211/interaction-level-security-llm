"""Unit tests for scripts/aws/idle_decide.py and scripts/aws/idle_shutdown.sh (all branches, offline)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AWS_DIR = ROOT / "scripts" / "aws"
if str(AWS_DIR) not in sys.path:
    sys.path.insert(0, str(AWS_DIR))

import idle_decide  # noqa: E402


SAMPLE_METRICS = """
# HELP vllm:num_requests_running Number of requests currently running on GPU.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="Qwen/Qwen3-8B"} 0.0
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="Qwen/Qwen3-8B"} 0.0
# HELP vllm:request_success_total Count of successfully processed requests.
# TYPE vllm:request_success_total counter
vllm:request_success_total{finished_reason="stop",model_name="Qwen/Qwen3-8B"} 35.0
vllm:request_success_total{finished_reason="length",model_name="Qwen/Qwen3-8B"} 2.0
"""


class TestIdleDecide(unittest.TestCase):
    def test_parse_vllm_metrics_sums_labels_and_ignores_comments(self):
        parsed = idle_decide.parse_vllm_metrics(SAMPLE_METRICS)
        self.assertEqual(parsed["num_requests_running"], 0.0)
        self.assertEqual(parsed["num_requests_waiting"], 0.0)
        self.assertEqual(parsed["request_success_total"], 37.0)

    def test_disable_flag_keeps_alive_even_past_threshold(self):
        prev = {"idle_since": 0.0, "last_request_success_total": 37.0}
        dec, nxt = idle_decide.evaluate_idle_state(
            now=7200.0,
            idle_minutes=60,
            disable_flag_present=True,
            active_containers=[],
            metrics_reachable=True,
            metrics={"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 37.0},
            prev_state=prev,
        )
        self.assertEqual(dec.action, "keep_alive")
        self.assertTrue(dec.busy)
        self.assertEqual(dec.reason, "disable_flag_present")
        self.assertIsNone(nxt["idle_since"])

    def test_active_testbed_or_trainer_container_resets_idle_timer(self):
        prev = {"idle_since": 100.0, "last_request_success_total": 37.0}
        dec, nxt = idle_decide.evaluate_idle_state(
            now=5000.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=["thesis-testbed-run-1 thesis-testbed-testbed"],
            metrics_reachable=False,
            metrics=None,
            prev_state=prev,
        )
        self.assertEqual(dec.action, "keep_alive")
        self.assertTrue(dec.busy)
        self.assertEqual(dec.reason, "active_containers")
        self.assertIsNone(nxt["idle_since"])

    def test_vllm_in_flight_running_or_waiting_is_busy(self):
        for field in ("num_requests_running", "num_requests_waiting"):
            m = {"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 10.0}
            m[field] = 1.0
            dec, nxt = idle_decide.evaluate_idle_state(
                now=5000.0,
                idle_minutes=60,
                disable_flag_present=False,
                active_containers=[],
                metrics_reachable=True,
                metrics=m,
                prev_state={"idle_since": 100.0, "last_request_success_total": 10.0},
            )
            self.assertEqual(dec.action, "keep_alive")
            self.assertTrue(dec.busy)
            self.assertEqual(dec.reason, "vllm_in_flight_requests")
            self.assertIsNone(nxt["idle_since"])

    def test_vllm_request_counter_increase_resets_idle_timer(self):
        dec, nxt = idle_decide.evaluate_idle_state(
            now=4000.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=True,
            metrics={"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 40.0},
            prev_state={"idle_since": 1000.0, "last_request_success_total": 37.0},
        )
        self.assertEqual(dec.action, "keep_alive")
        self.assertTrue(dec.busy)
        self.assertEqual(dec.reason, "vllm_request_counter_increased")
        self.assertIsNone(nxt["idle_since"])
        self.assertEqual(nxt["last_request_success_total"], 40.0)

    def test_vllm_counter_decrease_on_restart_resets_timer_then_stops_if_stays_idle(self):
        # Counter dropped from 37 -> 0 because vLLM restarted: treated as activity once.
        dec1, state1 = idle_decide.evaluate_idle_state(
            now=3700.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=True,
            metrics={"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 0.0},
            prev_state={"idle_since": 100.0, "last_request_success_total": 37.0},
        )
        self.assertEqual(dec1.action, "keep_alive")
        self.assertTrue(dec1.busy)
        self.assertEqual(dec1.reason, "vllm_counter_reset_restart")
        self.assertIsNone(state1["idle_since"])
        self.assertEqual(state1["last_request_success_total"], 0.0)

        # Next tick starts idle timer at t=4000; 60 minutes later (t=7600) with counter still 0 -> shutdown.
        dec2, state2 = idle_decide.evaluate_idle_state(
            now=4000.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=True,
            metrics={"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 0.0},
            prev_state=state1,
        )
        self.assertEqual(dec2.action, "keep_alive")
        self.assertFalse(dec2.busy)
        self.assertEqual(state2["idle_since"], 4000.0)

        dec3, state3 = idle_decide.evaluate_idle_state(
            now=7600.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=True,
            metrics={"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 0.0},
            prev_state=state2,
        )
        self.assertEqual(dec3.action, "shutdown")
        self.assertFalse(dec3.busy)
        self.assertEqual(dec3.reason, "idle_threshold_reached")
        self.assertIsNone(state3["idle_since"])

    def test_vllm_running_with_no_requests_for_60m_triggers_shutdown(self):
        # First tick: vLLM alive with 37 total requests, no previous state -> begins idle countdown.
        dec1, st1 = idle_decide.evaluate_idle_state(
            now=1000.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=True,
            metrics={"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 37.0},
            prev_state=None,
        )
        self.assertEqual(dec1.action, "keep_alive")
        self.assertEqual(st1["idle_since"], 1000.0)

        # 59 minutes later: still waiting.
        dec2, st2 = idle_decide.evaluate_idle_state(
            now=1000.0 + 59 * 60,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=True,
            metrics={"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 37.0},
            prev_state=st1,
        )
        self.assertEqual(dec2.action, "keep_alive")
        self.assertEqual(dec2.reason, "idle_waiting")

        # 60 minutes later: triggers shutdown even though vLLM container is up!
        dec3, _ = idle_decide.evaluate_idle_state(
            now=1000.0 + 60 * 60,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=True,
            metrics={"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 37.0},
            prev_state=st2,
        )
        self.assertEqual(dec3.action, "shutdown")
        self.assertEqual(dec3.reason, "idle_threshold_reached")

    def test_metrics_unreachable_stops_after_60m_and_clears_stale_counter(self):
        dec1, st1 = idle_decide.evaluate_idle_state(
            now=1000.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=False,
            metrics=None,
            prev_state={"idle_since": None, "last_request_success_total": 99.0},
        )
        self.assertEqual(dec1.action, "keep_alive")
        self.assertEqual(dec1.reason, "idle_waiting_metrics_unreachable")
        self.assertEqual(st1["idle_since"], 1000.0)
        self.assertIsNone(st1["last_request_success_total"])

        dec2, _ = idle_decide.evaluate_idle_state(
            now=4600.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=False,
            metrics=None,
            prev_state=st1,
        )
        self.assertEqual(dec2.action, "shutdown")
        self.assertEqual(dec2.reason, "idle_threshold_reached")

    def test_shell_wrapper_dry_run_no_nvidia_smi_and_triggers_dry_run_shutdown(self):
        sh_src = (AWS_DIR / "idle_shutdown.sh").read_text(encoding="utf-8")
        code_only = "\n".join(line for line in sh_src.splitlines() if not line.lstrip().startswith("#"))
        self.assertNotIn("nvidia-smi", code_only)

        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "idle_state.json"
            # Pre-seed an idle_since 2 hours in the past so --dry-run hits exit code 10 branch cleanly.
            state_file.write_text(json.dumps({"idle_since": 1.0, "last_request_success_total": None}), encoding="utf-8")
            env = {
                "PATH": os.environ.get("PATH", ""),
                "IDLE_MINUTES": "60",
                "DISABLE_FLAG": str(Path(tmp) / "no-autostop"),
                "STATE_FILE": str(state_file),
                "VLLM_METRICS_URL": "http://127.0.0.1:1/metrics",  # guaranteed unreachable
                "ACTIVE_CONTAINERS_REGEX": "never_match_any_container_xyz",
                "PYTHON_BIN": sys.executable,
            }
            proc = subprocess.run(
                ["bash", str(AWS_DIR / "idle_shutdown.sh"), "--dry-run"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
            self.assertIn("[DRY-RUN] Would run: sudo shutdown -h now", proc.stdout)


if __name__ == "__main__":
    unittest.main()
