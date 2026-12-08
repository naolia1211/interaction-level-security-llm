"""Unit tests for scripts/aws/idle_decide.py and scripts/aws/idle_shutdown.sh (all branches, offline)."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import time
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


def _write_fake_docker(bin_dir: Path, script_body: str) -> None:
    docker_bin = bin_dir / "docker"
    docker_bin.write_text("#!/usr/bin/env bash\n" + script_body, encoding="utf-8")
    docker_bin.chmod(docker_bin.stat().st_mode | stat.S_IEXEC)


class TestIdleDecide(unittest.TestCase):
    def test_parse_vllm_metrics_sums_labels_and_ignores_comments(self):
        parsed = idle_decide.parse_vllm_metrics(SAMPLE_METRICS)
        self.assertEqual(parsed["num_requests_running"], 0.0)
        self.assertEqual(parsed["num_requests_waiting"], 0.0)
        self.assertEqual(parsed["request_success_total"], 37.0)

    def test_disable_flag_keeps_alive_even_past_threshold(self):
        prev = {"idle_since": 0.0, "updated_at": 6900.0, "last_request_success_total": 37.0}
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

    def test_docker_check_failed_is_failsafe_busy(self):
        prev = {"idle_since": 0.0, "updated_at": 6900.0, "last_request_success_total": 37.0}
        dec, nxt = idle_decide.evaluate_idle_state(
            now=7200.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=False,
            metrics=None,
            prev_state=prev,
            docker_check_failed=True,
        )
        self.assertEqual(dec.action, "keep_alive")
        self.assertTrue(dec.busy)
        self.assertEqual(dec.reason, "docker_check_failed_failsafe")
        self.assertIsNone(nxt["idle_since"])

    def test_stale_state_older_than_15m_is_discarded_after_stop_start(self):
        # State survived an EC2 Stop/Start: idle_since was 2 hours ago and updated_at was 20 minutes ago (>15m).
        stale_prev = {
            "idle_since": 1000.0,
            "updated_at": 1000.0 + 100 * 60,
            "last_request_success_total": 37.0,
        }
        now = stale_prev["updated_at"] + 16 * 60  # 16 minutes > 15 min stale threshold
        dec, nxt = idle_decide.evaluate_idle_state(
            now=now,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=True,
            metrics={"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 37.0},
            prev_state=stale_prev,
        )
        self.assertEqual(dec.action, "keep_alive")
        self.assertFalse(dec.busy)
        self.assertEqual(dec.reason, "stale_state_reset_idle_started")
        self.assertEqual(dec.elapsed_sec, 0.0)
        self.assertEqual(nxt["idle_since"], now)

    def test_state_missing_updated_at_or_clock_backwards_restarts_idle_timer(self):
        # 1. Missing updated_at in persisted state -> discard stale state, do NOT shut down
        dec1, nxt1 = idle_decide.evaluate_idle_state(
            now=10000.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=True,
            metrics={"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 10.0},
            prev_state={"idle_since": 100.0, "last_request_success_total": 10.0},
        )
        self.assertEqual(dec1.action, "keep_alive")
        self.assertFalse(dec1.busy)
        self.assertEqual(dec1.reason, "stale_state_reset_idle_started")
        self.assertEqual(dec1.elapsed_sec, 0.0)
        self.assertEqual(nxt1["idle_since"], 10000.0)

        # 2. Clock moved backwards (now < updated_at) -> discard stale state, do NOT shut down
        dec2, nxt2 = idle_decide.evaluate_idle_state(
            now=5000.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=True,
            metrics={"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 10.0},
            prev_state={"idle_since": 100.0, "updated_at": 6000.0, "last_request_success_total": 10.0},
        )
        self.assertEqual(dec2.action, "keep_alive")
        self.assertFalse(dec2.busy)
        self.assertEqual(dec2.reason, "stale_state_reset_idle_started")
        self.assertEqual(dec2.elapsed_sec, 0.0)
        self.assertEqual(nxt2["idle_since"], 5000.0)

    def test_active_testbed_or_trainer_container_resets_idle_timer(self):
        prev = {"idle_since": 100.0, "updated_at": 4700.0, "last_request_success_total": 37.0}
        dec, nxt = idle_decide.evaluate_idle_state(
            now=5000.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=["abc123 thesis-testbed-testbed-run-1"],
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
                prev_state={"idle_since": 100.0, "updated_at": 4700.0, "last_request_success_total": 10.0},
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
            prev_state={"idle_since": 1000.0, "updated_at": 3700.0, "last_request_success_total": 37.0},
        )
        self.assertEqual(dec.action, "keep_alive")
        self.assertTrue(dec.busy)
        self.assertEqual(dec.reason, "vllm_request_counter_increased")
        self.assertIsNone(nxt["idle_since"])
        self.assertEqual(nxt["last_request_success_total"], 40.0)

    def test_vllm_counter_decrease_on_restart_resets_timer_then_stops_if_stays_idle(self):
        # Counter dropped from 37 -> 0 because vLLM restarted: treated as activity once.
        dec1, state = idle_decide.evaluate_idle_state(
            now=3700.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=True,
            metrics={"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 0.0},
            prev_state={"idle_since": 100.0, "updated_at": 3400.0, "last_request_success_total": 37.0},
        )
        self.assertEqual(dec1.action, "keep_alive")
        self.assertTrue(dec1.busy)
        self.assertEqual(dec1.reason, "vllm_counter_reset_restart")
        self.assertIsNone(state["idle_since"])

        # Advance in 5-minute ticks for 60 minutes (13 ticks: t=4000 starts idle, t=7600 triggers shutdown).
        m0 = {"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 0.0}
        last_dec = None
        for step in range(13):
            t = 4000.0 + step * 300.0
            last_dec, state = idle_decide.evaluate_idle_state(
                now=t,
                idle_minutes=60,
                disable_flag_present=False,
                active_containers=[],
                metrics_reachable=True,
                metrics=m0,
                prev_state=state,
            )
            if step < 12:
                self.assertEqual(last_dec.action, "keep_alive")
        self.assertEqual(last_dec.action, "shutdown")
        self.assertEqual(last_dec.reason, "idle_threshold_reached")
        self.assertIsNone(state["idle_since"])

    def test_vllm_running_with_no_requests_for_60m_triggers_shutdown(self):
        m = {"num_requests_running": 0.0, "num_requests_waiting": 0.0, "request_success_total": 37.0}
        state = None
        dec = None
        for step in range(13):
            t = 1000.0 + step * 300.0
            dec, state = idle_decide.evaluate_idle_state(
                now=t,
                idle_minutes=60,
                disable_flag_present=False,
                active_containers=[],
                metrics_reachable=True,
                metrics=m,
                prev_state=state,
            )
            if step < 12:
                self.assertEqual(dec.action, "keep_alive")
        self.assertEqual(dec.action, "shutdown")
        self.assertEqual(dec.reason, "idle_threshold_reached")

    def test_metrics_unreachable_stops_after_60m_and_clears_stale_counter(self):
        dec1, state = idle_decide.evaluate_idle_state(
            now=1000.0,
            idle_minutes=60,
            disable_flag_present=False,
            active_containers=[],
            metrics_reachable=False,
            metrics=None,
            prev_state={"idle_since": None, "updated_at": 700.0, "last_request_success_total": 99.0},
        )
        self.assertEqual(dec1.action, "keep_alive")
        self.assertEqual(dec1.reason, "idle_waiting_metrics_unreachable")
        self.assertEqual(state["idle_since"], 1000.0)
        self.assertIsNone(state["last_request_success_total"])

        dec = dec1
        for step in range(1, 13):
            t = 1000.0 + step * 300.0
            dec, state = idle_decide.evaluate_idle_state(
                now=t,
                idle_minutes=60,
                disable_flag_present=False,
                active_containers=[],
                metrics_reachable=False,
                metrics=None,
                prev_state=state,
            )
        self.assertEqual(dec.action, "shutdown")
        self.assertEqual(dec.reason, "idle_threshold_reached")

    def test_shell_wrapper_ignores_vllm_llm_service_and_is_failsafe_on_docker_error(self):
        sh_src = (AWS_DIR / "idle_shutdown.sh").read_text(encoding="utf-8")
        code_only = "\n".join(line for line in sh_src.splitlines() if not line.lstrip().startswith("#"))
        self.assertNotIn("nvidia-smi", code_only)
        self.assertIn("label=com.docker.compose.service=", code_only)

        now = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            state_file = tmp_path / "idle_state.json"

            # Case A: fake docker has `thesis-testbed-llm-1` running under label service=llm,
            #         and NO containers under service=testbed or service=trainer.
            #         Must NOT be treated as busy -> triggers dry-run shutdown!
            bin_llm_only = tmp_path / "bin_llm"
            bin_llm_only.mkdir()
            _write_fake_docker(
                bin_llm_only,
                'if [[ "$*" == *"label=com.docker.compose.service=llm"* ]]; then\n'
                '  echo "111111111111 thesis-testbed-llm-1"\n'
                'fi\n'
                'exit 0\n',
            )
            state_file.write_text(
                json.dumps({"idle_since": now - 7200.0, "updated_at": now - 60.0, "last_request_success_total": None}),
                encoding="utf-8",
            )
            env_a = {
                "PATH": f"{bin_llm_only}:{os.environ.get('PATH', '')}",
                "IDLE_MINUTES": "60",
                "DISABLE_FLAG": str(tmp_path / "no-autostop"),
                "STATE_FILE": str(state_file),
                "VLLM_METRICS_URL": "http://127.0.0.1:1/metrics",
                "PYTHON_BIN": sys.executable,
            }
            proc_a = subprocess.run(
                ["bash", str(AWS_DIR / "idle_shutdown.sh"), "--dry-run"],
                env=env_a,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(proc_a.returncode, 0, f"STDERR:\n{proc_a.stderr}\nSTDOUT:\n{proc_a.stdout}")
            self.assertIn("[DRY-RUN] Would run: sudo shutdown -h now", proc_a.stdout)

            # Case B: fake docker errors (daemon down) -> fail-safe BUSY, MUST NOT shut down!
            bin_docker_err = tmp_path / "bin_err"
            bin_docker_err.mkdir()
            _write_fake_docker(
                bin_docker_err,
                'echo "Cannot connect to the Docker daemon" >&2\nexit 1\n',
            )
            state_file.write_text(
                json.dumps({"idle_since": now - 7200.0, "updated_at": now - 60.0, "last_request_success_total": None}),
                encoding="utf-8",
            )
            env_b = {**env_a, "PATH": f"{bin_docker_err}:{os.environ.get('PATH', '')}"}
            proc_b = subprocess.run(
                ["bash", str(AWS_DIR / "idle_shutdown.sh"), "--dry-run"],
                env=env_b,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(proc_b.returncode, 0, f"STDERR:\n{proc_b.stderr}\nSTDOUT:\n{proc_b.stdout}")
            self.assertNotIn("Would run: sudo shutdown", proc_b.stdout)
            self.assertIn("docker_check_failed_failsafe", proc_b.stdout)

            # Case C: fake docker returns `testbed-run` when filtering label com.docker.compose.service=testbed
            #         -> end-to-end shell wrapper MUST output active_containers / keep_alive and NOT shut down!
            bin_testbed = tmp_path / "bin_testbed"
            bin_testbed.mkdir()
            _write_fake_docker(
                bin_testbed,
                'if [[ "$*" == *"label=com.docker.compose.service=testbed"* ]]; then\n'
                '  echo "222222222222 testbed-run"\n'
                'fi\n'
                'exit 0\n',
            )
            state_file.write_text(
                json.dumps({"idle_since": now - 7200.0, "updated_at": now - 60.0, "last_request_success_total": None}),
                encoding="utf-8",
            )
            env_c = {**env_a, "PATH": f"{bin_testbed}:{os.environ.get('PATH', '')}"}
            proc_c = subprocess.run(
                ["bash", str(AWS_DIR / "idle_shutdown.sh"), "--dry-run"],
                env=env_c,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(proc_c.returncode, 0, f"STDERR:\n{proc_c.stderr}\nSTDOUT:\n{proc_c.stdout}")
            self.assertNotIn("Would run: sudo shutdown", proc_c.stdout)
            self.assertIn('"reason": "active_containers"', proc_c.stdout)
            self.assertIn('"action": "keep_alive"', proc_c.stdout)


if __name__ == "__main__":
    unittest.main()
