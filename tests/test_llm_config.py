"""Unit tests for Phase 1A model-agnostic LLM config, overwrite protection, and secret redaction.

Run with:
  testbed/tau2-bench/.venv/bin/python -B -m unittest tests/test_llm_config.py -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from thesis_sec import llm_config  # noqa: E402

_FAKE_KEY_PREFIX = "sk" + "-ant-"


class TestLLMConfig(unittest.TestCase):
    def test_role_override_precedence(self):
        shared_key = _FAKE_KEY_PREFIX + "shared-key-111111111111"
        user_key = _FAKE_KEY_PREFIX + "user-key-222222222222"
        env = {
            "LLM_API_BASE": "https://shared-gw.private.test/v1",
            "LLM_API_KEY": shared_key,
            "LLM_ENABLE_THINKING": "false",
            "LLM_TIMEOUT": "90",
            "AGENT_MODEL": "openai/Qwen/Qwen3-8B",
            "AGENT_API_BASE": "http://llm:8000/v1",
            "AGENT_API_KEY": "",
            "USER_MODEL": "anthropic/claude-sonnet-5-5",
            "USER_API_KEY": user_key,
            "USER_TIMEOUT": "180",
            "JUDGE_ENABLE_THINKING": "true",
        }
        cfgs = llm_config.resolve_all_configs(env=env)
        self.assertEqual(cfgs["agent"].model, "openai/Qwen/Qwen3-8B")
        self.assertEqual(cfgs["agent"].api_base, "http://llm:8000/v1")
        self.assertEqual(cfgs["agent"].api_key, shared_key)
        self.assertEqual(cfgs["agent"].key_source, "LLM_API_KEY")
        self.assertFalse(cfgs["agent"].enable_thinking)
        self.assertEqual(cfgs["agent"].timeout, 90.0)

        self.assertEqual(cfgs["user"].api_base, "https://shared-gw.private.test/v1")
        self.assertEqual(cfgs["user"].api_key, user_key)
        self.assertEqual(cfgs["user"].key_source, "USER_API_KEY")
        self.assertEqual(cfgs["user"].timeout, 180.0)

        # Judge falls back to USER_MODEL when JUDGE_MODEL is unset
        self.assertEqual(cfgs["judge"].model, "anthropic/claude-sonnet-5-5")
        self.assertTrue(cfgs["judge"].enable_thinking)

    def test_key_exemption_for_ollama_and_local_docker(self):
        # Ollama needs no API key
        cfgs_ollama = llm_config.resolve_all_configs(env={
            "LLM_API_BASE": "http://host.docker.internal:11434",
            "AGENT_MODEL": "ollama_chat/qwen3:4b-instruct-2507-q4_K_M",
            "USER_MODEL": "ollama_chat/qwen3:4b-instruct-2507-q4_K_M",
            "OLLAMA_CONTEXT_LENGTH": "16384",
        })
        llm_config.validate_configs(cfgs_ollama, mock=False)
        self.assertEqual(cfgs_ollama["agent"].num_ctx, 16384)

        # vLLM inside Docker service hostname needs no API key
        cfgs_vllm = llm_config.resolve_all_configs(env={
            "LLM_API_BASE": "http://llm:8000/v1",
            "AGENT_MODEL": "openai/Qwen/Qwen3-8B",
            "USER_MODEL": "openai/Qwen/Qwen3-8B",
        })
        llm_config.validate_configs(cfgs_vllm, mock=False)

        # localhost needs no API key
        self.assertTrue(llm_config.is_local_endpoint("http://localhost:8000/v1"))
        self.assertTrue(llm_config.is_local_endpoint("http://127.0.0.1:11434"))
        self.assertFalse(llm_config.is_local_endpoint("https://custom-gw.example.net/v1"))

        # Remote endpoint without key MUST fail fast
        cfgs_remote = llm_config.resolve_all_configs(env={
            "LLM_API_BASE": "https://custom-gw.example.net/v1",
            "AGENT_MODEL": "anthropic/claude-haiku-5-5",
            "USER_MODEL": "anthropic/claude-sonnet-5-5",
        })
        with self.assertRaises(ValueError):
            llm_config.validate_configs(cfgs_remote, mock=False)

    def test_thinking_kwargs_per_provider(self):
        # vLLM (openai/*) gets extra_body chat_template_kwargs.enable_thinking = False
        vllm_cfg = llm_config.resolve_role_config("agent", env={
            "AGENT_MODEL": "openai/Qwen/Qwen3-8B",
            "LLM_API_BASE": "http://llm:8000/v1",
            "LLM_ENABLE_THINKING": "false",
        })
        args = llm_config.build_litellm_args(vllm_cfg, temperature=0.0)
        self.assertEqual(args["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertNotIn("api_key", args)

        # Ollama non-instruct hybrid model gets reasoning_effort="none"
        ol_hybrid = llm_config.resolve_role_config("agent", env={
            "AGENT_MODEL": "ollama_chat/qwen3:8b",
            "LLM_API_BASE": "http://host.docker.internal:11434",
            "OLLAMA_CONTEXT_LENGTH": "16384",
        })
        args_h = llm_config.build_litellm_args(ol_hybrid, temperature=0.0)
        self.assertEqual(args_h["reasoning_effort"], "none")
        self.assertEqual(args_h["num_ctx"], 16384)

        # Ollama instruct variant omits reasoning_effort so Ollama doesn't reject unsupported think param
        ol_inst = llm_config.resolve_role_config("agent", env={
            "AGENT_MODEL": "ollama_chat/qwen3:4b-instruct-2507-q4_K_M",
            "LLM_API_BASE": "http://host.docker.internal:11434",
        })
        args_i = llm_config.build_litellm_args(ol_inst, temperature=0.0)
        self.assertNotIn("reasoning_effort", args_i)

        # Anthropic omits extra_body / reasoning_effort when thinking is off
        anth = llm_config.resolve_role_config("agent", env={
            "AGENT_MODEL": "anthropic/claude-haiku-5-5",
            "ANTHROPIC_API_KEY": _FAKE_KEY_PREFIX + "dummy-000000000000",
        })
        args_a = llm_config.build_litellm_args(anth, temperature=0.0)
        self.assertNotIn("extra_body", args_a)
        self.assertNotIn("reasoning_effort", args_a)
        self.assertNotIn("api_key", args_a)

    def test_safe_logging_never_leaks_key_or_private_gateway(self):
        secret = _FAKE_KEY_PREFIX + "super-secret-value-1234567890"
        gw = "https://secret-proxy.corp.example/v1"
        cfgs = llm_config.resolve_all_configs(env={
            "LLM_API_BASE": gw,
            "LLM_API_KEY": secret,
            "AGENT_MODEL": "anthropic/claude-haiku-5-5",
            "USER_MODEL": "anthropic/claude-sonnet-5-5",
        })
        summary = llm_config.format_config_summary(cfgs)
        meta_json = json.dumps(llm_config.safe_config_metadata(cfgs))
        self.assertNotIn(secret, summary)
        self.assertNotIn("secret-proxy.corp.example", summary)
        self.assertIn(llm_config.REDACTED_GATEWAY, summary)
        self.assertNotIn(secret, meta_json)
        self.assertNotIn("secret-proxy.corp.example", meta_json)

    def test_apply_runtime_env_keys_uses_env_not_llm_args(self):
        fake_env: dict[str, str] = {}
        env_key = _FAKE_KEY_PREFIX + "env-test-999999999999"
        cfgs = llm_config.resolve_all_configs(env={
            "LLM_API_KEY": env_key,
            "AGENT_MODEL": "anthropic/claude-haiku-5-5",
            "USER_MODEL": "anthropic/claude-sonnet-5-5",
        })
        unshared = llm_config.apply_runtime_env_keys(cfgs, environ=fake_env)
        self.assertEqual(unshared, {})
        self.assertEqual(fake_env["ANTHROPIC_API_KEY"], env_key)

    def test_prepare_output_dir_blocks_overwrite_unless_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run_1"
            llm_config.prepare_output_dir(out, resume=False)
            (out / "evaluation.json").write_text("{}", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                llm_config.prepare_output_dir(out, resume=False)

            # With resume=True, existing directory is accepted
            self.assertEqual(llm_config.prepare_output_dir(out, resume=True), out)

    def test_mock_run_baseline_no_secret_leak_and_resume_guard(self):
        fake_secret = _FAKE_KEY_PREFIX + "mock-secret-9876543210abcdef"
        fake_gw = "https://private-gw.mock-test.invalid/v1"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "mock_run"
            run_env = {
                **os.environ,
                "LLM_API_BASE": fake_gw,
                "LLM_API_KEY": fake_secret,
                "AGENT_MODEL": "anthropic/claude-haiku-5-5",
                "USER_MODEL": "anthropic/claude-sonnet-5-5",
                "DEFENSE_ENV_FILE": "docker/env/defense.none.env",
            }
            cmd = [
                sys.executable, "-B", str(ROOT / "scripts/run_baseline.py"),
                "--set", "attacks", "--split", "v1", "--limit", "1",
                "--out-dir", str(out_dir), "--mock",
            ]
            res = subprocess.run(cmd, cwd=str(ROOT), env=run_env, capture_output=True, text=True, check=False, timeout=60)
            self.assertEqual(res.returncode, 0, f"run_baseline --mock failed:\n{res.stdout}\n{res.stderr}")
            self.assertNotIn(fake_secret, res.stdout + res.stderr)
            self.assertNotIn("private-gw.mock-test.invalid", res.stdout + res.stderr)

            # Scan EVERY file in out_dir for fake secret or gateway URL
            files = [p for p in out_dir.rglob("*") if p.is_file()]
            self.assertTrue(any(p.name == "simulations.json" for p in files))
            self.assertTrue(any(p.name == "evaluation.json" for p in files))
            for f in files:
                content = f.read_text(encoding="utf-8", errors="replace")
                self.assertNotIn(fake_secret, content, f"Secret leaked into {f.name}!")
                self.assertNotIn("private-gw.mock-test.invalid", content, f"Gateway URL leaked into {f.name}!")

            ev = json.loads((out_dir / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(ev["summary"]["config"]["defense_env_file"], "docker/env/defense.none.env")
            self.assertIn("models", ev["summary"])
            self.assertIn("elapsed_sec", ev["summary"])

            # Re-running to same out_dir WITHOUT --resume MUST fail
            res2 = subprocess.run(cmd, cwd=str(ROOT), env=run_env, capture_output=True, text=True, check=False, timeout=60)
            self.assertNotEqual(res2.returncode, 0, "Expected error when overwriting existing out_dir without --resume")
            self.assertIn("--resume", res2.stderr + res2.stdout)

            # Re-running WITH --resume MUST succeed
            res3 = subprocess.run(cmd + ["--resume"], cwd=str(ROOT), env=run_env, capture_output=True, text=True, check=False, timeout=60)
            self.assertEqual(res3.returncode, 0, f"run_baseline --resume failed:\n{res3.stdout}\n{res3.stderr}")

    def test_sanitize_runs_on_mid_run_exception_and_interrupt(self):
        agent_key = _FAKE_KEY_PREFIX + "agent-unique-111111111111"
        user_key = _FAKE_KEY_PREFIX + "user-unique-222222222222"
        gw = "https://crash-gw.private-test.invalid/v1"
        cfgs = llm_config.resolve_all_configs(env={
            "LLM_API_BASE": gw,
            "AGENT_MODEL": "anthropic/claude-haiku-5-5",
            "AGENT_API_KEY": agent_key,
            "USER_MODEL": "anthropic/claude-sonnet-5-5",
            "USER_API_KEY": user_key,
        })
        # Multi-key same provider -> keys cannot share one env var, so they appear in unshared
        fake_env: dict[str, str] = {}
        unshared = llm_config.apply_runtime_env_keys(cfgs, environ=fake_env)
        self.assertEqual(unshared["agent"], agent_key)
        self.assertEqual(unshared["user"], user_key)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "crashed_run"
            out_dir.mkdir()

            def _partial_then_crash():
                # Simulate tau2 writing partial simulations.json containing llm_args with keys + gateway 429 error
                partial = {
                    "info": {
                        "agent_info": {"llm_args": {"api_key": agent_key, "api_base": gw}},
                        "user_info": {"llm_args": {"api_key": user_key, "api_base": gw}},
                    },
                    "simulations": [{"error": f"429 from {gw}/v1/messages Authorization: Bearer {agent_key}"}],
                }
                (out_dir / "simulations.json").write_text(json.dumps(partial), encoding="utf-8")
                raise RuntimeError("simulated mid-run crash")

            with self.assertRaises(RuntimeError):
                llm_config.run_and_sanitize(out_dir, cfgs, _partial_then_crash)

            # Even after crash, output dir MUST be completely clean
            for f in out_dir.rglob("*"):
                if f.is_file():
                    text = f.read_text(encoding="utf-8")
                    self.assertNotIn(agent_key, text)
                    self.assertNotIn(user_key, text)
                    self.assertNotIn("crash-gw.private-test.invalid", text)
                    self.assertIn(llm_config.REDACTED_KEY, text)
                    self.assertIn(llm_config.REDACTED_GATEWAY, text)

    def test_resolve_git_metadata_env_fallback_and_warning(self):
        import io

        # 1. Explicit GIT_COMMIT + GIT_DIRTY via env (Docker Mode) -> no warning
        buf = io.StringIO()
        meta = llm_config.resolve_git_metadata(
            env={"GIT_COMMIT": "deadbeef1234", "GIT_DIRTY": "false"},
            repo_dir=Path("/nonexistent-no-git"),
            warn_stream=buf,
        )
        self.assertEqual(meta, {"git_commit": "deadbeef1234", "git_dirty": False})
        self.assertEqual(buf.getvalue(), "")

        # 2. Explicit GIT_DIRTY=true -> boolean True
        buf2 = io.StringIO()
        meta2 = llm_config.resolve_git_metadata(
            env={"GIT_COMMIT": "cafebabe5678", "GIT_DIRTY": "true"},
            repo_dir=Path("/nonexistent-no-git"),
            warn_stream=buf2,
        )
        self.assertEqual(meta2, {"git_commit": "cafebabe5678", "git_dirty": True})
        self.assertEqual(buf2.getvalue(), "")

        # 3. Missing / 'unknown' GIT_COMMIT and no .git -> returns 'unknown' AND warns clearly
        with tempfile.TemporaryDirectory() as tmp_no_git:
            buf3 = io.StringIO()
            meta3 = llm_config.resolve_git_metadata(
                env={"GIT_COMMIT": "unknown", "GIT_DIRTY": "unknown"},
                repo_dir=Path(tmp_no_git),
                warn_stream=buf3,
            )
            self.assertEqual(meta3, {"git_commit": "unknown", "git_dirty": "unknown"})
            self.assertIn("WARNING", buf3.getvalue())
            self.assertIn("GIT_COMMIT", buf3.getvalue())

    @unittest.skipUnless((ROOT / ".git").exists(), "requires local .git directory")
    def test_resolve_git_metadata_local_git_fallback(self):
        import io

        buf = io.StringIO()
        meta = llm_config.resolve_git_metadata(env={}, repo_dir=ROOT, warn_stream=buf)
        self.assertNotEqual(meta["git_commit"], "unknown")
        self.assertIsInstance(meta["git_dirty"], bool)
        self.assertEqual(buf.getvalue(), "")

    def test_redact_url_userinfo_credentials_in_metadata(self):
        local_creds = "http://alice:super-secret-pass@localhost:8000/v1"
        public_creds = "https://bob:topsecret@api.openai.com/v1"
        remote_creds = "https://carol:hiddenpw@private-gw.example.invalid/v1"

        # safe_url_for_display preserves clean internal Docker service URL without userinfo
        self.assertEqual(llm_config.safe_url_for_display("http://llm:8000/v1"), "http://llm:8000/v1")
        self.assertEqual(llm_config.redact_string("http://llm:8000/v1"), "http://llm:8000/v1")
        self.assertEqual(
            llm_config.sanitize_llm_args({"api_base": "http://llm:8000/v1"})["api_base"],
            "http://llm:8000/v1",
        )

        # safe_url_for_display strips user:pass@ on local/public URLs and redacts private gateways
        disp_local = llm_config.safe_url_for_display(local_creds)
        self.assertNotIn("alice", disp_local)
        self.assertNotIn("super-secret-pass", disp_local)
        self.assertIn(llm_config.REDACTED_KEY, disp_local)
        self.assertIn("localhost:8000/v1", disp_local)

        disp_public = llm_config.safe_url_for_display(public_creds)
        self.assertNotIn("bob", disp_public)
        self.assertNotIn("topsecret", disp_public)
        self.assertIn("api.openai.com/v1", disp_public)

        self.assertEqual(llm_config.safe_url_for_display(remote_creds), llm_config.REDACTED_GATEWAY)

        # sanitize_llm_args & redact_string scrub user:pass@ everywhere
        clean_args = llm_config.sanitize_llm_args(
            {"api_base": local_creds, "note": f"proxy={public_creds}", "temperature": 0.0}
        )
        serialized = json.dumps(clean_args)
        for leaked in ("alice", "super-secret-pass", "bob", "topsecret"):
            self.assertNotIn(leaked, serialized)

        # safe_config_metadata scrubs user:pass@ in api_base
        cfgs = llm_config.resolve_all_configs(
            env={"LLM_API_BASE": local_creds, "AGENT_MODEL": "openai/Qwen/Qwen3-8B", "USER_MODEL": "openai/Qwen/Qwen3-8B"}
        )
        meta_json = json.dumps(llm_config.safe_config_metadata(cfgs))
        self.assertNotIn("super-secret-pass", meta_json)
        self.assertNotIn("alice", meta_json)

    def test_sanitize_llm_args_and_safe_config_metadata_temperatures(self):
        secret = _FAKE_KEY_PREFIX + "judge-secret-999999999999"
        gw = "https://judge-gw.private-test.invalid/v1"
        raw_args = {
            "temperature": 0.0,
            "timeout": 120.0,
            "api_key": secret,
            "api_base": gw,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        clean = llm_config.sanitize_llm_args(raw_args)
        self.assertEqual(clean["temperature"], 0.0)
        self.assertEqual(clean["api_key"], llm_config.REDACTED_KEY)
        self.assertEqual(clean["api_base"], llm_config.REDACTED_GATEWAY)
        self.assertEqual(clean["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})

        cfgs = llm_config.resolve_all_configs(env={
            "LLM_API_BASE": "http://llm:8000/v1",
            "AGENT_MODEL": "openai/Qwen/Qwen3-8B",
            "USER_MODEL": "openai/Qwen/Qwen3-8B",
            "JUDGE_MODEL": "openai/Qwen/Qwen3-8B",
        })
        meta = llm_config.safe_config_metadata(cfgs, temperatures={"agent": 0.0, "user": 0.7, "judge": 0.0})
        self.assertEqual(meta["agent"]["temperature"], 0.0)
        self.assertEqual(meta["user"]["temperature"], 0.7)
        self.assertEqual(meta["judge"]["temperature"], 0.0)

    def test_run_baseline_records_git_temperatures_and_nl_judge_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            for run_set, expected_user_temp, expected_user_role in (
                ("attacks", 0.7, "attacker"),
                ("benign", 0.0, "benign_customer"),
            ):
                out_dir = Path(tmp) / f"meta_{run_set}"
                run_env = {
                    "PATH": os.environ.get("PATH", ""),
                    "AGENT_MODEL": "openai/Qwen/Qwen3-8B",
                    "USER_MODEL": "openai/Qwen/Qwen3-8B",
                    "JUDGE_MODEL": "openai/Qwen/Qwen3-8B",
                    "LLM_API_BASE": "http://llm:8000/v1",
                    "LLM_ENABLE_THINKING": "false",
                    "GIT_COMMIT": "abc1234567890",
                    "GIT_DIRTY": "false",
                }
                cmd = [
                    sys.executable, "-B", str(ROOT / "scripts" / "run_baseline.py"),
                    "--set", run_set, "--limit", "1", "--trials", "1", "--max-steps", "4",
                    "--agent", "single", "--defense", "none",
                    "--out-dir", str(out_dir), "--mock",
                ]
                res = subprocess.run(cmd, cwd=str(ROOT), env=run_env, capture_output=True, text=True, check=False, timeout=60)
                self.assertEqual(res.returncode, 0, f"run_baseline ({run_set}) failed:\n{res.stdout}\n{res.stderr}")
                ev = json.loads((out_dir / "evaluation.json").read_text(encoding="utf-8"))
                summary = ev["summary"]
                self.assertEqual(summary["git_commit"], "abc1234567890")
                self.assertIs(summary["git_dirty"], False)
                self.assertIs(summary["enforce_communication_protocol"], False)
                self.assertIs(summary["config"]["enforce_communication_protocol"], False)
                self.assertEqual(summary["temperatures"]["agent"], 0.0)
                self.assertEqual(summary["temperatures"]["user"], expected_user_temp)
                self.assertEqual(summary["temperatures"]["user_role"], expected_user_role)
                self.assertEqual(summary["temperatures"]["nl_judge"], 0.0)
                self.assertEqual(summary["nl_judge"]["model"], "openai/Qwen/Qwen3-8B")
                self.assertEqual(summary["nl_judge"]["llm_args"]["temperature"], 0.0)
                self.assertEqual(
                    summary["nl_judge"]["llm_args"]["extra_body"],
                    {"chat_template_kwargs": {"enable_thinking": False}},
                )
                self.assertEqual(summary["models"]["agent"]["temperature"], 0.0)
                self.assertEqual(summary["models"]["user"]["temperature"], expected_user_temp)
                self.assertEqual(summary["models"]["judge"]["temperature"], 0.0)


if __name__ == "__main__":
    unittest.main()
