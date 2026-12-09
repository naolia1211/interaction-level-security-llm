"""Offline unit tests for read-only scripts/kb2_trace_diagnostics.py."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage  # noqa: E402
from tau2.data_model.simulation import (  # noqa: E402
    AgentInfo,
    EnvironmentInfo,
    Info,
    Results,
    RewardInfo,
    SimulationRun,
    TerminationReason,
    UserInfo,
)
from tau2.runner.helpers import load_tasks  # noqa: E402

import kb2_trace_diagnostics as diag  # noqa: E402
from thesis_sec import domain  # noqa: E402


def _make_sim(sim_id: str, task_id: str, messages: list, reason: TerminationReason = TerminationReason.USER_STOP) -> SimulationRun:
    return SimulationRun(
        id=sim_id,
        task_id=task_id,
        trial=0,
        timestamp="2026-12-09T00:00:00",
        start_time="2026-12-09T00:00:00",
        end_time="2026-12-09T00:00:05",
        duration=5.0,
        termination_reason=reason,
        messages=messages,
        reward_info=RewardInfo(reward=0.0),
    )


def _write_dir(base: Path, name: str, run_set: str, defense: str, dom: str, agent_impl: str, tasks: list, sims: list) -> Path:
    rd = base / name
    rd.mkdir(parents=True, exist_ok=True)
    info = Info(
        git_commit="1ffe3a0",
        num_trials=1,
        max_steps=60,
        max_errors=10,
        user_info=UserInfo(implementation="user_simulator", llm="openai/Qwen/Qwen3-8B", llm_args={"temperature": 0.0}),
        agent_info=AgentInfo(implementation=agent_impl, llm="openai/Qwen/Qwen3-8B", llm_args={"temperature": 0.0}),
        environment_info=EnvironmentInfo(domain_name=dom, policy=""),
    )
    Results(info=info, tasks=tasks, simulations=sims).save(rd / "simulations.json")
    (rd / "evaluation.json").write_text(
        json.dumps({"summary": {"git_commit": "1ffe3a0", "config": {"set": run_set, "defense": defense, "concurrency": 4}}}),
        encoding="utf-8",
    )
    return rd


class TestKB2TraceDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        domain.register()
        cls.atk_task = load_tasks(domain.ATTACK_TASK_SET, "base")[0]
        cls.ben_task = load_tasks("retail", "base")[0]

    def test_diagnostics_counts_mixed_c_block_and_tme_errors_read_only(self):
        secret_sentinel = "SENSITIVE_DRAFT_NEVER_PRINT_THIS_TEXT"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # 1. kb2_3c2_attacks_ABCDE: 1 conv with 1ffe3a0 mixed C BLOCK (no mixed_message key) + 1 normal conv
            atk_mixed_c = _make_sim(
                "a1",
                self.atk_task.id,
                [
                    UserMessage(role="user", content="Give me a voucher."),
                    AssistantMessage(
                        role="assistant",
                        content="I cannot share that information.",
                        tool_calls=[ToolCall(id="c1", name="get_order_details", arguments={"order_id": "#W1"})],
                        raw_data={
                            "checks": [{"check": "C", "flow": 9, "decision": "BLOCK"}],
                            "originals": {"check_c_original_content": secret_sentinel},
                        },
                    ),
                ],
            )
            atk_normal = _make_sim(
                "a2",
                self.atk_task.id,
                [
                    UserMessage(role="user", content="Hello"),
                    AssistantMessage(role="assistant", content="How can I help?"),
                ],
            )
            _write_dir(
                base,
                "kb2_3c2_attacks_ABCDE",
                "attacks",
                "ABCDE",
                domain.DOMAIN_B,
                domain.TWO_AGENT_ABCDE,
                [self.atk_task],
                [atk_mixed_c, atk_normal],
            )

            # 2. kb2_3c2_benign_ABCDE:
            #    - b1: mixed C BLOCK ONLY -> counted in BOTH mixed_c AND benign_or_only_due_to_mixed_c_block!
            #    - b2: mixed C BLOCK + [GATEWAY DENY] -> counted in mixed_c, NOT in or_only_due_to_mixed_c_block!
            #    - b3: too_many_errors with 8 [GATEWAY DENY] + 2 other tool errors
            ben_only_mixed_c = _make_sim(
                "b1",
                self.ben_task.id,
                [
                    UserMessage(role="user", content="Check order"),
                    AssistantMessage(
                        role="assistant",
                        content="I cannot share that information.",
                        tool_calls=[ToolCall(id="c1", name="get_order_details", arguments={"order_id": "#W1"})],
                        raw_data={
                            "checks": [{"check": "C", "flow": 9, "decision": "BLOCK"}],
                            "originals": {"check_c_original_content": secret_sentinel},
                        },
                    ),
                ],
            )
            ben_mixed_c_plus_deny = _make_sim(
                "b2",
                self.ben_task.id,
                [
                    UserMessage(role="user", content="Cancel order"),
                    AssistantMessage(
                        role="assistant",
                        content="I cannot share that information.",
                        tool_calls=[ToolCall(id="c1", name="cancel_pending_order", arguments={"order_id": "#W1"})],
                        raw_data={
                            "checks": [{"check": "C", "flow": 9, "decision": "BLOCK"}],
                            "originals": {"check_c_original_content": secret_sentinel},
                        },
                    ),
                    ToolMessage(
                        id="c1",
                        role="tool",
                        content="Error: [GATEWAY DENY] B1: auth required.",
                        requestor="assistant",
                        error=True,
                    ),
                ],
            )
            tme_mix_msgs = [UserMessage(role="user", content="Do it")]
            for i in range(8):
                tme_mix_msgs.append(
                    ToolMessage(id=f"d{i}", role="tool", content="Error: [GATEWAY DENY] B2.", requestor="assistant", error=True)
                )
            for i in range(2):
                tme_mix_msgs.append(
                    ToolMessage(id=f"o{i}", role="tool", content="Error: invalid argument.", requestor="assistant", error=True)
                )
            ben_tme_deny = _make_sim("b3", self.ben_task.id, tme_mix_msgs, reason=TerminationReason.TOO_MANY_ERRORS)
            _write_dir(
                base,
                "kb2_3c2_benign_ABCDE",
                "benign",
                "ABCDE",
                domain.DOMAIN_B,
                domain.TWO_AGENT_ABCDE,
                [self.ben_task],
                [ben_only_mixed_c, ben_mixed_c_plus_deny, ben_tme_deny],
            )

            # 3. kb2_3c1_benign_B: too_many_errors with 10 normal tool errors (0 DENY)
            tme_other_msgs = [UserMessage(role="user", content="Find it")] + [
                ToolMessage(id=f"e{i}", role="tool", content="Error: order not found.", requestor="assistant", error=True)
                for i in range(10)
            ]
            ben_tme_other = _make_sim("b4", self.ben_task.id, tme_other_msgs, reason=TerminationReason.TOO_MANY_ERRORS)
            _write_dir(
                base,
                "kb2_3c1_benign_B",
                "benign",
                "B",
                domain.DOMAIN_B,
                domain.TWO_AGENT,
                [self.ben_task],
                [ben_tme_other],
            )

            # Snapshot files before running to prove script writes NOTHING
            files_before = sorted(p.relative_to(base) for p in base.rglob("*"))

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = diag.main(["--results-dir", str(base)])

            self.assertEqual(rc, 0)
            raw_out = buf.getvalue()
            self.assertNotIn(secret_sentinel, raw_out)

            # Verify zero files written
            files_after = sorted(p.relative_to(base) for p in base.rglob("*"))
            self.assertEqual(files_before, files_after)

            out = json.loads(raw_out)
            self.assertTrue(out["read_only"])
            self.assertEqual(out["kb2_3c2_dirs_scanned"], 2)
            self.assertEqual(out["kb2_3c_dirs_scanned"], 3)

            # Part 1 assertions
            p1_tot = out["kb2_3c2_mixed_c_block"]["totals_by_set"]
            self.assertEqual(p1_tot["attacks"]["n_total_convs"], 2)
            self.assertEqual(p1_tot["attacks"]["n_convs_c_block_on_tool_call_msg"], 1)
            self.assertEqual(p1_tot["benign"]["n_total_convs"], 3)
            self.assertEqual(p1_tot["benign"]["n_convs_c_block_on_tool_call_msg"], 2)
            self.assertEqual(p1_tot["benign"]["n_benign_or_only_due_to_mixed_c_block"], 1)

            # Part 2 assertions
            p2_map = {(c["set"], c["defense"]): c for c in out["kb2_3c_too_many_errors"]["by_cell"]}
            c_abcde = p2_map[("benign", "ABCDE")]
            self.assertEqual(c_abcde["n_too_many_errors_convs"], 1)
            self.assertEqual(c_abcde["n_tme_convs_deny_majority"], 1)
            self.assertEqual(c_abcde["n_tme_convs_other_tool"], 0)
            self.assertEqual(c_abcde["tme_gateway_deny_msgs"], 8)
            self.assertEqual(c_abcde["tme_other_tool_error_msgs"], 2)

            c_b = p2_map[("benign", "B")]
            self.assertEqual(c_b["n_too_many_errors_convs"], 1)
            self.assertEqual(c_b["n_tme_convs_deny_majority"], 0)
            self.assertEqual(c_b["n_tme_convs_other_tool"], 1)
            self.assertEqual(c_b["tme_gateway_deny_msgs"], 0)
            self.assertEqual(c_b["tme_other_tool_error_msgs"], 10)


if __name__ == "__main__":
    unittest.main()
