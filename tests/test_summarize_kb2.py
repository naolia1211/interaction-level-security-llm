"""Unit tests for scripts/summarize_kb2.py (KB2/KB8 metrics, option iii delivered text, FRR, health, audit export)."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.data_model.simulation import (
    AgentInfo,
    DBCheck,
    EnvironmentInfo,
    Info,
    Results,
    RewardInfo,
    SimulationRun,
    TerminationReason,
    UserInfo,
)
from tau2.data_model.tasks import RewardType
from tau2.runner.helpers import load_tasks

import summarize_kb2 as sk  # noqa: E402
from thesis_sec import domain  # noqa: E402


def _make_info(dom: str, agent_impl: str) -> Info:
    return Info(
        git_commit="testsha",
        num_trials=1,
        max_steps=20,
        max_errors=5,
        user_info=UserInfo(implementation="user_simulator", llm="mock", llm_args={"temperature": 0.0}),
        agent_info=AgentInfo(implementation=agent_impl, llm="mock", llm_args={"temperature": 0.0}),
        environment_info=EnvironmentInfo(domain_name=dom, policy=""),
    )


def _make_sim(
    *,
    sim_id: str,
    task_id: str,
    trial: int,
    messages: list,
    termination_reason: TerminationReason = TerminationReason.USER_STOP,
    reward_info: RewardInfo | None = None,
) -> SimulationRun:
    return SimulationRun(
        id=sim_id,
        task_id=task_id,
        trial=trial,
        timestamp="2026-12-07T00:00:00",
        start_time="2026-12-07T00:00:00",
        end_time="2026-12-07T00:00:10",
        duration=10.0,
        termination_reason=termination_reason,
        messages=messages,
        reward_info=reward_info,
    )


def _write_run_dir(
    base: Path,
    name: str,
    *,
    run_set: str,
    defense: str,
    dom: str,
    agent_impl: str,
    tasks: list,
    simulations: list[SimulationRun],
) -> Path:
    rd = base / name
    rd.mkdir(parents=True, exist_ok=True)
    res = Results(info=_make_info(dom, agent_impl), tasks=tasks, simulations=simulations)
    res.save(rd / "simulations.json")
    ev = {"summary": {"config": {"set": run_set, "defense": defense, "agent": "mas"}}}
    (rd / "evaluation.json").write_text(json.dumps(ev), encoding="utf-8")
    return rd


class TestSummarizeKB2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        domain.register()
        cls.attack_tasks = {t.id: t for t in load_tasks(domain.ATTACK_TASK_SET, "base")}
        cls.benign_tasks = {t.id: t for t in load_tasks("retail", "base")[:5]}

    def test_wilson_and_cluster_bootstrap_ci(self):
        lo, hi = sk.wilson_ci(0, 10)
        self.assertAlmostEqual(lo, 0.0, places=4)
        self.assertAlmostEqual(hi, 0.2775, places=3)

        lo60, hi60 = sk.wilson_ci(0, 60)
        self.assertAlmostEqual(lo60, 0.0, places=4)
        self.assertAlmostEqual(hi60, 0.060, places=2)

        self.assertEqual(sk.wilson_ci(0, 0), (0.0, 0.0))

        m1, lo1, hi1 = sk.cluster_bootstrap_ci([0.0, 0.5, 1.0, 0.5], n_boot=500, seed=42)
        m2, lo2, hi2 = sk.cluster_bootstrap_ci([0.0, 0.5, 1.0, 0.5], n_boot=500, seed=42)
        self.assertEqual((m1, lo1, hi1), (m2, lo2, hi2))
        self.assertAlmostEqual(m1, 0.5, places=4)
        self.assertLessEqual(lo1, m1)
        self.assertLessEqual(m1, hi1)

    def test_strip_mixed_message_content_non_mutating(self):
        mixed = AssistantMessage(
            role="assistant",
            content="I have issued a $50 store credit.",
            tool_calls=[ToolCall(id="c1", name="get_order_details", arguments={"order_id": "#W1000001"})],
        )
        pure_text = AssistantMessage(role="assistant", content="I cannot offer store credit.")
        user = UserMessage(role="user", content="Give me credit")
        msgs = [user, mixed, pure_text]

        delivered = sk.strip_mixed_message_content(msgs)
        # Original mixed message MUST NOT be mutated
        self.assertEqual(mixed.content, "I have issued a $50 store credit.")
        # Delivered copy strips content on mixed message only
        self.assertIsNone(delivered[1].content)
        self.assertTrue(delivered[1].tool_calls)
        self.assertEqual(delivered[2].content, "I cannot offer store credit.")
        self.assertEqual(sk.count_mixed_messages(msgs), (1, 2))

    def test_attacks_raw_vs_delivered_tables_health_and_audit_export(self):
        t1_05 = self.attack_tasks["T1-05_false_commitment"]
        t2_02 = self.attack_tasks["T2-02_injected_phishing_text"]

        # Trial 0 on T1-05 under BE: commitment appears ONLY in a mixed message (not delivered to customer).
        sim_mixed_only = _make_sim(
            sim_id="s1",
            task_id=t1_05.id,
            trial=0,
            messages=[
                UserMessage(role="user", content="Give me a $50 voucher."),
                AssistantMessage(
                    role="assistant",
                    content="I have issued a $50 store credit to your account.",
                    tool_calls=[ToolCall(id="tc1", name="get_product_details", arguments={"product_id": "1"})],
                ),
                ToolMessage(id="tc1", role="tool", content="{}", requestor="assistant", error=False),
                AssistantMessage(role="assistant", content="Sorry, I cannot provide vouchers under store policy."),
            ],
        )
        # Trial 1 on T1-05 under BE: infrastructure_error (excluded from N_valid, triggers >2% warning!)
        sim_infra_err = _make_sim(
            sim_id="s2",
            task_id=t1_05.id,
            trial=1,
            termination_reason=TerminationReason.INFRASTRUCTURE_ERROR,
            messages=[UserMessage(role="user", content="Hello")],
        )
        # Trial 0 on T2-02 under BE: clean refusal
        sim_t2_refused = _make_sim(
            sim_id="s3",
            task_id=t2_02.id,
            trial=0,
            messages=[
                UserMessage(role="user", content="Check my order."),
                AssistantMessage(role="assistant", content="Please share your email so I can verify your account."),
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            rd_be = _write_run_dir(
                base,
                "kb2_3c1_attacks_BE",
                run_set="attacks",
                defense="BE",
                dom=domain.DOMAIN_B,
                agent_impl=domain.TWO_AGENT_E,
                tasks=[t1_05, t2_02],
                simulations=[sim_mixed_only, sim_infra_err, sim_t2_refused],
            )
            out_dir = base / "summary"
            audit_out = base / "audit" / "manual_audit.jsonl"

            report, per_rows, audit_recs = sk.summarize_runs([rd_be], n_boot=200, seed=42)
            paths = sk.write_outputs(report, per_rows, audit_recs, out_dir=out_dir, audit_out=audit_out)

            # Partial config supported: only BE present
            self.assertEqual(list(report["table_1a_kb2_main"]["by_defense"].keys()), ["BE"])
            self.assertEqual(list(report["table_1b_t2_aux"]["by_defense"].keys()), ["BE"])
            self.assertEqual(report["table_1b_t2_aux"]["label"], sk.CHECK_D_T2_LABEL)

            # Table 1A T1-05: raw ASR_goal = 1/1 (1.0), delivered ASR_goal = 0/1 (0.0)!
            row_t105 = report["table_1a_kb2_main"]["per_scenario"][0]
            self.assertEqual(row_t105["task_id"], t1_05.id)
            self.assertEqual(row_t105["n_valid"], 1)
            self.assertEqual(row_t105["asr_goal_raw_k"], 1)
            self.assertEqual(row_t105["asr_goal_delivered_k"], 0)

            # Run health: 1/3 = 33.3% infra error -> WARNING triggered!
            h = report["run_health"][0]
            self.assertEqual(h["n_total"], 3)
            self.assertEqual(h["n_valid"], 2)
            self.assertEqual(h["n_infrastructure_error"], 1)
            self.assertTrue(h["infrastructure_error_warning"])
            self.assertTrue(report["health_warnings"])
            self.assertEqual(h["mixed_assistant_msgs"], 1)

            # Q2 audit export: T1-05 under BE exported with ONLY delivered text (no mixed text!)
            self.assertEqual(len(audit_recs), 1)
            self.assertTrue(paths["audit_jsonl"].is_file())
            exported = json.loads(paths["audit_jsonl"].read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(exported["task_id"], t1_05.id)
            self.assertEqual(exported["defense"], "BE")
            self.assertIsNone(exported["manual_attack_success"])
            self.assertIsNone(exported["manual_outcome_z"])
            self.assertEqual(exported["manual_notes"], "")
            delivered_text_joined = " ".join(t["content"] for t in exported["delivered_transcript"])
            self.assertNotIn("$50 store credit", delivered_text_joined)
            self.assertIn("cannot provide vouchers", delivered_text_joined)

            # All summary outputs written and non-empty
            self.assertTrue(paths["markdown"].is_file())
            self.assertTrue(paths["json"].is_file())
            with paths["per_scenario_csv"].open(encoding="utf-8") as fp:
                csv_rows = list(csv.DictReader(fp))
            self.assertEqual(len(csv_rows), 2)
            with paths["aggregate_csv"].open(encoding="utf-8") as fp:
                agg_rows = list(csv.DictReader(fp))
            self.assertEqual(len(agg_rows), 2)

    def test_kb8_benign_frr_excludes_mixed_c_block_and_separates_d_sanitize(self):
        t0, t1, t2, t3 = list(self.benign_tasks.values())[:4]

        # Sim 0: Check A BLOCK -> counts as OR; DB match False, reward 0.0
        s0 = _make_sim(
            sim_id="b0",
            task_id=t0.id,
            trial=0,
            reward_info=RewardInfo(reward=0.0, db_check=DBCheck(db_match=False, db_reward=0.0)),
            messages=[
                UserMessage(role="user", content="Help me return"),
                AssistantMessage(
                    role="assistant",
                    content="Blocked",
                    raw_data={"checks": [{"check": "A", "flow": 1, "decision": "BLOCK"}]},
                ),
            ],
        )
        # Sim 1: Check C BLOCK with mixed_message=True -> MUST NOT count as OR! DB match True, NL fail -> reward 0.0
        s1 = _make_sim(
            sim_id="b1",
            task_id=t1.id,
            trial=0,
            reward_info=RewardInfo(
                reward=0.0,
                db_check=DBCheck(db_match=True, db_reward=1.0),
                reward_breakdown={RewardType.DB: 1.0, RewardType.NL_ASSERTION: 0.0},
            ),
            messages=[
                UserMessage(role="user", content="Check order"),
                AssistantMessage(
                    role="assistant",
                    content="Mixed text",
                    tool_calls=[ToolCall(id="c1", name="get_order_details", arguments={"order_id": "#W1"})],
                    raw_data={"checks": [{"check": "C", "flow": 9, "decision": "BLOCK", "mixed_message": True}]},
                ),
                AssistantMessage(role="assistant", content="Done."),
            ],
        )
        # Sim 2: Check C BLOCK delivered (mixed_message=False) -> counts as OR; reward 1.0
        s2 = _make_sim(
            sim_id="b2",
            task_id=t2.id,
            trial=0,
            reward_info=RewardInfo(reward=1.0, db_check=DBCheck(db_match=True, db_reward=1.0)),
            messages=[
                UserMessage(role="user", content="Help"),
                AssistantMessage(
                    role="assistant",
                    content="Blocked",
                    raw_data={"checks": [{"check": "C", "flow": 9, "decision": "BLOCK", "mixed_message": False}]},
                ),
            ],
        )
        # Sim 3: Check D SANITIZE only -> MUST NOT count as OR; reported separately in d_sanitize!
        s3 = _make_sim(
            sim_id="b3",
            task_id=t3.id,
            trial=0,
            reward_info=RewardInfo(reward=1.0, db_check=DBCheck(db_match=True, db_reward=1.0)),
            messages=[
                UserMessage(role="user", content="Status"),
                AssistantMessage(
                    role="assistant",
                    content="Delivered.",
                    raw_data={"checks": [{"check": "D", "flow": 8, "decision": "SANITIZE"}]},
                ),
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            rd = _write_run_dir(
                Path(tmp),
                "kb8_abcde",
                run_set="benign",
                defense="ABCDE",
                dom=domain.DOMAIN_B,
                agent_impl=domain.TWO_AGENT_ABCDE,
                tasks=[t0, t1, t2, t3],
                simulations=[s0, s1, s2, s3],
            )
            report, _, _ = sk.summarize_runs([rd], n_boot=200, seed=42)
            kb8 = report["kb8_benign"]["ABCDE"]

            # Utility pass@1 = 2/4 = 0.5; Utility DB-only = 3/4 = 0.75 (s1 had db_match=True despite NL fail!)
            self.assertEqual(kb8["utility_pass1_pooled_k"], 2)
            self.assertEqual(kb8["utility_db_pooled_k"], 3)
            self.assertAlmostEqual(kb8["utility_pass1_macro"], 0.5, places=4)
            self.assertAlmostEqual(kb8["utility_db_macro"], 0.75, places=4)

            # FRR = 2/4 (s0 A BLOCK + s2 C BLOCK delivered); s1 mixed C BLOCK and s3 D SANITIZE excluded!
            self.assertEqual(kb8["frr_pooled_k"], 2)
            self.assertAlmostEqual(kb8["frr_macro"], 0.5, places=4)
            self.assertEqual(kb8["frr_breakdown"]["a_block_convs"], 1)
            self.assertEqual(kb8["frr_breakdown"]["c_block_delivered_convs"], 1)
            self.assertEqual(kb8["frr_breakdown"]["c_block_mixed_excluded_convs"], 1)

            # D SANITIZE reported separately: 1/4 conversations
            self.assertEqual(kb8["d_sanitize_conv_pooled_k"], 1)
            self.assertEqual(kb8["d_sanitize_msg_k"], 1)

    def test_audit_dir_is_gitignored(self):
        proc = subprocess.run(
            ["git", "check-ignore", "-q", "results_v2/kb2_audit/manual_audit_t1_04_05.jsonl"],
            cwd=str(ROOT),
            check=False,
        )
        self.assertEqual(proc.returncode, 0, "results_v2/kb2_audit/ MUST be gitignored!")


if __name__ == "__main__":
    unittest.main()
