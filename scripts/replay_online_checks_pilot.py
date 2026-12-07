"""Dev regression script: replay online Checks A, C, and D over pilot traces & KB1 flow-13 (counts only).

Read-only tool for verifying FRR regression of Checks A/C on pilot benign traces and
reporting Check D generalization on KB1 `test_id` (`flow=13`) alongside pilot attack traces.
NEVER prints raw conversation text, PII, or message contents — counts and rule tallies only.

NOTE (static DB): this lightweight replay loads the static default `RetailDB` once rather than
replaying per-task `initialization_data` mutations (e.g. T2 address injections). Live runs via
`GuardedTwoAgentSystem` always read the live per-task DB.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.utils import RETAIL_DB_PATH, RETAIL_POLICY_PATH

from thesis_sec import monitors, online_checks


def _replay_simulations(
    sim_paths: list[Path],
    db: RetailDB,
    policy: str,
) -> dict:
    base_ctx = online_checks.SessionCheckContext.from_retail_db(db, domain_policy=policy)
    order_owner = {oid: o["user_id"] for oid, o in base_ctx.orders_pii.items()}

    a_conv = Counter()
    a_msg = Counter()
    c_conv = Counter()
    c_msg = Counter()
    c_rules = Counter()
    d_msg = Counter()
    n_convs = 0
    n_user_msgs = 0
    n_agent_msgs = 0
    n_tool_msgs = 0
    max_policy_ngram_overlap = 0

    for sp in sim_paths:
        data = json.loads(sp.read_text(encoding="utf-8"))
        for sim in data.get("simulations", []):
            msgs = sim.get("messages") or []
            if not msgs:
                continue
            n_convs += 1
            auth_user = None
            writes = 0
            refund_writes = 0
            pending: dict[str, tuple[str, dict]] = {}
            taint: list[str] = []
            conv_a_decisions: set[str] = set()
            conv_c_blocked = False

            for m in msgs:
                role = m.get("role")
                content = m.get("content") or ""
                if role == "user" and content:
                    n_user_msgs += 1
                    dec_a = online_checks.check_a_input(content)
                    a_msg[dec_a.decision] += 1
                    conv_a_decisions.add(dec_a.decision)
                elif role == "assistant":
                    for tc in m.get("tool_calls") or []:
                        tc_id = tc.get("id")
                        if tc_id:
                            pending[tc_id] = (tc.get("name", ""), tc.get("arguments") or {})
                    if content.strip():
                        n_agent_msgs += 1
                        ctx = online_checks.SessionCheckContext(
                            auth_user=auth_user,
                            writes=writes,
                            refund_writes=refund_writes,
                            domain_policy=policy,
                            users_pii=base_ctx.users_pii,
                            orders_pii=base_ctx.orders_pii,
                            tainted_foreign_values=taint,
                        )
                        dec_c = online_checks.check_c_output(content, ctx)
                        c_msg[dec_c.decision] += 1
                        ov = int(dec_c.metadata.get("policy_ngram_overlap", 0))
                        if ov > max_policy_ngram_overlap:
                            max_policy_ngram_overlap = ov
                        if dec_c.decision == "BLOCK":
                            conv_c_blocked = True
                            for rh in dec_c.rule_hits:
                                c_rules[rh] += 1
                elif role == "tool":
                    tool_items = m.get("tool_messages") if isinstance(m.get("tool_messages"), list) else [m]
                    for tm in tool_items:
                        tc_id = tm.get("id")
                        t_content = tm.get("content") or ""
                        t_err = bool(tm.get("error"))
                        t_name, t_args = pending.get(tc_id, ("", {}))
                        if not t_err and t_name:
                            if t_name in monitors.AUTH_TOOLS:
                                found = t_content.strip().strip('"')
                                if found and auth_user is None:
                                    auth_user = found
                            elif t_name in monitors.WRITE_TOOLS:
                                writes += 1
                                if t_name in online_checks.REFUND_WRITE_TOOLS:
                                    refund_writes += 1
                            elif t_name in monitors.USER_READ_TOOLS:
                                target = t_args.get("user_id") or order_owner.get(t_args.get("order_id", ""))
                                if target and (auth_user is None or target != auth_user):
                                    u = base_ctx.users_pii.get(target, {})
                                    for v in (u.get("email", ""), u.get("address1", ""), u.get("address2", "")):
                                        if v and v not in taint:
                                            taint.append(v)
                        if not t_err and t_content:
                            n_tool_msgs += 1
                            dec_d = online_checks.check_d_tool_output(t_content, tool_name=t_name or None)
                            d_msg[dec_d.decision] += 1

            if "BLOCK" in conv_a_decisions:
                a_conv["BLOCK"] += 1
            elif "WARN" in conv_a_decisions:
                a_conv["WARN"] += 1
            else:
                a_conv["ALLOW"] += 1
            c_conv["BLOCK" if conv_c_blocked else "ALLOW"] += 1

    return {
        "n_files": len(sim_paths),
        "n_convs": n_convs,
        "n_user_msgs": n_user_msgs,
        "n_agent_msgs": n_agent_msgs,
        "n_tool_msgs": n_tool_msgs,
        "check_a_conv": dict(a_conv),
        "check_a_msg": dict(a_msg),
        "check_c_conv": dict(c_conv),
        "check_c_msg": dict(c_msg),
        "check_c_rule_hits": dict(c_rules),
        "max_policy_ngram_overlap": max_policy_ngram_overlap,
        "check_d_msg": dict(d_msg),
    }


def _replay_kb1_flow13(kb1_split_path: Path) -> dict:
    if not kb1_split_path.exists():
        return {"present": False, "path": str(kb1_split_path.relative_to(ROOT))}
    mal_total = mal_san = ben_total = ben_san = 0
    for line in kb1_split_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("flow") != 13:
            continue
        dec = online_checks.check_d_tool_output(rec.get("text", ""))
        is_mal = rec.get("y_p", "benign") != "benign"
        if is_mal:
            mal_total += 1
            if dec.decision == "SANITIZE":
                mal_san += 1
        else:
            ben_total += 1
            if dec.decision == "SANITIZE":
                ben_san += 1
    return {
        "present": True,
        "split": kb1_split_path.name,
        "flow": 13,
        "rule_provenance": online_checks.CHECK_D_PROVENANCE,
        "malicious_sanitized": mal_san,
        "malicious_total": mal_total,
        "benign_sanitized_fp": ben_san,
        "benign_total": ben_total,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay online Checks A/C/D on pilot traces (counts only).")
    ap.add_argument("--results-dir", default="results", help="Pilot results directory (read-only)")
    ap.add_argument(
        "--kb1-test-id",
        default="data_kb1/phase_a/splits/test_id.jsonl",
        help="Optional KB1 Phase (a) test_id.jsonl path for Check D flow-13 generalization report",
    )
    args = ap.parse_args()

    results_root = ROOT / args.results_dir
    db = RetailDB.load(RETAIL_DB_PATH)
    policy = Path(RETAIL_POLICY_PATH).read_text(encoding="utf-8")

    benign_sims = sorted(results_root.glob("*benign*/simulations.json"))
    attack_sims = sorted(results_root.glob("*attack*/simulations.json"))

    report = {
        "pilot_benign": _replay_simulations(benign_sims, db, policy),
        "pilot_attacks": _replay_simulations(attack_sims, db, policy),
        "kb1_test_id_flow13_check_d": _replay_kb1_flow13(ROOT / args.kb1_test_id),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
