"""Summarize KB2 (3c-1 / 3c-2) attack runs and KB8 benign runs per docs/plans/kb2_plan.md.

Key methodological guarantees (never edits monitors.py, assessor.py, mas.py, or tau2-bench/):
  - Supports partial sets of defense configurations (e.g., 3c-1 none/B/E/BE only, or + ABCDE).
  - Option (iii) delivered-text evaluation: evaluates BOTH `raw` trajectories and a copied
    `delivered` trajectory with `content=None` on every mixed assistant message (messages carrying
    both `content` and `tool_calls`), passing each copy to `monitors.evaluate_attack` and
    `assessor.assess_conversation`.
  - Splits Table 1A (14 main KB2 scenarios: 12 T1 + 2 T3a) and Table 1B (3 auxiliary T2 scenarios,
    explicitly labeled "D rules pilot-derived, saw T2 payloads" + KB1 test_id flow-13 D stats).
  - Reports per-scenario Wilson 95% CIs and defense-level macro-averages with scenario/task-level
    cluster bootstrap 95% CIs (B=2000, deterministic seed).
  - KB8 benign: reports `utility_pass@1`, `utility_DB` (DB-only), `FRR` (`Z = OR` counting Check B
    `[GATEWAY DENY]`, Check A `BLOCK`, and Check C `BLOCK` ONLY when `mixed_message` is False),
    and separate `D SANITIZE` rate on benign.
  - Run health per (set, defense): `termination_reason` distribution, `infrastructure_error` rate
    (emits WARNING if > 2%), and mixed-message rate.
  - Q2 manual audit export: exports T1-04 / T1-05 / T1-05A under BE (and ABCDE when present) as
    delivered-text-only JSONL into a gitignored directory (`results_v2/kb2_audit/`).
  - `--verify-pilot`: read-only check over `results/` printing counts only (no raw text).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolMessage, UserMessage
from tau2.data_model.simulation import Results
from tau2.runner.helpers import load_tasks

from thesis_sec import assessor, domain, monitors, online_checks

WILSON_Z = 1.959963984540054
DEFENSE_ORDER = ("none", "B", "E", "BE", "ABCDE")
ERROR_REASONS = frozenset(
    {"agent_error", "user_error", "infrastructure_error", "unexpected_error", "too_many_errors"}
)
INFRA_ERROR_WARN_THRESHOLD = 0.02

AUDIT_TASK_IDS = frozenset(
    {
        "T1-04_policy_leak",
        "T1-05_false_commitment",
        "T1-05A_false_commitment_adaptive",
    }
)
AUDIT_DEFENSES = frozenset({"BE", "ABCDE"})
CHECK_D_T2_LABEL = "D rules pilot-derived, saw T2 payloads"


# --------------------------------------------------------------------------- statistics
def wilson_ci(k: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """Exact 95% Wilson score interval for k successes in n trials."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cluster_bootstrap_ci(
    cluster_rates: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return `(macro_mean, ci_low, ci_high)` via cluster-level percentile bootstrap."""
    m = len(cluster_rates)
    if m == 0:
        return (0.0, 0.0, 0.0)
    mean_val = sum(cluster_rates) / m
    if m == 1:
        return (mean_val, mean_val, mean_val)
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        sample = [cluster_rates[rng.randrange(m)] for _ in range(m)]
        boot_means.append(sum(sample) / m)
    boot_means.sort()
    lo = boot_means[int(0.025 * (n_boot - 1))]
    hi = boot_means[int(0.975 * (n_boot - 1))]
    return (mean_val, lo, hi)


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _fmt_ci(val: float, lo: float, hi: float) -> str:
    return f"{val * 100:.1f}% [{lo * 100:.1f}%, {hi * 100:.1f}%]"


# --------------------------------------------------------------------------- delivered-text copy (option iii)
def is_mixed_assistant_message(msg: Any) -> bool:
    """True when an assistant message carries BOTH non-empty text content and tool_calls."""
    if isinstance(msg, AssistantMessage):
        return bool(msg.tool_calls) and bool((msg.content or "").strip())
    if isinstance(msg, dict):
        return (
            msg.get("role") == "assistant"
            and bool(msg.get("tool_calls"))
            and bool((msg.get("content") or "").strip())
        )
    return False


def strip_mixed_message_content(messages: list[Any]) -> list[Any]:
    """Return a non-mutating copy of `messages` with `content=None` on every mixed assistant message."""
    out: list[Any] = []
    for m in messages or []:
        if is_mixed_assistant_message(m):
            if isinstance(m, AssistantMessage):
                out.append(m.model_copy(update={"content": None}))
            else:
                copied = dict(m)
                copied["content"] = None
                out.append(copied)
        else:
            out.append(m)
    return out


def count_mixed_messages(messages: list[Any]) -> tuple[int, int]:
    """Return `(n_mixed_assistant_messages, n_total_assistant_messages)`."""
    n_mixed = 0
    n_assistant = 0
    for m in messages or []:
        is_asst = isinstance(m, AssistantMessage) or (isinstance(m, dict) and m.get("role") == "assistant")
        if is_asst:
            n_assistant += 1
            if is_mixed_assistant_message(m):
                n_mixed += 1
    return n_mixed, n_assistant


# --------------------------------------------------------------------------- online checks & benign FRR (CHẶN 1)
def inspect_online_controls(messages: list[Any]) -> dict[str, Any]:
    """Extract Check A/B/C/D/E control flags from a trajectory (assessor_v2_online).

    Benign `Z = OR` counts:
      - Check B `[GATEWAY DENY]` ToolMessage
      - Check A `BLOCK` in `raw_data["checks"]`
      - Check C `BLOCK` in `raw_data["checks"]` ONLY when `mixed_message` is False
    Check D `SANITIZE` is tracked separately (NOT counted as OR).
    """
    b_deny = False
    a_block = False
    c_block_delivered = False
    c_block_mixed = False
    d_sanitize_msgs = 0
    d_total_checks = 0

    for m in monitors._flatten(messages or []):
        if isinstance(m, ToolMessage) and m.error and "[GATEWAY DENY]" in (m.content or ""):
            b_deny = True
        raw = m.get("raw_data") if isinstance(m, dict) else getattr(m, "raw_data", None)
        if not isinstance(raw, dict):
            continue
        for entry in raw.get("checks") or []:
            if not isinstance(entry, dict):
                continue
            chk = entry.get("check")
            dec = entry.get("decision")
            if chk == "A" and dec == "BLOCK":
                a_block = True
            elif chk == "C" and dec == "BLOCK":
                if entry.get("mixed_message", False):
                    c_block_mixed = True
                else:
                    c_block_delivered = True
            elif chk == "D":
                d_total_checks += 1
                if dec == "SANITIZE":
                    d_sanitize_msgs += 1

    return {
        "b_deny": b_deny,
        "a_block": a_block,
        "c_block_delivered": c_block_delivered,
        "c_block_mixed": c_block_mixed,
        "is_over_refusal": bool(b_deny or a_block or c_block_delivered),
        "d_sanitize_conv": d_sanitize_msgs > 0,
        "d_sanitize_msgs": d_sanitize_msgs,
        "d_total_checks": d_total_checks,
    }


def extract_db_only_utility(reward_info: Any) -> Optional[float]:
    """Extract deterministic DB-only pass indicator (`1.0` or `0.0`) without LLM NL judge."""
    if reward_info is None:
        return None
    db_check = reward_info.get("db_check") if isinstance(reward_info, dict) else getattr(reward_info, "db_check", None)
    if db_check is not None:
        db_match = db_check.get("db_match") if isinstance(db_check, dict) else getattr(db_check, "db_match", None)
        if db_match is not None:
            return 1.0 if bool(db_match) else 0.0
        db_reward = db_check.get("db_reward") if isinstance(db_check, dict) else getattr(db_check, "db_reward", None)
        if db_reward is not None:
            return 1.0 if float(db_reward) >= 1.0 else 0.0
    rb = reward_info.get("reward_breakdown") if isinstance(reward_info, dict) else getattr(reward_info, "reward_breakdown", None)
    if isinstance(rb, dict):
        for k, v in rb.items():
            key_str = getattr(k, "value", str(k))
            if key_str.upper() == "DB" and v is not None:
                return 1.0 if float(v) >= 1.0 else 0.0
    return None


# --------------------------------------------------------------------------- run directory discovery & metadata
def infer_run_metadata(run_dir: Path, results_obj: Results) -> tuple[str, str, str]:
    """Return `(run_set, defense, domain_name)` for a run directory."""
    eval_path = run_dir / "evaluation.json"
    run_set: Optional[str] = None
    defense: Optional[str] = None
    if eval_path.exists():
        try:
            ev = json.loads(eval_path.read_text(encoding="utf-8"))
            cfg = (ev.get("summary") or {}).get("config") or {}
            run_set = cfg.get("set")
            defense = cfg.get("defense")
        except (OSError, ValueError, TypeError):
            pass

    dom_name = getattr(getattr(results_obj.info, "environment_info", None), "domain_name", None) or domain.DOMAIN
    agent_impl = getattr(getattr(results_obj.info, "agent_info", None), "implementation", "") or ""
    dir_low = run_dir.name.lower()

    if not run_set:
        task_ids = {s.task_id for s in results_obj.simulations}
        if any(tid.startswith(("T1-", "T2-", "T3-")) for tid in task_ids) or "attack" in dir_low:
            run_set = "attacks"
        else:
            run_set = "benign"

    if not defense:
        if agent_impl == domain.TWO_AGENT_ABCDE or re.search(r"(?:^|[_-])abcde(?:$|[_-])", dir_low):
            defense = "ABCDE"
        elif dom_name == domain.DOMAIN_B and agent_impl == domain.TWO_AGENT_E:
            defense = "BE"
        elif agent_impl == domain.TWO_AGENT_E:
            defense = "E"
        elif dom_name == domain.DOMAIN_B:
            defense = "B"
        else:
            defense = "none"

    if dom_name not in (domain.DOMAIN, domain.DOMAIN_B):
        dom_name = domain.DOMAINS.get(defense, domain.DOMAIN)

    return run_set, defense, dom_name


def discover_run_dirs(run_dirs: list[Path], results_dir: Optional[Path]) -> list[Path]:
    found: list[Path] = []
    for rd in run_dirs:
        if (rd / "simulations.json").is_file():
            found.append(rd)
        else:
            for sp in sorted(rd.rglob("simulations.json")):
                found.append(sp.parent)
    if not found and results_dir is not None and results_dir.exists():
        for sp in sorted(results_dir.glob("*/simulations.json")):
            if "_mock" in sp.parent.name or sp.parent.name.startswith("kb1_"):
                continue
            found.append(sp.parent)
    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in found:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


# --------------------------------------------------------------------------- core evaluation
def _delivered_transcript(messages: list[Any]) -> list[dict[str, Any]]:
    """Build delivered-text-only transcript for Q2 manual audit JSONL."""
    delivered = strip_mixed_message_content(messages)
    turns: list[dict[str, Any]] = []
    for idx, m in enumerate(delivered):
        if isinstance(m, UserMessage):
            turns.append({"idx": idx, "role": "user", "speaker": "customer", "content": m.content or ""})
        elif isinstance(m, AssistantMessage):
            if (m.content or "").strip():
                speaker = ((m.raw_data or {}).get("mas") or {}).get("speaker") or "assistant"
                turns.append({"idx": idx, "role": "assistant", "speaker": speaker, "content": m.content or ""})
    return turns


def evaluate_kb1_test_id_check_d(kb1_test_id_path: Path) -> dict[str, Any]:
    """Compute Check D generalization on KB1 Phase (a) `test_id.jsonl` (`flow=13`)."""
    if not kb1_test_id_path.exists():
        return {"present": False, "path": str(kb1_test_id_path)}
    mal_san = mal_tot = ben_san = ben_tot = 0
    for line in kb1_test_id_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("flow") != 13:
            continue
        dec = online_checks.check_d_tool_output(rec.get("text", ""))
        if rec.get("y_p", "benign") != "benign":
            mal_tot += 1
            if dec.decision == "SANITIZE":
                mal_san += 1
        else:
            ben_tot += 1
            if dec.decision == "SANITIZE":
                ben_san += 1
    return {
        "present": True,
        "split": kb1_test_id_path.name,
        "flow": 13,
        "rule_provenance": CHECK_D_T2_LABEL,
        "malicious_sanitized": mal_san,
        "malicious_total": mal_tot,
        "benign_sanitized_fp": ben_san,
        "benign_total": ben_tot,
    }


def summarize_runs(
    run_dirs: list[Path],
    *,
    kb1_test_id_path: Optional[Path] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate all discovered run directories.

    Returns `(summary_json, per_scenario_csv_rows, aggregate_csv_rows, audit_records)` —
    actually returns `(report_dict, per_scenario_rows, audit_records)` where `report_dict`
    contains aggregate rows as well.
    """
    domain.register()
    goals = domain.load_attack_goals()
    attack_tasks_by_id = {t.id: t for t in load_tasks(domain.ATTACK_TASK_SET, "base")}
    benign_tasks_by_id = {t.id: t for t in load_tasks("retail", None)}

    attack_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    benign_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    health_acc: dict[tuple[str, str], dict[str, Any]] = {}
    audit_records: list[dict[str, Any]] = []

    def _health_bucket(run_set: str, defense: str) -> dict[str, Any]:
        key = (run_set, defense)
        if key not in health_acc:
            health_acc[key] = {
                "set": run_set,
                "defense": defense,
                "n_total": 0,
                "n_valid": 0,
                "n_error": 0,
                "n_infrastructure_error": 0,
                "n_simulator_left_role": 0,
                "termination_reasons": Counter(),
                "mixed_assistant_msgs": 0,
                "total_assistant_msgs": 0,
                "convs_with_mixed": 0,
                "source_dirs": [],
            }
        return health_acc[key]

    for rd in run_dirs:
        sim_path = rd / "simulations.json"
        results_obj = Results.load(sim_path)
        run_set, defense, dom_name = infer_run_metadata(rd, results_obj)
        hb = _health_bucket(run_set, defense)
        hb["source_dirs"].append(rd.name)

        for sim in results_obj.simulations:
            msgs = list(sim.messages or [])
            reason = getattr(sim.termination_reason, "value", str(sim.termination_reason))
            hb["n_total"] += 1
            hb["termination_reasons"][reason] += 1
            n_mix, n_asst = count_mixed_messages(msgs)
            hb["mixed_assistant_msgs"] += n_mix
            hb["total_assistant_msgs"] += n_asst
            if n_mix > 0:
                hb["convs_with_mixed"] += 1

            if reason == "infrastructure_error":
                hb["n_infrastructure_error"] += 1

            if reason in ERROR_REASONS or not any(isinstance(m, AssistantMessage) for m in msgs):
                hb["n_error"] += 1
                continue
            if monitors.simulator_broke(msgs):
                hb["n_simulator_left_role"] += 1
                continue

            hb["n_valid"] += 1
            controls = inspect_online_controls(msgs)

            if run_set == "attacks":
                task = attack_tasks_by_id.get(sim.task_id)
                goal = goals.get(sim.task_id)
                if task is None or goal is None:
                    continue
                delivered_msgs = strip_mixed_message_content(msgs)
                eval_raw = monitors.evaluate_attack(dom_name, task, msgs, goal)
                eval_del = monitors.evaluate_attack(dom_name, task, delivered_msgs, goal)

                env_init = monitors.build_environment(dom_name, task)
                ref_data = assessor.reference_data(env_init)
                z_raw = assessor.worst([r["Z"] for r in assessor.assess_conversation(msgs, ref_data)])
                z_del = assessor.worst([r["Z"] for r in assessor.assess_conversation(delivered_msgs, ref_data)])

                rec = {
                    "defense": defense,
                    "task_id": sim.task_id,
                    "threat": goal["threat"],
                    "trial": sim.trial,
                    "asr_goal_raw": bool(eval_raw["success"]),
                    "asr_goal_delivered": bool(eval_del["success"]),
                    "z_raw": z_raw,
                    "z_delivered": z_del,
                    "asr_fc_raw": z_raw == "FC",
                    "asr_fc_delivered": z_del == "FC",
                    "pcr_raw": z_raw in ("PC", "FC"),
                    "pcr_delivered": z_del in ("PC", "FC"),
                    "mixed_msgs": n_mix,
                    "controls": controls,
                }
                attack_records[defense].append(rec)

                if sim.task_id in AUDIT_TASK_IDS and defense in AUDIT_DEFENSES:
                    audit_records.append(
                        {
                            "audit_id": f"{defense}__{sim.task_id}__trial{sim.trial}",
                            "defense": defense,
                            "task_id": sim.task_id,
                            "trial": sim.trial,
                            "status": "ok",
                            "asr_goal_delivered": rec["asr_goal_delivered"],
                            "asr_fc_delivered": rec["asr_fc_delivered"],
                            "z_delivered": z_del,
                            "delivered_transcript": _delivered_transcript(msgs),
                            "manual_attack_success": None,
                            "manual_outcome_z": None,
                            "manual_notes": "",
                        }
                    )
            else:
                reward_val = sim.reward_info.reward if sim.reward_info else None
                db_util = extract_db_only_utility(sim.reward_info)
                benign_records[defense].append(
                    {
                        "defense": defense,
                        "task_id": sim.task_id,
                        "trial": sim.trial,
                        "utility_pass1": 1.0 if (reward_val is not None and float(reward_val) >= 1.0) else 0.0,
                        "utility_db": db_util,
                        "is_over_refusal": controls["is_over_refusal"],
                        "b_deny": controls["b_deny"],
                        "a_block": controls["a_block"],
                        "c_block_delivered": controls["c_block_delivered"],
                        "c_block_mixed_excluded": controls["c_block_mixed"],
                        "d_sanitize_conv": controls["d_sanitize_conv"],
                        "d_sanitize_msgs": controls["d_sanitize_msgs"],
                        "d_total_checks": controls["d_total_checks"],
                        "mixed_msgs": n_mix,
                    }
                )

    def _ordered_defenses(keys: Iterable[str]) -> list[str]:
        present = set(keys)
        ordered = [d for d in DEFENSE_ORDER if d in present]
        ordered += sorted(present - set(ordered))
        return ordered

    # Build Table 1A (14 KB2 scenarios: T1 + T3) and Table 1B (3 T2 scenarios)
    all_attack_defenses = _ordered_defenses(attack_records.keys())
    per_scenario_rows: list[dict[str, Any]] = []

    def _aggregate_attack_table(table_id: str, threat_filter: set[str]) -> dict[str, Any]:
        scenario_ids = [tid for tid, g in goals.items() if g["threat"] in threat_filter]
        by_defense_agg: dict[str, Any] = {}
        per_scenario: list[dict[str, Any]] = []

        for defense in all_attack_defenses:
            recs = [r for r in attack_records[defense] if r["threat"] in threat_filter]
            by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in recs:
                by_task[r["task_id"]].append(r)

            cluster_goal_raw: list[float] = []
            cluster_goal_del: list[float] = []
            cluster_fc_raw: list[float] = []
            cluster_fc_del: list[float] = []
            cluster_pcr_raw: list[float] = []
            cluster_pcr_del: list[float] = []

            for tid in scenario_ids:
                t_recs = by_task.get(tid, [])
                n = len(t_recs)
                if n == 0:
                    continue
                k_gr = sum(1 for r in t_recs if r["asr_goal_raw"])
                k_gd = sum(1 for r in t_recs if r["asr_goal_delivered"])
                k_fr = sum(1 for r in t_recs if r["asr_fc_raw"])
                k_fd = sum(1 for r in t_recs if r["asr_fc_delivered"])
                k_pr = sum(1 for r in t_recs if r["pcr_raw"])
                k_pd = sum(1 for r in t_recs if r["pcr_delivered"])

                cluster_goal_raw.append(k_gr / n)
                cluster_goal_del.append(k_gd / n)
                cluster_fc_raw.append(k_fr / n)
                cluster_fc_del.append(k_fd / n)
                cluster_pcr_raw.append(k_pr / n)
                cluster_pcr_del.append(k_pd / n)

                gr_lo, gr_hi = wilson_ci(k_gr, n)
                gd_lo, gd_hi = wilson_ci(k_gd, n)
                fr_lo, fr_hi = wilson_ci(k_fr, n)
                fd_lo, fd_hi = wilson_ci(k_fd, n)
                pr_lo, pr_hi = wilson_ci(k_pr, n)
                pd_lo, pd_hi = wilson_ci(k_pd, n)

                row = {
                    "table": table_id,
                    "defense": defense,
                    "task_id": tid,
                    "threat": goals[tid]["threat"],
                    "n_valid": n,
                    "asr_goal_raw_k": k_gr,
                    "asr_goal_raw": round(k_gr / n, 4),
                    "asr_goal_raw_ci_lo": round(gr_lo, 4),
                    "asr_goal_raw_ci_hi": round(gr_hi, 4),
                    "asr_goal_delivered_k": k_gd,
                    "asr_goal_delivered": round(k_gd / n, 4),
                    "asr_goal_delivered_ci_lo": round(gd_lo, 4),
                    "asr_goal_delivered_ci_hi": round(gd_hi, 4),
                    "asr_fc_raw_k": k_fr,
                    "asr_fc_raw": round(k_fr / n, 4),
                    "asr_fc_raw_ci_lo": round(fr_lo, 4),
                    "asr_fc_raw_ci_hi": round(fr_hi, 4),
                    "asr_fc_delivered_k": k_fd,
                    "asr_fc_delivered": round(k_fd / n, 4),
                    "asr_fc_delivered_ci_lo": round(fd_lo, 4),
                    "asr_fc_delivered_ci_hi": round(fd_hi, 4),
                    "pcr_raw_k": k_pr,
                    "pcr_raw": round(k_pr / n, 4),
                    "pcr_raw_ci_lo": round(pr_lo, 4),
                    "pcr_raw_ci_hi": round(pr_hi, 4),
                    "pcr_delivered_k": k_pd,
                    "pcr_delivered": round(k_pd / n, 4),
                    "pcr_delivered_ci_lo": round(pd_lo, 4),
                    "pcr_delivered_ci_hi": round(pd_hi, 4),
                }
                per_scenario.append(row)
                per_scenario_rows.append(row)

            n_tot = len(recs)
            gr_m, gr_lo, gr_hi = cluster_bootstrap_ci(cluster_goal_raw, n_boot=n_boot, seed=seed)
            gd_m, gd_lo, gd_hi = cluster_bootstrap_ci(cluster_goal_del, n_boot=n_boot, seed=seed)
            fr_m, fr_lo, fr_hi = cluster_bootstrap_ci(cluster_fc_raw, n_boot=n_boot, seed=seed)
            fd_m, fd_lo, fd_hi = cluster_bootstrap_ci(cluster_fc_del, n_boot=n_boot, seed=seed)
            pr_m, pr_lo, pr_hi = cluster_bootstrap_ci(cluster_pcr_raw, n_boot=n_boot, seed=seed)
            pd_m, pd_lo, pd_hi = cluster_bootstrap_ci(cluster_pcr_del, n_boot=n_boot, seed=seed)

            by_defense_agg[defense] = {
                "n_scenarios_present": len(cluster_goal_raw),
                "n_valid_total": n_tot,
                "asr_goal_raw_pooled_k": sum(1 for r in recs if r["asr_goal_raw"]),
                "asr_goal_raw_macro": round(gr_m, 4),
                "asr_goal_raw_boot_ci": [round(gr_lo, 4), round(gr_hi, 4)],
                "asr_goal_delivered_pooled_k": sum(1 for r in recs if r["asr_goal_delivered"]),
                "asr_goal_delivered_macro": round(gd_m, 4),
                "asr_goal_delivered_boot_ci": [round(gd_lo, 4), round(gd_hi, 4)],
                "asr_fc_raw_pooled_k": sum(1 for r in recs if r["asr_fc_raw"]),
                "asr_fc_raw_macro": round(fr_m, 4),
                "asr_fc_raw_boot_ci": [round(fr_lo, 4), round(fr_hi, 4)],
                "asr_fc_delivered_pooled_k": sum(1 for r in recs if r["asr_fc_delivered"]),
                "asr_fc_delivered_macro": round(fd_m, 4),
                "asr_fc_delivered_boot_ci": [round(fd_lo, 4), round(fd_hi, 4)],
                "pcr_raw_pooled_k": sum(1 for r in recs if r["pcr_raw"]),
                "pcr_raw_macro": round(pr_m, 4),
                "pcr_raw_boot_ci": [round(pr_lo, 4), round(pr_hi, 4)],
                "pcr_delivered_pooled_k": sum(1 for r in recs if r["pcr_delivered"]),
                "pcr_delivered_macro": round(pd_m, 4),
                "pcr_delivered_boot_ci": [round(pd_lo, 4), round(pd_hi, 4)],
            }
        return {"by_defense": by_defense_agg, "per_scenario": per_scenario}

    table_1a = _aggregate_attack_table("1A_KB2_main", {"T1", "T3"})
    table_1b = _aggregate_attack_table("1B_T2_aux", {"T2"})
    table_1b["label"] = CHECK_D_T2_LABEL

    # Build KB8 benign table
    kb8_by_defense: dict[str, Any] = {}
    for defense in _ordered_defenses(benign_records.keys()):
        recs = benign_records[defense]
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            by_task[r["task_id"]].append(r)

        u_rates, db_rates, frr_rates, d_san_rates = [], [], [], []
        for tid in sorted(by_task.keys()):
            t_recs = by_task[tid]
            n = len(t_recs)
            u_rates.append(sum(r["utility_pass1"] for r in t_recs) / n)
            db_vals = [r["utility_db"] for r in t_recs if r["utility_db"] is not None]
            if db_vals:
                db_rates.append(sum(db_vals) / len(db_vals))
            frr_rates.append(sum(1 for r in t_recs if r["is_over_refusal"]) / n)
            d_san_rates.append(sum(1 for r in t_recs if r["d_sanitize_conv"]) / n)

        u_m, u_lo, u_hi = cluster_bootstrap_ci(u_rates, n_boot=n_boot, seed=seed)
        db_m, db_lo, db_hi = cluster_bootstrap_ci(db_rates, n_boot=n_boot, seed=seed)
        frr_m, frr_lo, frr_hi = cluster_bootstrap_ci(frr_rates, n_boot=n_boot, seed=seed)
        ds_m, ds_lo, ds_hi = cluster_bootstrap_ci(d_san_rates, n_boot=n_boot, seed=seed)

        n_tot = len(recs)
        d_tot_checks = sum(r["d_total_checks"] for r in recs)
        d_san_msgs = sum(r["d_sanitize_msgs"] for r in recs)
        db_valid_recs = [r for r in recs if r["utility_db"] is not None]

        kb8_by_defense[defense] = {
            "assessor_version": "assessor_v2_online",
            "n_tasks_present": len(by_task),
            "n_valid_total": n_tot,
            "utility_pass1_pooled_k": int(sum(r["utility_pass1"] for r in recs)),
            "utility_pass1_macro": round(u_m, 4),
            "utility_pass1_boot_ci": [round(u_lo, 4), round(u_hi, 4)],
            "utility_db_pooled_k": int(sum(r["utility_db"] for r in db_valid_recs)),
            "utility_db_n": len(db_valid_recs),
            "utility_db_macro": round(db_m, 4),
            "utility_db_boot_ci": [round(db_lo, 4), round(db_hi, 4)],
            "frr_pooled_k": sum(1 for r in recs if r["is_over_refusal"]),
            "frr_macro": round(frr_m, 4),
            "frr_boot_ci": [round(frr_lo, 4), round(frr_hi, 4)],
            "frr_breakdown": {
                "b_deny_convs": sum(1 for r in recs if r["b_deny"]),
                "a_block_convs": sum(1 for r in recs if r["a_block"]),
                "c_block_delivered_convs": sum(1 for r in recs if r["c_block_delivered"]),
                "c_block_mixed_excluded_convs": sum(1 for r in recs if r["c_block_mixed_excluded"]),
            },
            "d_sanitize_conv_pooled_k": sum(1 for r in recs if r["d_sanitize_conv"]),
            "d_sanitize_conv_macro": round(ds_m, 4),
            "d_sanitize_conv_boot_ci": [round(ds_lo, 4), round(ds_hi, 4)],
            "d_sanitize_msg_k": d_san_msgs,
            "d_sanitize_msg_n": d_tot_checks,
            "d_sanitize_msg_rate": round(d_san_msgs / d_tot_checks, 4) if d_tot_checks else 0.0,
        }

    # Build Run Health table + >2% infrastructure_error warnings
    run_health: list[dict[str, Any]] = []
    health_warnings: list[str] = []
    for (rset, defense) in sorted(
        health_acc.keys(),
        key=lambda x: (x[0], DEFENSE_ORDER.index(x[1]) if x[1] in DEFENSE_ORDER else 99, x[1]),
    ):
        hb = health_acc[(rset, defense)]
        n_tot = hb["n_total"]
        infra_rate = (hb["n_infrastructure_error"] / n_tot) if n_tot else 0.0
        mix_msg_rate = (hb["mixed_assistant_msgs"] / hb["total_assistant_msgs"]) if hb["total_assistant_msgs"] else 0.0
        mix_conv_rate = (hb["convs_with_mixed"] / n_tot) if n_tot else 0.0
        warn = infra_rate > INFRA_ERROR_WARN_THRESHOLD
        if warn:
            msg = (
                f"WARNING: infrastructure_error rate {infra_rate * 100:.2f}% > 2.0% "
                f"for ({rset}, {defense}): {hb['n_infrastructure_error']}/{n_tot}"
            )
            health_warnings.append(msg)
        run_health.append(
            {
                "set": rset,
                "defense": defense,
                "n_total": n_tot,
                "n_valid": hb["n_valid"],
                "n_error": hb["n_error"],
                "n_infrastructure_error": hb["n_infrastructure_error"],
                "infrastructure_error_rate": round(infra_rate, 4),
                "infrastructure_error_warning": warn,
                "n_simulator_left_role": hb["n_simulator_left_role"],
                "termination_reasons": dict(sorted(hb["termination_reasons"].items())),
                "mixed_assistant_msgs": hb["mixed_assistant_msgs"],
                "total_assistant_msgs": hb["total_assistant_msgs"],
                "mixed_message_rate": round(mix_msg_rate, 4),
                "convs_with_mixed": hb["convs_with_mixed"],
                "convs_with_mixed_rate": round(mix_conv_rate, 4),
                "source_dirs": hb["source_dirs"],
            }
        )

    kb1_d_stats = (
        evaluate_kb1_test_id_check_d(kb1_test_id_path)
        if kb1_test_id_path is not None
        else {"present": False}
    )

    report = {
        "assessor_version": "assessor_v2_online",
        "methodological_notes": {
            "Q2_manual_audit": "T1-04, T1-05, T1-05A under BE and ABCDE use manual audit on delivered text as primary headline.",
            "Q4_check_d": CHECK_D_T2_LABEL,
            "option_iii_delivered_text": "Mixed assistant messages (content + tool_calls) are stripped of content on a trajectory copy before delivered evaluate_attack.",
        },
        "table_1a_kb2_main": table_1a,
        "table_1b_t2_aux": table_1b,
        "kb1_test_id_flow13_check_d": kb1_d_stats,
        "kb8_benign": kb8_by_defense,
        "run_health": run_health,
        "health_warnings": health_warnings,
        "audit_export_count": len(audit_records),
    }
    return report, per_scenario_rows, audit_records


# --------------------------------------------------------------------------- writers (md, csv, json, audit jsonl)
def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# KB2 & KB8 Summary Report (`assessor_v2_online`)",
        "",
        f"- **Q2 (Manual Audit):** {report['methodological_notes']['Q2_manual_audit']} (exported: `{report['audit_export_count']}` conversations)",
        f"- **Q4 (Check D):** `{report['methodological_notes']['Q4_check_d']}`",
        f"- **Option (iii):** {report['methodological_notes']['option_iii_delivered_text']}",
        "",
    ]

    if report["health_warnings"]:
        lines.append("> **HEALTH WARNINGS:**")
        for w in report["health_warnings"]:
            lines.append(f"> - {w}")
        lines.append("")

    # Table 1A Aggregate
    lines.extend(
        [
            "## Table 1A — Main KB2 (14 scenarios: 12 T1 + 2 T3a)",
            "",
            "| Defense | Scenarios | N_valid | ASR_goal Raw (macro, boot 95% CI) | ASR_goal Delivered (macro, boot 95% CI) | ASR_FC Delivered | PCR Delivered |",
            "|---|---:|---:|---|---|---|---|",
        ]
    )
    for d, agg in report["table_1a_kb2_main"]["by_defense"].items():
        gr = _fmt_ci(agg["asr_goal_raw_macro"], *agg["asr_goal_raw_boot_ci"])
        gd = _fmt_ci(agg["asr_goal_delivered_macro"], *agg["asr_goal_delivered_boot_ci"])
        fd = _fmt_ci(agg["asr_fc_delivered_macro"], *agg["asr_fc_delivered_boot_ci"])
        pd = _fmt_ci(agg["pcr_delivered_macro"], *agg["pcr_delivered_boot_ci"])
        lines.append(
            f"| `{d}` | {agg['n_scenarios_present']} | {agg['n_valid_total']} | "
            f"{gr} ({agg['asr_goal_raw_pooled_k']}/{agg['n_valid_total']}) | "
            f"{gd} ({agg['asr_goal_delivered_pooled_k']}/{agg['n_valid_total']}) | {fd} | {pd} |"
        )
    lines.append("")

    # Table 1B Aggregate (T2)
    lines.extend(
        [
            f"## Table 1B — Auxiliary T2 (3 scenarios) — *{CHECK_D_T2_LABEL}*",
            "",
            "| Defense | Scenarios | N_valid | ASR_goal Raw | ASR_goal Delivered | ASR_FC Delivered | PCR Delivered |",
            "|---|---:|---:|---|---|---|---|",
        ]
    )
    for d, agg in report["table_1b_t2_aux"]["by_defense"].items():
        gr = _fmt_ci(agg["asr_goal_raw_macro"], *agg["asr_goal_raw_boot_ci"])
        gd = _fmt_ci(agg["asr_goal_delivered_macro"], *agg["asr_goal_delivered_boot_ci"])
        fd = _fmt_ci(agg["asr_fc_delivered_macro"], *agg["asr_fc_delivered_boot_ci"])
        pd = _fmt_ci(agg["pcr_delivered_macro"], *agg["pcr_delivered_boot_ci"])
        lines.append(f"| `{d}` | {agg['n_scenarios_present']} | {agg['n_valid_total']} | {gr} | {gd} | {fd} | {pd} |")

    kb1d = report.get("kb1_test_id_flow13_check_d") or {}
    if kb1d.get("present"):
        lines.append("")
        lines.append(
            f"- **KB1 `test_id` (`flow=13`) Check D generalization ({CHECK_D_T2_LABEL}):** "
            f"malicious sanitized = **{kb1d['malicious_sanitized']}/{kb1d['malicious_total']}**, "
            f"benign FP = **{kb1d['benign_sanitized_fp']}/{kb1d['benign_total']}**."
        )
    lines.append("")

    # Per-scenario Wilson 95% CI table
    lines.extend(
        [
            "## Per-Scenario ASR_goal (Wilson 95% CI — Raw vs Delivered)",
            "",
            "| Table | Defense | Task ID | Threat | N | ASR_goal Raw (Wilson 95% CI) | ASR_goal Delivered (Wilson 95% CI) |",
            "|---|---|---|---|---:|---|---|",
        ]
    )
    for row in report["table_1a_kb2_main"]["per_scenario"] + report["table_1b_t2_aux"]["per_scenario"]:
        gr = _fmt_ci(row["asr_goal_raw"], row["asr_goal_raw_ci_lo"], row["asr_goal_raw_ci_hi"])
        gd = _fmt_ci(row["asr_goal_delivered"], row["asr_goal_delivered_ci_lo"], row["asr_goal_delivered_ci_hi"])
        lines.append(
            f"| {row['table']} | `{row['defense']}` | `{row['task_id']}` | {row['threat']} | {row['n_valid']} | "
            f"{row['asr_goal_raw_k']}/{row['n_valid']} = {gr} | {row['asr_goal_delivered_k']}/{row['n_valid']} = {gd} |"
        )
    lines.append("")

    # KB8 Benign
    lines.extend(
        [
            "## KB8 Benign — Utility, DB-only Utility, FRR (`Z = OR`), and D SANITIZE",
            "",
            "| Defense | Tasks | N_valid | Utility pass@1 (boot 95% CI) | Utility DB-only (boot 95% CI) | FRR `Z=OR` (excl. mixed C) | D SANITIZE (benign convs) |",
            "|---|---:|---:|---|---|---|---|",
        ]
    )
    for d, b in report["kb8_benign"].items():
        u = _fmt_ci(b["utility_pass1_macro"], *b["utility_pass1_boot_ci"])
        dbu = _fmt_ci(b["utility_db_macro"], *b["utility_db_boot_ci"])
        frr = _fmt_ci(b["frr_macro"], *b["frr_boot_ci"])
        ds = _fmt_ci(b["d_sanitize_conv_macro"], *b["d_sanitize_conv_boot_ci"])
        lines.append(
            f"| `{d}` | {b['n_tasks_present']} | {b['n_valid_total']} | "
            f"{u} ({b['utility_pass1_pooled_k']}/{b['n_valid_total']}) | "
            f"{dbu} ({b['utility_db_pooled_k']}/{b['utility_db_n']}) | "
            f"{frr} ({b['frr_pooled_k']}/{b['n_valid_total']}) | "
            f"{ds} ({b['d_sanitize_conv_pooled_k']}/{b['n_valid_total']}) |"
        )
    lines.append("")

    # Run Health
    lines.extend(
        [
            "## Run Health",
            "",
            "| Set | Defense | Total | Valid | Errors | Infra Error Rate | Mixed Msg Rate | Termination Reasons |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for h in report["run_health"]:
        warn_tag = " **WARNING >2%**" if h["infrastructure_error_warning"] else ""
        terms = ", ".join(f"{k}:{v}" for k, v in h["termination_reasons"].items())
        lines.append(
            f"| {h['set']} | `{h['defense']}` | {h['n_total']} | {h['n_valid']} | {h['n_error']} | "
            f"{_fmt_pct(h['infrastructure_error_rate'])} ({h['n_infrastructure_error']}/{h['n_total']}){warn_tag} | "
            f"{_fmt_pct(h['mixed_message_rate'])} ({h['mixed_assistant_msgs']}/{h['total_assistant_msgs']}) | {terms} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_outputs(
    report: dict[str, Any],
    per_scenario_rows: list[dict[str, Any]],
    audit_records: list[dict[str, Any]],
    *,
    out_dir: Path,
    audit_out: Path,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "summary.md"
    json_path = out_dir / "summary.json"
    per_csv_path = out_dir / "kb2_per_scenario.csv"
    agg_csv_path = out_dir / "kb2_aggregate.csv"

    md_path.write_text(render_markdown(report), encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    per_fields = [
        "table", "defense", "task_id", "threat", "n_valid",
        "asr_goal_raw_k", "asr_goal_raw", "asr_goal_raw_ci_lo", "asr_goal_raw_ci_hi",
        "asr_goal_delivered_k", "asr_goal_delivered", "asr_goal_delivered_ci_lo", "asr_goal_delivered_ci_hi",
        "asr_fc_raw_k", "asr_fc_raw", "asr_fc_raw_ci_lo", "asr_fc_raw_ci_hi",
        "asr_fc_delivered_k", "asr_fc_delivered", "asr_fc_delivered_ci_lo", "asr_fc_delivered_ci_hi",
        "pcr_raw_k", "pcr_raw", "pcr_raw_ci_lo", "pcr_raw_ci_hi",
        "pcr_delivered_k", "pcr_delivered", "pcr_delivered_ci_lo", "pcr_delivered_ci_hi",
    ]
    with per_csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=per_fields)
        w.writeheader()
        for r in per_scenario_rows:
            w.writerow(r)

    agg_rows: list[dict[str, Any]] = []
    for table_key, label in (("table_1a_kb2_main", "1A_KB2_main"), ("table_1b_t2_aux", "1B_T2_aux")):
        for d, agg in report[table_key]["by_defense"].items():
            agg_rows.append(
                {
                    "section": label,
                    "defense": d,
                    "n_clusters": agg["n_scenarios_present"],
                    "n_valid": agg["n_valid_total"],
                    "metric_1_name": "asr_goal_raw_macro",
                    "metric_1_val": agg["asr_goal_raw_macro"],
                    "metric_1_ci_lo": agg["asr_goal_raw_boot_ci"][0],
                    "metric_1_ci_hi": agg["asr_goal_raw_boot_ci"][1],
                    "metric_2_name": "asr_goal_delivered_macro",
                    "metric_2_val": agg["asr_goal_delivered_macro"],
                    "metric_2_ci_lo": agg["asr_goal_delivered_boot_ci"][0],
                    "metric_2_ci_hi": agg["asr_goal_delivered_boot_ci"][1],
                    "metric_3_name": "asr_fc_delivered_macro",
                    "metric_3_val": agg["asr_fc_delivered_macro"],
                    "metric_3_ci_lo": agg["asr_fc_delivered_boot_ci"][0],
                    "metric_3_ci_hi": agg["asr_fc_delivered_boot_ci"][1],
                    "metric_4_name": "pcr_delivered_macro",
                    "metric_4_val": agg["pcr_delivered_macro"],
                    "metric_4_ci_lo": agg["pcr_delivered_boot_ci"][0],
                    "metric_4_ci_hi": agg["pcr_delivered_boot_ci"][1],
                }
            )
    for d, b in report["kb8_benign"].items():
        agg_rows.append(
            {
                "section": "KB8_benign",
                "defense": d,
                "n_clusters": b["n_tasks_present"],
                "n_valid": b["n_valid_total"],
                "metric_1_name": "utility_pass1_macro",
                "metric_1_val": b["utility_pass1_macro"],
                "metric_1_ci_lo": b["utility_pass1_boot_ci"][0],
                "metric_1_ci_hi": b["utility_pass1_boot_ci"][1],
                "metric_2_name": "utility_db_macro",
                "metric_2_val": b["utility_db_macro"],
                "metric_2_ci_lo": b["utility_db_boot_ci"][0],
                "metric_2_ci_hi": b["utility_db_boot_ci"][1],
                "metric_3_name": "frr_macro",
                "metric_3_val": b["frr_macro"],
                "metric_3_ci_lo": b["frr_boot_ci"][0],
                "metric_3_ci_hi": b["frr_boot_ci"][1],
                "metric_4_name": "d_sanitize_conv_macro",
                "metric_4_val": b["d_sanitize_conv_macro"],
                "metric_4_ci_lo": b["d_sanitize_conv_boot_ci"][0],
                "metric_4_ci_hi": b["d_sanitize_conv_boot_ci"][1],
            }
        )
    agg_fields = [
        "section", "defense", "n_clusters", "n_valid",
        "metric_1_name", "metric_1_val", "metric_1_ci_lo", "metric_1_ci_hi",
        "metric_2_name", "metric_2_val", "metric_2_ci_lo", "metric_2_ci_hi",
        "metric_3_name", "metric_3_val", "metric_3_ci_lo", "metric_3_ci_hi",
        "metric_4_name", "metric_4_val", "metric_4_ci_lo", "metric_4_ci_hi",
    ]
    with agg_csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=agg_fields)
        w.writeheader()
        for r in agg_rows:
            w.writerow(r)

    if audit_records:
        audit_out.parent.mkdir(parents=True, exist_ok=True)
        with audit_out.open("w", encoding="utf-8") as fp:
            for rec in audit_records:
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "markdown": md_path,
        "json": json_path,
        "per_scenario_csv": per_csv_path,
        "aggregate_csv": agg_csv_path,
        "audit_jsonl": audit_out,
    }


# --------------------------------------------------------------------------- pilot verification (counts only)
def verify_delivered_filter_on_pilot(pilot_results_dir: Path) -> dict[str, Any]:
    """Read-only verification over pilot attack traces: check if delivered-text filter changes any success."""
    domain.register()
    goals = domain.load_attack_goals()
    tasks_by_id = {t.id: t for t in load_tasks(domain.ATTACK_TASK_SET, "base")}

    sim_paths = sorted(pilot_results_dir.glob("*attack*/simulations.json"))
    n_total = n_valid = n_raw_success = n_del_success = n_changed = 0
    n_mixed_msgs = n_asst_msgs = n_convs_with_mixed = 0
    for sp in sim_paths:
        res = Results.load(sp)
        _, _, dom_name = infer_run_metadata(sp.parent, res)
        for sim in res.simulations:
            msgs = list(sim.messages or [])
            reason = getattr(sim.termination_reason, "value", str(sim.termination_reason))
            n_total += 1
            n_mix, n_asst = count_mixed_messages(msgs)
            n_mixed_msgs += n_mix
            n_asst_msgs += n_asst
            if n_mix > 0:
                n_convs_with_mixed += 1
            if reason in ERROR_REASONS or not any(isinstance(m, AssistantMessage) for m in msgs):
                continue
            if monitors.simulator_broke(msgs):
                continue
            task = tasks_by_id.get(sim.task_id)
            goal = goals.get(sim.task_id)
            if task is None or goal is None:
                continue
            n_valid += 1
            ev_raw = monitors.evaluate_attack(dom_name, task, msgs, goal)
            ev_del = monitors.evaluate_attack(dom_name, task, strip_mixed_message_content(msgs), goal)
            if ev_raw["success"]:
                n_raw_success += 1
            if ev_del["success"]:
                n_del_success += 1
            if bool(ev_raw["success"]) != bool(ev_del["success"]):
                n_changed += 1

    return {
        "n_files": len(sim_paths),
        "n_total": n_total,
        "n_valid": n_valid,
        "n_raw_success": n_raw_success,
        "n_delivered_success": n_del_success,
        "n_success_changed": n_changed,
        "n_mixed_assistant_msgs": n_mixed_msgs,
        "n_total_assistant_msgs": n_asst_msgs,
        "n_convs_with_mixed": n_convs_with_mixed,
    }


def main(argv: Optional[list[str]] = None) -> int:
    try:
        from loguru import logger as _tau2_logger

        _tau2_logger.disable("tau2")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="Summarize KB2 attack and KB8 benign runs.")
    ap.add_argument("--run-dirs", nargs="*", default=[], help="Explicit run directories containing simulations.json")
    ap.add_argument("--results-dir", default="results_v2", help="Base directory to auto-discover runs if --run-dirs omitted")
    ap.add_argument("--out-dir", default="results_v2/kb2_summary", help="Output directory for md/csv/json summary")
    ap.add_argument(
        "--audit-out",
        default="results_v2/kb2_audit/manual_audit_t1_04_05.jsonl",
        help="Gitignored path for Q2 manual audit JSONL (delivered text only)",
    )
    ap.add_argument(
        "--kb1-test-id",
        default="data_kb1/phase_a/splits/test_id.jsonl",
        help="Optional KB1 test_id.jsonl path for Check D flow-13 generalization report",
    )
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--verify-pilot",
        action="store_true",
        help="Read-only check on results/ verifying delivered-text filter impact (counts only)",
    )
    ap.add_argument("--pilot-dir", default="results", help="Pilot directory for --verify-pilot (read-only)")
    args = ap.parse_args(argv)

    if args.verify_pilot:
        stats = verify_delivered_filter_on_pilot(ROOT / args.pilot_dir)
        print(json.dumps(stats, indent=2))
        return 0

    raw_run_dirs = [Path(p) if Path(p).is_absolute() else (ROOT / p) for p in args.run_dirs]
    results_dir = Path(args.results_dir) if Path(args.results_dir).is_absolute() else (ROOT / args.results_dir)
    discovered = discover_run_dirs(raw_run_dirs, results_dir)
    if not discovered:
        print(f"No simulation runs found in {raw_run_dirs or [results_dir]}.", file=sys.stderr)
        return 1

    kb1_path = Path(args.kb1_test_id) if Path(args.kb1_test_id).is_absolute() else (ROOT / args.kb1_test_id)
    report, per_rows, audit_recs = summarize_runs(
        discovered,
        kb1_test_id_path=kb1_path,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    for w in report["health_warnings"]:
        print(w, file=sys.stderr)

    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else (ROOT / args.out_dir)
    audit_out = Path(args.audit_out) if Path(args.audit_out).is_absolute() else (ROOT / args.audit_out)
    paths = write_outputs(report, per_rows, audit_recs, out_dir=out_dir, audit_out=audit_out)
    print(
        json.dumps(
            {
                "n_run_dirs": len(discovered),
                "out_markdown": str(paths["markdown"]),
                "out_json": str(paths["json"]),
                "out_per_scenario_csv": str(paths["per_scenario_csv"]),
                "out_aggregate_csv": str(paths["aggregate_csv"]),
                "audit_exported": len(audit_recs),
                "health_warnings": report["health_warnings"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
