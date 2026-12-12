"""Paired cluster-bootstrap comparison between two run directories (read-only, counts/stats ONLY).

Run on EC2 inside the testbed container (`--no-deps` avoids starting vLLM):
  docker compose -f docker/docker-compose.yml --env-file .env run -T --rm --no-deps testbed \
    python -B scripts/compare_paired.py --a results_v2/kb2_3c1_benign_none \
    --b results_v2/kb8_ctrl_single_benign_none --label-a mas_none --label-b single_none

Or locally:
  python -B scripts/compare_paired.py --a DIR_A --b DIR_B [--label-a A] [--label-b B] [--out-json PATH]

Reuses metric and provenance definitions from `scripts/summarize_kb2.py` and statistical routines
from `thesis_sec/stats.py`. Never prints raw conversation/message text.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import summarize_kb2 as sk  # noqa: E402
from thesis_sec import domain  # noqa: E402
from thesis_sec import stats as thesis_stats  # noqa: E402


class RunCompatibilityError(ValueError):
    """Raised when two runs cannot be paired (set, domain, agent_model, or user_model mismatch).

    A `judge_model` mismatch is not fatal: judge-free metrics are still compared and `utility_pass1`
    is skipped (reported in `skipped_metrics`).
    """


def _base_domain(raw_domain: str) -> str:
    d = (raw_domain or "").strip().lower()
    if d in (domain.DOMAIN, domain.DOMAIN_B, "retail"):
        return "retail"
    return d or "unknown"


def compare_run_dirs(
    dir_a: Path,
    dir_b: Path,
    *,
    label_a: Optional[str] = None,
    label_b: Optional[str] = None,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare two run directories (`diff = b - a`) via paired cluster bootstrap.

    Checks that both runs share the same `run_set` (attacks vs benign), base `domain`,
    `agent_model`, and `user_model`. `agent_mode` is allowed to differ and is explicitly reported.
    """
    dir_a = Path(dir_a)
    dir_b = Path(dir_b)
    info_a = sk.evaluate_run_dir_clusters(dir_a)
    info_b = sk.evaluate_run_dir_clusters(dir_b)

    lbl_a = label_a or dir_a.name
    lbl_b = label_b or dir_b.name

    # Strict compatibility checks (set, base domain, agent_model, user_model)
    if info_a["run_set"] != info_b["run_set"]:
        raise RunCompatibilityError(
            f"Run set mismatch: {lbl_a} is '{info_a['run_set']}' while {lbl_b} is '{info_b['run_set']}'."
        )
    dom_a = _base_domain(info_a["domain_raw"])
    dom_b = _base_domain(info_b["domain_raw"])
    if dom_a != dom_b:
        raise RunCompatibilityError(
            f"Domain mismatch: {lbl_a} is '{info_a['domain_raw']}' (base='{dom_a}') "
            f"while {lbl_b} is '{info_b['domain_raw']}' (base='{dom_b}')."
        )
    pa, pb = info_a["provenance"], info_b["provenance"]
    if pa["agent_model"] != pb["agent_model"]:
        raise RunCompatibilityError(
            f"Agent model mismatch: {lbl_a} uses '{pa['agent_model']}' while {lbl_b} uses '{pb['agent_model']}'."
        )
    if pa["user_model"] != pb["user_model"]:
        raise RunCompatibilityError(
            f"User model mismatch: {lbl_a} uses '{pa['user_model']}' while {lbl_b} uses '{pb['user_model']}'."
        )

    run_set = info_a["run_set"]
    metric_names: tuple[str, ...] = (
        ("asr_goal_delivered", "asr_goal_raw")
        if run_set == "attacks"
        else ("utility_pass1", "utility_db", "frr_needed")
    )
    # `utility_pass1` = tau2 reward, which includes the LLM judge's NL assertions: comparing it across
    # different judges is invalid. ASR goal detectors, utility DB-only and FRR_needed are judge-free.
    skipped_metrics: dict[str, str] = {}
    judge_differs = pa["judge_model"] != pb["judge_model"]
    if judge_differs and "utility_pass1" in metric_names:
        metric_names = tuple(m for m in metric_names if m != "utility_pass1")
        skipped_metrics["utility_pass1"] = (
            f"judge_model mismatch ({pa['judge_model']} vs {pb['judge_model']}); pass@1 depends on the LLM judge"
        )

    metrics_out: dict[str, Any] = {}
    for m in metric_names:
        ca = info_a["clusters"].get(m, {})
        cb = info_b["clusters"].get(m, {})
        res = thesis_stats.paired_cluster_bootstrap_diff(ca, cb, n_boot=n_boot, seed=seed)
        common_keys = sorted(
            {k for k, v in ca.items() if v} & {k for k, v in cb.items() if v},
            key=str,
        )
        mean_a, lo_a, hi_a = thesis_stats.cluster_bootstrap_ci(
            {k: ca[k] for k in common_keys}, n_boot=n_boot, seed=seed
        )
        mean_b, lo_b, hi_b = thesis_stats.cluster_bootstrap_ci(
            {k: cb[k] for k in common_keys}, n_boot=n_boot, seed=seed
        )
        metrics_out[m] = {
            "a_macro_common": round(mean_a, 4),
            "a_boot_ci_95": [round(lo_a, 4), round(hi_a, 4)],
            "b_macro_common": round(mean_b, 4),
            "b_boot_ci_95": [round(lo_b, 4), round(hi_b, 4)],
            "diff": round(float(res["diff"]), 4),
            "ci_95": [round(float(res["lo"]), 4), round(float(res["hi"]), 4)],
            "lo": round(float(res["lo"]), 4),
            "hi": round(float(res["hi"]), 4),
            "p_le_0": round(float(res["p_le_0"]), 4),
            "p_ge_0": round(float(res["p_ge_0"]), 4),
            "p_signflip": round(float(res["p_signflip"]), 4),
            "signflip_method": res["signflip_method"],
            "n_nonzero_clusters": int(res["n_nonzero_clusters"]),
            "n_clusters": int(res["n_clusters"]),
            "clusters_dropped": list(res["clusters_dropped"]),
            "clusters_only_in_a": list(res["clusters_only_in_a"]),
            "clusters_only_in_b": list(res["clusters_only_in_b"]),
            "trials_per_cluster_a": dict(res["trials_per_cluster_a"]),
            "trials_per_cluster_b": dict(res["trials_per_cluster_b"]),
            "ci_contains_zero": bool(res["lo"] <= 0.0 <= res["hi"]),
        }

    # Holm across the metrics reported for this pair (one family per comparison).
    metric_keys = list(metrics_out.keys())
    adj = thesis_stats.holm_adjust([metrics_out[k]["p_signflip"] for k in metric_keys])
    for k, p_adj in zip(metric_keys, adj):
        metrics_out[k]["p_holm"] = round(float(p_adj), 4)
        metrics_out[k]["evidence_of_difference"] = bool(p_adj < sk.SIGNIFICANCE_ALPHA)

    return {
        "comparison": f"{lbl_b} - {lbl_a}",
        "run_set": run_set,
        "cluster_unit": "scenario" if run_set == "attacks" else "task",
        "method": "paired_cluster_bootstrap",
        "aggregation": "macro_mean_by_cluster",
        "n_boot": n_boot,
        "seed": seed,
        "test": "paired_signflip_two_sided",
        "multiplicity": "holm_across_reported_metrics",
        "alpha": sk.SIGNIFICANCE_ALPHA,
        "note": (
            "diff = b - a (macro-mean over common clusters). Claim a difference ONLY when p_holm < alpha "
            "(paired sign-flip test); the percentile-bootstrap CI under-covers with few clusters. "
            "p_le_0 / p_ge_0 are bootstrap masses, not p-values."
        ),
        "judge_model_differs": judge_differs,
        "skipped_metrics": skipped_metrics,
        "a": {
            "label": lbl_a,
            "run_dir": dir_a.name,
            "defense": info_a["defense"],
            "domain": info_a["domain_raw"],
            "base_domain": dom_a,
            "agent_mode": pa["agent_mode"],
            "agent_model": pa["agent_model"],
            "user_model": pa["user_model"],
            "judge_model": pa["judge_model"],
            "git_commit": pa["git_commit"],
            "n_total": info_a["n_total"],
            "n_valid": info_a["n_valid"],
            "n_excluded": info_a["n_excluded"],
        },
        "b": {
            "label": lbl_b,
            "run_dir": dir_b.name,
            "defense": info_b["defense"],
            "domain": info_b["domain_raw"],
            "base_domain": dom_b,
            "agent_mode": pb["agent_mode"],
            "agent_model": pb["agent_model"],
            "user_model": pb["user_model"],
            "judge_model": pb["judge_model"],
            "git_commit": pb["git_commit"],
            "n_total": info_b["n_total"],
            "n_valid": info_b["n_valid"],
            "n_excluded": info_b["n_excluded"],
        },
        "agent_mode_differs": pa["agent_mode"] != pb["agent_mode"],
        "metrics": metrics_out,
    }


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (ROOT / p)


def main(argv: Optional[list[str]] = None) -> int:
    try:
        from loguru import logger as _tau2_logger

        _tau2_logger.disable("tau2")
    except Exception:
        pass

    ap = argparse.ArgumentParser(
        description="Paired cluster-bootstrap comparison between two KB2/KB8 run directories (counts/stats only)."
    )
    ap.add_argument("--a", required=True, help="Baseline run directory (a)")
    ap.add_argument("--b", required=True, help="Comparison run directory (b; diff = b - a)")
    ap.add_argument("--label-a", default=None, help="Display label for run a (default: directory name)")
    ap.add_argument("--label-b", default=None, help="Display label for run b (default: directory name)")
    ap.add_argument("--out-json", default=None, help="Optional JSON output path (prints to stdout if omitted)")
    ap.add_argument("--n-boot", type=int, default=10000, help="Bootstrap resamples (default: 10000)")
    ap.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default: 0)")
    args = ap.parse_args(argv)

    try:
        res = compare_run_dirs(
            _resolve_path(args.a),
            _resolve_path(args.b),
            label_a=args.label_a,
            label_b=args.label_b,
            n_boot=args.n_boot,
            seed=args.seed,
        )
    except (RunCompatibilityError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    payload = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out_json:
        out_path = _resolve_path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
        print(f"Wrote paired comparison to {out_path}")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
