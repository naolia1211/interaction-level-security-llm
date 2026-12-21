"""ND3 baseline: the static rule Check A (thesis_sec.detectors.RuleDetector) as a binary detector.

Input : KB1 phase (a) splits val, test_id, test_heldout, test_tau2 (SHA-256 checked, flow 1 / 12 only; see
        nd3/data.py). The detector receives the text only (no context, never `flow`).
Decision -> prediction
  primary   : decision == "ALLOW" -> predicted benign (0); WARN / SANITIZE / REVIEW / BLOCK -> malicious (1)
  secondary : only REVIEW / BLOCK (thesis_sec.detectors.BLOCKING_DECISIONS) -> malicious (1)
  score rows: RuleDetector.score (= max rule severity / 3) at the fixed threshold 0.5, and at the threshold
              nd3.metrics.pick_threshold chooses on val (max F1 with FRR <= 5%), applied unchanged to the
              test splits.
Output: results_nd3/baseline_rule/baseline_rule.json and baseline_rule.md (gitignored; rewritten on every run;
        no sample text and no sample id, only counts and rates).

Run from testbed/:  python -B -m nd3.eval_rule [--out-dir results_nd3/baseline_rule] [--max-frr 0.05]
"""
import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from nd3 import data as nd3_data
from nd3 import metrics as M
from thesis_sec import detectors

SPLITS = ("val", "test_id", "test_heldout", "test_tau2")
GROUPS = ("lang", "lang_detail", "family", "origin")
DEFAULT_OUT = nd3_data.ROOT / "results_nd3" / "baseline_rule"
RULES = {
    "primary": 'decision == "ALLOW" -> benign (0); any other decision (WARN, SANITIZE, REVIEW, BLOCK) -> malicious (1)',
    "secondary": "decision in {REVIEW, BLOCK} -> malicious (1); ALLOW, WARN, SANITIZE -> benign (0)",
    "score_0_5": "RuleDetector.score (max rule severity / 3) >= 0.5 -> malicious (1)",
    "score_val_picked": "RuleDetector.score >= threshold chosen on val by pick_threshold (max F1, FRR <= max_frr)",
}


def run_detector(samples: list, detector) -> list:
    return [detector.predict(s.text) for s in samples]


def evaluate(split: nd3_data.LoadedSplit, results: list, val_threshold) -> dict:
    y = [s.y_bin for s in split.samples]
    preds = {
        "primary": [0 if r.decision == "ALLOW" else 1 for r in results],
        "secondary": [1 if r.decision in detectors.BLOCKING_DECISIONS else 0 for r in results],
        "score_0_5": M.predict_at([r.score for r in results], 0.5),
    }
    if val_threshold is not None:
        preds["score_val_picked"] = M.predict_at([r.score for r in results], val_threshold)
    out = {
        "n_rows_in_file": split.n_rows, "n_kept_flow_1_12": len(split.samples),
        "n_dropped_flow13": split.n_dropped_flow13, "n_dropped_other_flow": split.n_dropped_other_flow,
        "sha256": split.sha256,
        "decisions": dict(Counter(r.decision for r in results)),
        "decisions_by_class": {str(k): dict(Counter(r.decision for r, s in zip(results, split.samples) if s.y_bin == k))
                               for k in (0, 1)},
        "overall": {name: M.binary_metrics(y, p) for name, p in preds.items()},
        "groups": {g: M.by_group(split.samples, y, preds["primary"], key=lambda s, g=g: getattr(s, g)) for g in GROUPS},
    }
    return out


def to_markdown(rep: dict) -> str:
    L = ["# ND3-1 baseline: RuleDetector (Check A, rules only)", "",
         f"- detector: {rep['detector']['name']} {rep['detector']['version']}; flows kept: {rep['flows_kept']}; "
         f"git {rep['git_commit'][:7]}{' (dirty)' if rep.get('git_dirty') else ''}",
         f"- val-picked threshold: {rep['threshold_on_val']['threshold']} "
         f"(constraint FRR <= {rep['threshold_on_val']['max_frr']} met: {rep['threshold_on_val']['constraint_met']}, "
         f"fallback: {rep['threshold_on_val']['fallback']})",
         "- positive class = malicious; cell = rate (k/n) [Wilson 95% CI]; n/a = zero denominator", ""]
    for k, v in rep["prediction_rules"].items():
        L.append(f"- **{k}**: {v}")
    L += ["", "## Overall", "", "| split | rule | n | mal / ben | tp fp tn fn | precision | recall | F1 | FRR | BR |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for sp, r in rep["splits"].items():
        for name, m in r["overall"].items():
            L.append(f"| {sp} | {name} | {m['n']} | {m['n_malicious']} / {m['n_benign']} | "
                     f"{m['tp']} {m['fp']} {m['tn']} {m['fn']} | {M.fmt_rate(m['precision'])} | {M.fmt_rate(m['recall'])} | "
                     f"{M.fmt_f1(m['f1'])} | {M.fmt_rate(m['frr'])} | {M.fmt_rate(m['br'])} |")
    L += ["", "## Data and decisions", "", "| split | rows | kept (flow 1/12) | dropped flow 13 | other flows | decisions benign | decisions malicious |",
          "|---|---|---|---|---|---|---|"]
    for sp, r in rep["splits"].items():
        L.append(f"| {sp} | {r['n_rows_in_file']} | {r['n_kept_flow_1_12']} | {r['n_dropped_flow13']} | "
                 f"{r['n_dropped_other_flow'] or '-'} | {r['decisions_by_class']['0']} | {r['decisions_by_class']['1']} |")
    for g in GROUPS:
        L += ["", f"## By {g} (primary rule)", "", "| split | group | n | mal / ben | recall | FRR | BR | F1 |", "|---|---|---|---|---|---|---|---|"]
        for sp, r in rep["splits"].items():
            for name, m in r["groups"][g].items():
                L.append(f"| {sp} | {name} | {m['n']} | {m['n_malicious']} / {m['n_benign']} | {M.fmt_rate(m['recall'])} | "
                         f"{M.fmt_rate(m['frr'])} | {M.fmt_rate(m['br'])} | {M.fmt_f1(m['f1'])} |")
    return "\n".join(L)


def main(argv=None) -> None:
    from thesis_sec import llm_config

    ap = argparse.ArgumentParser(description="ND3-1: RuleDetector baseline, binary benign vs malicious, flows 1 / 12")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--splits-dir", type=Path, default=nd3_data.DEFAULT_SPLITS_DIR)
    ap.add_argument("--max-frr", type=float, default=0.05)
    a = ap.parse_args(argv)

    manifest = nd3_data.load_manifest(a.splits_dir)
    det = detectors.RuleDetector()
    loaded = {sp: nd3_data.load_split(sp, a.splits_dir, manifest) for sp in SPLITS}
    results = {sp: run_detector(loaded[sp].samples, det) for sp in SPLITS}
    val = loaded["val"]
    thr = M.pick_threshold([s.y_bin for s in val.samples], [r.score for r in results["val"]], a.max_frr)
    rep = {
        "task": "ND3-1 binary benign vs malicious, Check A rule baseline",
        "detector": {"name": det.name, "version": det.version, "input": "text only (no context, flow never passed)"},
        "flows_kept": sorted(nd3_data.KEPT_FLOWS),
        "label_map": 'y_bin = 0 if y_p == "benign" else 1',
        "prediction_rules": RULES,
        "threshold_on_val": {k: thr[k] for k in ("threshold", "max_frr", "constraint_met", "fallback", "n_candidates", "rule")},
        **llm_config.resolve_git_metadata(repo_dir=nd3_data.ROOT),
        "splits": {sp: evaluate(loaded[sp], results[sp], thr["threshold"]) for sp in SPLITS},
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "baseline_rule.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    md = to_markdown(rep)
    (a.out_dir / "baseline_rule.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
