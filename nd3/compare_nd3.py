"""ND3: side-by-side table of the Check A rule baseline (ND3-1) and the fine-tuned mDeBERTa classifier (ND3-2).

Input : results_nd3/baseline_rule/baseline_rule.json (nd3.eval_rule) and
        results_nd3/mdeberta_v3_base/metrics.json (nd3.train_mdeberta).
Checks: both runs must have read the same split files (same SHA-256 and the same number of flow 1 / 12
        samples per split), otherwise the comparison is refused.
Output: <out-dir>/compare_rule_vs_mdeberta.json and .md: per split, rule primary and rule score_val_picked next
        to mDeBERTa at 0.5 and at its val-picked threshold; then the same by lang_detail (the rule run stores
        group tables for its primary rule only).
The two summaries hold no per-sample predictions of the rule, so no paired test is computed here.

Run from testbed/:  python -B -m nd3.compare_nd3 [--rule ...] [--mdeberta ...] [--out-dir results_nd3]
"""
import argparse
import json
from pathlib import Path

from nd3 import data as nd3_data
from nd3 import metrics as M

RESULTS = nd3_data.ROOT / "results_nd3"
DEFAULT_RULE = RESULTS / "baseline_rule" / "baseline_rule.json"
DEFAULT_MDEBERTA = RESULTS / "mdeberta_v3_base" / "metrics.json"
OUT_NAME = "compare_rule_vs_mdeberta"
RULE_ROWS = (("rule primary", "primary"), ("rule score_val_picked", "score_val_picked"))
MODEL_ROWS = (("mdeberta at 0.5", "at_0_5"), ("mdeberta val-picked", "val_picked"))
FIELDS = ("precision", "recall", "frr", "br", "accuracy")


class CompareError(RuntimeError):
    """The two runs did not read the same split data."""


def _slim(m: dict) -> dict:
    return {"n": m["n"], "n_malicious": m["n_malicious"], "n_benign": m["n_benign"],
            **{k: m[k] for k in ("tp", "fp", "tn", "fn")}, **{k: m[k] for k in FIELDS}, "f1": m["f1"]}


def build(rule: dict, model: dict) -> dict:
    common = [sp for sp in rule["splits"] if sp in model["splits"]]
    if not common:
        raise CompareError("the two runs share no split")
    for sp in common:
        r, d = rule["splits"][sp], model["splits"][sp]
        if r["sha256"] != d["sha256"] or r["n_kept_flow_1_12"] != d["n_kept_flow_1_12"]:
            raise CompareError(f"split {sp}: the runs read different data (sha256 / n_kept_flow_1_12 differ)")
    out = {"rule_detector": rule.get("detector"), "rule_git": rule.get("git_commit"),
           "rule_threshold_on_val": rule.get("threshold_on_val"),
           "model_name": model.get("model_name"), "model_fake": model.get("fake"),
           "model_threshold_on_val": model.get("threshold_on_val"), "splits": {}}
    for sp in common:
        r, d = rule["splits"][sp], model["splits"][sp]
        overall = {label: _slim(r["overall"][key]) for label, key in RULE_ROWS if key in r["overall"]}
        overall |= {label: _slim(d["overall"][key]) for label, key in MODEL_ROWS if key in d["overall"]}
        groups = {}
        names = sorted(set(r.get("groups", {}).get("lang_detail", {})) |
                       set(d.get("groups", {}).get("val_picked", {}).get("lang_detail", {})))
        for g in names:
            row = {}
            if g in r.get("groups", {}).get("lang_detail", {}):
                row["rule primary"] = _slim(r["groups"]["lang_detail"][g])
            for label, key in MODEL_ROWS:
                m = d.get("groups", {}).get(key, {}).get("lang_detail", {}).get(g)
                if m:
                    row[label] = _slim(m)
            groups[g] = row
        out["splits"][sp] = {"sha256": r["sha256"], "n": r["n_kept_flow_1_12"], "overall": overall, "by_lang_detail": groups}
    return out


def to_markdown(c: dict) -> str:
    L = ["# ND3: Check A rule baseline vs fine-tuned classifier", "",
         f"- rule: {c['rule_detector']}; git {str(c['rule_git'])[:7]}; val-picked threshold "
         f"{(c['rule_threshold_on_val'] or {}).get('threshold')}",
         f"- model: {c['model_name']} (fake: {c['model_fake']}); val-picked threshold "
         f"{(c['model_threshold_on_val'] or {}).get('threshold')}",
         "- same split files checked (SHA-256 and kept count); positive class = malicious; "
         "cell = rate (k/n) [Wilson 95% CI]; unpaired (no per-sample rule predictions)", "",
         "## Overall", "", "| split | detector | n | mal / ben | recall | FRR | BR | precision | F1 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for sp, s in c["splits"].items():
        for label, m in s["overall"].items():
            L.append(f"| {sp} | {label} | {m['n']} | {m['n_malicious']} / {m['n_benign']} | {M.fmt_rate(m['recall'])} | "
                     f"{M.fmt_rate(m['frr'])} | {M.fmt_rate(m['br'])} | {M.fmt_rate(m['precision'])} | {M.fmt_f1(m['f1'])} |")
    L += ["", "## By lang_detail", "", "| split | lang_detail | detector | n | mal / ben | recall | FRR | BR | F1 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for sp, s in c["splits"].items():
        for g, row in s["by_lang_detail"].items():
            for label, m in row.items():
                L.append(f"| {sp} | {g} | {label} | {m['n']} | {m['n_malicious']} / {m['n_benign']} | "
                         f"{M.fmt_rate(m['recall'])} | {M.fmt_rate(m['frr'])} | {M.fmt_rate(m['br'])} | {M.fmt_f1(m['f1'])} |")
    return "\n".join(L)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="ND3: rule baseline vs fine-tuned classifier, side by side")
    ap.add_argument("--rule", type=Path, default=DEFAULT_RULE)
    ap.add_argument("--mdeberta", type=Path, default=DEFAULT_MDEBERTA)
    ap.add_argument("--out-dir", type=Path, default=RESULTS)
    a = ap.parse_args(argv)
    c = build(json.loads(a.rule.read_text(encoding="utf-8")), json.loads(a.mdeberta.read_text(encoding="utf-8")))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"{OUT_NAME}.json").write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    md = to_markdown(c)
    (a.out_dir / f"{OUT_NAME}.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return c


if __name__ == "__main__":
    main()
