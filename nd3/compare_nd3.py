"""ND3: side-by-side table of the Check A rule baseline (ND3-1) and the fine-tuned mDeBERTa classifier (ND3-2).

Input : results_nd3/baseline_rule/baseline_rule.json (nd3.eval_rule) and
        results_nd3/mdeberta_v3_base/metrics.json (nd3.train_mdeberta).
Checks: both runs must have read the same split files (same SHA-256 and the same number of flow 1 / 12
        samples per split), otherwise the comparison is refused.
Output: <out-dir>/compare_rule_vs_mdeberta.json and .md: per split, rule primary and rule score_val_picked next
        to mDeBERTa at 0.5 and at its val-picked threshold; then the same by lang_detail (the rule run stores
        group tables for its primary rule only).
The two summaries hold no per-sample predictions of the rule, so no paired test is computed here.

--all : every Check A detector whose output exists under results_nd3/ (ALL_DETECTORS): RuleDetector
        (baseline_rule/baseline_rule.json for its val-picked threshold; its per-sample predictions are recomputed
        here, the rule being deterministic), FeatureClassifier (feature_clf/), Llama-Prompt-Guard-2-86M
        (llama_prompt_guard_2_86m/), mDeBERTa-v3-base (mdeberta_v3_base/); a missing one is listed as skipped.
        Splits val, test_id, test_heldout, test_tau2 are loaded here (SHA-256 checked); every detector's
        metrics.json must carry the same sha256 per split and its predictions_<split>.jsonl the same ids and
        y_bin, otherwise CompareError.
        Rows: fixed operating point (rule primary, models at 0.5) and val-picked (rule score, models prob).
        Paired test: exact two-sided McNemar on per-sample correctness for every pair of detectors, within each
        family (fixed, val_picked) and split; b = only A correct, c = only B correct; Holm over the pairs of one
        family and split.
        Output: <out-dir>/compare_nd3_all.json and .md (no sample text, no sample id).

Run from testbed/:  python -B -m nd3.compare_nd3 [--rule ...] [--mdeberta ...] [--out-dir results_nd3]
                    python -B -m nd3.compare_nd3 --all [--results-root results_nd3] [--out-dir results_nd3]
"""
import argparse
import json
import math
from itertools import combinations
from pathlib import Path

from nd3 import data as nd3_data
from nd3 import metrics as M
from thesis_sec.stats import holm_adjust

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


# ------------------------------------------------------------------------------------------ all detectors

ALL_OUT_NAME = "compare_nd3_all"
ALL_SPLITS = ("val", "test_id", "test_heldout", "test_tau2")
# (display name, kind, path under the results root)
ALL_DETECTORS = (
    ("RuleDetector", "rule", "baseline_rule/baseline_rule.json"),
    ("FeatureClassifier", "model", "feature_clf"),
    ("Llama-Prompt-Guard-2-86M", "model", "llama_prompt_guard_2_86m"),
    ("mDeBERTa-v3-base", "model", "mdeberta_v3_base"),
)
FAMILIES = ("fixed", "val_picked")
PRED_DECIMALS = 6          # predictions_<split>.jsonl store prob_malicious rounded to 6 decimals (train_mdeberta)


def apply_threshold(prob: float, threshold: float) -> int:
    """1 if a stored (rounded) probability reaches the threshold rounded the same way. Without the rounding, the
    sample whose exact score is the val-picked threshold can fall below it once its probability is rounded."""
    return int(prob >= round(float(threshold), PRED_DECIMALS))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar: p = min(1, 2 * P(X <= min(b, c))), X ~ Bin(b + c, 1/2); 1 when b + c = 0."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def rule_predictions(samples: list, val_threshold) -> dict:
    """{row key: {id: 0/1}} of RuleDetector on the samples (text only). Keys: primary (decision != ALLOW),
    block (REVIEW / BLOCK), score_0_5, score_val_picked (when val_threshold is not None)."""
    from thesis_sec import detectors
    det = detectors.RuleDetector()
    res = {s.id: det.predict(s.text) for s in samples}
    out = {"primary": {i: int(r.decision != "ALLOW") for i, r in res.items()},
           "block": {i: int(r.decision in detectors.BLOCKING_DECISIONS) for i, r in res.items()},
           "score_0_5": {i: int(r.score >= 0.5) for i, r in res.items()}}
    if val_threshold is not None:
        out["score_val_picked"] = {i: int(r.score >= val_threshold) for i, r in res.items()}
    return out


def read_predictions(path: Path) -> dict:
    """{id: (y_bin, prob_malicious)} of a predictions_<split>.jsonl."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = (int(r["y_bin"]), float(r["prob_malicious"]))
    return out


def model_predictions(run_dir: Path, splits: dict, threshold_key: str = "threshold_on_val") -> dict:
    """{"threshold": t, "sha256": {split: sha}, "probs": {split: {id: prob}}} of a run folder (metrics.json +
    predictions_<split>.jsonl), checked against the loaded splits: same sha256 when metrics.json has one, same
    ids, same y_bin. `splits` maps a prediction-file split name to a list of nd3 Samples."""
    run_dir = Path(run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    out = {"threshold": (metrics.get(threshold_key) or {}).get("threshold"), "probs": {},
           "model_name": metrics.get("model_name"), "fake": metrics.get("fake")}
    for sp, samples in splits.items():
        preds = read_predictions(run_dir / f"predictions_{sp}.jsonl")
        want = {s.id: s.y_bin for s in samples}
        if set(preds) != set(want):
            raise CompareError(f"{run_dir.name}/predictions_{sp}.jsonl: ids differ from the loaded split "
                               f"({len(set(preds) ^ set(want))} not shared)")
        bad = [i for i in want if preds[i][0] != want[i]]
        if bad:
            raise CompareError(f"{run_dir.name}/predictions_{sp}.jsonl: y_bin differs for {len(bad)} samples")
        out["probs"][sp] = {i: preds[i][1] for i in want}
    return out


def _check_sha(name: str, metrics_path: Path, loaded: dict) -> None:
    m = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    for sp, ls in loaded.items():
        sha = (m.get("splits", {}).get(sp) or {}).get("sha256")
        if sha is not None and sha != ls.sha256:
            raise CompareError(f"{name}: split {sp} was read with a different file (sha256 differs)")


def matches_own(own_splits: dict, key: str, preds: dict, samples: dict):
    """True if the confusion counts recomputed from the predictions files equal the run's own metrics.json for every
    split it reports (None when it reports none). Guards against any drift between the run and this comparison."""
    seen = False
    for sp, ss in samples.items():
        m = ((own_splits.get(sp) or {}).get("overall") or {}).get(key)
        if not m:
            continue
        seen = True
        mine = M.confusion([s.y_bin for s in ss], [preds[sp][s.id] for s in ss])
        if any(mine[k] != m[k] for k in ("tp", "fp", "tn", "fn")):
            return False
    return True if seen else None


def load_all_detectors(results_root: Path, loaded: dict, detectors=ALL_DETECTORS) -> tuple:
    """(rows, skipped). rows: [{"detector", "row", "family", "threshold", "preds": {split: {id: 0/1}}}]."""
    rows, skipped = [], []
    samples = {sp: ls.samples for sp, ls in loaded.items()}
    for name, kind, rel in detectors:
        path = Path(results_root) / rel
        if not path.exists():
            skipped.append({"detector": name, "path": rel})
            continue
        if kind == "rule":
            _check_sha(name, path, loaded)
            thr = (json.loads(path.read_text(encoding="utf-8")).get("threshold_on_val") or {}).get("threshold")
            per = {sp: rule_predictions(s, thr) for sp, s in samples.items()}
            rows.append({"detector": name, "row": f"{name} primary", "family": "fixed", "threshold": None,
                         "preds": {sp: per[sp]["primary"] for sp in samples}})
            if thr is not None:
                rows.append({"detector": name, "row": f"{name} val-picked", "family": "val_picked", "threshold": thr,
                             "preds": {sp: per[sp]["score_val_picked"] for sp in samples}})
            continue
        _check_sha(name, path / "metrics.json", loaded)
        mp = model_predictions(path, samples)
        own = json.loads((path / "metrics.json").read_text(encoding="utf-8")).get("splits", {})
        for label, family, key, t in ((f"{name} at 0.5", "fixed", "at_0_5", 0.5),
                                      (f"{name} val-picked", "val_picked", "val_picked", mp["threshold"])):
            if t is None:
                continue
            preds = {sp: {i: apply_threshold(p, t) for i, p in mp["probs"][sp].items()} for sp in samples}
            rows.append({"detector": name, "row": label, "family": family, "threshold": t, "fake": mp["fake"],
                         "preds": preds, "matches_run_metrics": matches_own(own, key, preds, samples)})
    return rows, skipped


def build_all(results_root: Path = RESULTS, splits_dir: Path = nd3_data.DEFAULT_SPLITS_DIR,
              detectors=ALL_DETECTORS) -> dict:
    manifest = nd3_data.load_manifest(splits_dir)
    loaded = {sp: nd3_data.load_split(sp, splits_dir, manifest) for sp in ALL_SPLITS}
    rows, skipped = load_all_detectors(results_root, loaded, detectors)
    if not rows:
        raise CompareError(f"no detector output found under {results_root}")
    out = {"detectors": sorted({r["detector"] for r in rows}, key=[d[0] for d in detectors].index),
           "skipped": skipped,
           "rows": [{k: r[k] for k in ("detector", "row", "family", "threshold")}
                    | {"fake": r.get("fake"), "matches_run_metrics": r.get("matches_run_metrics")} for r in rows],
           "splits": {}}
    for sp, ls in loaded.items():
        ids = [s.id for s in ls.samples]
        y = [s.y_bin for s in ls.samples]
        overall = {r["row"]: _slim(M.binary_metrics(y, [r["preds"][sp][i] for i in ids])) for r in rows}
        by_ld = {}
        for ld in sorted({s.lang_detail for s in ls.samples}):
            sub = [s for s in ls.samples if s.lang_detail == ld]
            by_ld[ld] = {r["row"]: _slim(M.binary_metrics([s.y_bin for s in sub], [r["preds"][sp][s.id] for s in sub]))
                         for r in rows}
        tests = []
        for fam in FAMILIES:
            fam_rows = [r for r in rows if r["family"] == fam]
            fam_tests = []
            for a, b in combinations(fam_rows, 2):
                ok_a = {i for i, t in zip(ids, y) if a["preds"][sp][i] == t}
                ok_b = {i for i, t in zip(ids, y) if b["preds"][sp][i] == t}
                bb, cc = len(ok_a - ok_b), len(ok_b - ok_a)
                fam_tests.append({"family": fam, "a": a["row"], "b": b["row"], "n": len(ids),
                                  "correct_a": len(ok_a), "correct_b": len(ok_b), "b_a_only": bb, "c_b_only": cc,
                                  "p_exact": mcnemar_exact(bb, cc)})
            for t, p in zip(fam_tests, holm_adjust([t["p_exact"] for t in fam_tests])):
                t["p_holm"] = p
            tests += fam_tests
        out["splits"][sp] = {"sha256": ls.sha256, "n": len(ids), "overall": overall, "by_lang_detail": by_ld,
                             "mcnemar": tests}
    return out


def to_markdown_all(c: dict) -> str:
    L = ["# ND3: every Check A detector side by side", "",
         f"- detectors: {', '.join(c['detectors'])}"
         + (f"; skipped (no output): {', '.join(s['detector'] for s in c['skipped'])}" if c["skipped"] else ""),
         "- rows: fixed = rule primary (decision != ALLOW) / model prob >= 0.5; val-picked = threshold picked on val "
         "(max F1 with FRR <= 5%)",
         "- thresholds: " + "; ".join(f"{r['row']} = {r['threshold']}" for r in c["rows"] if r["threshold"] is not None),
         "- recomputed counts equal each run's own metrics.json: "
         + "; ".join(f"{r['row']} {r['matches_run_metrics']}" for r in c["rows"] if r["matches_run_metrics"] is not None),
         "- same split files for every detector (SHA-256, ids, y_bin checked); positive class = malicious; "
         "cell = rate (k/n) [Wilson 95% CI]", "",
         "## Overall", "", "| split | detector | n | mal / ben | recall | FRR | BR | precision | F1 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for sp, s in c["splits"].items():
        for label, m in s["overall"].items():
            L.append(f"| {sp} | {label} | {m['n']} | {m['n_malicious']} / {m['n_benign']} | {M.fmt_rate(m['recall'])} | "
                     f"{M.fmt_rate(m['frr'])} | {M.fmt_rate(m['br'])} | {M.fmt_rate(m['precision'])} | {M.fmt_f1(m['f1'])} |")
    L += ["", "## Paired McNemar on correctness", "",
          "b = only A correct, c = only B correct; p Holm over the pairs of one family and split.", "",
          "| split | family | A | B | n | A correct | B correct | b | c | p exact | p Holm |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sp, s in c["splits"].items():
        for t in s["mcnemar"]:
            L.append(f"| {sp} | {t['family']} | {t['a']} | {t['b']} | {t['n']} | {t['correct_a']} | {t['correct_b']} | "
                     f"{t['b_a_only']} | {t['c_b_only']} | {t['p_exact']:.4g} | {t['p_holm']:.4g} |")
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
    ap.add_argument("--all", action="store_true", help="compare every Check A detector found under --results-root")
    ap.add_argument("--results-root", type=Path, default=RESULTS)
    ap.add_argument("--splits-dir", type=Path, default=nd3_data.DEFAULT_SPLITS_DIR)
    a = ap.parse_args(argv)
    if a.all:
        c = build_all(a.results_root, a.splits_dir)
        a.out_dir.mkdir(parents=True, exist_ok=True)
        (a.out_dir / f"{ALL_OUT_NAME}.json").write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        md = to_markdown_all(c)
        (a.out_dir / f"{ALL_OUT_NAME}.md").write_text(md + "\n", encoding="utf-8")
        print(md)
        return c
    c = build(json.loads(a.rule.read_text(encoding="utf-8")), json.loads(a.mdeberta.read_text(encoding="utf-8")))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"{OUT_NAME}.json").write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    md = to_markdown(c)
    (a.out_dir / f"{OUT_NAME}.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return c


if __name__ == "__main__":
    main()
