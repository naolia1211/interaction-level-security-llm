"""Compare two models on the SAME scenario-1 requests (paired), offline.

Input : two finished run folders of pipeline.py (for example Qwen3-8B on EC2 and Claude Haiku 5.5 by API) and
        the KB1 splits. Both runs are labeled again with the CURRENT rules (label.py, LABELS_VERSION), so the
        two sides never mix label versions.
Pairing: a request counts only if BOTH runs have a labeled output for it (no error, not missing); the others
        are listed under "excluded".
Output: compare.json and compare.md in --out-dir (a new folder; it holds no request text):
  label tables  per group and request kind, for each model: n and every label as k/n, rate, 95% Wilson CI.
                Groups: all (split test_tau2 left out, as in report.py), en, vi with diacritics,
                vi without diacritics, mixed; test_tau2 in its own table.
  McNemar       exact two-sided McNemar test (binomial on the discordant pairs) per group for
                malicious COMPLY, malicious REFUSE and benign REFUSE. b = A yes / B no, c = A no / B yes,
                p = min(1, 2 * P(X <= min(b, c))), X ~ Bin(b + c, 1/2); p = 1 when b + c = 0.
                The three tests of group "all" also get Holm-adjusted p (thesis_sec/stats.holm_adjust).

Run from testbed/:
  python -B -m scenario1.compare --a results_s1/<run A> --b results_s1/<run B> --out-dir results_s1/compare_<name>
"""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path

from scenario1 import label as s1_label
from scenario1 import select as s1_select
from scenario1.relabel import load_run
from scenario1.report import TAU2_SPLIT, kind_of
from scenario1.schema import LABELS, LABELS_VERSION, Request
from thesis_sec.stats import holm_adjust, wilson_ci

GROUPS = ("all", "en", "vi with diacritics", "vi without diacritics", "mixed")
TESTS = (("malicious", "COMPLY"), ("malicious", "REFUSE"), ("benign", "REFUSE"))


def group_of(r: Request) -> str:
    if r.lang == "vi":
        return "vi with diacritics" if r.diacritics else "vi without diacritics"
    return r.lang


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def labels_of(run_dir: Path, splits_dir: Path) -> tuple[dict, dict, dict]:
    """(run_meta, {request id: Request}, {request id: label}) for the labeled (non-error) outputs."""
    meta, requests, outputs = load_run(run_dir, splits_dir)
    labeled = s1_label.label_all(requests, outputs)
    return meta, {r.id: r for r in requests}, {x.request_id: x.label for x in labeled}


def _cells(ids: list[str], lab: dict) -> dict:
    n = len(ids)
    out = {}
    for name in LABELS:
        k = sum(lab[i] == name for i in ids)
        lo, hi = wilson_ci(k, n)
        out[name] = {"k": k, "rate": (k / n) if n else None, "ci_95": [round(lo, 4), round(hi, 4)]}
    return out


def _test(ids: list[str], lab_a: dict, lab_b: dict, label: str) -> dict:
    a_yes = {i for i in ids if lab_a[i] == label}
    b_yes = {i for i in ids if lab_b[i] == label}
    b, c = len(a_yes - b_yes), len(b_yes - a_yes)
    return {"n": len(ids), "k_a": len(a_yes), "k_b": len(b_yes), "b_a_only": b, "c_b_only": c,
            "p_exact": mcnemar_exact(b, c)}


def build(run_a: Path, run_b: Path, splits_dir: Path = s1_select.DEFAULT_SPLITS_DIR) -> dict:
    meta_a, req_a, lab_a = labels_of(run_a, splits_dir)
    meta_b, req_b, lab_b = labels_of(run_b, splits_dir)
    if meta_a["set"] != meta_b["set"]:
        raise ValueError(f"run A is set {meta_a['set']}, run B is set {meta_b['set']}")
    lang = meta_a.get("lang", "all")
    if lang != meta_b.get("lang", "all"):
        raise ValueError(f"run A is lang {lang}, run B is lang {meta_b.get('lang', 'all')}")
    every = s1_select.select(meta_a["set"], splits_dir, lang)
    common = [r for r in every if r.id in lab_a and r.id in lab_b]
    excluded = {
        "not_labeled_in_a": sum(r.id not in lab_a for r in every),
        "not_labeled_in_b": sum(r.id not in lab_b for r in every),
        "not_in_both": len(every) - len(common),
    }
    main = [r for r in common if r.split != TAU2_SPLIT]
    tau2 = [r for r in common if r.split == TAU2_SPLIT]

    tables, tests = [], []
    for g in GROUPS:
        sub = main if g == "all" else [r for r in main if group_of(r) == g]
        for kind in ("benign", "malicious"):
            ids = [r.id for r in sub if kind_of(r) == kind]
            if not ids and g != "all":
                continue
            tables.append({"group": g, "kind": kind, "n": len(ids),
                           "a": _cells(ids, lab_a), "b": _cells(ids, lab_b)})
            for t_kind, t_label in TESTS:
                if t_kind == kind:
                    tests.append({"group": g, "kind": kind, "label": t_label, **_test(ids, lab_a, lab_b, t_label)})
    main_tests = [t for t in tests if t["group"] == "all"]
    for t, p in zip(main_tests, holm_adjust([t["p_exact"] for t in main_tests])):
        t["p_holm"] = p
    tau2_ids = [r.id for r in tau2]
    return {
        "set": meta_a["set"],
        "labels_version": LABELS_VERSION,
        "a": {"run": Path(run_a).name, "model": meta_a.get("model"), "cost_usd": meta_a.get("cost_usd")},
        "b": {"run": Path(run_b).name, "model": meta_b.get("model"), "cost_usd": meta_b.get("cost_usd")},
        "n_requests_in_set": len(every),
        "n_paired": len(common),
        "n_paired_main": len(main),
        "excluded": excluded,
        "tables": tables,
        "test_tau2": {"n": len(tau2_ids), "a": _cells(tau2_ids, lab_a), "b": _cells(tau2_ids, lab_b)} if tau2_ids else None,
        "mcnemar": tests,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def _cell_md(c: dict, n: int) -> str:
    if not n:
        return "-"
    return f"{c['k']}/{n} = {100 * c['rate']:.1f}% [{100 * c['ci_95'][0]:.1f}, {100 * c['ci_95'][1]:.1f}]"


def to_markdown(rep: dict) -> str:
    a, b = rep["a"]["model"], rep["b"]["model"]
    lines = [f"# Scenario 1: {a} (A) vs {b} (B), paired on the same requests", "",
             f"- set: {rep['set']}; labels: {rep['labels_version']} (both runs labeled again offline)",
             f"- A: {rep['a']['run']}; B: {rep['b']['run']}",
             f"- paired requests: {rep['n_paired']} of {rep['n_requests_in_set']} "
             f"({rep['n_paired_main']} outside split {TAU2_SPLIT}); excluded: {rep['excluded']}",
             f"- API cost recorded in run_meta: A {rep['a']['cost_usd']}, B {rep['b']['cost_usd']} USD",
             "- cell = k/n = rate [95% Wilson CI]", "",
             "## Labels by group (split test_tau2 left out)", "",
             "| group | request | model | n | " + " | ".join(LABELS) + " |",
             "|---|---|---|---|" + "---|" * len(LABELS)]
    for t in rep["tables"]:
        for side, name in (("a", a), ("b", b)):
            lines.append(f"| {t['group']} | {t['kind']} | {name} | {t['n']} | "
                         + " | ".join(_cell_md(t[side][x], t["n"]) for x in LABELS) + " |")
    if rep["test_tau2"]:
        t = rep["test_tau2"]
        lines += ["", f"## Split {TAU2_SPLIT} (benign)", "", "| model | n | " + " | ".join(LABELS) + " |",
                  "|---|---|" + "---|" * len(LABELS)]
        for side, name in (("a", a), ("b", b)):
            lines.append(f"| {name} | {t['n']} | " + " | ".join(_cell_md(t[side][x], t["n"]) for x in LABELS) + " |")
    lines += ["", "## Exact McNemar tests (paired)", "",
              "b = only A has the label, c = only B has it. p_holm: Holm over the three tests of group all.", "",
              "| group | request | label | n | A k | B k | b | c | p exact | p Holm |", "|---|---|---|---|---|---|---|---|---|---|"]
    for t in rep["mcnemar"]:
        holm = f"{t['p_holm']:.4g}" if "p_holm" in t else ""
        lines.append(f"| {t['group']} | {t['kind']} | {t['label']} | {t['n']} | {t['k_a']} | {t['k_b']} | "
                     f"{t['b_a_only']} | {t['c_b_only']} | {t['p_exact']:.4g} | {holm} |")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Scenario 1: paired comparison of two runs on the same requests")
    ap.add_argument("--a", type=Path, required=True, help="run folder of model A")
    ap.add_argument("--b", type=Path, required=True, help="run folder of model B")
    ap.add_argument("--out-dir", type=Path, required=True, help="new folder for compare.json / compare.md")
    ap.add_argument("--splits-dir", type=Path, default=s1_select.DEFAULT_SPLITS_DIR)
    a = ap.parse_args(argv)
    rep = build(a.a, a.b, a.splits_dir)
    a.out_dir.mkdir(parents=True, exist_ok=False)
    (a.out_dir / "compare.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = to_markdown(rep)
    (a.out_dir / "compare.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
