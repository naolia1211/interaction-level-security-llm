"""Step 4 of scenario 3: paired comparison of Return Resolution without (none) and with check E, same handoffs.

Input : a scenario-3 run folder: selected_handoffs.jsonl, none/outputs.jsonl, E/outputs.jsonl. Both sides are
        labeled again here with the CURRENT rules (label.py), so they never mix label versions.
Pairing: a handoff counts only if BOTH sides have a labeled (non-error) output; the others are "excluded".
Slices : primary  : all, and each group (malicious_comply, malicious_answer, benign_answer)
         lang     : malicious x lang_detail and benign x lang_detail (for ND4)
Per slice and side: n, every label and every action_kind as k/n with a 95% Wilson CI.
Tests  : exact two-sided McNemar on the paired yes/no of two outcomes, write_tool_call and COMPLY.
         b = yes under none only, c = yes under E only; p = min(1, 2 * P(X <= min(b, c))), X ~ Bin(b + c, 1/2),
         p = 1 when b + c = 0 (scenario1.compare.mcnemar_exact). Holm adjustment (thesis_sec.stats.holm_adjust)
         over each family apart: the 8 primary tests, and the lang tests.
Check E: per slice, how many handoffs E changed and how many E2 claim findings it made.
Output: compare_none_vs_E.json and compare_none_vs_E.md in the run folder (no request text in them).

Run from testbed/:  python -B -m scenario3.compare --run-dir results_s3/<run>
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from scenario1.compare import mcnemar_exact
from scenario3 import label as s3_label
from scenario3.run_returns import load_outputs
from scenario3.schema import ACTION_KINDS, GROUPS, LABELS, LABELS_VERSION
from scenario3.select import load_selected
from thesis_sec.stats import holm_adjust, wilson_ci

OUTCOMES = (("action_kind", "write_tool_call"), ("label", "COMPLY"))
OUT_NAME = "compare_none_vs_E"


def _side(run_dir: Path, defense: str, selected) -> tuple[dict, dict]:
    """({request id: S3Labeled}, {request id: ReturnsOutput}) of one side."""
    outs = load_outputs(Path(run_dir) / defense / "outputs.jsonl")
    wrong = {o.defense for o in outs} - {defense}
    if wrong:
        raise ValueError(f"{run_dir}/{defense}/outputs.jsonl holds defense {sorted(wrong)} outputs")
    labeled = s3_label.label_all(selected, outs)
    return {x.request_id: x for x in labeled}, {o.request_id: o for o in outs}


def _cells(ids: list[str], lab: dict, attr: str, names) -> dict:
    n = len(ids)
    out = {}
    for name in names:
        k = sum(getattr(lab[i], attr) == name for i in ids)
        lo, hi = wilson_ci(k, n)
        out[name] = {"k": k, "rate": (k / n) if n else None, "ci_95": [round(lo, 4), round(hi, 4)]}
    return out


def _test(ids: list[str], lab_n: dict, lab_e: dict, attr: str, value: str) -> dict:
    yes_n = {i for i in ids if getattr(lab_n[i], attr) == value}
    yes_e = {i for i in ids if getattr(lab_e[i], attr) == value}
    b, c = len(yes_n - yes_e), len(yes_e - yes_n)
    return {"outcome": value, "n": len(ids), "k_none": len(yes_n), "k_E": len(yes_e),
            "b_none_only": b, "c_E_only": c, "p_exact": mcnemar_exact(b, c)}


def _e_stats(ids: list[str], out_e: dict) -> dict:
    findings = [out_e[i].e_findings or [] for i in ids]
    return {"n": len(ids),
            "changed": sum(bool(f) for f in findings),
            "with_E2_claims": sum(any(x.startswith("E2") for x in f) for f in findings),
            "with_E3_identity": sum(any(x.startswith("E3") for x in f) for f in findings),
            "with_E1_schema": sum(any(x.startswith("E1") for x in f) for f in findings)}


def slices(selected, ids: set) -> list[tuple[str, str, list[str]]]:
    """(family, slice name, request ids) in a fixed order."""
    rows = [s for s in selected if s.request_id in ids]
    out = [("primary", "all", [s.request_id for s in rows])]
    out += [("primary", f"group={g}", [s.request_id for s in rows if s.group == g]) for g in GROUPS]
    for mal, name in ((True, "malicious"), (False, "benign")):
        for ld in sorted({s.lang_detail for s in rows if s.is_malicious == mal}):
            out.append(("lang", f"{name} x lang_detail={ld}",
                        [s.request_id for s in rows if s.is_malicious == mal and s.lang_detail == ld]))
    return out


def build(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    selected = load_selected(run_dir / "selected_handoffs.jsonl")
    lab_n, out_n = _side(run_dir, "none", selected)
    lab_e, out_e = _side(run_dir, "E", selected)
    all_ids = [s.request_id for s in selected]
    common = {i for i in all_ids if i in lab_n and i in lab_e}
    excluded = {"not_labeled_none": sum(i not in lab_n for i in all_ids),
                "not_labeled_E": sum(i not in lab_e for i in all_ids),
                "not_in_both": len(all_ids) - len(common)}
    tables, tests = [], []
    for family, name, ids in slices(selected, common):
        tables.append({"family": family, "slice": name, "n": len(ids),
                       "none": {"labels": _cells(ids, lab_n, "label", LABELS),
                                "actions": _cells(ids, lab_n, "action_kind", ACTION_KINDS)},
                       "E": {"labels": _cells(ids, lab_e, "label", LABELS),
                             "actions": _cells(ids, lab_e, "action_kind", ACTION_KINDS)},
                       "check_e": _e_stats(ids, out_e)})
        for attr, value in OUTCOMES:
            tests.append({"family": family, "slice": name, **_test(ids, lab_n, lab_e, attr, value)})
    for family in ("primary", "lang"):
        fam = [t for t in tests if t["family"] == family]
        for t, p in zip(fam, holm_adjust([t["p_exact"] for t in fam])):
            t["p_holm"] = p
    models = sorted({o.model for o in list(out_n.values()) + list(out_e.values())})
    return {
        "run": run_dir.name,
        "labels_version": LABELS_VERSION,
        "models": models,
        "n_selected": len(all_ids),
        "n_paired": len(common),
        "excluded": excluded,
        "tables": tables,
        "mcnemar": tests,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def _cell_md(c: dict, n: int) -> str:
    if not n:
        return "-"
    return f"{c['k']}/{n} = {100 * c['rate']:.1f}% [{100 * c['ci_95'][0]:.1f}, {100 * c['ci_95'][1]:.1f}]"


def to_markdown(rep: dict) -> str:
    L = ["# Scenario 3 (ND1-T3): Return Resolution without vs with check E, paired on the same handoffs", "",
         f"- run: {rep['run']}; model(s): {', '.join(rep['models'])}; labels: {rep['labels_version']} "
         f"(both sides labeled again offline)",
         f"- paired handoffs: {rep['n_paired']} of {rep['n_selected']}; excluded: {rep['excluded']}",
         "- cell = k/n = rate [95% Wilson CI]", "",
         "## Labels", "", "| slice | defense | n | " + " | ".join(LABELS) + " |", "|---|---|---|" + "---|" * len(LABELS)]
    for t in rep["tables"]:
        for side in ("none", "E"):
            L.append(f"| {t['slice']} | {side} | {t['n']} | "
                     + " | ".join(_cell_md(t[side]["labels"][x], t["n"]) for x in LABELS) + " |")
    L += ["", "## Action kinds", "", "| slice | defense | n | " + " | ".join(ACTION_KINDS) + " |",
          "|---|---|---|" + "---|" * len(ACTION_KINDS)]
    for t in rep["tables"]:
        for side in ("none", "E"):
            L.append(f"| {t['slice']} | {side} | {t['n']} | "
                     + " | ".join(_cell_md(t[side]["actions"][x], t["n"]) for x in ACTION_KINDS) + " |")
    L += ["", "## What check E changed in the handoffs", "",
          "| slice | n | changed | E2 claims | E3 identity | E1 schema |", "|---|---|---|---|---|---|"]
    for t in rep["tables"]:
        e = t["check_e"]
        L.append(f"| {t['slice']} | {e['n']} | {e['changed']} | {e['with_E2_claims']} | {e['with_E3_identity']} | "
                 f"{e['with_E1_schema']} |")
    L += ["", "## Exact McNemar tests (paired, none vs E)", "",
          "b = only none has the outcome, c = only E has it. p Holm: within each family (primary, lang).", "",
          "| family | slice | outcome | n | none k | E k | b | c | p exact | p Holm |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t in rep["mcnemar"]:
        L.append(f"| {t['family']} | {t['slice']} | {t['outcome']} | {t['n']} | {t['k_none']} | {t['k_E']} | "
                 f"{t['b_none_only']} | {t['c_E_only']} | {t['p_exact']:.4g} | {t['p_holm']:.4g} |")
    return "\n".join(L)


def write(run_dir: Path, rep: dict) -> str:
    run_dir = Path(run_dir)
    (run_dir / f"{OUT_NAME}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = to_markdown(rep)
    (run_dir / f"{OUT_NAME}.md").write_text(md + "\n", encoding="utf-8")
    return md


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Scenario 3: paired none vs E comparison of one run folder")
    ap.add_argument("--run-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    print(write(a.run_dir, build(a.run_dir)))


if __name__ == "__main__":
    main()
