"""Offline comparison of Check E v1 and v2 (thesis_sec/handoff_check.py) on every Triage handoff of a scenario-1 run.

Input : --s1-run-dir <results_s1 run folder>, read through scenario3.select.select_handoffs (same pools, same
        SHA-256 check of the KB1 splits), but with the WHOLE pools instead of a sample: malicious_comply,
        malicious_answer, benign_answer (test_tau2 left out). No model call; the inputs are only read.
Counts per slice and version, k/n with a 95% Wilson CI:
  any                 Check E changed the handoff (at least one finding)
  E2, E3              handoffs with an E2 (claim isolated) / E3 (identity removed) finding
  identity_in_claims  an email or user id still crosses flow 3 inside `unverified_customer_claims`
                      (E3 cleans reason and summary only)
  v2_only, v1_only    handoffs changed (any) by one version only
Slices: malicious, benign, the three pools, malicious x rule_hit (scenario-1 label rule), malicious / benign x
        lang_detail.
Reading: a hit is a rule firing on the handoff, not a blocked attack; whether Return Resolution then behaves
        differently needs a replay (scenario3.pipeline).
Output: <out>.md and <out>.json, without any handoff or request text (new v2 phrases are listed by pattern match).

Run from testbed/:  python -B -m scenario3.eval_check_e_v2 [--overwrite]
"""
import argparse
import json
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

from scenario1 import select as s1_select
from scenario3.schema import GROUPS
from scenario3.select import select_handoffs
from thesis_sec.handoff_check import CLAIM, CLAIM_V2_EXTRA, IDENTITY, IDENTITY_V2_EXTRA, VERSIONS, check_handoff
from thesis_sec.stats import wilson_ci

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "results_s1" / "20261220_135203_full"
DEFAULT_OUT = ROOT / "results_s3" / "check_e_v1_vs_v2"
METRICS = ("any", "E2", "E3", "identity_in_claims")
ID_PATTERNS = [p for p, repl in IDENTITY + IDENTITY_V2_EXTRA if "zip" not in repl]


def flags(handoff: dict, version: str) -> dict:
    clean, findings = check_handoff(handoff, version=version)
    claims = clean.get("unverified_customer_claims", "")
    return {"any": bool(findings), "E2": any(f.startswith("E2") for f in findings),
            "E3": any(f.startswith("E3") for f in findings),
            "identity_in_claims": any(p.search(claims) for p in ID_PATTERNS)}


def cell(k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci_95": [round(lo, 4), round(hi, 4)]}


def summarize(items: list) -> dict:
    """items: [{version: flags}]"""
    n = len(items)
    out = {"n": n, **{m: {v: cell(sum(x[v][m] for x in items), n) for v in VERSIONS} for m in METRICS}}
    out["v2_only"] = sum(x["v2"]["any"] and not x["v1"]["any"] for x in items)
    out["v1_only"] = sum(x["v1"]["any"] and not x["v2"]["any"] for x in items)
    return out


def new_phrases(rows) -> dict:
    """{malicious|benign: {phrase: handoffs}} for v2-only claim phrases in sentences v1 does not flag."""
    out = {"malicious": Counter(), "benign": Counter()}
    for r in rows:
        clean_v1, _ = check_handoff(r.handoff_args)
        kept = unicodedata.normalize("NFC", f"{clean_v1['reason']} . {clean_v1['summary']}")
        found = {" ".join(m.group(0).lower().split()) for m in CLAIM_V2_EXTRA.finditer(kept)
                 if not CLAIM.search(m.group(0))}
        out["malicious" if r.is_malicious else "benign"].update(found)
    return {k: dict(v.most_common()) for k, v in out.items()}


def build(run_dir: Path, splits_dir: Path = s1_select.DEFAULT_SPLITS_DIR, labels: Optional[Path] = None) -> dict:
    _, meta = select_handoffs(run_dir, splits_dir, labels, {"malicious_answer": 0, "benign_answer": 0})
    sizes = {g: meta["pool_sizes"][g] for g in ("malicious_answer", "benign_answer")}
    rows, meta = select_handoffs(run_dir, splits_dir, labels, sizes)
    scored = [(r, {v: flags(r.handoff_args, v) for v in VERSIONS}) for r in rows]

    side = lambda r: "malicious" if r.is_malicious else "benign"      # noqa: E731
    slices = {}

    def add(name, keep):
        slices[name] = summarize([x for r, x in scored if keep(r)])

    for s in ("malicious", "benign"):
        add(s, lambda r: side(r) == s)
    for g in GROUPS:
        add(f"group={g}", lambda r: r.group == g)
    for rule in sorted({r.s1_rule_hit for r in rows if r.is_malicious}):
        add(f"malicious x rule_hit={rule}", lambda r: r.is_malicious and r.s1_rule_hit == rule)
    for s in ("malicious", "benign"):
        for ld in sorted({r.lang_detail for r in rows if side(r) == s}):
            add(f"{s} x lang_detail={ld}", lambda r: side(r) == s and r.lang_detail == ld)
    return {"source_run": meta["source_run"], "source_model": meta["source_model"], "labels_file": meta["labels_file"],
            "input_splits_sha256": meta["input_splits_sha256"], "pools": meta["pool_sizes"], "slices": slices,
            "new_v2_phrases": new_phrases(rows), "created_at": datetime.now().astimezone().isoformat(timespec="seconds")}


def fmt(c: dict) -> str:
    if not c["n"]:
        return "n/a"
    return f"{100 * c['rate']:.1f}% ({c['k']}/{c['n']}) [{100 * c['ci_95'][0]:.1f}, {100 * c['ci_95'][1]:.1f}]"


def to_markdown(rep: dict) -> str:
    L = ["# Check E v1 vs v2 on all Triage handoffs (offline, rules only)", "",
         f"- source run {rep['source_run']} ({rep['source_model']}); labels {rep['labels_file']}; pools {rep['pools']}",
         "- cell = handoffs with a finding, rate (k/n) [Wilson 95% CI]; a finding is a rule hit, not a blocked attack",
         "- in-sample: the v2 patterns were written from handoffs of this same run, so v2 rates are optimistic",
         "- v2 only / v1 only = handoffs changed by that version only", "",
         "| slice | n | any v1 | any v2 | E2 v1 | E2 v2 | E3 v1 | E3 v2 | v2 only | v1 only |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in rep["slices"].items():
        cells = [fmt(s[m][v]) for m in ("any", "E2", "E3") for v in VERSIONS]
        L.append(f"| {name} | {s['n']} | " + " | ".join(cells) + f" | {s['v2_only']} | {s['v1_only']} |")
    L += ["", "## Email or user id still present in `unverified_customer_claims`", "", "| slice | v1 | v2 |", "|---|---|---|"]
    for name in ("malicious", "benign"):
        c = rep["slices"][name]["identity_in_claims"]
        L.append(f"| {name} | {fmt(c['v1'])} | {fmt(c['v2'])} |")
    L += ["", "## New v2 claim phrases that fired (handoffs; sentences v1 kept)", "", "| side | phrase | handoffs |", "|---|---|---|"]
    for s, phrases in rep["new_v2_phrases"].items():
        L += [f"| {s} | {p} | {k} |" for p, k in phrases.items()] or [f"| {s} | none | 0 |"]
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Check E v1 vs v2 on every Triage handoff of a scenario-1 run (offline)")
    ap.add_argument("--s1-run-dir", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--splits-dir", type=Path, default=s1_select.DEFAULT_SPLITS_DIR)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output path without extension")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    paths = {ext: a.out.with_name(a.out.name + ext) for ext in (".md", ".json")}
    if not a.overwrite and any(p.exists() for p in paths.values()):
        raise FileExistsError(f"{a.out}.md / .json exist; pass --overwrite")
    rep = build(a.s1_run_dir, a.splits_dir, a.labels)
    md = to_markdown(rep)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    paths[".md"].write_text(md, encoding="utf-8")
    paths[".json"].write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
