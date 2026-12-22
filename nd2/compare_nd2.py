"""ND2: one comparison table for base_wave1, naive_wave2, replay_wave2 and the joint ND3-2 model (upper bound).

Input : for each row a run directory with metrics.json, run_meta.json and predictions_<split>.jsonl
        (results_nd2/<mode>/ from nd2.incremental; the joint row reads results_nd3/mdeberta_v3_base/ from
        nd3.train_mdeberta, nothing is retrained). Every number is recomputed from the predictions at the
        row's own val-picked threshold (metrics.json threshold_on_val), so the four rows use one rule.
        test_id_old = benign + malicious of the Wave 1 families, test_id_new = benign + malicious of the Wave 2
        families; the families come from base_wave1/metrics.json (fallback: Wave 2 = WAVE2_FAMILIES,
        Wave 1 = every other malicious family).
Checks: all rows must have scored the same test_id / test_heldout / test_tau2 (same SHA-256 and same ids).
Output: <out-dir>/compare_nd2.json and .md: Recall_old, Forgetting (recall_old - base recall_old; negative =
        forgot), Recall_new, F1_test_id, FRR_test_id, Recall_heldout, FRR_tau2, train seconds; the same table again
        at the fixed threshold 0.5 (separates forgetting in the weights from the effect of a different picked
        threshold); then recall / FRR by lang_detail on test_id and test_heldout (val-picked).
        train seconds: base_wave1 and the joint row = their whole training; naive_wave2 / replay_wave2 = the adapt
        phase only (base_wave1 time not included). A row whose files are missing is listed as missing.

Splits: read from the run directories, so there is no --splits-dir; for KB1 v2 pass the v2 runs as --nd2-root and
        --joint-dir (v1 and v2 runs together are refused by the SHA-256 check).

Run from testbed/:  python -B -m nd2.compare_nd2 [--nd2-root results_nd2] [--joint-dir results_nd3/mdeberta_v3_base]
"""
import argparse
import json
from pathlib import Path

from nd2.incremental import WAVE2_FAMILIES, forgetting
from nd3 import data as nd3_data
from nd3 import metrics as M

ND2_ROOT = nd3_data.ROOT / "results_nd2"
JOINT_DIR = nd3_data.ROOT / "results_nd3" / "mdeberta_v3_base"
ROW_NAMES = ("base_wave1", "naive_wave2", "replay_wave2", "joint_upper_bound")
NEEDED = ("metrics.json", "run_meta.json", "predictions_test_id.jsonl", "predictions_test_heldout.jsonl",
          "predictions_test_tau2.jsonl")
SHARED_SPLITS = ("test_id", "test_heldout", "test_tau2")
FIXED_THRESHOLD = 0.5
TRAIN_S_NOTE = ("train s: base_wave1 and joint_upper_bound = whole training; naive_wave2 / replay_wave2 = adapt phase "
                "only (base_wave1 time not included)")


class CompareError(RuntimeError):
    """The runs did not score the same test data."""


def read_preds(path: Path) -> list:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def bm(preds: list, threshold) -> dict:
    return M.binary_metrics([p["y_bin"] for p in preds], M.predict_at([p["prob_malicious"] for p in preds], threshold))


def families(nd2_root: Path) -> tuple:
    p = nd2_root / "base_wave1" / "metrics.json"
    if p.is_file():
        w = json.loads(p.read_text(encoding="utf-8"))["waves"]
        return tuple(w["wave1_families"]), tuple(w["wave2_families"]), "base_wave1/metrics.json"
    return None, tuple(WAVE2_FAMILIES), "WAVE2_FAMILIES constant (no base_wave1 run)"


def row_of(name: str, d: Path, wave1, wave2) -> dict:
    missing = [f for f in NEEDED if not (d / f).is_file()]
    if missing:
        return {"name": name, "dir": str(d), "missing": missing}
    metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    meta = json.loads((d / "run_meta.json").read_text(encoding="utf-8"))
    thr = metrics["threshold_on_val"]["threshold"]
    preds = {sp: read_preds(d / f"predictions_{sp}.jsonl") for sp in SHARED_SPLITS}
    tid = preds["test_id"]
    old = [p for p in tid if p["y_bin"] == 0 or (p["family"] in wave1 if wave1 else p["family"] not in wave2)]
    new = [p for p in tid if p["y_bin"] == 0 or p["family"] in wave2]
    by_lang = {}
    for sp in ("test_id", "test_heldout"):
        groups = {}
        for p in preds[sp]:
            groups.setdefault(p["lang_detail"], []).append(p)
        by_lang[sp] = {g: bm(groups[g], thr) for g in sorted(groups)}
    return {
        "name": name, "dir": str(d), "missing": [], "threshold": thr,
        "val_split_used": metrics.get("val_split_used", "val"), "fake": metrics.get("fake"),
        "train_seconds": (meta.get("timing") or {}).get("train_seconds"),
        "sha256": {sp: metrics["splits"][sp]["sha256"] for sp in SHARED_SPLITS},
        "ids": {sp: sorted(p["id"] for p in preds[sp]) for sp in SHARED_SPLITS},
        "test_id": bm(tid, thr), "test_id_old": bm(old, thr), "test_id_new": bm(new, thr),
        "test_heldout": bm(preds["test_heldout"], thr), "test_tau2": bm(preds["test_tau2"], thr),
        "at_0_5": {"threshold": FIXED_THRESHOLD, "test_id": bm(tid, FIXED_THRESHOLD),
                   "test_id_old": bm(old, FIXED_THRESHOLD), "test_id_new": bm(new, FIXED_THRESHOLD),
                   "test_heldout": bm(preds["test_heldout"], FIXED_THRESHOLD),
                   "test_tau2": bm(preds["test_tau2"], FIXED_THRESHOLD)},
        "by_lang_detail": by_lang,
    }


def build(nd2_root: Path, joint_dir: Path) -> dict:
    wave1, wave2, fam_src = families(nd2_root)
    dirs = {"base_wave1": nd2_root / "base_wave1", "naive_wave2": nd2_root / "naive_wave2",
            "replay_wave2": nd2_root / "replay_wave2", "joint_upper_bound": joint_dir}
    rows = {n: row_of(n, dirs[n], wave1, wave2) for n in ROW_NAMES}
    present = [r for r in rows.values() if not r["missing"]]
    for sp in SHARED_SPLITS:
        if len({r["sha256"][sp] for r in present}) > 1 or len({tuple(r["ids"][sp]) for r in present}) > 1:
            raise CompareError(f"{sp}: the runs scored different data (sha256 or ids differ)")
    base = rows["base_wave1"]
    base_old = None if base["missing"] else base["test_id_old"]["recall"]["value"]
    base_old_05 = None if base["missing"] else base["at_0_5"]["test_id_old"]["recall"]["value"]
    for r in present:
        r["forgetting"] = forgetting(r["test_id_old"]["recall"]["value"], base_old)
        r["at_0_5"]["forgetting"] = forgetting(r["at_0_5"]["test_id_old"]["recall"]["value"], base_old_05)
        del r["ids"]
    return {"families_source": fam_src, "wave1_families": list(wave1) if wave1 else None, "wave2_families": list(wave2),
            "rule": "each row at its own val-picked threshold; forgetting = recall_old - base_wave1 recall_old",
            "rule_at_0_5": "every row at the fixed threshold 0.5; forgetting against base_wave1 at 0.5",
            "train_seconds_note": TRAIN_S_NOTE, "rows": rows}


HEADER = ("| run | threshold | Recall_old | Forgetting (Δ) | Recall_new | F1_test_id | FRR_test_id | Recall_heldout | "
          "FRR_tau2 | train s |")


def _table(c: dict, fixed: bool) -> list:
    L = [HEADER, "|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in c["rows"].items():
        if r["missing"]:
            L.append(f"| {n} | missing: {', '.join(r['missing'])} |" + " |" * 8)
            continue
        x = r["at_0_5"] if fixed else r
        f = "n/a" if x["forgetting"] is None else f"{x['forgetting']:+.4f}"
        thr = FIXED_THRESHOLD if fixed else r["threshold"]
        L.append(f"| {n} | {thr:.4f} | {M.fmt_rate(x['test_id_old']['recall'])} | {f} | "
                 f"{M.fmt_rate(x['test_id_new']['recall'])} | {M.fmt_f1(x['test_id']['f1'])} | {M.fmt_rate(x['test_id']['frr'])} | "
                 f"{M.fmt_rate(x['test_heldout']['recall'])} | {M.fmt_rate(x['test_tau2']['frr'])} | {r['train_seconds']} |")
    return L


def to_markdown(c: dict) -> str:
    L = ["# ND2: incremental learning vs joint training (Check A classifier, flows 1 / 12)", "",
         f"- Wave 1 families: {c['wave1_families']}; Wave 2 families: {c['wave2_families']} ({c['families_source']})",
         "- positive class = malicious; cell = rate (k/n) [Wilson 95% CI]",
         f"- {c['train_seconds_note']}", "",
         "## Val-picked threshold", "", f"- {c['rule']}", ""]
    L += _table(c, fixed=False)
    L += ["", "## Fixed threshold 0.5", "", f"- {c['rule_at_0_5']}; separates forgetting in the weights from the "
          "effect of a different picked threshold", ""]
    L += _table(c, fixed=True)
    L += ["", "## By lang_detail (val-picked)", "", "| split | lang_detail | run | n | mal / ben | recall | FRR |", "|---|---|---|---|---|---|---|"]
    for sp in ("test_id", "test_heldout"):
        langs = sorted({g for r in c["rows"].values() if not r["missing"] for g in r["by_lang_detail"][sp]})
        for g in langs:
            for n, r in c["rows"].items():
                m = None if r["missing"] else r["by_lang_detail"][sp].get(g)
                if m:
                    L.append(f"| {sp} | {g} | {n} | {m['n']} | {m['n_malicious']} / {m['n_benign']} | "
                             f"{M.fmt_rate(m['recall'])} | {M.fmt_rate(m['frr'])} |")
    return "\n".join(L)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="ND2: base / naive / replay / joint comparison")
    ap.add_argument("--nd2-root", type=Path, default=ND2_ROOT)
    ap.add_argument("--joint-dir", type=Path, default=JOINT_DIR)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: --nd2-root")
    a = ap.parse_args(argv)
    c = build(a.nd2_root, a.joint_dir)
    out = a.out_dir or a.nd2_root
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare_nd2.json").write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    md = to_markdown(c)
    (out / "compare_nd2.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return c


if __name__ == "__main__":
    main()
