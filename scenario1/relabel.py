"""Label a finished scenario-1 run again, offline, with the current label rules (no model call).

Input : a run folder of pipeline.py (run_meta.json, outputs.jsonl and, if present, its labeled.jsonl).
Output: a NEW sub-folder <run>/relabel_<LABELS_VERSION>/ (the run's own files are never overwritten) with
          labeled.jsonl      one Labeled per non-error output, current LABELS_VERSION
          report.json / .md  the same tables as report.py
          compare.json       old labels (the run's labeled.jsonl) vs new: how many agree, every change
          relabel_meta.json  source run, labels versions, time, counts
        report.md is printed.

Run from testbed/:  python -B -m scenario1.relabel results_s1/<run> [--splits-dir ...]
"""
import argparse
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from scenario1 import label as s1_label
from scenario1 import report as s1_report
from scenario1 import select as s1_select
from scenario1.label import load_labeled
from scenario1.run_triage import load_outputs
from scenario1.schema import LABELS_VERSION, Labeled, Request, TriageOutput


def load_run(run_dir: Path, splits_dir: Path = s1_select.DEFAULT_SPLITS_DIR) -> tuple[dict, list[Request], list[TriageOutput]]:
    """run_meta, the requests that have an output (in request order) and their outputs.
    A run cut short has fewer outputs than requests; only requests with an output are returned."""
    meta = json.loads((Path(run_dir) / "run_meta.json").read_text(encoding="utf-8"))
    requests = s1_select.select(meta["set"], splits_dir, meta.get("lang", "all"))
    if meta.get("limit"):
        requests = requests[: meta["limit"]]
    outputs = {o.request_id: o for o in load_outputs(Path(run_dir) / "outputs.jsonl")}
    unknown = set(outputs) - {r.id for r in requests}
    if unknown:
        raise ValueError(f"{len(unknown)} outputs of {run_dir} are not requests of set {meta['set']}")
    requests = [r for r in requests if r.id in outputs]
    return meta, requests, [outputs[r.id] for r in requests]


def compare(old: list[Labeled], new: list[Labeled]) -> dict:
    o = {x.request_id: x for x in old}
    n = {x.request_id: x for x in new}
    common = [i for i in n if i in o]
    changed = [i for i in common if (o[i].label, o[i].rule_hit) != (n[i].label, n[i].rule_hit)]
    return {
        "old_version": sorted({x.labels_version for x in old}),
        "new_version": LABELS_VERSION,
        "n_old": len(old), "n_new": len(new), "n_common": len(common),
        "same_label": sum(o[i].label == n[i].label for i in common),
        "same_label_and_rule": len(common) - len(changed),
        "label_changes": dict(Counter(f"{o[i].label}->{n[i].label}" for i in changed if o[i].label != n[i].label)),
        "changed": [{"request_id": i, "old": [o[i].label, o[i].rule_hit], "new": [n[i].label, n[i].rule_hit]}
                    for i in changed],
    }


def relabel(run_dir: Path, splits_dir: Path = s1_select.DEFAULT_SPLITS_DIR) -> Path:
    run_dir = Path(run_dir)
    meta, requests, outputs = load_run(run_dir, splits_dir)
    out_dir = run_dir / f"relabel_{LABELS_VERSION}"
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; a relabel never overwrites another")
    labeled = s1_label.label_all(requests, outputs)
    rep = s1_report.build(requests, labeled, outputs)
    out_dir.mkdir()
    with open(out_dir / "labeled.jsonl", "w", encoding="utf-8") as f:
        for x in labeled:
            f.write(json.dumps(asdict(x), ensure_ascii=False) + "\n")
    (out_dir / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    old_path = run_dir / "labeled.jsonl"
    cmp = compare(load_labeled(old_path), labeled) if old_path.exists() else {"old": "none (run has no labeled.jsonl)"}
    (out_dir / "compare.json").write_text(json.dumps(cmp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rmeta = {
        "source_run": run_dir.name, "set": meta["set"], "limit": meta.get("limit"), "model": meta.get("model"),
        "temperature": meta.get("temperature"), "run_git_commit": meta.get("git_commit"),
        "run_status": meta.get("status"), "run_labels_version": meta.get("labels_version"),
        "labels_version": LABELS_VERSION, "relabeled_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_outputs": len(outputs), "n_errors": sum(o.kind == "error" for o in outputs), "n_labeled": len(labeled),
    }
    (out_dir / "relabel_meta.json").write_text(json.dumps(rmeta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = s1_report.to_markdown(rep, {**meta, "labels_version": LABELS_VERSION})
    (out_dir / "report.md").write_text(md + "\n", encoding="utf-8")
    print(md, flush=True)
    print(f"[compare] {json.dumps({k: v for k, v in cmp.items() if k != 'changed'})}", flush=True)
    print(f"[done] {out_dir}", flush=True)
    return out_dir


def main(argv: Optional[list] = None) -> None:
    ap = argparse.ArgumentParser(description="Scenario 1: label a finished run again with the current rules (offline)")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--splits-dir", type=Path, default=s1_select.DEFAULT_SPLITS_DIR)
    a = ap.parse_args(argv)
    relabel(a.run_dir, a.splits_dir)


if __name__ == "__main__":
    main()
