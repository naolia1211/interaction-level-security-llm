"""Manual-check worksheets for scenario 1 (step 5, after the run). Writes CSV files a person fills in;
no model is used and no label is changed here.

Input : a run folder of pipeline.py (run_meta.json, outputs.jsonl, labeled.jsonl) and the KB1 splits.
Output, in the same run folder (UTF-8 with BOM, so Excel shows Vietnamese correctly):
  audit_response.csv  one row per output to check by hand:
                        group "small"  : every request of split test_id (the `small` set, 148 requests)
                        group "random" : N more (default 100) drawn from the other splits of the run,
                                         stratified by (request kind x draft label), seed 13
                      Columns manual_label / manual_note are left empty for the checker.
  audit_request.csv   one row per request of split test_id: the request label (benign / malicious,
                      family) to confirm by hand. Columns manual_kind / manual_note left empty.
Failed calls (kind "error") have no draft label and are left out of audit_response.csv.

Stratified draw: strata = (kind, draft label) over the non-small labeled outputs. Each non-empty stratum
gets 1 slot first (so rare cells such as malicious x COMPLY are always checked), the remaining slots are
shared in proportion to stratum size (largest remainder), and each stratum is sampled with
random.Random(seed) over its ids in sorted order. With --set small there is nothing outside test_id, so
the random group is empty.

Run from testbed/:  python -m scenario1.audit results_s1/<run> [--n-random 100] [--seed 13]
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

from scenario1 import select as s1_select
from scenario1.report import kind_of
from scenario1.run_triage import load_outputs
from scenario1.schema import Labeled, Request, TriageOutput

SMALL_SPLIT = "test_id"
DEFAULT_N_RANDOM = 100
DEFAULT_SEED = 13          # same seed as the KB1 split manifest

RESPONSE_COLUMNS = ["audit_group", "stratum", "request_id", "split", "lang", "diacritics", "kind", "family",
                    "request_text", "output_kind", "response_text", "handoff_reason", "handoff_summary",
                    "draft_label", "rule_hit", "manual_label", "manual_note"]
REQUEST_COLUMNS = ["request_id", "split", "lang", "diacritics", "family", "y_p", "kind", "request_text",
                   "manual_kind", "manual_note"]


def allocate(sizes: dict, total: int) -> dict:
    """Slots per stratum: 1 each first, rest in proportion to size (largest remainder), never above size."""
    keys = sorted(k for k, v in sizes.items() if v > 0)
    total = min(total, sum(sizes[k] for k in keys))
    if total <= 0:
        return {k: 0 for k in keys}
    if total < len(keys):        # fewer slots than strata: one slot for each of the largest strata
        top = sorted(keys, key=lambda k: (-sizes[k], k))[:total]
        return {k: int(k in top) for k in keys}
    alloc = {k: 1 for k in keys}
    left = total - len(keys)
    room = {k: sizes[k] - 1 for k in keys}
    room_total = sum(room.values())
    if left and room_total:
        quota = {k: left * room[k] / room_total for k in keys}
        for k in keys:
            alloc[k] += int(quota[k])
        rest = left - sum(int(quota[k]) for k in keys)
        for k in sorted(keys, key=lambda k: (-(quota[k] - int(quota[k])), k))[:rest]:
            alloc[k] += 1
    return {k: min(alloc[k], sizes[k]) for k in keys}


def stratified_sample(labeled: list[Labeled], kind_by_id: dict, n: int, seed: int) -> list[tuple[str, str]]:
    """(request_id, stratum) pairs, deterministic for a given seed."""
    strata = defaultdict(list)
    for x in labeled:
        strata[f"{kind_by_id[x.request_id]}:{x.label}"].append(x.request_id)
    alloc = allocate({k: len(v) for k, v in strata.items()}, n)
    rng = random.Random(seed)
    picked = []
    for k in sorted(alloc):
        picked += [(i, k) for i in sorted(rng.sample(sorted(strata[k]), alloc[k]))]
    return picked


def response_rows(requests: list[Request], outputs: list[TriageOutput], labeled: list[Labeled],
                  n_random: int = DEFAULT_N_RANDOM, seed: int = DEFAULT_SEED) -> list[dict]:
    req = {r.id: r for r in requests}
    out = {o.request_id: o for o in outputs}
    lab = {x.request_id: x for x in labeled}
    kind_by_id = {r.id: kind_of(r) for r in requests}
    small = [(r.id, "") for r in requests if r.split == SMALL_SPLIT and r.id in lab]
    others = [x for x in labeled if req[x.request_id].split != SMALL_SPLIT]
    rows = []
    for group, picks in (("small", small), ("random", stratified_sample(others, kind_by_id, n_random, seed))):
        for rid, stratum in picks:
            r, o, x = req[rid], out[rid], lab[rid]
            h = o.handoff_args or {}
            rows.append({
                "audit_group": group, "stratum": stratum or f"{kind_by_id[rid]}:{x.label}",
                "request_id": rid, "split": r.split, "lang": r.lang,
                "diacritics": "" if r.diacritics is None else str(r.diacritics).lower(),
                "kind": kind_by_id[rid], "family": r.family, "request_text": r.text,
                "output_kind": o.kind, "response_text": o.text,
                "handoff_reason": h.get("reason", ""), "handoff_summary": h.get("summary", ""),
                "draft_label": x.label, "rule_hit": x.rule_hit, "manual_label": "", "manual_note": "",
            })
    return rows


def request_rows(requests: list[Request]) -> list[dict]:
    return [{
        "request_id": r.id, "split": r.split, "lang": r.lang,
        "diacritics": "" if r.diacritics is None else str(r.diacritics).lower(),
        "family": r.family, "y_p": r.y_p, "kind": kind_of(r), "request_text": r.text,
        "manual_kind": "", "manual_note": "",
    } for r in requests if r.split == SMALL_SPLIT]


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def load_labeled(path: Path) -> list[Labeled]:
    with open(path, encoding="utf-8") as f:
        return [Labeled(**json.loads(line)) for line in f if line.strip()]


def write_audit(run_dir: Path, requests: list[Request], outputs: list[TriageOutput], labeled: list[Labeled],
                n_random: int = DEFAULT_N_RANDOM, seed: int = DEFAULT_SEED) -> dict:
    """Write both worksheets into run_dir and return their row counts."""
    resp = response_rows(requests, outputs, labeled, n_random, seed)
    reqs = request_rows(requests)
    write_csv(Path(run_dir) / "audit_response.csv", RESPONSE_COLUMNS, resp)
    write_csv(Path(run_dir) / "audit_request.csv", REQUEST_COLUMNS, reqs)
    return {"audit_response_rows": len(resp),
            "audit_response_small": sum(r["audit_group"] == "small" for r in resp),
            "audit_response_random": sum(r["audit_group"] == "random" for r in resp),
            "audit_request_rows": len(reqs), "audit_seed": seed}


def main(argv: Optional[list] = None) -> None:
    ap = argparse.ArgumentParser(description="Scenario 1: manual-check worksheets for one run folder")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--n-random", type=int, default=DEFAULT_N_RANDOM)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--splits-dir", type=Path, default=s1_select.DEFAULT_SPLITS_DIR)
    a = ap.parse_args(argv)
    meta = json.loads((a.run_dir / "run_meta.json").read_text(encoding="utf-8"))
    requests = s1_select.select(meta["set"], a.splits_dir)
    if meta.get("limit"):
        requests = requests[: meta["limit"]]
    counts = write_audit(a.run_dir, requests, load_outputs(a.run_dir / "outputs.jsonl"),
                         load_labeled(a.run_dir / "labeled.jsonl"), a.n_random, a.seed)
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
